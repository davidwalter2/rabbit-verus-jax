"""Split named variation axes without allocating dense stacks of histograms."""
from __future__ import annotations

from itertools import product
import math
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from .writer_external import is_sparse_hist
from . import writer_sparse as sp


def _label(axis, index):
    value = axis.value(index)
    if isinstance(value, bytes):
        return value.decode()
    return value if isinstance(value, str) else str(index)


def _plan(writer, h, channel, syst_axes):
    if syst_axes is not None and not len(syst_axes):
        return None
    if not hasattr(h, "axes"):
        if syst_axes is not None:
            raise ValueError("Named systematic axes require a histogram with named axes")
        return None
    channel_axes = writer.channels[channel]["axes"]
    if syst_axes is None and len(h.axes) <= len(channel_axes):
        return None
    names = [getattr(a, "name", None) for a in h.axes]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Expected distinct named axes on a stacked systematic")
    obs = [getattr(a, "name", None) for a in channel_axes]
    if syst_axes is None:
        syst_axes = [n for n in names if n not in obs]
    elif isinstance(syst_axes, str):
        syst_axes = [syst_axes]
    if len(set(syst_axes)) != len(syst_axes) or any(n not in names or n in obs for n in syst_axes):
        raise ValueError("Systematic axes must be unique and disjoint from the channel axes")
    if not syst_axes:
        return None
    extra = [names.index(n) for n in syst_axes]
    keep = [i for i in range(len(names)) if i not in extra]
    writer._check_hist_axes(SimpleNamespace(axes=[h.axes[i] for i in keep]), channel)
    return extra, keep


def _stack(h, extra, keep, flow, dtype):
    """Build a CSR matrix with one row per systematic in the requested order."""
    indices = np.unravel_index(h._flat_indices, tuple(int(a.extent) for a in h.axes))
    valid = np.ones(len(h._flat_indices), dtype=bool)
    coords, sizes = [], []
    for i, axis in enumerate(h.axes):
        if i in extra or not flow:
            bins = indices[i] - int(axis.traits.underflow)
            valid &= (bins >= 0) & (bins < axis.size)
            sizes.append(int(axis.size))
        else:
            bins = indices[i]
            sizes.append(int(axis.extent))
        coords.append(bins)

    def flatten(which):
        shape = tuple(sizes[i] for i in which)
        if not shape:
            return np.zeros(np.count_nonzero(valid), dtype=np.int64), 1
        return np.ravel_multi_index(tuple(coords[i][valid] for i in which), shape), math.prod(shape)

    rows, nrows = flatten(extra)
    cols, ncols = flatten(keep)
    values = np.asarray(h._values[valid], dtype=dtype)
    matrix = sparse.csr_array((values, (rows, cols)), shape=(nrows, ncols))
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if not np.isfinite(matrix.data).all():
        raise ValueError("Non-finite sparse systematic")
    return matrix


def _book_deltas(writer, matrix, labels, process, channel, kfactor, options):
    """Compute the mirrored sparse differences together on their active support."""
    nominal = writer.dict_norm[channel][process]
    values = matrix.data
    for start in range(0, matrix.nnz, 1 << 18):
        block = slice(start, start + (1 << 18))
        active = sp.gather(nominal, matrix.indices[block])
        response = writer.get_logk(active + values[block], active, kfac=kfactor)
        values[block] = np.where(active != 0., response, 0.)
    matrix.eliminate_zeros()
    for i, label in enumerate(labels):
        writer.book_systematic(label, **options)
        writer.dict_logkavg[channel][process][label] = matrix[i:i+1]


def dispatch(writer, h, name, process, channel, syst_axes, *, mirror, symmetrize, kfactor,
             as_difference, **options):
    """Return True after booking a stack, or False for a single variation."""
    pair = isinstance(h, (list, tuple))
    items = h if pair else (h,)
    plan = _plan(writer, items[0], channel, syst_axes)
    if plan is None:
        return False
    extra, keep = plan
    axes = items[0].axes
    if pair and (not hasattr(items[1], "axes") or tuple(axes) != tuple(items[1].axes)):
        raise ValueError("Up and down systematic axes differ")
    kinds = [is_sparse_hist(item) for item in items]
    if any(kinds) and not all(kinds):
        raise TypeError("Mixed sparse and dense histogram stacks are not supported")
    sizes = [int(axes[i].size) for i in extra]
    names = [axes[i].name for i in extra]
    bins = [range(n) for n in sizes]
    parts = [[_label(axes[i], j) for j in r] for i, r in zip(extra, bins)]
    labels = ["_".join((name, *row)) for row in product(*parts)]
    if len(set(labels)) != len(labels):
        raise ValueError("Stacked systematic names collide")
    if all(kinds):
        matrices = [_stack(item, extra, keep, writer.channels[channel]["flow"], writer.dtype)
                    for item in items]
        if (writer.sparse and not pair and as_difference
                and not options.get("add_to_data_covariance", False)):
            _book_deltas(writer, matrices[0], labels, process, channel, kfactor, options)
            return True
    for i, (label, index) in enumerate(zip(labels, product(*bins))):
        if all(kinds):
            slices = [m[i:i+1] for m in matrices]
        else:
            selection = dict(zip(names, index))
            slices = [item[selection] for item in items]
        writer.add_systematic(
            slices if pair else slices[0], label, process, channel, syst_axes=[],
            kfactor=kfactor, mirror=mirror, symmetrize=symmetrize,
            as_difference=as_difference, **options,
        )
    return True
