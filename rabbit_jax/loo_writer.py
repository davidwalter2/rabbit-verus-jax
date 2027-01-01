"""Fold-aware histogram booking and HDF5 output for the JAX tensor writer."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import operator

import jax.numpy as jnp
import numpy as np

from . import _verified_kernels as vk


@dataclass
class FoldedProcess:
    axis: object
    nominal: np.ndarray
    variance: np.ndarray
    shared: np.ndarray
    variations: dict = field(default_factory=dict)


def _read(writer, h, channel, axis, *, variance=False):
    names = list(h.axes.name)
    if isinstance(axis, str):
        if axis not in names:
            raise ValueError(f"Missing fold axis {axis!r}")
        i = names.index(axis)
    else:
        i = operator.index(axis)
        if not -len(names) <= i < len(names):
            raise ValueError("Invalid fold axis index")
        i %= len(names)
    a = h.axes[i]
    if a.size < 2:
        raise ValueError("MC-stat fold axis must have size >= 2")
    other = list(h.axes)
    other.pop(i)
    axes = writer.channels[channel]["axes"]
    if len(axes) != len(other) or any(x != y for x, y in zip(axes, other)):
        raise ValueError("Fold histogram axes differ from the channel")
    read = h.variances if variance else h.values
    array = read(flow=True)
    if array is None:
        raise ValueError("Fold histogram requires variances")
    arr = np.moveaxis(array, i, 0)
    start = int(a.traits.underflow)
    if (start and arr[0].any()) or (a.traits.overflow and arr[-1].any()):
        raise ValueError("Nonempty flow bin on the MC-stat fold axis")
    arr = (arr[start:start + a.size] if writer.channels[channel]["flow"]
           else np.moveaxis(read(), i, 0))
    arr = np.array(arr, dtype=writer.dtype, order="C").reshape(a.size, -1)
    if arr.shape[1] != writer.nbinschan[channel]:
        raise ValueError("Fold histogram size differs from the channel")
    if not np.isfinite(arr).all() or (variance and np.any(arr < 0)):
        raise ValueError("Invalid MC-stat fold values or variances")
    return a, arr


def _retained(folds):
    """Exclusive sum, in the reverse omission order of the Rabbit format."""
    k = len(folds)
    if k == 2:
        return folds
    if k <= 8:
        return (1.0 - np.eye(k)[::-1]) @ folds
    out = np.zeros_like(folds)
    np.cumsum(folds[:-1], axis=0, out=out[1:])
    out[:-1] += np.cumsum(folds[:0:-1], axis=0)[::-1]
    return out[::-1]


def _variance_override(writer, values, channel, *, keep_sparse=False):
    from . import writer_sparse as sp

    writer._check_hist_axes(values, channel)
    column = sp.flat_column(values, writer.nbinschan[channel], writer.dtype,
                            writer.channels[channel]["flow"], keep=keep_sparse)
    if column is not None:
        if np.any(sp.support(column)[1] < 0):
            raise ValueError("Invalid process variance override")
        return column
    if hasattr(values, "variances"):
        values = values.variances(flow=writer.channels[channel]["flow"])
    result = np.asarray(values, dtype=writer.dtype).reshape(-1)
    if (result.size != writer.nbinschan[channel] or not np.isfinite(result).all()
            or np.any(result < 0.0)):
        raise ValueError("Invalid process variance override")
    return result


def book_nominal(writer, h, name, channel, fold_axis, variance_override):
    axis, values = _read(writer, h, channel, fold_axis)
    _, variance = _read(writer, h, channel, fold_axis, variance=True)
    k = len(values)
    if writer._fold_count not in (None, k):
        raise ValueError("Folded processes must have the same number of MC-stat folds")
    full = values.sum(axis=0)
    total = variance.sum(axis=0)
    if variance_override is not None:
        target = _variance_override(writer, variance_override, channel)
        variance *= np.divide(target, total, where=total > 0, out=np.ones_like(total))
        total = target
    flat = ~np.any(variance, axis=0)
    if not writer.allow_negative_expectation:
        flat |= np.any(values < 0, axis=0)
        full = np.maximum(full, 0.0)
    values[:, flat] = full[flat] / k
    variance[:, flat] = 0.0
    low = vk.mcstat_loo_underpopulated(
        jnp.asarray(_retained(values)), jnp.asarray(_retained(variance)), writer.mcstat_fold_min_kstat
    )
    share = flat | np.any(np.asarray(low, dtype=bool), axis=0)
    return full, total, FoldedProcess(axis, values, variance, share)


def _responses(writer, nominal, variations, name, symmetrize, kfactor):
    def shift(v):
        return jnp.asarray(writer.get_logk(v, nominal, kfac=kfactor))

    up = shift(variations[0])
    if len(variations) == 1:
        return {(name, 0): up}
    down = -shift(variations[1])
    if symmetrize == "conservative":
        return {(name, 0): vk.asym_syst_conservative(up, down)}
    avg = vk.asym_syst_avg(up, down)
    if symmetrize == "average":
        return {(name, 0): avg}
    scale = math.sqrt(3.0) if symmetrize == "quadratic" else 1.0
    diff = vk.asym_syst_halfdiff(up, down, scale)
    if symmetrize in ("linear", "quadratic"):
        return {(name + "SymAvg", 0): avg, (name + "SymDiff", 0): diff}
    return {(name, 0): avg, (name, 1): diff}


def _sparse_mirror(writer, nominal, full, retained, variations, kfactor):
    """Compute both responses once, on the host between calls to the verified kernels."""
    from .writer_sparse import share_response_tile

    if share_response_tile(nominal.size, retained.size):
        # Pointwise shifts use identical arguments for every row. Keep the
        # temporary concatenation bounded even for very wide or many-fold cards.
        values = np.concatenate((full[None, :], variations))
        centers = np.concatenate((nominal[None, :], retained))
        combined = writer.get_logk(values, centers, kfac=kfactor)
        # Only the first row is kept as-is. Do not retain the replica buffer.
        return combined[0].copy(), combined[1:]
    return (writer.get_logk(full, nominal, kfac=kfactor),
            writer.get_logk(variations, retained, kfac=kfactor))


def book_variation(writer, h, name, process, channel, fold_axis, *, mirror,
                   symmetrize, kfactor, as_difference, **options):
    key = channel, process
    if key not in writer._folded:
        raise ValueError(f"No folded process {process!r} in channel {channel!r}")
    proc = writer._folded[key]
    pair = isinstance(h, (list, tuple))
    if pair and len(h) != 2:
        raise ValueError("Expected an up/down pair")
    if not pair and not mirror:
        raise ValueError("Single folded variation requires mirror=True")
    if writer.sparse and pair and symmetrize not in ("average", "conservative", "linear", "quadratic"):
        raise NotImplementedError("Sparse split variations require symmetric logk")
    k = len(proc.nominal)
    nominal = writer.dict_norm[channel][process]
    retained = _retained(proc.nominal)
    full, replicas = [], []
    shared = proc.shared.copy()
    for item in (h if pair else [h]):
        axis, raw = _read(writer, item, channel, fold_axis)
        if axis != proc.axis:
            raise ValueError("Systematic and nominal MC-stat fold axes differ")
        projected, selected = raw.sum(axis=0), _retained(raw)
        if as_difference:
            projected = nominal + projected
            selected = retained + selected
        if writer.systematic_type == "log_normal":
            shared |= np.any(retained * selected <= 0, axis=0)
        full.append(projected)
        replicas.append(selected)
    if options.get("add_to_data_covariance", False):
        # A fixed shift has no replica column. Use its full sample response.
        return writer.add_systematic(full if pair else full[0], name, process, channel,
                                     mirror=mirror, symmetrize=symmetrize, kfactor=kfactor, **options)
    sparse_mirror = writer.sparse and not pair
    if sparse_mirror:
        projected, varied = _sparse_mirror(writer, nominal, full[0], retained, replicas[0], kfactor)
        common, split = {(name, 0): projected}, {(name, 0): varied}
    else:
        split = _responses(writer, retained, replicas, name, symmetrize, kfactor)
        common = _responses(writer, nominal, full, name, symmetrize, kfactor)
    updates = {}
    for idx, response in split.items():
        fallback = common[idx]
        if writer.systematic_type == "normal":
            eligible = np.where(np.all(proc.nominal >= 0, axis=0), nominal, 0.0)
            fallback = vk.mcstat_loo_shared_additive(retained, eligible, k, fallback)
        result = np.where(shared, fallback, response)
        updates[idx] = np.where(nominal == 0, 0.0, result).astype(writer.dtype)
    if sparse_mirror:
        # Folded nominal columns always span the channel. A mirrored shift
        # needs no additional symmetrization or sparse projection here.
        writer.book_systematic(name, **options)
        writer.dict_logkavg[channel][process][name] = common[name, 0]
    else:
        writer.add_systematic(full if pair else full[0], name, process, channel,
                              mirror=mirror, symmetrize=symmetrize, kfactor=kfactor, **options)
    proc.variations.update(updates)


# A response tensor for eight-channel W+Z already exceeds the available
# process memory on some hosts. Compression chunks stay independent of the
# work tile, which always spans at least one complete bin.
_DENSE_TILE_BYTES = 256 << 20


def _fold_moments(writer, f, norm, channels, columns):
    from .writer_sparse import dataset

    k = writer._fold_count
    if k is None:
        return
    f.attrs["mcstat_fold_k"] = k
    f.attrs["mcstat_fold_logk"] = "leave_one_out"
    f.attrs["mcstat_fold_variation_policy"] = "shared_per_bin"
    starts = np.cumsum([0] + [writer.nbinschan[ch] for ch, _ in channels])
    spans = {ch: slice(starts[i], starts[i + 1]) for i, (ch, _) in enumerate(channels)}
    blocks = [(spans[ch], columns[p], proc) for (ch, p), proc in writer._folded.items()]
    shape = (k, *norm.shape)
    nh = dataset(writer, f, "hnorm_folds", shape)
    vh = dataset(writer, f, "hsumw2_folds", shape)
    for r in range(k):
        y, v = norm / k, np.zeros_like(norm)
        for span, col, proc in blocks:
            y[span, col] = proc.nominal[r]
            v[span, col] = proc.variance[r]
        off = slice(r * y.size, (r + 1) * y.size)
        nh[off], vh[off] = y.ravel(), v.ravel()
        del y, v


def _response_columns(writer, channel, columns, index):
    """Resolve names once per channel. Skip shifts absorbed in a data covariance."""
    common, split = [], []
    for process in writer.dict_norm[channel]:
        col = columns[process]
        for component, values in enumerate((writer.dict_logkavg, writer.dict_logkhalfdiff)):
            if component and writer.symmetric_tensor:
                break
            for name, data in values[channel][process].items():
                if name in index:
                    common.append((col, component, index[name], data))
        block = writer._folded.get((channel, process))
        if block is not None:
            for (name, component), data in block.variations.items():
                split.append((col, component, index[name], data))
    return common, split


def _store_tile(ds, offset, tile):
    flat = tile.reshape(-1)
    # An unwritten HDF5 chunk reads as zero. This is also safe for
    # partially filled chunks that straddle a channel or fold boundary.
    if np.count_nonzero(flat):
        ds[offset:offset + flat.size] = flat


def write_dense_responses(writer, f, norm, channels, procs, systs):
    """Write hlogk and its replicas using one reusable bin tile at a time.

    Each fold replaces exactly the same set of columns. After serializing
    the nominal tile we can rescale its shared columns once, then overwrite
    the split columns for each replica without copying the nominal tensor.
    """
    from .writer_sparse import dataset

    columns = {p: j for j, p in enumerate(procs)}
    index = {s: i for i, s in enumerate(systs)}
    k = writer._fold_count
    nsyst = len(systs)
    ncomp = 1 if writer.symmetric_tensor else 2
    shape = (*norm.shape, nsyst) if ncomp == 1 else (*norm.shape, ncomp, nsyst)
    nominal = dataset(writer, f, "hlogk", shape)
    _fold_moments(writer, f, norm, channels, columns)
    replicas = None
    if k and any(proc.variations for proc in writer._folded.values()):
        replicas = dataset(writer, f, "hlogk_folds", (k, *shape))
    width = len(procs) * ncomp * nsyst
    if not width:
        return
    step = max(1, _DENSE_TILE_BYTES // (writer.dtype.itemsize * width))
    start = 0
    for channel, _ in channels:
        common, split = _response_columns(writer, channel, columns, index)
        nb = writer.nbinschan[channel]
        if common or split:
            for lo in range(0, nb, step):
                hi = min(nb, lo + step)
                offset = (start + lo) * width
                tile = np.zeros((hi - lo, len(procs), ncomp, nsyst), dtype=writer.dtype)
                for col, component, idx, data in common:
                    tile[:, col, component, idx] = data[lo:hi]
                tile[norm[start + lo:start + hi] == 0] = 0.
                _store_tile(nominal, offset, tile)
                if replicas is not None:
                    if writer.systematic_type == "normal":
                        tile *= (k - 1.) / k
                    for r in range(k):
                        for col, component, idx, data in split:
                            tile[:, col, component, idx] = data[r, lo:hi]
                        _store_tile(replicas, r * nominal.size + offset, tile)
                del tile
        start += nb
