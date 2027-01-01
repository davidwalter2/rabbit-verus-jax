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


def _variance_override(writer, values, channel):
    writer._check_hist_axes(values, channel)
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
    writer.add_systematic(full if pair else full[0], name, process, channel,
                          mirror=mirror, symmetrize=symmetrize, kfactor=kfactor, **options)
    proc.variations.update(updates)


def write_folds(writer, f, norm, logk, channels, procs, systs):
    """Store one replica at a time, in the same order as the main tensors."""
    from .io_and_aux import _DEFAULT_COMPRESSION_KWARGS, write_flat_in_chunks

    k = writer._fold_count
    if k is None:
        return
    additive = writer.systematic_type == "normal"
    f.attrs["mcstat_fold_k"] = k
    f.attrs["mcstat_fold_logk"] = "leave_one_out"
    f.attrs["mcstat_fold_variation_policy"] = "shared_per_bin"
    starts = np.cumsum([0] + [writer.nbinschan[ch] for ch, _ in channels])
    spans = {ch: slice(starts[i], starts[i + 1]) for i, (ch, _) in enumerate(channels)}
    columns = {p: j for j, p in enumerate(procs)}
    blocks = [(spans[ch], columns[p], proc) for (ch, p), proc in writer._folded.items()]
    selected = {s for _, _, block in blocks for s, _ in block.variations}
    index = {s: i for i, s in enumerate(systs)}
    sparse = writer.sparse
    if sparse:
        rows, cols = np.nonzero(norm)
        pick = np.array([i for i, s in enumerate(systs) if s in selected], dtype=np.int64)
        if selected:
            if additive:
                f.attrs["mcstat_fold_additive_delta"] = "full_normalization"
            write_flat_in_chunks(pick, f, "hmcstat_folded_syst_idx", maxChunkBytes=writer.chunkSize)
            packed = {systs[i]: j for j, i in enumerate(pick)}
            # Map a channel/process block to its sparse coordinates just once.
            groups = []
            for span, col, proc in blocks:
                entries = np.flatnonzero((cols == col) & (rows >= span.start) & (rows < span.stop))
                groups.append((entries, rows[entries] - span.start, col, proc))

    def dataset(name, shape):
        size = math.prod(shape)
        kwargs = {}
        if size:
            kwargs.update(_DEFAULT_COMPRESSION_KWARGS)
            kwargs["chunks"] = (min(size, max(1, writer.chunkSize // writer.dtype.itemsize)),)
        ds = f.create_dataset(name, (size,), dtype=writer.dtype, **kwargs)
        ds.attrs["original_shape"] = np.array(shape, dtype=np.int64)
        return ds

    shape = (k, len(rows)) if sparse else (k, *norm.shape)
    nh = dataset("hnorm_folds", shape)
    vh = dataset("hsumw2_folds", shape)
    if selected:
        lh = (dataset("hlogk_folds_delta", (k, len(rows), len(pick))) if sparse
              else dataset("hlogk_folds", (k, *logk.shape)))
    for r in range(k):
        y, v = norm / k, np.zeros_like(norm)
        for span, col, proc in blocks:
            y[span, col] = proc.nominal[r]
            v[span, col] = proc.variance[r]
        if sparse:
            y, v = y[rows, cols], v[rows, cols]
        off = slice(r * y.size, (r + 1) * y.size)
        nh[off], vh[off] = y.ravel(), v.ravel()
        if not selected:
            continue
        if sparse:
            variations = np.zeros((len(rows), len(pick)), dtype=writer.dtype)
            for entries, local, col, proc in groups:
                for (s, component), data in proc.variations.items():
                    ref = (logk[rows[entries], col, index[s]] if writer.symmetric_tensor
                           else logk[rows[entries], col, component, index[s]])
                    values = data[r, local]
                    if additive:
                        values = np.asarray(vk.mcstat_loo_rescale(jnp.asarray(values), k))
                    variations[entries, packed[s]] = values - ref
        else:
            variations = logk * ((k - 1.0) / k) if additive else logk.copy()
            for span, col, proc in blocks:
                for (s, component), data in proc.variations.items():
                    if writer.symmetric_tensor:
                        variations[span, col, index[s]] = data[r]
                    else:
                        variations[span, col, component, index[s]] = data[r]
        lh[r * variations.size:(r + 1) * variations.size] = variations.ravel()
        del variations
