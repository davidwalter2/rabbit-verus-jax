"""Serialize sparse process columns without expanding the channel grid."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import jax
import numpy as np
from scipy import sparse

from . import _verified_kernels as vk


def _tile_width(count):
    return 2048 if count <= 2048 else 65536


def share_response_tile(a, b):
    """Can both inputs use a single existing tile without increasing its width?"""
    return a + b <= _tile_width(max(a, b))


@lru_cache(maxsize=8)
def _compiled(kernel):
    return jax.jit(kernel)


def _clipped_log(syst, nominal, kfac, epsilon, limit):
    response = vk.tensor_writer_logk_log_normal(syst, nominal, kfac, epsilon)
    return vk.tensor_writer_clip_response(response, limit)


def pointwise(kernel, a, b, *params, dtype):
    """Run generated elementwise kernels on fixed-size host buffers.

    The number of nonzeros varies independently for every variation. Keep
    only two compile shapes per kernel, also for a final partial block.
    Padding with unit inputs is safe for log-ratios. No reduction here may
    depend on the padded tail.
    """
    a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
    count = a.size
    result = np.empty(count, dtype=dtype)
    if count:
        width = _tile_width(count)
        run = _compiled(kernel)
        # Slice contiguous arrays as views. Slicing ndarray.flat always
        # copies, even for full tiles already in the JAX input layout.
        # Non-contiguous and broadcast inputs must stay bounded per tile.
        left = a.reshape(-1) if a.flags.c_contiguous else a.flat
        right = b.reshape(-1) if b.flags.c_contiguous else b.flat
        stop = count - count % width
        for i in range(0, stop, width):
            x = np.asarray(left[i:i+width], dtype=np.float64)
            y = np.asarray(right[i:i+width], dtype=np.float64)
            result[i:i+width] = np.asarray(run(x, y, *params))
        if stop < count:
            n = count - stop
            x = np.ones(width, dtype=np.float64)
            y = np.ones(width, dtype=np.float64)
            x[:n] = left[stop:]
            y[:n] = right[stop:]
            result[stop:] = np.asarray(run(x, y, *params))[:n]
    return result.reshape(a.shape)


def flat_column(h, size, dtype, flow, *, keep):
    """Return a canonical CSR row for a sparse template, or None for dense input.

    Raw SciPy inputs use the channel layout directly. WUMS stores flow bins
    even for channels that drop them. Always own the CSR before coalescing
    duplicates so callers can safely reuse the same histogram.
    """
    from .writer_external import is_sparse_hist

    if sparse.issparse(h):
        if math.prod(h.shape) != size:
            raise ValueError(f"Sparse histogram shape {h.shape} does not match {size} bins")
        coo = h.tocoo(copy=False)
        cols = np.ravel_multi_index(coo.coords, h.shape)
        row = sparse.csr_array(
            (np.array(coo.data, dtype=dtype, copy=True),
             np.array(cols, copy=True), np.array([0, len(cols)], dtype=np.int64)),
            shape=(1, size),
        )
    elif is_sparse_hist(h):
        row = h.to_flat_csr(dtype, flow=flow)
        if row.shape != (1, size):
            raise ValueError(f"Sparse histogram shape {row.shape} does not match {size} bins")
    else:
        return None
    row.check_format(full_check=True)
    row.sum_duplicates()
    row.eliminate_zeros()
    if not np.all(np.isfinite(row.data)):
        raise ValueError("Non-finite sparse histogram")
    if keep:
        return row
    result = np.zeros(size, dtype=dtype)
    result[row.indices] = row.data
    return result


def support(column):
    """Return an optional (active bins, channel size) and the active values."""
    if sparse.issparse(column):
        return (column.indices, column.shape[1]), column.data
    return None, column


def pack(values, layout):
    if layout is None:
        return values
    indices, size = layout
    nz = np.flatnonzero(values)
    return sparse.csr_array(
        (values[nz], indices[nz], np.array([0, len(nz)], dtype=indices.dtype)),
        shape=(1, size),
    )


def clear(column, bins):
    """Zero selected response bins without inserting explicit CSR zeros."""
    if sparse.issparse(column):
        keep = ~np.isin(column.indices, bins, assume_unique=True)
        return pack(column.data[keep], (column.indices[keep], column.shape[1]))
    result = column.copy()
    result[bins] = 0.
    return result


def _entries(column):
    """Nonzeros in increasing local bin order, including variance-only bins."""
    if sparse.issparse(column):
        csr = column.tocsr(copy=False)
        if not csr.has_canonical_format:
            csr = csr.copy()
            csr.sum_duplicates()
        keep = csr.data != 0
        return csr.indices[keep], csr.data[keep]
    bins = np.flatnonzero(column)
    return bins, column[bins]


def _intersection(column, bins):
    """Positions and values of sparse nonzeros on increasing nominal bins."""
    rows, values = _entries(column)
    pos = np.searchsorted(bins, rows)
    valid = pos < len(bins)
    pos, rows, values = pos[valid], rows[valid], values[valid]
    valid = bins[pos] == rows
    return pos[valid], values[valid]


def take(column, bins):
    """Read only bins on the nominal support, preserving implicit zeros."""
    if not sparse.issparse(column):
        return column[bins]
    pos, values = _intersection(column, bins)
    result = np.zeros(len(bins), dtype=column.dtype)
    result[pos] = values
    return result


@dataclass
class Block:
    channel: str
    process: str
    bins: np.ndarray      # increasing local bin
    entries: np.ndarray   # corresponding row in hnorm_sparse


def _collect(writer, channels, procs, columns, *, map_rows):
    offsets = {}
    n = 0
    for key, _ in channels:
        offsets[key] = n
        n += writer.nbinschan[key]
    if n * len(procs) > np.iinfo(np.int64).max:
        raise OverflowError("Sparse histogram layout exceeds int64")
    proc_index = {p: j for j, p in enumerate(procs)}
    slots, values, blocks = [], [], []
    for key, _ in channels:
        for proc, column in columns[key].items():
            bins, data = _entries(column)
            if not len(bins):
                continue
            if map_rows:
                blocks.append((key, proc, bins))
            slots.append((bins.astype(np.int64, copy=False) + offsets[key])
                         * len(procs) + proc_index[proc])
            values.append(data)
    if not slots:
        return np.empty(0, np.int64), np.empty(0, writer.dtype), []
    flat = np.concatenate(slots)
    order = np.argsort(flat)
    result = []
    if map_rows:
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        start = 0
        for key, proc, bins in blocks:
            stop = start + len(bins)
            result.append(Block(key, proc, bins, inverse[start:stop]))
            start = stop
    return flat[order], np.concatenate(values)[order], result


def dataset(writer, f, name, shape):
    """Flat HDF5 layout shared with the reference reader."""
    from .io_and_aux import _DEFAULT_COMPRESSION_KWARGS

    size = math.prod(map(int, shape))
    kwargs = {}
    if size:
        kwargs.update(_DEFAULT_COMPRESSION_KWARGS)
        kwargs["chunks"] = (min(size, max(1, writer.chunkSize // writer.dtype.itemsize)),)
    ds = f.create_dataset(name, (size,), dtype=writer.dtype, **kwargs)
    ds.attrs["original_shape"] = np.array(shape, dtype=np.int64)
    return ds


def _write_moment(writer, f, name, shape, flat, values):
    # hsumw and hsumw2 are dense on disk in both Rabbit formats. Materialize
    # only nonempty HDF5 chunks, with explicit zeros between active entries.
    ds = dataset(writer, f, name, shape)
    if not len(flat):
        return
    width = min(ds.chunks[0], max(1, (8 << 20) // writer.dtype.itemsize))
    start = 0
    while start < len(flat):
        offset = int(flat[start]) // width * width
        end = min(offset + width, ds.size)
        stop = np.searchsorted(flat, end)
        tile = np.zeros(end - offset, dtype=writer.dtype)
        tile[flat[start:stop] - offset] = values[start:stop]
        ds[offset:end] = tile
        start = stop


def _responses(writer, blocks, indices):
    for block in blocks:
        for component, responses in enumerate((writer.dict_logkavg, writer.dict_logkhalfdiff)):
            if component and writer.symmetric_tensor:
                break
            # Blocks own disjoint rows. Visit data columns in final order
            # inside each block, skipping shifts absorbed by the covariance.
            shifts = responses[block.channel][block.process]
            for name in sorted(shifts.keys() & indices.keys(), key=indices.__getitem__):
                column = shifts[name]
                if sparse.issparse(column):
                    nz, values = _intersection(column, block.bins)
                else:
                    values = column[block.bins]
                    nz = np.flatnonzero(values)
                    values = values[nz]
                if len(nz):
                    yield block.entries[nz], indices[name] + component * len(indices), values


def _ordered_responses(writer, blocks, columns, nrows):
    """Place COO entries directly in row order with one cursor per nominal entry."""
    cursor = np.zeros(nrows + 1, dtype=np.intp)
    count = 0
    max_entries = np.iinfo(np.intp).max // 2
    for rows, _, _ in _responses(writer, blocks, columns):
        count += len(rows)
        if count > max_entries:
            raise OverflowError("Sparse response coordinates exceed the array index limit")
        # Nominal bins and canonicalized column entries are both unique.
        cursor[rows + 1] += 1
    np.cumsum(cursor, out=cursor)
    if cursor[-1] != count:
        raise ValueError("Duplicate sparse response row within a column")
    idx = np.empty((count, 2), dtype=writer.idxdtype)
    values = np.empty(count, dtype=writer.dtype)
    for rows, col, data in _responses(writer, blocks, columns):
        pos = cursor[rows]
        idx[pos, 0] = rows
        idx[pos, 1] = col
        values[pos] = data
        cursor[rows] = pos + 1
    return idx, values


def write(writer, f, channels, procs, systs):
    """Produce canonical row-major COO, storing only nonzero responses."""
    from .io_and_aux import write_sparse

    shape = (sum(writer.nbinschan[c] for c, _ in channels), len(procs))
    flat, norm, blocks = _collect(writer, channels, procs, writer.dict_norm, map_rows=True)
    _write_moment(writer, f, "hsumw", shape, flat, norm)
    variance_slots, variance, _ = _collect(
        writer, channels, procs, writer.dict_sumw2, map_rows=False,
    )
    _write_moment(writer, f, "hsumw2", shape, variance_slots, variance)
    del variance_slots, variance
    coords = np.column_stack(np.divmod(flat, len(procs))) if len(flat) else np.empty((0, 2), np.int64)
    write_sparse(coords, norm, shape, f, "hnorm_sparse", maxChunkBytes=writer.chunkSize)
    del flat, coords

    columns = {s: i for i, s in enumerate(systs)}
    width = len(columns) * (1 if writer.symmetric_tensor else 2)
    idx, values = _ordered_responses(writer, blocks, columns, len(norm))
    write_sparse(idx, values, (len(norm), width), f, "hlogk_sparse", maxChunkBytes=writer.chunkSize)
    del idx, values
    if writer._fold_count is not None:
        _write_folds(writer, f, blocks, norm, systs)


# A work tile can span many compressed on-disk chunks. Coupling the two
# budgets would repeat the Python variation loop for every tiny chunk.
_FOLD_TILE_BYTES = 256 << 20


def _write_folds(writer, f, blocks, norm, systs):
    from .io_and_aux import write_flat_in_chunks

    k = writer._fold_count
    f.attrs["mcstat_fold_k"] = k
    f.attrs["mcstat_fold_logk"] = "leave_one_out"
    f.attrs["mcstat_fold_variation_policy"] = "shared_per_bin"
    n = len(norm)
    nh = dataset(writer, f, "hnorm_folds", (k, n))
    vh = dataset(writer, f, "hsumw2_folds", (k, n))
    active = [(bl, writer._folded[bl.channel, bl.process]) for bl in blocks
              if (bl.channel, bl.process) in writer._folded]
    for r in range(k):
        y, v = norm / k, np.zeros_like(norm)
        for bl, proc in active:
            y[bl.entries] = proc.nominal[r, bl.bins]
            v[bl.entries] = proc.variance[r, bl.bins]
        nh[r*n:(r+1)*n], vh[r*n:(r+1)*n] = y, v
        del y, v

    selected = {s for proc in writer._folded.values() for s, _ in proc.variations}
    if not selected:
        return
    pick = np.array([i for i, s in enumerate(systs) if s in selected], dtype=np.int64)
    packed = {systs[i]: j for j, i in enumerate(pick)}
    additive = writer.systematic_type == "normal"
    if additive:
        f.attrs["mcstat_fold_additive_delta"] = "full_normalization"
    write_flat_in_chunks(pick, f, "hmcstat_folded_syst_idx", maxChunkBytes=writer.chunkSize)
    width = len(pick)
    ds = dataset(writer, f, "hlogk_folds_delta", (k, n, width))
    # A replica may have a response even if its average is zero. Work on
    # nominal support and bound temporary space by one tile or one wide row.
    step = max(1, _FOLD_TILE_BYTES // (max(1, width) * writer.dtype.itemsize))
    # All additive columns share one scalar coefficient. Compute it once
    # with the verified kernel and keep the template buffers on the host.
    scale = np.asarray(vk.mcstat_loo_rescale(1., k), dtype=writer.dtype) if additive else None
    by_tile = {}
    for bl, proc in active:
        if not proc.variations:
            continue
        ids = bl.entries // step
        cuts = np.flatnonzero(ids[1:] != ids[:-1]) + 1
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(ids)]):
            by_tile.setdefault(int(ids[a]), []).append((bl, proc, slice(a, b)))

    for tile, members in by_tile.items():
        start = tile * step
        size = min(step, n - start)
        for r in range(k):
            delta = np.zeros((size, width), dtype=writer.dtype)
            for bl, proc, part in members:
                bins = bl.bins[part]
                entries = bl.entries[part] - start
                common = writer.dict_logkavg[bl.channel][bl.process]
                for (s, component), data in proc.variations.items():
                    if component or s not in packed:
                        raise ValueError(f"Unsupported sparse folded response {s!r}")
                    values = data[r, bins]
                    if additive:
                        values = values * scale
                    ref = gather(common[s], bins) if s in common else 0.
                    delta[entries, packed[s]] = values - ref
            if np.count_nonzero(delta):
                off = (r * n + start) * width
                ds[off:off + delta.size] = delta.ravel()
            del delta


def gather(column, bins):
    """Gather arbitrary, possibly repeated bin indices from a canonical column."""
    if not sparse.issparse(column):
        return column[bins]
    pos = np.searchsorted(column.indices, bins)
    active = np.flatnonzero(pos < column.nnz)
    active = active[column.indices[pos[active]] == bins[active]]
    result = np.zeros(len(bins), dtype=column.dtype)
    result[active] = column.data[pos[active]]
    return result
