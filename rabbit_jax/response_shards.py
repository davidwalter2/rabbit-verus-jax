"""Response sharding for a single host with multiple JAX devices.

Interleave observed bins so that each device sees each large channel. Pack
the response on the host before transfer. Only one leading slice of each
dense block and sparse stream resides on each device. Rates are replicated
so cross-bin model terms, selection and global scores retain their semantics.
"""
from contextlib import nullcontext
from functools import cached_property
import logging

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from . import _verus_native as native
from .hybrid_logk import HybridLogkSpec, materialize_hybrid_bin_chunk

logger = logging.getLogger("rabbit_fit")
BINS = "response_bins"
SIZE = 1 << 20


def devices(options):
    count = int(getattr(options, "nDevices", 1))
    indices = getattr(options, "devices", None)
    if count < 1:
        raise ValueError("--nDevices must be positive")
    if indices is not None:
        if len(indices) != count:
            raise ValueError("--devices must specify exactly --nDevices visible devices")
        if len(set(indices)) != count or min(indices) < 0:
            raise ValueError("--devices requires distinct non-negative device indices")
    available = jax.local_devices()
    if count > len(available) or (indices and max(indices) >= len(available)):
        raise ValueError(f"--nDevices/--devices out of range for {len(available)} visible devices")
    return tuple(available[i] for i in (indices if indices is not None else range(count)))


def placement(options):
    """Keep ordinary arrays and dense solves on the lead device for this fit."""
    if getattr(options, "nDevices", 1) == 1 and getattr(options, "devices", None) is None:
        return nullcontext()
    chosen = devices(options)
    return jax.default_device(chosen[0])


def check_placement(options):
    """Prevent library callers from silently allocating outside the requested set."""
    if getattr(options, "devices", None) is None and getattr(options, "nDevices", 1) == 1:
        return
    active = jax.config.jax_default_device
    if active is None:
        active = jax.local_devices()[0]
    if active not in devices(options):
        raise ValueError("Use 'with rabbit_jax.response_shards.placement(options):' "
                         "around model construction and fitting for this --devices subset")


def free_memory(chosen):
    """Use the tightest selected allocator, falling back to its visible CUDA id."""
    import os
    import subprocess

    available = []
    for device in chosen:
        try:
            stats = device.memory_stats()
            if stats and "bytes_limit" in stats and "bytes_in_use" in stats:
                available.append(max(0, int(stats["bytes_limit"]) - int(stats["bytes_in_use"])))
                continue
        except (RuntimeError, TypeError, ValueError, NotImplementedError):
            pass
        try:
            index = jax.local_devices().index(device)
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            ident = str(index) if visible is None else visible.split(",")[index].strip()
            if not ident:
                return None
            mb = subprocess.check_output(
                ["nvidia-smi", "--id=" + ident, "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=2.0)
            available.append(max(0, int(mb)) * 1024**2)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None
    return min(available, default=None)


def make_mesh(options, *, sparse, nbins, response):
    if getattr(options, "nDevices", 1) == 1:
        if getattr(options, "devices", None) is not None:
            devices(options)
        return None
    chosen = devices(options)
    if sparse or not response:
        raise ValueError("--nDevices > 1 requires dense response tensors (hybrid packing supported)")
    if nbins < len(chosen):
        raise ValueError("--nDevices exceeds the number of observed bins")
    logger.info("Sharding %d bins over %s", nbins, chosen)
    return Mesh(np.asarray(chosen), (BINS,))


def mapped(mesh, fn, inputs):
    # The stable API replaced the experimental one in JAX 0.7.
    if hasattr(jax, "shard_map"):
        return jax.shard_map(fn, mesh=mesh, in_specs=inputs, out_specs=P(), check_vma=False)
    from jax.experimental.shard_map import shard_map
    return shard_map(fn, mesh=mesh, in_specs=inputs, out_specs=P(), check_rep=False)


def upload(mesh, slices):
    """Place each slice directly on its owner, including on uneven last bins."""
    arrays = [jax.device_put(x[None], d) for x, d in zip(slices, mesh.devices.flat)]
    shape = (mesh.size,) + slices[0].shape
    return jax.make_array_from_single_device_arrays(shape, NamedSharding(mesh, P(BINS)), arrays)


def squeeze(tree):
    return jax.tree_util.tree_map(lambda x: x[0], tree)


def _pad(array, length):
    if len(array) == length:
        return array
    result = np.zeros(length, dtype=array.dtype)
    result[:len(array)] = array
    return result


def _rows(local, nlocal, block, folds, processes):
    """Convert the packed row ids to local (fold, bin, process) flat indices."""
    nnz = local[3].size
    ptr, old = local[5], local[6]
    updated = np.zeros(processes * folds * block + 1, np.int32)
    rows = np.empty(nnz, np.int32)
    for p in range(processes):
        for k in range(folds):
            first = (p * folds + k) * nlocal
            start = (p * folds + k) * block
            a, b = ptr[first], ptr[first + nlocal]
            updated[start:start + nlocal] = ptr[first:first + nlocal]
            updated[start + nlocal:start + block + 1] = b
            for lo in range(int(a), int(b), SIZE):
                sl = slice(lo, min(int(b), lo + SIZE))
                rows[sl] = (old[sl] + k * (block - nlocal)) * processes + p
    return updated, rows


def _dense(local, p, folds, block, width, cols):
    """Align device shapes with zero columns carrying distinct gather indices."""
    group = dict(zip(local[0], zip(local[1], local[2])))
    idx = np.empty(0, np.int32)
    if p in group:
        raw, idx = group[p]
        if raw.shape == (folds * block, cols):
            return raw, idx
    data = np.zeros((folds, block, cols), np.float64)
    if p in group and len(idx):
        data[:, :len(raw) // folds, :len(idx)] = raw.reshape(folds, -1, len(idx))
    if len(idx) < cols:
        extra = np.setdiff1d(np.arange(width, dtype=np.int32), idx)[:cols - len(idx)]
        idx = np.concatenate([idx, extra])
    return data.reshape(folds * block, cols), idx


class Shards:
    def __init__(self, mesh, n, local, pointers):
        self.mesh, self.nbins = mesh, n
        self.local, self.pointers = local, pointers

    def _apply(self, buffers, vector, transpose):
        spec = self.local
        dense, indices, data, cols, _, rows = squeeze(buffers)
        k, m, p = spec.n_folds, spec.nbins, spec.nproc
        if transpose:
            positions = jnp.arange(m) * self.mesh.size + jax.lax.axis_index(BINS)
            vec = jnp.take(vector.reshape(k, self.nbins, p), positions,
                           axis=1, mode="fill", fill_value=0.).reshape(-1)
            total = jnp.zeros(spec.k_dim, vector.dtype)
        else:
            vec = vector
            total = jnp.zeros(k * m * p, vector.dtype)
        if spec.has_sparse:
            # Window the residual stream so AD through the transpose does
            # not construct full COO or keep every window's intermediates.
            size = min(SIZE, spec.s_nnz)
            def step(i, acc):
                first = i * size
                start = jnp.minimum(first, spec.s_nnz - size)
                def take(a):
                    return jax.lax.dynamic_slice_in_dim(a, start, size)
                dst, src = (cols, rows) if transpose else (rows, cols)
                contrib = take(data) * vec[take(src)]
                return acc.at[take(dst)].add(jnp.where(start + jnp.arange(size) >= first, contrib, 0.))
            total = jax.lax.fori_loop(0, (spec.s_nnz + size - 1) // size,
                                      jax.checkpoint(step, prevent_cse=False), total)
        if transpose:
            for proc, mat, idx in zip(spec.dense_proc_ids, dense, indices):
                total = total.at[idx].add(vec.reshape(-1, p)[:, proc] @ mat)
            return jax.lax.psum(total, BINS)
        total = total.reshape((-1, p))
        for proc, mat, idx in zip(spec.dense_proc_ids, dense, indices):
            total = total.at[:, proc].add(mat @ vec[idx])
        gathered = jax.lax.all_gather(total.reshape(k, m, p), BINS, axis=2)
        out = gathered.reshape(k, -1, p)[:, :self.nbins]
        return out[0] if k == 1 else out

    @cached_property
    def forward(self):
        return jax.jit(mapped(self.mesh, lambda a, x: self._apply(a, x, False),
                              (P(BINS), P())))

    @cached_property
    def transpose(self):
        return jax.jit(mapped(self.mesh, lambda a, x: self._apply(a, x, True),
                              (P(BINS), P())))


def distribute(mesh, array, *, n_folds, nbins, nproc, k_dim, dense=False):
    """Pack contiguous local folds without staging the entire array on any device."""
    k, n, p, width = n_folds, nbins, nproc, k_dim
    block = (n + mesh.size - 1) // mesh.size
    if max(k * block * p, width) > np.iinfo(np.int32).max:
        raise OverflowError("Sharded response exceeds the 32-bit gather index range")
    from . import fold_input
    src = fold_input.matrix(array, k, n, p, width)
    views = [fold_input.view(src, slice(i, None, mesh.size)) for i in range(mesh.size)]
    parts = []
    for view in views:
        piece = None if dense or not view.shape[1] else native.hybrid_count_and_pack(view, force=True)
        if piece is None:
            if isinstance(view, fold_input.FoldBlocks):
                if view.size:
                    raise ValueError("Compact folds require hybrid sharding")
                view = np.empty(view.shape)
            count = k * view.shape[1]
            piece = (list(range(p)),
                     [view[:, :, j].reshape(count, width) for j in range(p)],
                     [np.arange(width, dtype=np.int32)] * p,
                     np.empty(0, np.float64), np.empty(0, np.int32),
                     np.zeros(p * count + 1, np.int32), np.empty(0, np.int32))
        parts.append(piece)
    dense_cols = np.zeros(p, np.int32)
    for part in parts:
        for proc, idx in zip(part[0], part[2]):
            dense_cols[proc] = max(dense_cols[proc], len(idx))
    ids = tuple(int(i) for i in np.flatnonzero(dense_cols))
    blocks, indices = [], []
    for proc in ids:
        mats, cols = zip(*(_dense(part, proc, k, block, width, int(dense_cols[proc]))
                           for part in parts))
        blocks.append(upload(mesh, mats))
        indices.append(upload(mesh, cols))
    nnz = max(part[3].size for part in parts)
    data = upload(mesh, [_pad(part[3], nnz) for part in parts])
    cols = upload(mesh, [_pad(part[4], nnz) for part in parts])
    ptrs, rows = zip(*(_rows(part, view.shape[1], block, k, p)
                       for part, view in zip(parts, views)))
    buffers = (tuple(blocks), tuple(indices), data, cols, upload(mesh, ptrs),
               upload(mesh, [_pad(row, nnz) for row in rows]))
    size = sum(a.nbytes for a in jax.tree_util.tree_leaves(buffers))
    spec = HybridLogkSpec(k * block, k, block, p, width, ids, nnz > 0, nnz,
                          k * block * p * width * 8, size // mesh.size)
    logger.info("Sharded %d x %d x %d x %d responses across %d devices (%.1f MiB/device)",
                k, n, p, width, mesh.size, size / mesh.size / 2**20)
    return buffers, Shards(mesh, n, spec, ptrs), None


def materializer(plan, cb):
    """Pre-compute CSR windows with one common capacity per process."""
    spec = plan.local
    n, k, p = spec.nbins, spec.n_folds, spec.nproc
    first = np.arange(0, n, cb, dtype=np.int64)[:, None, None]
    base = np.arange(p) * spec.n_rows + np.arange(k)[:, None] * n
    tables = []
    for indptr in plan.pointers:
        lo = indptr[base + first]
        hi = indptr[base + np.minimum(first + cb, n)]
        tables.append(np.stack([lo, hi - lo], axis=2))
    caps = tuple(int(c) for c in np.maximum.reduce(
        [table[:, :, 1].max(axis=(0, 1)) for table in tables]))

    def chunk(buf, r0, rc, p0, cnt):
        return materialize_hybrid_bin_chunk(buf, spec, r0, rc, p0, cnt,
                                            cb=cb, caps_per_proc=caps, interleaved=True)
    return chunk, upload(plan.mesh, tables)


def project_on_mesh(mesh, project):
    """Sum local projections once and replicate the resulting small matrix."""
    shared, sliced = P(), P(BINS)
    return mapped(mesh, project, (shared, shared, shared, sliced, sliced,
                                  shared, shared, sliced, sliced, shared, shared))


def local_factors(mesh, n, weights, pidx, coeff):
    pos = jnp.arange(n) * mesh.size + jax.lax.axis_index(BINS)
    weights = jnp.take(weights, pos, axis=1, mode="fill", fill_value=0.)
    if pidx is not None:
        pidx = jnp.take(pidx, pos, axis=0, mode="fill", fill_value=0)
        coeff = jnp.take(coeff, pos, axis=0, mode="fill", fill_value=0.)
    return weights, pidx, coeff
