"""Thin ctypes bridge to the Verus-verified C-ABI preprocessing library (`librabbit_verus`).

Executes non-AD host preprocessing (hybrid Dense+BCSR packing, chunk sparse caps,
Barlow-Beeston stats/masks, k-fold protections, HDF5 layout/index validation,
floating-mask normalization, constraint bound checks) inside compiled Verus-verified
Rust (`verus/src/preprocess.rs`) when built, with compact NumPy fallbacks otherwise.
"""

from __future__ import annotations

import ctypes as _c
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

_U8, _I8, _I32, _I64, _U64, _SZ, _F64 = _c.c_uint8, _c.c_int8, _c.c_int32, _c.c_int64, _c.c_uint64, _c.c_size_t, _c.c_double
_P = _c.POINTER
_U8P, _I8P, _I32P, _I64P, _U64P, _SZP, _F64P = _P(_U8), _P(_I8), _P(_I32), _P(_I64), _P(_U64), _P(_SZ), _P(_F64)

_SIGS: dict[str, tuple[list[Any], Any]] = {
    "rabbit_verus_count_col_nnz_3d": ([_F64P, _SZ, _SZ, _SZ, _U64P], _I32),
    "rabbit_verus_classify_and_plan_hybrid": ([_U64P, _SZ, _SZ, _SZ, _U64, _U64, _U8P, _SZP, _SZP, _SZP, _U64P, _U64P], _I32),
    "rabbit_verus_extract_dense_col_indices": ([_U8P, _SZ, _SZ, _SZP, _I32P, _SZ], _I32),
    "rabbit_verus_pack_hybrid_logk": ([_F64P, _SZ, _SZ, _SZ, _U8P, _SZP, _SZP, _SZP, _F64P, _SZ, _F64P, _I32P, _I32P, _I32P, _SZ], _I32),
    "rabbit_verus_compute_chunk_sparse_caps": ([_I32P, _SZ, _SZ, _SZ, _SZ, _I32P], _I32),
    "rabbit_verus_compute_bb_stats_and_masks": ([_F64P, _F64P, _SZ, _SZ, _U8, _F64, _F64P, _F64P, _F64P, _U8P, _F64P, _U8P], _I64),
    "rabbit_verus_opt_out_low_kstat_folds": ([_F64P, _F64P, _F64P, _F64P, _F64P, _F64P, _F64P, _U8, _SZ, _SZ, _SZ, _SZ, _F64, _U8, _U8P], _I64),
    "rabbit_verus_share_noisy_folds": ([_F64P, _F64P, _F64P, _F64P, _SZ, _SZ, _SZ, _SZ, _SZ, _F64, _U8, _U8P, _F64P], _I64),
    "rabbit_verus_validate_hdf5_layout": ([_U64, _U64, _U64, _U64, _U64, _U64, _U64, _U64, _U8, _U8, _U64, _U64], _c.c_uint32),
    "rabbit_verus_validate_index_bounds": ([_I64P, _SZ, _I64], _U8),
    "rabbit_verus_normalize_floating_mask": ([_SZ, _U8, _U8P, _I64P, _SZ, _U8P, _I64P], _I64),
    "rabbit_verus_validate_constraint_bounds": ([_F64P, _F64P, _SZ], _U8),
    "rabbit_verus_classify_active_bounds": ([_F64P, _F64P, _F64P, _SZ, _F64, _I8P], _I64),
    "rabbit_verus_choose_chunk_within_budget": ([_U64, _U64, _U64, _U64], _U64),
    "rabbit_verus_should_use_hybrid_logk": ([_U64, _U64, _U64, _U64, _U64], _U8),
}


def _load_native_lib() -> Optional[_c.CDLL]:
    ext = "dylib" if sys.platform == "darwin" else "so"
    env_p = os.environ.get("RABBIT_VERUS_LIB")
    roots = ([Path(env_p)] if env_p else []) + [
        Path(__file__).resolve().parents[1] / "verus" / "build" / f"librabbit_verus.{ext}",
        Path(__file__).resolve().parent / f"_librabbit_verus.{ext}",
    ]
    for path in roots:
        if path.is_file():
            try:
                lib = _c.CDLL(str(path))
                for name, (args, res) in _SIGS.items():
                    fn = getattr(lib, name)
                    fn.argtypes, fn.restype = args, res
                return lib
            except OSError:
                continue
    return None


_LIB = _load_native_lib()


def is_native_available() -> bool:
    return _LIB is not None


def _ptr(arr: Optional[np.ndarray], ctype: Any) -> Any:
    return arr.ctypes.data_as(ctype) if (arr is not None and arr.size > 0) else _c.cast(0, ctype)


def _c_copy(arr: np.ndarray, in_place: bool) -> np.ndarray:
    if in_place and arr.dtype == np.float64 and arr.flags.writeable and arr.flags["C_CONTIGUOUS"]:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64).copy()


def preprocessing_workers() -> int:
    """Limit parallel native scans to the job's CPU affinity and thread budget."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    requested = os.environ.get("RABBIT_PREPROCESS_THREADS", os.environ.get("OMP_NUM_THREADS", "8"))
    return max(1, min(8, available, int(requested.split(",")[0])))


def _map_blocks(func, count, workers):
    if workers == 1 or count <= 1:
        for i in range(count):
            func(i)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, count)) as pool:
            for _ in pool.map(func, range(count)):
                pass


def _pack_native_blocks(
    folds, chunk_rows, thresh_num, thresh_den, min_dense_bytes, savings_num, savings_den, force,
):
    """Plan globally, pack disjoint row ranges with the verified native kernels.

    The observed part of each fold is contiguous even when masked rows
    separate folds. Never concatenate the uncompressed folds on the host.
    """
    nf, nb, nproc, k_dim = folds.shape
    n_rows = nf * nb
    dense_bytes = n_rows * nproc * k_dim * 8
    # Each worker handles at most 16 MiB of input (or one unusually wide
    # row). Counts fit in uint16, and packed block scratch scales with
    # this limit, independently of the card size.
    step = max(1, min(chunk_rows, 65535, (16 << 20) // (nproc * k_dim * 8)))
    blocks = [(f, r, min(step, nb - r)) for f in range(nf) for r in range(0, nb, step)]
    workers = preprocessing_workers() if dense_bytes >= (32 << 20) else 1
    counts = np.empty((len(blocks), nproc, k_dim), dtype=np.uint16)

    def count(i):
        f, r, nr = blocks[i]
        part = np.ascontiguousarray(folds[f, r:r + nr], dtype=np.float64)
        output = np.empty((nproc, k_dim), dtype=np.uint64)
        if _LIB.rabbit_verus_count_col_nnz_3d(
            _ptr(part, _F64P), nr, nproc, k_dim, _ptr(output, _U64P)
        ) != 0:
            raise RuntimeError("Verus count_col_nnz_3d failed")
        counts[i] = output

    _map_blocks(count, len(blocks), workers)
    col_nnz = counts.sum(axis=0, dtype=np.uint64)
    col_kind = np.empty((nproc, k_dim), dtype=np.uint8)
    col_dpos = np.empty((nproc, k_dim), dtype=np.uintp)
    d_counts = np.empty(nproc, dtype=np.uintp)
    s_nnz_p = np.empty(nproc, dtype=np.uintp)
    td_cols, ts_nnz = _U64(0), _U64(0)
    if _LIB.rabbit_verus_classify_and_plan_hybrid(
        _ptr(col_nnz, _U64P), n_rows, nproc, k_dim, int(thresh_num), int(thresh_den),
        _ptr(col_kind, _U8P), _ptr(col_dpos, _SZP), _ptr(d_counts, _SZP),
        _ptr(s_nnz_p, _SZP), _c.byref(td_cols), _c.byref(ts_nnz),
    ) != 0:
        raise RuntimeError("Verus classify_and_plan_hybrid failed")
    est_d, est_s = int(td_cols.value), int(ts_nnz.value)
    est_db = n_rows * est_d * 8 + est_d * 4
    est_sb = est_s * 16 + (nproc * n_rows + 1) * 4 if est_s else 0
    if not force and not _LIB.rabbit_verus_should_use_hybrid_logk(
        dense_bytes, est_db + est_sb, int(min_dense_bytes), int(savings_num), int(savings_den)
    ):
        return None
    if max(n_rows, est_s, k_dim) > np.iinfo(np.int32).max:
        raise ValueError("Hybrid logk exceeds the 32-bit sparse index range")

    d_col_off = np.zeros(nproc + 1, dtype=np.uintp)
    np.cumsum(d_counts, out=d_col_off[1:])
    d_idxs = np.empty(est_d, dtype=np.int32)
    if _LIB.rabbit_verus_extract_dense_col_indices(
        _ptr(col_kind, _U8P), nproc, k_dim, _ptr(d_col_off, _SZP), _ptr(d_idxs, _I32P), est_d
    ) != 0:
        raise RuntimeError("Verus extract_dense_col_indices failed")
    dpids = [p for p in range(nproc) if d_counts[p]]
    dense = {p: np.empty((n_rows, int(d_counts[p])), dtype=np.float64) for p in dpids}
    indices = [d_idxs[d_col_off[p]:d_col_off[p + 1]] for p in dpids]

    # CSR order is (process, fold, bin, column). Assign one non-overlapping
    # interval per (process, block) before any worker starts writing.
    per_block = np.sum(counts, axis=2, where=(col_kind == 1)[None], dtype=np.int64)
    del counts
    offsets = np.empty(nproc * len(blocks) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(per_block.T.ravel(), out=offsets[1:])
    if offsets[-1] != est_s:
        raise RuntimeError("Inconsistent native sparse logk counts")
    s_data = np.empty(est_s, dtype=np.float64)
    s_idx = np.empty(est_s, dtype=np.int32)
    s_indptr = np.empty(nproc * n_rows + 1, dtype=np.int32)
    s_indptr[0] = 0
    s_lrows = np.empty(est_s, dtype=np.int32)

    def pack(i):
        f, r, nr = blocks[i]
        first = f * nb + r
        part = np.ascontiguousarray(folds[f, r:r + nr], dtype=np.float64)
        doff = d_col_off * np.uintp(nr)
        nsp = int(per_block[i].sum())
        vals = np.empty(nr * est_d, dtype=np.float64)
        data = np.empty(nsp, dtype=np.float64)
        idx = np.empty(nsp, dtype=np.int32)
        ptr = np.empty(nproc * nr + 1, dtype=np.int32)
        rows = np.empty(nsp, dtype=np.int32)
        if _LIB.rabbit_verus_pack_hybrid_logk(
            _ptr(part, _F64P), nr, nproc, k_dim, _ptr(col_kind, _U8P), _ptr(col_dpos, _SZP),
            _ptr(doff, _SZP), _ptr(d_counts, _SZP), _ptr(vals, _F64P), vals.size,
            _ptr(data, _F64P), _ptr(idx, _I32P), _ptr(ptr, _I32P), _ptr(rows, _I32P), nsp,
        ) != 0:
            raise RuntimeError("Verus pack_hybrid_logk failed")
        for p in dpids:
            dense[p][first:first + nr] = vals[doff[p]:doff[p + 1]].reshape(nr, -1)
        for p in range(nproc):
            off = p * len(blocks) + i
            a, b = int(offsets[off]), int(offsets[off + 1])
            lo, hi = int(ptr[p * nr]), int(ptr[(p + 1) * nr])
            if b - a != hi - lo:
                raise RuntimeError("Input changed between native logk scans")
            s_data[a:b] = data[lo:hi]
            s_idx[a:b] = idx[lo:hi]
            s_lrows[a:b] = rows[lo:hi] + first
            start = p * n_rows + first + 1
            s_indptr[start:start + nr] = ptr[p * nr + 1:(p + 1) * nr + 1] - lo + a

    _map_blocks(pack, len(blocks), workers)
    return dpids, list(dense.values()), indices, s_data, s_idx, s_indptr, s_lrows, est_db, est_sb


def hybrid_count_and_pack(
    arr_3d: np.ndarray, *, chunk_rows: int = 2048, thresh_num: int = 1, thresh_den: int = 4,
    min_dense_bytes: int = 2 * 1024 * 1024, savings_num: int = 3, savings_den: int = 4, force: bool = False,
) -> Optional[tuple[list[int], list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]]:
    """Accept (rows, processes, columns) or separated observed fold views."""
    from .fold_input import FoldBlocks
    compact = isinstance(arr_3d, FoldBlocks)
    folds = arr_3d if compact else np.asarray(arr_3d)
    if folds.ndim == 3:
        folds = folds[None]
    nf, nb, nproc, k_dim = folds.shape
    n_rows = nf * nb
    dense_bytes = n_rows * nproc * k_dim * 8
    if not force and dense_bytes < int(min_dense_bytes):
        return None
    if min(nf, nb, nproc, k_dim, chunk_rows) < 1:
        raise ValueError("Invalid hybrid logk dimensions or block size")
    if _LIB is not None:
        return _pack_native_blocks(
            folds, chunk_rows, thresh_num, thresh_den, min_dense_bytes, savings_num, savings_den, force,
        )

    # Portable NumPy fallback. Count within individual folds to avoid
    # materializing a full contiguous copy when masked bins separate them.
    from . import _verified_dispatch as _vd
    if compact:
        chunk_rows = min(chunk_rows, max(1, (16 << 20) // (nproc * k_dim * 8)))
        col_nnz = sum(np.count_nonzero(folds[f, start:start + chunk_rows], axis=0)
                      for f in range(nf) for start in range(0, nb, chunk_rows))
    else:
        col_nnz = sum(np.count_nonzero(f, axis=0) for f in folds)
    dpids, dixs, sparse_cols, est_db, est_s = [], [], [], 0, 0
    for p in range(nproc):
        dl, sl, _ = _vd.partition_columns(col_nnz[p].tolist(), n_rows, thresh_num, thresh_den)
        da, sa = np.asarray(dl, dtype=np.int32), np.asarray(sl, dtype=np.int32)
        sparse_cols.append(sa)
        if da.size:
            dpids.append(p)
            dixs.append(da)
            est_db += n_rows * da.size * 8 + da.size * 4
        est_s += int(col_nnz[p, sa].sum())
    est_sb = est_s * 16 + (nproc * n_rows + 1) * 4 if est_s else 0
    if not force and not _vd.should_use_hybrid_logk(
        dense_bytes, est_db + est_sb, min_dense_bytes, savings_num, savings_den
    ):
        return None
    if max(n_rows, est_s, k_dim) > np.iinfo(np.int32).max:
        raise ValueError("Hybrid logk exceeds the 32-bit sparse index range")
    dense = [np.empty((n_rows, da.size), np.float64) for da in dixs]
    data = np.empty(est_s, dtype=np.float64)
    indices = np.empty(est_s, dtype=np.int32)
    ptr = np.zeros(nproc * n_rows + 1, dtype=np.int32)
    rows = np.empty(est_s, dtype=np.int32)
    pos = 0
    for p, sa in enumerate(sparse_cols):
        for f in range(nf):
            for start in range(0, nb, chunk_rows):
                part = folds[f, start:start + chunk_rows][:, p]
                first = f * nb + start
                if p in dpids:
                    j = dpids.index(p)
                    dense[j][first:first + len(part)] = part[:, dixs[j]]
                if sa.size:
                    sub = part[:, sa]
                    rz, cz = np.nonzero(sub)
                    dest = slice(pos, pos + rz.size)
                    data[dest] = sub[rz, cz]
                    indices[dest] = sa[cz]
                    rows[dest] = rz + first
                    pos += rz.size
                    offset = p * n_rows + first + 1
                    ptr[offset:offset + len(part)] = np.bincount(rz, minlength=len(part))
    np.cumsum(ptr, out=ptr)
    return dpids, dense, dixs, data, indices, ptr, rows, est_db, est_sb


def compute_chunk_sparse_caps(s_indptr_host: np.ndarray, n_folds: int, nbins: int, nproc: int, chunk_bins: int) -> tuple[int, ...]:
    cb = max(1, min(int(chunk_bins), int(nbins)))
    if _LIB is not None:
        ind, caps = np.ascontiguousarray(s_indptr_host, dtype=np.int32), np.empty((nproc,), dtype=np.int32)
        if _LIB.rabbit_verus_compute_chunk_sparse_caps(_ptr(ind, _I32P), n_folds, nbins, nproc, cb, _ptr(caps, _I32P)) == 0:
            return tuple(int(c) for c in caps)
    nr = n_folds * nbins
    return tuple(max(int(s_indptr_host[p * nr + f * nbins + min(nbins, b0 + cb)] - s_indptr_host[p * nr + f * nbins + b0]) for f in range(n_folds) for b0 in range(0, nbins, cb)) for p in range(nproc))


def compute_bb_stats_and_masks(sumw_in: np.ndarray, sumw2_in: np.ndarray, *, is_full: bool, min_bb_kstat: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], int]:
    sw, sw2 = np.ascontiguousarray(sumw_in, dtype=np.float64), np.ascontiguousarray(sumw2_in, dtype=np.float64)
    is_2d, nb, nproc = sw.ndim > 1, int(sw.shape[0]), (int(sw.shape[1]) if sw.ndim > 1 else 1)
    sh = sw.shape if is_full else (nb,)
    if _LIB is not None and nb > 0 and nproc > 0:
        osw, ovb, osb, oks = (np.empty(sh, dtype=np.float64) for _ in range(4))
        om, opzv = np.empty(sh, dtype=np.uint8), np.empty(sw.shape, dtype=np.uint8)
        nex = _LIB.rabbit_verus_compute_bb_stats_and_masks(_ptr(sw, _F64P), _ptr(sw2, _F64P), nb, nproc, int(is_full), float(min_bb_kstat), _ptr(osw, _F64P), _ptr(ovb, _F64P), _ptr(osb, _F64P), _ptr(om, _U8P), _ptr(oks, _F64P), _ptr(opzv, _U8P))
        if nex >= 0:
            return osw, ovb, osb, om.astype(bool), oks, (opzv.astype(bool) if (not is_full and is_2d) else None), int(nex)
    pzv = (sw2 == 0.0) if (not is_full and is_2d) else None
    osw, ovb = (sw, sw2) if (is_full or not is_2d) else (np.sum(np.where(pzv, 0.0, sw), axis=-1), np.sum(sw2, axis=-1))
    bm = (ovb == 0.0) | (osw == 0.0)
    low = (float(min_bb_kstat) > 0.0) & ((np.square(osw) / np.where(bm, 1.0, ovb)) < float(min_bb_kstat))
    mask = bm | low
    return osw, ovb, np.sqrt(np.maximum(ovb, 0.0)), mask, np.where(mask, 1.0, np.square(osw) / np.where(mask, 1.0, ovb)), pzv, int(np.sum(low & ~bm))


def opt_out_low_kstat_folds_native(norm: np.ndarray, sumw: np.ndarray, sumw2: np.ndarray, norm_folds: np.ndarray, sumw2_folds: np.ndarray, logk: Optional[np.ndarray], logk_folds: Optional[np.ndarray], *, min_kstat: float, is_normal: bool, in_place: bool) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    k, nbf, nproc = norm_folds.shape
    nf_o, sw2f_o, has_lf = _c_copy(norm_folds, in_place), _c_copy(sumw2_folds, in_place), (logk_folds is not None)
    if has_lf and logk is None:
        raise ValueError("opt_out_low_kstat_fold_templates: `logk` must be provided when `logk_folds` is not None (passing logk=None would inject NaNs).")
    lf_o = _c_copy(logk_folds, in_place) if has_lf else None
    lk_c = np.ascontiguousarray(logk[:nbf], dtype=np.float64) if has_lf else np.zeros((0,), dtype=np.float64)
    lk_s = (int(np.prod(lf_o.shape[3:])) if lf_o.ndim > 3 else 1) if lf_o is not None else 0
    nc, swc, sw2c = (np.ascontiguousarray(a[:nbf], dtype=np.float64) for a in (norm, sumw, sumw2))
    if _LIB is not None and k > 0 and nbf > 0 and nproc > 0:
        fl = np.empty((nbf, nproc), dtype=np.uint8)
        if _LIB.rabbit_verus_opt_out_low_kstat_folds(_ptr(nc, _F64P), _ptr(swc, _F64P), _ptr(sw2c, _F64P), _ptr(nf_o, _F64P), _ptr(sw2f_o, _F64P), _ptr(lk_c, _F64P), _ptr(lf_o, _F64P), int(has_lf), k, nbf, nproc, lk_s, float(min_kstat), int(is_normal), _ptr(fl, _U8P)) >= 0:
            return nf_o, sw2f_o, lf_o, fl.astype(bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        ks = np.where(sw2c > 0.0, np.square(swc) / np.where(sw2c > 0.0, sw2c, 1.0), np.inf)
    flag = (ks < float(min_kstat)) & np.any(sw2f_o > 0.0, axis=0)
    if np.any(flag):
        for fi in range(k):
            nf_o[fi][flag] = nc[flag] / k; sw2f_o[fi][flag] = 0.0
        if lf_o is not None:
            bi, pi = np.nonzero(flag); src = lk_c[bi, pi] * (1.0 / k if is_normal else 1.0)
            for fi in range(k):
                lf_o[fi, bi, pi] = src
    return nf_o, sw2f_o, lf_o, flag


def share_noisy_folds_native(norm: np.ndarray, norm_folds: np.ndarray, logk: np.ndarray, logk_folds: np.ndarray, *, max_dev: float, is_normal: bool, in_place: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k, nbf, nproc = logk_folds.shape[:3]
    asym, n_asym, nsyst = logk_folds.ndim == 5, (int(logk_folds.shape[3]) if logk_folds.ndim == 5 else 1), int(logk_folds.shape[-1])
    lf_o = _c_copy(logk_folds, in_place)
    lk_c, nc, nfc = np.ascontiguousarray(logk[:nbf], dtype=np.float64), np.ascontiguousarray(norm[:nbf], dtype=np.float64), np.ascontiguousarray(norm_folds, dtype=np.float64)
    if _LIB is not None and k > 0 and nbf > 0 and nproc > 0 and n_asym in (1, 2):
        fl, dev = np.empty((nbf, nproc), dtype=np.uint8), np.empty((nbf, nproc), dtype=np.float64)
        if _LIB.rabbit_verus_share_noisy_folds(_ptr(nc, _F64P), _ptr(nfc, _F64P), _ptr(lk_c, _F64P), _ptr(lf_o, _F64P), k, nbf, nproc, n_asym, nsyst, float(max_dev), int(is_normal), _ptr(fl, _U8P), _ptr(dev, _F64P)) >= 0:
            return lf_o, fl.astype(bool), dev
    inv_k = 1.0 / k; sh = lk_c * inv_k if is_normal else lk_c; dev = np.zeros((nbf, nproc), dtype=np.float64)
    for fi in range(k):
        d = np.sum(np.abs(lf_o[fi] - sh), axis=2) if asym else (lf_o[fi] - sh)
        df = np.sqrt(np.einsum("...i,...i->...", d, d)); denom = np.abs(nc) * inv_k
        df = np.where(denom > 0.0, df / np.where(denom > 0.0, denom, 1.0), 0.0) if is_normal else np.where(nfc[fi] == 0.0, 0.0, df)
        np.maximum(dev, df, out=dev)
    flag = (dev > float(max_dev)) if float(max_dev) > 0.0 else np.zeros((nbf, nproc), dtype=bool)
    if np.any(flag):
        bi, pi = np.nonzero(flag)
        for fi in range(k):
            lf_o[fi, bi, pi] = sh[bi, pi]
    return lf_o, flag, dev


def validate_hdf5_layout(**kw: Any) -> int:
    args = tuple(int(kw[k]) for k in ("nbins", "nbinsfull", "nproc", "nsyst", "nsystnoconstraint", "nsignals", "logk_dim0", "logk_dim1", "has_logk", "has_folds", "k_folds", "fold_nbins"))
    if _LIB is not None:
        return int(_LIB.rabbit_verus_validate_hdf5_layout(*args))
    nb, nbf, np_, ns, nsnc, nsig, ld0, ld1, hlk, hf, kf, fnb = args
    for code, bad in enumerate((nb <= 0, nb > nbf, np_ <= 0, nsnc > ns, nsig > np_, bool(hlk) and (ld0 < nb or ld1 != np_), bool(hf) and (kf < 2 or fnb < nb or fnb > nbf)), 1):
        if bad:
            return code
    return 0


def validate_index_bounds(indices: np.ndarray, upper_bound: int) -> bool:
    arr = np.ascontiguousarray(indices, dtype=np.int64).ravel()
    return bool(_LIB.rabbit_verus_validate_index_bounds(_ptr(arr, _I64P), arr.size, int(upper_bound))) if _LIB is not None else bool(np.all((arr >= 0) & (arr < int(upper_bound))))


def normalize_floating_mask(n: int, floating: np.ndarray | Sequence[int] | Sequence[bool] | None) -> tuple[np.ndarray, np.ndarray]:
    if floating is None:
        return np.ones(n, dtype=bool), np.arange(n, dtype=int)
    arr = np.asarray(floating); is_bool = arr.dtype == bool
    if is_bool and arr.shape != (n,):
        raise ValueError(f"floating_mask has shape {arr.shape}, expected ({n},)")
    if _LIB is not None and n >= 0:
        om, oi = np.empty((n,), dtype=np.uint8), np.empty((n,), dtype=np.int64)
        if is_bool:
            cnt = _LIB.rabbit_verus_normalize_floating_mask(n, 1, _ptr(np.ascontiguousarray(arr, dtype=np.uint8), _U8P), _ptr(None, _I64P), 0, _ptr(om, _U8P), _ptr(oi, _I64P))
            return om.astype(bool), oi[:cnt].astype(int)
        ii = np.ascontiguousarray(arr, dtype=np.int64).ravel()
        if _LIB.rabbit_verus_normalize_floating_mask(n, 0, _ptr(None, _U8P), _ptr(ii, _I64P), ii.size, _ptr(om, _U8P), _ptr(oi, _I64P)) < 0:
            raise IndexError("floating index out of bounds")
        return om.astype(bool), ii.astype(int)
    if is_bool:
        return arr.copy(), np.flatnonzero(arr).astype(int)
    idx = arr.astype(int).reshape(-1); m = np.zeros(n, dtype=bool); m[idx] = True
    return m, idx


def validate_constraint_bounds(lb: np.ndarray, ub: np.ndarray) -> bool:
    lo, hi = np.ascontiguousarray(lb, dtype=np.float64).ravel(), np.ascontiguousarray(ub, dtype=np.float64).ravel()
    if lo.size != hi.size:
        return False
    return bool(_LIB.rabbit_verus_validate_constraint_bounds(_ptr(lo, _F64P), _ptr(hi, _F64P), lo.size)) if _LIB is not None else bool(not np.any(np.isnan(lo) | np.isnan(hi) | (lo > hi)))


def classify_active_bounds(x: np.ndarray, lb: np.ndarray, ub: np.ndarray, tol: float) -> np.ndarray:
    xv, lo, hi = (np.ascontiguousarray(a, dtype=np.float64).ravel() for a in (x, lb, ub))
    if _LIB is not None and xv.size == lo.size == hi.size:
        out = np.empty((xv.size,), dtype=np.int8)
        if _LIB.rabbit_verus_classify_active_bounds(_ptr(xv, _F64P), _ptr(lo, _F64P), _ptr(hi, _F64P), xv.size, float(tol), _ptr(out, _I8P)) >= 0:
            return out
    out = np.zeros((xv.size,), dtype=np.int8)
    out[np.isfinite(hi) & ((hi - xv) <= tol)] = 1; out[np.isfinite(lo) & ((xv - lo) <= tol)] = -1
    out[np.isfinite(lo) & np.isfinite(hi) & (np.abs(hi - lo) <= tol)] = 2
    return out
