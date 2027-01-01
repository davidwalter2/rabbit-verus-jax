"""Dense leave-one-out MC-stat protection masks for the JAX fitter."""
from __future__ import annotations

import math

import numpy as np

from . import _verus_native as _vn
from .fold_input import FoldBlocks


def _replica_nominals(folds: np.ndarray) -> np.ndarray:
    """Replica r omits fold k-1-r. Exclusive sums preserve small residual yields."""
    k = len(folds)
    if k == 2:
        return 2.0 * folds
    scale = k / (k - 1.0)
    if k <= 8:
        weights = (1.0 - np.eye(k)[::-1]) * scale
        return np.tensordot(weights, folds, axes=1)
    result = np.zeros_like(folds)
    np.cumsum(folds[:-1], axis=0, out=result[1:])
    result[:-1] += np.cumsum(folds[:0:-1], axis=0)[::-1]
    return result[::-1] * scale


def _max_deviation(
    norm: np.ndarray,
    folds: np.ndarray,
    logk: np.ndarray,
    logk_folds: np.ndarray,
    additive: bool,
) -> np.ndarray:
    """Largest replica deviation per template in jackknife units."""
    k = len(folds)
    fraction = (k - 1.0) / k
    # The Rust kernel compares each replica with the supplied shared response,
    # combining the two asymmetric components before taking the Euclidean norm.
    # Its original additive convention is per single fold, so normalize the
    # additive response here using the actual (k-1)/k event fraction instead.
    # Additive shifts can populate an empty replica and must always count.
    active = np.ones_like(folds) if additive else _replica_nominals(folds)
    shared = logk * fraction if additive else logk
    # The native interface takes a mutable buffer. Give it only a private
    # contiguous chunk and request deviations without replacing any entries.
    scratch = np.array(logk_folds, dtype=np.float64, order="C", copy=True)
    _, _, dev = _vn.share_noisy_folds_native(
        norm, active, shared, scratch, max_dev=0.0, is_normal=False, in_place=True
    )
    if additive:
        denom = np.abs(norm) * fraction
        dev = np.divide(dev, denom, out=np.zeros_like(dev), where=denom > 0)
    return math.sqrt(k - 1.0) * dev


def protection_masks(
    norm: np.ndarray,
    sumw: np.ndarray,
    sumw2: np.ndarray,
    nf: np.ndarray,
    vf: np.ndarray,
    logk: np.ndarray | None,
    logk_folds: np.ndarray | None,
    *,
    min_kstat: float,
    max_dev: float,
    systematic_type: str,
    chunk_bins: int,
    diagnostics: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return separate low-statistics and noisy-variation masks.

    Only the fitter's private nominal and variance folds (nf and vf) are
    modified. Apply the union of the masks after contracting the logk tensor
    with the nuisance vector, leaving the input card reusable by other fits.
    """
    if systematic_type not in ("normal", "log_normal"):
        raise ValueError(f"Unknown systematic type {systematic_type!r}")
    if chunk_bins < 1:
        raise ValueError("chunk_bins must be positive")
    if (norm.ndim != 2 or nf.ndim != 3 or len(nf) < 2 or nf.shape[1:] != norm.shape
            or vf.shape != nf.shape):
        raise ValueError("Invalid dense nominal or MC-stat fold shape")
    if min_kstat > 0:
        if sumw.shape != norm.shape or sumw2.shape != norm.shape:
            raise ValueError("Low-statistics protection requires per-process sumw and sumw2")
        if not nf.flags.writeable or not vf.flags.writeable:
            raise ValueError("Nominal and variance folds must be writable")
        if np.shares_memory(nf, vf) or any(
            np.shares_memory(dest, src) for dest in (nf, vf)
            for src in (norm, sumw, sumw2, logk, logk_folds)
            if src is not None and not isinstance(src, FoldBlocks)
        ):
            raise ValueError("Nominal and variance folds must be independent copies")
    check_deviation = max_dev > 0 and logk_folds is not None
    if check_deviation:
        if (logk is None or logk.ndim not in (3, 4) or logk.shape[:2] != norm.shape
                or (logk.ndim == 4 and logk.shape[2] != 2)
                or logk_folds.shape != (len(nf), *logk.shape)):
            raise ValueError("Inconsistent dense logk and leave-one-out logk_folds shapes")
        check_deviation = logk.shape[-1] > 0

    optout = np.zeros(norm.shape, dtype=bool)
    shared = np.zeros_like(optout)
    if min_kstat <= 0 and not check_deviation:
        return optout, shared
    workers = 1
    if check_deviation and logk_folds.nbytes >= 32 << 20 and _vn._LIB is not None:
        workers = _vn.preprocessing_workers()
        # Each worker owns a private contiguous copy of just its block.
        # Split the existing scratch budget instead of multiplying it.
        bytes_per_bin = 8 * int(np.prod(logk_folds.shape[2:])) * len(nf)
        chunk_bins = min(chunk_bins, max(1, (256 << 20) // (workers * bytes_per_bin)))
    blocks = range(0, len(norm), chunk_bins)
    peaks = np.zeros(len(blocks)) if diagnostics is not None and check_deviation else None

    def protect(i):
        start = blocks[i]
        rows = slice(start, start + chunk_bins)
        if min_kstat > 0:
            # The native routine can copy non-contiguous bin slices. Write its
            # results back even for a strided view of the private fold arrays.
            n, v, _, mask = _vn.opt_out_low_kstat_folds_native(
                norm[rows], sumw[rows], sumw2[rows], nf[:, rows], vf[:, rows],
                None, None, min_kstat=min_kstat, is_normal=False, in_place=True,
            )
            nf[:, rows], vf[:, rows] = n, v
            optout[rows] = mask
        if check_deviation:
            dev = _max_deviation(
                norm[rows], nf[:, rows], logk[rows], logk_folds[:, rows],
                systematic_type == "normal",
            )
            if peaks is not None:
                peaks[i] = np.max(dev, where=~optout[rows], initial=0.)
            shared[rows] = (dev > max_dev) & ~optout[rows]

    _vn._map_blocks(protect, len(blocks), workers)
    if peaks is not None:
        diagnostics["maximum"] = float(np.max(peaks, initial=0.))
    return optout, shared
