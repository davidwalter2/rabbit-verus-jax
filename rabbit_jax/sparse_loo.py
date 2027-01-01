"""Sparse nominal and delete-one templates on the card's (bin, process) support."""
from __future__ import annotations

import math
import numpy as np
import jax
import jax.numpy as jnp

from . import _verified_kernels as vk
from . import loo
from .loo_protection import _replica_nominals, protection_masks


def init_support(fit, norm):
    if (norm.shape != (fit.nbinsfull, len(fit.indata.procs)) or norm.values.ndim != 1
            or norm.indices.shape != (norm.nnz, 2) or norm.indices.dtype.kind not in "iu"):
        raise ValueError("Invalid sparse nominal shape or indices")
    if max(norm.nnz, *norm.shape) > np.iinfo(np.int32).max:
        raise OverflowError("Sparse coordinates exceed 32-bit device indexing")
    rows, cols = norm.indices.T
    if (np.any(rows < 0) or np.any(rows >= norm.shape[0])
            or np.any(cols < 0) or np.any(cols >= norm.shape[1])):
        raise ValueError("Invalid or duplicate sparse nominal coordinates")
    keys = rows.astype(np.int64) * norm.shape[1] + cols.astype(np.int64)
    if np.any(keys[1:] <= keys[:-1]) and len(np.unique(keys)) != len(keys):
        raise ValueError("Invalid or duplicate sparse nominal coordinates")
    fit._norm_vals = jnp.asarray(norm.values, dtype=fit.dtype)
    fit._norm_rows = jnp.asarray(rows, dtype=jnp.int32)
    fit._norm_cols = jnp.asarray(cols, dtype=jnp.int32)
    # Usually the observed entries are a prefix. Also support unsorted COO.
    keep = rows < fit.nbins
    n = int(keep.sum())
    idx = slice(0, n) if keep[:n].all() else np.flatnonzero(keep).astype(np.int32)
    fit._obs_support = idx
    fit._obs_rows = fit._norm_rows[idx]
    fit._obs_cols = fit._norm_cols[idx]


def validate_response(fit, response):
    ncols = fit.nsyst * (1 if fit.symmetric_tensor else 2)
    if (response.shape != (fit._norm_sp.nnz, ncols)
            or response.indices.shape != (response.nnz, 2)
            or response.indices.dtype.kind not in "iu" or response.values.ndim != 1
            or np.any(response.indices < 0)
            or np.any(response.indices[:, 0] >= fit._norm_sp.nnz)
            or np.any(response.indices[:, 1] >= ncols)):
        raise ValueError("Invalid sparse systematic response coordinates")


def prepare(fit, data, nf, vf, min_ks, max_dev, chunk, diagnostics):
    """Protect compact entries directly, including masked entries in the diagnostics."""
    k = len(nf)
    norm = data.norm
    rows, cols = norm.indices.T
    if nf.shape != (k, norm.nnz) or vf.shape != nf.shape:
        raise ValueError("Invalid sparse nominal or MC-stat fold shape")
    nom = np.asarray(norm.values, dtype=np.float64)
    sw, sw2 = fit._sumw_np, fit._sumw2_np
    if min_ks > 0. and (sw.shape != norm.shape or sw2.shape != norm.shape):
        raise ValueError("Low-statistics protection requires per-process sumw and sumw2")
    optout, shared = protection_masks(
        nom[:, None], sw[rows, cols, None] if min_ks > 0. else None,
        sw2[rows, cols, None] if min_ks > 0. else None, nf[:, :, None], vf[:, :, None],
        None, None, min_kstat=min_ks, max_dev=0., systematic_type=fit.systematic_type,
        chunk_bins=chunk, diagnostics=diagnostics,
    )
    optout, shared = optout[:, 0], shared[:, 0]
    idx = fit._obs_support
    delta = getattr(data, "logk_folds_delta", None)
    if delta is not None:
        syst = np.asarray(data.mcstat_folded_syst_idx)
        if (syst.ndim != 1 or syst.dtype.kind not in "iu" or np.any(syst < 0)
                or np.any(syst >= fit.nsyst) or len(syst) != len(np.unique(syst))
                or delta.shape != (k, norm.nnz, len(syst))):
            raise ValueError("Invalid sparse MC-stat fold response shape or systematic indices")
        fit._loo_syst_idx = jnp.asarray(syst, dtype=jnp.int32)
        fit._logk_folds_obs_2d_j = jnp.asarray(delta[:, idx], dtype=fit.dtype)
        fit._logk_folds_j = fit._logk_folds_obs_2d_j
        if max_dev > 0.:
            step = min(chunk, max(1, (128 << 20) // (k * max(1, len(syst)) * 8)))
            for start in range(0, norm.nnz, step):
                part = slice(start, start + step)
                d = np.linalg.norm(delta[:, part], axis=-1)
                if fit.systematic_type == "normal":
                    n = np.abs(nom[part])
                    d = np.divide(d, n, out=np.zeros_like(d), where=n > 0)
                else:
                    d[_replica_nominals(nf[:, part]) == 0] = 0
                dev = math.sqrt(k - 1) * np.max(d, axis=0)
                peak = float(np.max(dev, where=~optout[part], initial=0.))
                diagnostics["maximum"] = max(diagnostics.get("maximum", 0.), peak)
                shared[part] = (dev > max_dev) & ~optout[part]
    fit._loo_shared = jnp.asarray((optout | shared)[idx])
    if fit.systematic_type == "log_normal":
        # Do not subtract one dominant fold from the sum. Each result needs
        # just one bin vector and one observed support vector.
        empty = np.zeros(fit.nbins, dtype=bool)
        for omit in range(k):
            values = np.zeros(len(rows[idx]), dtype=np.float64)
            for i in range(k):
                if i != omit:
                    values += nf[i, idx]
            empty |= np.bincount(rows[idx].astype(np.int64, copy=False), weights=values,
                                 minlength=fit.nbins) == 0
        fit._loo_empty = empty
        loo.check_observations(fit, fit.nobs_np)
    return optout, shared


def scatter(fit, values, *, full=False):
    """Build a single process matrix only for a caller that needs the processes."""
    if full:
        shape = (fit.nbinsfull, fit.nproc)
        rows, cols = fit._norm_rows, fit._norm_cols
    else:
        shape = (fit.nbins, fit.nproc)
        rows, cols = fit._obs_rows, fit._obs_cols
    return jnp.zeros(shape, dtype=values.dtype).at[rows, cols].set(values, unique_indices=True)


def contracted(fit, mta, *, full=False):
    vals = jnp.zeros_like(fit._norm_vals).at[fit._lk_rows].add(fit._lk_vals * mta[fit._lk_cols])
    return vals if full else vals[fit._obs_support]


def scale(fit, full):
    rows, cols = (fit._norm_rows, fit._norm_cols) if full else (fit._obs_rows, fit._obs_cols)
    a = fit._additive_scale
    return a[0 if a.shape[0] == 1 else rows, cols]


def expected(fit, rnorm, mta, *, full):
    rows, cols = (fit._norm_rows, fit._norm_cols) if full else (fit._obs_rows, fit._obs_cols)
    r = rnorm[rows, cols]
    values = fit._norm_vals if full else fit._norm_vals[fit._obs_support]
    if mta is None:
        out = values * r
    elif fit.systematic_type == "normal":
        out = vk.mcstat_fold_yield_normal(values, r, contracted(fit, mta, full=full), scale(fit, full))
    else:
        out = vk.mcstat_fold_yield_log_normal(values, r, contracted(fit, mta, full=full))
    return scatter(fit, out, full=full)


def replicas(fit, raw, split, rnorm, theta, mta):
    """Evaluate the coupled shifts on observed support, before the per-bin reduction."""
    reps = loo.replica_nominals(raw)
    r = rnorm[fit._obs_rows, fit._obs_cols]
    if not fit._has_logk:
        return reps * r
    base = contracted(fit, mta)
    varied = base if split is None else base + split @ theta[fit._loo_syst_idx]
    additive = scale(fit, False) if fit.systematic_type == "normal" else None
    return loo.shifted_replicas(fit, reps, r, base, varied, split is not None, additive=additive)


def yields(fit, values):
    return jnp.zeros((values.shape[0], fit.nbins), dtype=values.dtype).at[:, fit._obs_rows].add(values)


def profile_sum(fit, values, one):
    bb = fit.bbstat
    if not bb.enabled or (bb.binByBinStatMode == "lite" and not bb.dynamic
                          and bb.proc_zero_var_mask is None):
        return jnp.sum(jax.vmap(lambda n: one(n, None))(yields(fit, values)))
    # Keep only one scratch (bin, process) matrix live during AD for full BB.
    # Checkpoint the scatter as well as the scalar likelihood in the scan.
    def step(v):
        norm = scatter(fit, v)
        return one(jnp.sum(norm, axis=-1), norm)
    return jnp.sum(jax.lax.map(jax.checkpoint(step, prevent_cse=False), values))
