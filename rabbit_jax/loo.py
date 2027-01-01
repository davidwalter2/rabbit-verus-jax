"""Delete-one MC-stat replicas. Formula kernels come from the Verus IR."""
from __future__ import annotations

import logging
import math

import jax.numpy as jnp
import numpy as np

from . import _verified_kernels as vk
from .loo_protection import _replica_nominals, protection_masks
from .mcstat import bound_fold_deviation

logger = logging.getLogger(__name__)


def replica_nominals(folds):
    """Replica r omits fold k-1-r. Never subtract a large fold from its sum."""
    k = folds.shape[0]
    if k < 2:
        raise ValueError("At least two folds are required")
    if k == 2:
        return vk.mcstat_loo_rescale(folds, k)
    if k <= 8:
        keep = 1.0 - jnp.eye(k, dtype=folds.dtype)[::-1]
        return jnp.tensordot(vk.mcstat_loo_rescale(keep, k), folds, axes=1)
    zero = jnp.zeros_like(folds[:1])
    left = jnp.concatenate((zero, jnp.cumsum(folds[:-1], axis=0)))
    right = jnp.concatenate((jnp.cumsum(folds[:0:-1], axis=0)[::-1], zero))
    return vk.mcstat_loo_rescale((left + right)[::-1], k)


def bound_deviations(delta, kappa, form):
    """For k>2 the same shrinkage factor acts on the entire replica vector."""
    k = delta.shape[0]
    if kappa == 0:
        return delta
    if k == 2:
        return bound_fold_deviation(delta, kappa, form)
    radius = vk.mcstat_loo_radius_squared(jnp.sum(jnp.square(delta / kappa), axis=0), k)
    if form == "taper":
        return vk.mcstat_loo_taper(delta, radius)
    if form == "tanh":
        return vk.mcstat_loo_tanh(delta, radius)
    raise ValueError(f"Unknown MC-stat fold bound {form!r}")


def profile_correction(u, dref, vref, split, total, static_lite):
    """Count just the profiled variance attributable to split processes."""
    split_ref = jnp.sum(split, axis=-1)
    if static_lite:
        split = split_ref[:, None]
        total = total[:, None]
    fraction = vk.mcstat_loo_split_fraction(split, total)
    variance = jnp.square(u)
    split_now = jnp.sum(fraction * variance, axis=-1)
    cur = dref + jnp.sum(variance, axis=-1)
    return jnp.sum(vk.mcstat_loo_profile_correction(split_now, cur, split_ref, vref))


def expand_nominals(values, norm):
    """Align sparse nominal and variance entries with the fitter's bin layout."""
    rows, cols = norm.indices.T
    if (np.any(rows < 0) or np.any(rows >= norm.shape[0])
            or np.any(cols < 0) or np.any(cols >= norm.shape[1])
            or len(np.unique(rows * np.int64(norm.shape[1]) + cols)) != len(rows)):
        raise ValueError("Invalid or duplicate sparse nominal coordinates")
    result = np.zeros((len(values), *norm.shape), dtype=values.dtype)
    result[:, rows, cols] = values
    return result


def prepare(fit, data, nf, vf, logk, lf, min_ks, max_dev, chunk):
    """Apply guards to private copies of the raw folds. Keep split logk read-only."""
    if not all(np.isfinite(v) and v >= 0 for v in (min_ks, max_dev, fit.mcstat_fold_bound)):
        raise ValueError("MC-stat fold protection thresholds must be finite and nonnegative")
    if fit.mcstat_fold_bound_form not in ("taper", "tanh"):
        raise ValueError("Expected taper or tanh for mcStatFoldBoundForm")
    if fit.mcStatDebiasCov == "dataPropagated":
        raise ValueError("dataPropagated covariance does not propagate the fold templates")
    norm = fit._norm_dense_np
    diagnostics = {}
    optout, shared = protection_masks(
        norm, fit._sumw_np, fit._sumw2_np, nf, vf, logk, lf, min_kstat=min_ks,
        max_dev=max_dev, systematic_type=fit.systematic_type, chunk_bins=chunk, diagnostics=diagnostics,
    )
    delta = getattr(data, "logk_folds_delta", None)
    if delta is not None:
        # Sparse deltas act only on the indicated symmetric nuisance columns.
        # Other, shared variations may use both components of mthetaalpha.
        rows, cols = data.norm.indices.T
        fit._loo_syst_idx = jnp.asarray(data.mcstat_folded_syst_idx, dtype=jnp.int32)
        fit._logk_folds_obs_2d_j = jnp.asarray(delta, dtype=fit.dtype)
        fit._logk_folds_j = fit._logk_folds_obs_2d_j
        if max_dev > 0:
            for start in range(0, len(rows), chunk):
                r, c = rows[start:start + chunk], cols[start:start + chunk]
                d = np.linalg.norm(delta[:, start:start + chunk], axis=-1)
                if fit.systematic_type == "normal":
                    n = np.abs(norm[r, c])
                    d = np.divide(d, n, out=np.zeros_like(d), where=n > 0)
                else:
                    d[_replica_nominals(nf[:, r, c]) == 0] = 0
                dev = math.sqrt(len(nf) - 1) * np.max(d, axis=0)
                diagnostics["maximum"] = max(diagnostics.get("maximum", 0.), float(np.max(dev, where=~optout[r, c], initial=0.)))
                flag = dev > max_dev
                shared[r, c] = flag & ~optout[r, c]
    logger.info(
        "Delete-one MC-stat (%d folds): %d low-statistics templates opted out, "
        "%d noisy templates shared, maximum scaled deviation %s",
        len(nf), np.count_nonzero(optout), np.count_nonzero(shared),
        f"{diagnostics['maximum']:.6g}" if "maximum" in diagnostics else "not evaluated",
    )
    fit.mcstat_fold_optout_templates = optout
    fit.mcstat_fold_shared_templates = shared
    fit._loo_shared = jnp.asarray((optout | shared)[:fit.nbins])
    if fit.systematic_type == "log_normal":
        empty = np.zeros(fit.nbins, dtype=bool)
        for start in range(0, fit.nbins, chunk):
            stop = min(start + chunk, fit.nbins)
            reps = _replica_nominals(nf[:, start:stop])
            empty[start:stop] = np.any(np.sum(reps, axis=-1) == 0, axis=0)
        fit._loo_empty = empty
        check_observations(fit, fit.nobs_np)


def check_observations(fit, nobs):
    if fit._loo_empty is not None and not (fit.chisqFit or fit.covarianceFit):
        bad = fit._loo_empty & (nobs[:fit.nbins] > 0)
        if np.any(bad):
            raise RuntimeError(f"Positive Poisson data with an empty MC-stat replica in bins {np.flatnonzero(bad)}")


def replica_norms(fit, raw, logk, split, rnorm, theta, mta):
    """Contract split variations before applying sharing masks and bounds."""
    k = raw.shape[0]
    replicas = replica_nominals(raw)
    mult = fit.systematic_type == "log_normal"
    if not fit._has_logk:
        return replicas * rnorm
    if fit._logk_is_sparse:
        # Only the nominal and contracted shifts need dense (bin, process)
        # scratch space. No dense [k, bins, processes, systematics] expansion.
        rows, cols = fit._norm_rows, fit._norm_cols
        vals = jnp.zeros_like(fit._norm_vals).at[fit._lk_rows].add(
            fit._lk_vals * mta[fit._lk_cols]
        )
        full = jnp.zeros_like(fit._norm_dense_j).at[rows, cols].add(vals)[:fit.nbins]
        variation = full
        if split is not None:
            delta = split @ theta[fit._loo_syst_idx]
            shift = jnp.zeros((k, fit.nbinsfull, fit.nproc), dtype=raw.dtype)
            variation = full + shift.at[:, rows, cols].set(delta)[:, :fit.nbins]
    else:
        full = fit._logk_matvec(logk, mta, full=False)
        variation = full
        if split is not None:
            variation = fit._logk_folds_matvec(split, mta)
            if not mult:
                variation = vk.mcstat_loo_rescale(variation, k)
    return shifted_replicas(fit, replicas, rnorm, full, variation, split is not None)


def shifted_replicas(fit, replicas, rnorm, full, variation, split):
    """Common response, including the coupling among all deleted replicas."""
    mult = fit.systematic_type == "log_normal"
    if split:
        variation = jnp.where(fit._loo_shared, full, variation)
        if mult and fit.mcstat_fold_bound:
            variation = full + bound_deviations(
                variation - full, fit.mcstat_fold_bound, fit.mcstat_fold_bound_form
            )
    if mult:
        return vk.mcstat_fold_yield_log_normal(replicas, rnorm, variation)
    return vk.mcstat_fold_yield_normal(replicas, rnorm, variation, fit._additive_scale[:fit.nbins])
