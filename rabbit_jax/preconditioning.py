"""Reference construction and device transforms for Rabbit block whitening."""

import logging
import time

import jax
import jax.numpy as jnp
import numpy as np

from rabbit import preconditioner as host
from .diagnostics import match_regexp_params

logger = logging.getLogger(__name__)


class _RestoreError(RuntimeError):
    """Aborting the fit is mandatory if the original data could not be restored."""


def reference_matrix(fit, point, source):
    """Keep the actual likelihood and variances across a temporary Asimov evaluation."""
    if source == "hessian":
        return fit.loss_hess(point)
    if source != "gaussnewton":
        raise ValueError(f"Unknown preconditioning source {source!r}")
    nobs = fit.nobs_np.copy()
    variances = None if fit.varnobs_np is None else fit.varnobs_np.copy()
    # Use the auxiliary observation at the reference point, independent
    # of the observed data and any previously loaded postfit beta values.
    asimov = fit._expected_yield_at(
        jnp.asarray(point, dtype=fit.dtype), profile=False, full=False,
        fixed_beta=fit.bbstat.beta0 if fit.bbstat.enabled else None,
    )
    if fit._loo_empty is not None and not (fit.chisqFit or fit.covarianceFit):
        missing = fit._loo_empty & (np.asarray(asimov) > 0)
        if missing.any():
            raise ValueError("Positive temporary Asimov prediction with an empty "
                             f"MC-stat replica in bins {np.flatnonzero(missing)[:8]}")
    try:
        fit.set_nobs(asimov, variances)
        return fit.loss_hess(point)
    finally:
        try:
            fit.set_nobs(nobs, variances)
        except Exception as exc:
            raise _RestoreError("Could not restore observations after preconditioning") from exc


def build(fit, point):
    """Choose blocks in full fit coordinates, excluding all frozen parameters."""
    options = fit.options
    source = getattr(options, "preconditionFrom", "hessian")
    grouping = getattr(options, "preconditionBlocks", "auto")
    threshold = float(getattr(options, "preconditionBlockThreshold", 0.1))
    ridge = float(getattr(options, "preconditionRidge", 1.e-8))
    transform = getattr(options, "preconditionTransform", "ridge")
    if source not in ("hessian", "gaussnewton"):
        raise ValueError(f"Unknown preconditioning source {source!r}")
    if transform not in ("ridge", "spectral"):
        raise ValueError(f"Unknown preconditioning transform {transform!r}")
    if not np.isfinite(ridge) or ridge < 0.0:
        raise ValueError("preconditionRidge must be finite and nonnegative")
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("preconditionBlockThreshold must be finite and nonnegative")
    if grouping not in ("auto", "expressions", "none"):
        raise ValueError(f"Unknown preconditioning block mode {grouping!r}")
    # HDF5 systematic group indices exclude model parameters.
    groups = getattr(fit.indata, "systgroupidxs", None)
    blocks = host.select_index_blocks(
        fit.parms, fit.cw_np, fit.frozen_mask,
        expressions=getattr(options, "preconditionParams", None),
        match_fn=match_regexp_params,
        groups=getattr(fit.indata, "systgroups", None),
        group_idxs=None if groups is None else [
            fit.nparams + np.asarray(idx, dtype=np.int64) for idx in groups
        ],
    )
    if not any(len(idx) for _, idx in blocks):
        logger.warning("No floating parameters selected for preconditioning")
        return None
    started = time.perf_counter()
    try:
        hess = reference_matrix(fit, point, source)
    except _RestoreError:
        raise
    except Exception as exc:
        # Only the optional reference calculation can fall back. The exact
        # optimizer and all postfit curvature checks keep their usual errors.
        logger.warning("Could not compute %s reference (%s). Running without preconditioning.",
                       source, exc)
        return None
    logger.info("Preconditioner reference (%s) took %.3f s", source, time.perf_counter() - started)
    if grouping != "expressions":
        scope = np.unique(np.concatenate([idx for _, idx in blocks]))
        blocks = (host.auto_blocks(hess, scope, threshold=threshold)
                  if grouping == "auto" else [("all", scope)])
    pc = host.Preconditioner.from_hessian(
        hess, point.copy(), blocks, ridge=ridge, transform=transform,
        names=np.asarray(fit.parms).astype(str),
    )
    return pc if pc.enabled else None


def device_groups(pc):
    """Transfer only block factors. Batch equal sizes to avoid one launch per block."""
    groups = {}
    for b in pc.blocks:
        groups.setdefault((len(b.idx), b.linv is None), []).append(b)
    return tuple(
        (jnp.asarray(np.stack([b.idx for b in blocks]), dtype=jnp.int32),
         None if solve else jnp.asarray(np.stack([b.linv for b in blocks])),
         jnp.asarray(np.stack([b.chol for b in blocks])) if solve else None)
        for (_, solve), blocks in sorted(groups.items())
    )


@jax.jit
def transform_hessian(matrix, groups):
    """Apply the full congruence, including couplings to unselected parameters."""
    def left(h):
        for indices, inverse, chol in groups:
            if inverse is None:
                rows = jax.scipy.linalg.solve_triangular(chol, h[indices], lower=True)
            else:
                rows = inverse @ h[indices]
            h = h.at[indices].set(rows, unique_indices=True)
        return h

    return left(left(matrix).T).T
