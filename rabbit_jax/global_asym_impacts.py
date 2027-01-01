"""Global impacts by refitting at displaced auxiliary observations."""
import logging

import jax.numpy as jnp
import numpy as np

from . import _verified_kernels as vk
from .diagnostics import match_regexp_params

logger = logging.getLogger("rabbit_fit")


def _label(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def _envelope(shifts):
    """Negative and positive envelopes in quadrature over sources."""
    # The verified square root guards its derivative at zero and would turn
    # NaN into zero. Preserve failed refits for every group containing them.
    bad = ~np.isfinite(shifts).all(axis=(0, 1))
    result = []
    for sign in (-1., 1.):
        extreme = np.maximum(0., np.max(sign * shifts, axis=1))
        extent = np.asarray(vk.grouped_quadrature_impact(jnp.asarray(extreme.T)))
        result.append(np.where(bad, np.nan, sign * extent))
    return np.stack(result)


def _sources(fit, include, exclude):
    names = [_label(p) for p in fit.parms]
    selected = set(names) if include is None else set(match_regexp_params(include, names))
    if exclude is not None:
        selected.difference_update(match_regexp_params(exclude, names))
    # Statistical nuisances first, then priored model parameters (matched
    # against the bare parameter name as in the TensorFlow implementation).
    order = [*range(fit.nparams, fit.npar), *range(fit.nparams)]
    indices = [i for i in order if fit.cw_np[i] > 0 and names[i] in selected]
    labels = [names[i] + ("_prior" if i < fit.nparams else "") for i in indices]
    if len(set(labels)) != len(labels):
        raise ValueError("Ambiguous nuisance and model prior impact labels")
    position = {idx: k for k, idx in enumerate(indices)}
    groups = {}
    for key, ids in zip(fit.indata.systgroups, fit.indata.systgroupidxs):
        groups.setdefault(_label(key), []).extend(fit.nparams + int(i) for i in ids)
    lookup = {p: i for i, p in enumerate(names) if not fit.frozen_mask[i]}
    for key, params in (getattr(fit.param_model, "param_impact_groups", None) or {}).items():
        groups.setdefault(_label(key), []).extend(lookup[_label(p)] for p in params
                                                  if _label(p) in lookup)
    members = {k: [position[i] for i in dict.fromkeys(ids) if i in position]
               for k, ids in groups.items()}
    members = {k: v for k, v in members.items() if v}
    if indices:
        if "Total" in members:
            raise ValueError("The global asymmetric impact group Total is reserved")
        members["Total"] = list(range(len(indices)))
    return indices, labels, members


def _skip_postfit_distance(fit):
    return getattr(fit.options, "noHessian", False) or getattr(fit.options, "noEDM", False)


def _converged(fit):
    """Resolve inconclusive optimizer stops using the nominal EDM criterion."""
    if not np.isfinite(fit.x).all():
        return False
    if fit.status == 0:
        return np.isfinite(getattr(fit.minimizer_result, "fun", 0.))
    if fit.constraints or _skip_postfit_distance(fit):
        return False
    # Near a high-statistics minimum even a tiny displacement can give
    # a large gradient. Solve for that displacement with a single RHS,
    # without forming the inverse or evaluating the sandwich covariance.
    import scipy.linalg as sl
    value, gradient, bread, _ = fit._postfit_bread(fit._postfit_plan())
    if not np.isfinite(value):
        return False
    active = np.flatnonzero(~fit.frozen_mask)
    block = bread[np.ix_(active, active)]
    g = gradient[active]
    factor = sl.cho_factor(.5 * (block + block.T), lower=True)
    step = sl.cho_solve(factor, g)
    edm = float(vk.edm_dot_half(jnp.asarray(g), jnp.asarray(step)))
    logger.debug("Asymmetric impact refit status %s, EDM %.6g", fit.status, edm)
    return 0. <= edm < 1.e-5


def refit(fit, *, include=None, exclude=None, sigma=1., linear_warmstart=False):
    """Shift each constraint centre in units of its own prior standard error."""
    if not np.isfinite(sigma) or sigma <= 0.:
        raise ValueError("globalAsymImpactsSigma must be positive and finite")
    indices, labels, members = _sources(fit, include, exclude)
    cov = None
    if linear_warmstart:
        cov = fit.cov if fit.constraints or fit.cov_curv is None else fit.cov_curv
        if cov is None or (fit.cov_curv is None and not fit.constraints
                           and not getattr(fit, "external_cov_loaded", False)):
            raise ValueError("Linear warm start for global asymmetric impacts requires a covariance")
    widths = np.sqrt(fit.prefit_variance())
    nominal = fit.x.copy()
    logger.info("Computing global asymmetric impacts for %d sources", len(indices))
    impacts = np.full((len(indices), 2, fit.npar), np.nan)
    for k, i in enumerate(indices):
        if cov is not None:
            start = np.asarray(vk.global_impacts_x0(
                jnp.asarray(cov[:, i:i+1]), fit.cw[i:i+1]))[:, 0]
        else:
            start = np.zeros_like(nominal)
            start[i] = widths[i]
        for j, sign in enumerate((-1., 1.)):
            with fit._profile_state():
                fit.x0[i] += sign * sigma * widths[i]
                # A fixed source can move its penalty, never its fitted value.
                fit.x += np.where(fit.frozen_mask, 0., sign * sigma * start)
                try:
                    if not fit.constraints and _skip_postfit_distance(fit):
                        # Allow the bounded stationarity check on precision-limited
                        # stops. Neither the covariance nor the EDM is exported.
                        fit.minimize(mcstat_warm_start=False, no_hessian=True)
                    else:
                        fit.minimize(mcstat_warm_start=False, compute_postfit=False)
                    if not _converged(fit):
                        raise RuntimeError(f"unsuccessful fit (status={fit.status})")
                except Exception as exc:
                    logger.warning("Refit of %s at %+g sigma failed (%s), recording NaN",
                                   labels[k], sign * sigma, exc)
                    continue
                impacts[k, j] = fit.x - nominal
    grouped = np.empty((len(members), 2, fit.npar))
    for row, selected in enumerate(members.values()):
        values = impacts if len(selected) == len(indices) else impacts[selected]
        grouped[row] = _envelope(values)
    return (np.asarray([k.encode() for k in labels], dtype="S"), impacts,
            np.asarray([k.encode() for k in members], dtype="S"), grouped)
