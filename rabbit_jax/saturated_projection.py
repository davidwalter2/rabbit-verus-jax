"""Likelihood ratio tests for projected, independently scaled yields.

The parent model remains at its fitted point. The child inserts unit bin
scales between the parent's model parameters and the systematic parameters.
"""
from copy import copy
import logging

import jax
import jax.numpy as jnp
import numpy as np

from . import _verified_kernels as vk
from .diagnostics import saturated_snapshot_path
from .mcstat import mcstat_projection_test
from .param_models import CompositeParamModel, SaturatedProjectModel

logger = logging.getLogger(__name__)


def _indices(fit, output_indices):
    observed = {key: ch for key, ch in fit.indata.channel_info.items()
                if not ch.get("masked", False)}
    if not isinstance(output_indices, dict):
        if len(observed) != 1:
            raise ValueError("Supply a channel-index dictionary for a multi-channel projection")
        output_indices = {next(iter(observed)): output_indices}
    if not output_indices or set(output_indices).difference(observed):
        raise ValueError("Saturated projections need known, observed channels")
    ordered = {}
    for key, channel in observed.items():
        if key not in output_indices:
            continue
        ids = np.asarray(output_indices[key])
        count = channel["stop"] - channel["start"]
        if (ids.shape != (count,) or ids.dtype.kind not in "iu" or not ids.size
                or ids.min() < -1 or ids.max() >= count or ids.max() < 0):
            raise ValueError(f"Invalid projected bin indices in channel {key!r}")
        if np.unique(ids[ids >= 0]).size != int(ids.max()) + 1:
            raise ValueError(f"Empty projected bins in channel {key!r}")
        ordered[key] = ids
    return ordered


def _augment(parent, ids, mapping_tag, path, info):
    from .fitter import JaxFitter

    if parent.constraints:
        raise ValueError("Saturated projection tests do not support hard constraints")
    if getattr(parent, "unbinned_terms", None):
        raise ValueError("Saturated projection tests require binned data")
    model = SaturatedProjectModel(parent.indata, info, ids)
    composite = CompositeParamModel([parent.param_model, model])
    start, stop = parent.nparams, composite.nparams
    psi = np.arange(start, stop)
    keep = np.r_[0:start, stop:stop + parent.nsyst]
    if set(parent.parms.astype(str)) & set(model.params.astype(str)):
        raise ValueError("Duplicate parameter names after adding saturated scales")
    # A legacy callable expects precisely the parent's layout.
    reg = parent.regularizer
    fit = JaxFitter(
        parent.indata, composite, parent.options, do_blinding=parent.blinding.enabled,
        regularizer=(None if reg is None else lambda x: reg(x[keep])),
        regularizers=[copy(reg) for reg in parent.regularizers],
    )
    fit.snapshot_file = saturated_snapshot_path(path, mapping_tag)
    fit.set_nobs(parent.nobs_np.copy(), None if parent.varnobs_np is None
                 else parent.varnobs_np.copy())
    fit.tau = parent.tau
    if fit.bbstat.enabled:
        fit.bbstat.beta0 = jnp.array(parent.bbstat.beta0)
        fit.bbstat.beta = jnp.array(parent.bbstat.beta)
    if parent.blinding.enabled:
        # Do not draw a different offset when composing a blinded model.
        fit.blinding.values_poi_add = parent.blinding.values_poi_add.copy()
        fit.blinding.values_theta = parent.blinding.values_theta.copy()
        fit.blinding.arm(parent.blinding.armed)
    fit.x[keep] = parent.x
    fit.x[psi] = 1.
    fit.x0[keep] = parent.x0
    fit.frozen_mask[keep] = parent.frozen_mask
    fit.frozen_mask[psi] = False
    fit._has_frozen = bool(fit.frozen_mask.any())
    fit.frozen_params = list(parent.frozen_params)
    # Keep immutable observable anchors (e.g. SVD's prefit nexp0). Only
    # parameter indices must be recalculated after inserting the scales.
    if parent.regularizers and not parent._regularizers_armed:
        raise ValueError("Initialize regularizers on the parent before testing projections")
    for cloned in fit.regularizers:
        if getattr(cloned, "needs_observables", True):
            if hasattr(cloned, "set_layout"):
                cloned.set_layout(fit.parms)
        else:
            cloned.set_expectations(fit._to_physical_x(jnp.asarray(fit.x)), None,
                                    parms=fit.parms)
    fit._regularizers_armed = True
    if parent._mcstat_asimov_on:
        # Evaluate the new scales' centering terms at the actual generator,
        # even if a subsequent fit changed the nuisance coordinates.
        current = fit.x.copy()
        fit.x[keep] = np.asarray(parent._mcstat_asimov_x0_j)
        fit.set_mcstat_asimov(True)
        fit.x[:] = current
    fit._invalidate_lin_cache()
    return fit, psi


def _hessian(fit, scalar, *args):
    @jax.jit
    def block(x, directions, *a):
        _, hvp = jax.linearize(lambda y: jax.grad(scalar)(y, *a), x)
        return jax.vmap(hvp)(directions)
    return fit._assemble_hessian_chunked(block, jnp.asarray(fit.x, dtype=fit.dtype), args)


def _extra_variance(fit):
    """Score variance of the MC templates when BB is off."""
    _, rho = fit._mcstat_gof_bin_inputs()
    if fit.chisqFit:
        precision = 1. / fit._varnobs_j
    elif fit.covarianceFit:
        precision = jnp.diag(fit.data_cov_inv_j)
    else:
        yields = fit._expected_norm_jax(jnp.asarray(fit.x, dtype=fit.dtype)).sum(-1)
        precision = jnp.where(yields > 0., 1. / jnp.where(yields > 0., yields, 1.), 0.)

    def objective(x, mt, weights):
        n = fit._expected_norm_jax(x, mt).sum(-1)
        r = n - jax.lax.stop_gradient(n)
        return jnp.sum(vk.direct_gn_quadratic(r, 0., weights, 0., 0.))
    return _hessian(fit, objective, fit._model_tensors(), rho * precision)


def _null_curvature(fit):
    bread = fit.fisher_curvature() if fit.covMode == "fisher" else fit.loss_hess()
    meat = fit.mcstat_meat()
    if not fit.bbstat.enabled:
        meat = meat + _extra_variance(fit)
    return bread, meat


_FLAT_RTOL = 1.e-8


def _projection_check(fit, psi):
    """Require ordinary Fisher null directions to remain flat after debiasing."""
    lam = np.setdiff1d(np.flatnonzero(~fit.frozen_mask), psi)
    def schur(debiased):
        def data(x, *args):
            return fit._fisher_surrogate_jax(x, *args, debiased=debiased, projection=True)
        matrix = _hessian(fit, data, *fit._current_args())
        cross = matrix[np.ix_(psi, lam)]
        profile = matrix[np.ix_(psi, psi)] - cross @ np.linalg.solve(
            matrix[np.ix_(lam, lam)], cross.T)
        return .5 * (profile + profile.T)
    h, v = np.linalg.eigh(schur(False))
    null = v[:, np.abs(h) <= _FLAT_RTOL * np.max(np.abs(h))]
    if not null.shape[1]:
        return True
    a = schur(True)
    worst = np.max(np.abs(np.linalg.eigvalsh(null.T @ a @ null)))
    return bool(worst <= 1.e-6 * np.max(np.abs(np.linalg.eigvalsh(a))))


def _spectral_block(block):
    """Measure rank in comparable parameter units, including empty bins.

    A common normalization and free scales have a flat direction. A small
    residual score at the minimum can shift its eigenvalue to either side
    of zero by much more than floating-point roundoff. Scale out distinct
    parameter units so that a weak independent constraint is not discarded.
    """
    diagonal = np.abs(np.diag(block))
    units = np.sqrt(np.where(diagonal > 0., diagonal, 1.))
    matrix = .5 * (block + block.T) / units[:, None] / units[None, :]
    eig, vectors = np.linalg.eigh(matrix)
    cutoff = _FLAT_RTOL * np.max(np.abs(eig))
    return eig, vectors, cutoff, units


def _cycle_width(n, saved=0):
    """Fit the new basis, next vector and saved vectors in 16 MiB."""
    return min(n, 256, (16 << 20) // (n * 8) - 1 - saved)


def _retry_scaled_cg(operator, residual, gradient, *, converged, spare=0):
    """Retry the same equation within fixed work and memory limits.

    For independent signs z with equal probabilities, the mean square of
    (B z)[i] is the squared norm of row i. Use this to equilibrate
    B = S H S symmetrically without storing any rows of H. The scale
    affects the search directions and adds a second residual check.
    Compute the distance in the original coordinates.
    """
    from scipy.sparse.linalg import LinearOperator, cg

    # A local fixed sequence keeps this independent of toy generation.
    rng = np.random.default_rng(0)
    scale = np.ones_like(residual)
    rounds, samples = 3, 16
    coupled = False
    for _round in range(rounds):
        norms = np.zeros_like(scale)
        for sample in range(samples):
            signs = rng.choice((-1., 1.), size=scale.size)
            # Leave the caller's floating-point policy in effect while
            # evaluating the model, just as in the original CG solve.
            product = operator @ (scale * signs)
            # For a diagonal Hessian the signed products are identical.
            # A large difference indicates coupling. Reuse two unscaled
            # probes to select a solver, never to accept a point.
            if _round == 0 and sample == 0:
                first = signs * product
            elif _round == 0 and sample == 1:
                second = signs * product
                peak = max(np.max(np.abs(first)), np.max(np.abs(second)))
                if peak > 0.:
                    a, b = first / peak, second / peak
                    coupled = np.linalg.norm(a-b) > .5 * max(np.linalg.norm(a), np.linalg.norm(b))
            with np.errstate(over="raise", invalid="raise"):
                np.hypot(norms, scale * product, out=norms)
        # A zero row may reflect an unconstrained, inactive nuisance.
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scale /= np.sqrt(np.where(norms > 0., norms, 1.))
    with np.errstate(over="raise", invalid="raise"):
        diagonal = scale * scale
    if not np.all(np.isfinite(diagonal) & (diagonal > 0.)):
        raise np.linalg.LinAlgError("Invalid preconditioner")
    # Diagonal preconditioning can turn a few well-measured directions
    # with unit priors into a much harder system. A converged first step
    # which passes both actual residual checks needs no correction.
    if converged and _scaled_residual_ok(scale, gradient, residual):
        return None, 0, scale
    # At the iteration cap keep the full-score CG tolerance. When the first
    # solve converged but left an unresolved weak direction, target the
    # remaining score so CG does not immediately accept a zero correction.
    tolerance = 1.e-7 * np.linalg.norm(residual if converged else gradient)
    start = None
    limit = 1024
    width = _cycle_width(len(scale))
    if converged:
        width = min(width, spare - 2)
    # After a timeout, preserve all of the diagonal retry on widely
    # varying scales (geometric standard deviation above eight).
    if coupled and width >= 80 and (converged or np.std(np.log2(scale)) <= 3.):
        # A strong low-rank update to unit priors has few distinct
        # eigenvalues. Diagonal scaling can spread the repeated one.
        # Try one orthogonalized cycle in the original coordinates.
        # Reserve the basis products plus initial and final residuals.
        from scipy.sparse.linalg import gmres

        # On a weak component, translate the scaled residual limit
        # into original units using ||S d|| <= max(S) ||d||.
        # Always verify both true residuals after the correction.
        reduction = .02 * np.linalg.norm(residual)
        target = min(5.e-9 * np.linalg.norm(gradient), reduction)
        if converged:
            target = min(target, 1.e-6 * np.linalg.norm((scale / scale.max()) * gradient))
        delta, failed = gmres(operator, residual, restart=width, maxiter=1,
                              rtol=1.e-7, atol=target)
        if failed not in (0, 1) or not np.isfinite(delta).all():
            return delta, failed, scale
        # Starting from zero costs at most width + 1 products inside
        # GMRES, leaving the second residual product for this check.
        error = residual - operator @ delta
        raw = np.linalg.norm(error)
        if not np.isfinite(raw):
            raise np.linalg.LinAlgError("Invalid GMRES residual")
        scaled = _scaled_residual_ok(scale, gradient, error)
        if failed == 0:
            # A small raw residual can still leave a weak component.
            # In that case try CG from zero. A failure of the raw
            # check still goes directly to the caller for rejection.
            if scaled or raw > 1.e-6 * np.linalg.norm(gradient):
                return delta, 0, scale
        elif not converged and scaled and raw < reduction:
            # Continue a finite, useful partial correction with CG
            # at exactly the original tolerance. Verify the combined
            # step in the caller regardless of the CG iteration count.
            start = delta
            residual = error
        # When the first CG solve converged, spend only its unused
        # products so a stalled cycle cannot shorten either retry.
        if not converged:
            limit -= width + 2

    # When the first solve converged, try a short scaled correction
    # first. This is effective on weak, nearly independent parameters.
    # On a stall, solve the same residual from zero without changing
    # the clustered spectrum of models with unit priors.
    budget = 256 if converged else limit
    preconditioner = LinearOperator(operator.shape, matvec=lambda p: diagonal * p,
                                    dtype=np.float64)
    delta, failed = cg(operator, residual, M=preconditioner, maxiter=budget,
                       atol=tolerance, rtol=0.)
    if converged and failed == budget and np.isfinite(delta).all():
        delta, failed = cg(operator, residual, maxiter=limit - budget, atol=tolerance, rtol=0.)
    return (delta if start is None else start + delta), failed, scale


def _scaled_residual_ok(scale, gradient, residual):
    """Check the same relative tolerance on the equilibrated equation."""
    with np.errstate(over="raise", invalid="raise"):
        norm = np.linalg.norm(scale * gradient)
        return np.isfinite(norm) and np.linalg.norm(scale * residual) <= 1.e-6 * norm


_PRIOR_PROBES = 72
_MAX_PRIOR_SIZE = 8192
_BASE_SCREENS = 11 + 32 + 1
_PRIOR_SCREEN = 2 * _PRIOR_PROBES + 64 + 1
_EXTRA_DIRECTIONS = 8
# Two full residual cycles, including independent products.
_RESIDUAL_EXTENSION = 2 * (256 + 3)


def _prior_scale(product, n, scale):
    """Estimate diagonal prior units when the measured part has low rank.

    For H = D + U C U.T and probes X supported on one half of the
    parameters, the other half of H X sees only the update. Combinations
    nulling that response also remove the update on the probed half
    when both halves span the measured directions. Use this only as a
    scaling heuristic for an independently verified curvature search.
    """
    rng = np.random.default_rng(2)
    perm = rng.permutation(n)
    estimate = np.empty(n)
    noise = np.empty(n)
    probe = np.zeros(n)
    for order, k in ((perm, n // 2), (perm[::-1], n - n // 2)):
        active = order[:k]
        x = rng.choice((-1., 1.), size=(k, _PRIOR_PROBES))
        y = np.empty((n, _PRIOR_PROBES))
        probe.fill(0.)
        for j in range(_PRIOR_PROBES):
            probe[active] = scale[active] * x[:, j]
            y[:, j] = product(probe)[order]
            # Stop early once at least eight near-null combinations
            # are available. Work with a small triangular factor.
            width = j + 1
            if width % 24:
                continue
            cross = y[k:, :width]
            peak = np.max(np.abs(cross), axis=1)
            cross = cross / np.where(peak > 0., peak, 1.)[:, None]
            _, sv, vh = np.linalg.svd(np.linalg.qr(cross, mode="r"), full_matrices=False)
            if not sv[0]:
                return None
            if sv[-8] <= 1.e-10 * sv[0]:
                break
        else:
            return None
        # Fit the response to the unscaled signs. The measured
        # coefficient includes the initial multiplier on each probe.
        weights = vh[-8:].T
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            a, b = x[:, :width] @ weights, y[:k, :width] @ weights
            denom = np.sum(a*a, axis=1)
            if not np.all(denom > 0.):
                return None
            estimate[active] = np.sum(a*b, axis=1) / denom
            # A measured parameter without a prior can have a large
            # response before projection. Do not invert cancellation
            # noise left by the small null-space combination.
            noise[active] = 64.*np.finfo(float).eps * np.max(np.abs(y[:k, :width]), axis=1)
    if not np.isfinite(estimate).all():
        return None
    # Keep the initial probe units for unresolved priors, including
    # a parameter with no response at all.
    units = scale.copy()
    present = np.abs(estimate) > noise
    units[present] = np.sqrt(scale[present]) / np.sqrt(np.abs(estimate[present]))
    measured_free = np.count_nonzero(~present & (noise > 0.))
    return units, measured_free


def _negative_ritz(product, rng, n, scale, steps, confirm=None):
    """Find a negative Ritz value and confirm it in the fit coordinates."""
    q = rng.normal(size=n)
    q /= np.linalg.norm(q)
    basis = np.empty((steps, n))
    images = np.empty_like(basis)
    for i in range(len(basis)):
        basis[i] = q
        images[i] = scale * product(scale * q)
        # Reorthogonalize twice to retain a weak direction when strong
        # directions have widely different curvature.
        rows = basis[:i+1]
        q = images[i].copy()
        for _ in range(2):
            q -= (rows @ q) @ rows
        length = np.linalg.norm(q)
        if not np.isfinite(length):
            raise np.linalg.LinAlgError("Non-finite Krylov vector")
        if length <= 1.e-12 * np.linalg.norm(images[i]):
            break
        q /= length
    small = rows @ images[:i+1].T
    negative, peak = _check_ritz(product, scale, [rows], small, confirm)
    # A small final product after a large one suggests a few measured
    # directions over a much weaker background. Only a heuristic for
    # deciding whether to spend more products on a new scaling.
    weak_tail = np.linalg.norm(images[i]) < peak / steps
    return negative, len(rows), weak_tail


def _long_common_ritz(product, rng, n, scale, steps, confirm):
    """Use both work arrays for basis vectors on a longer scalar search."""
    q = rng.normal(size=n)
    q /= np.linalg.norm(q)
    small = np.empty((steps, steps))
    panels = []
    for i in range(steps):
        slot = i % _PRIOR_PROBES
        if slot == 0:
            panels.append(np.empty((min(steps-i, _PRIOR_PROBES), n)))
        panels[-1][slot] = q
        blocks = panels[:-1] + [panels[-1][:slot+1]]
        q = scale * product(scale * q)
        norm = np.linalg.norm(q)
        # Record the symmetric projection as we go. No need to keep
        # all the images. Use both passes to build the next direction.
        for iteration in range(2):
            weights = [rows @ q for rows in blocks]
            if not iteration:
                small[:i+1, i] = np.concatenate(weights)
                small[i, :i] = small[:i, i]
            for rows, w in zip(blocks, weights):
                q -= w @ rows
        length = np.linalg.norm(q)
        if not np.isfinite(length) or not np.isfinite(norm):
            raise np.linalg.LinAlgError("Non-finite Krylov vector")
        if length <= 1.e-12 * norm:
            break
        q /= length
    return _check_ritz(product, scale, blocks, small[:i+1, :i+1], confirm)[0]


def _check_ritz(product, scale, blocks, small, confirm):
    """Confirm a projected mode against the original Hessian and loss."""
    eig, vectors = np.linalg.eigh(.5 * small + .5 * small.T)
    if not np.isfinite(eig).all():
        raise np.linalg.LinAlgError("Non-finite projected spectrum")
    peak = np.max(np.abs(eig))
    # A measured direction can exceed a prior curvature by many
    # orders of magnitude. Screen above a roundoff floor, then check
    # cancellation in the individual terms of the true Rayleigh sum.
    cutoff = 8. * np.finfo(float).eps * peak
    if eig[0] >= -cutoff:
        return False, peak
    direction = vectors[:len(blocks[0]), 0] @ blocks[0]
    if len(blocks) == 2:
        direction += vectors[len(blocks[0]):, 0] @ blocks[1]
    direction *= scale
    image = product(direction)
    curvature = direction @ image
    if not np.isfinite(curvature):
        raise np.linalg.LinAlgError("Non-finite curvature")
    # Keep all previous rejections. For smaller modes require a
    # negative sum large relative to its absolute terms, too.
    magnitude = np.abs(direction) @ np.abs(image)
    if not np.isfinite(magnitude):
        raise np.linalg.LinAlgError("Non-finite curvature scale")
    tolerance = max(cutoff, _FLAT_RTOL * min(peak, magnitude))
    negative = curvature < -tolerance
    if negative and confirm is not None and max(eig[0], curvature) >= -_FLAT_RTOL * peak:
        # A residual score on a curved set of equivalent normalizations
        # can lift a flat direction just below zero. Resolve these weak
        # modes against the objective before calling them saddles.
        negative = confirm(direction, curvature)
    return negative, peak


def _negative_curvature(product, n, scale, remaining, confirm=None):
    """Screen for saddles independently of the score, within the HVP budget.

    Row scaling resolves weak individual coordinates but can spread a
    repeated eigenvalue from unit priors over the whole spectrum. In
    that case a second Krylov search in the original coordinates can
    separate the few measured modes. Unequal parameter units can also
    hide that structure. None of the searches certifies definiteness.
    """
    rng = np.random.default_rng(1)
    if scale is None:
        # Two sign products give the exact relative scales on a diagonal
        # problem and a cheap estimate for coupled rows.
        a, b = (product(rng.choice((-1., 1.), size=n)) for _ in range(2))
        norms = np.maximum(np.abs(a), np.abs(b))
        scale = 1. / np.sqrt(np.where(norms > 0., norms, 1.))
    negative, used, _ = _negative_ritz(product, rng, n, scale, 8, confirm)
    # Keep the original screen near the work limit. Its two scaling
    # probes, eight directions and confirmation cost at most 11 HVPs.
    # An early invariant subspace already captured the sampled spectrum.
    if negative or used < 8 or remaining < _BASE_SCREENS:
        return negative
    # One common factor preserves eigenvalue multiplicities and keeps
    # the product scales bounded even for very large curvatures.
    negative, used, weak = _negative_ritz(product, rng, n, scale.min(), 32, confirm)
    # The prior search is optional. Only start it with room for both
    # half-probes and the full independent confirmation. Cap storage
    # for the response matrix and Ritz basis at 4.5 MiB each.
    required = _BASE_SCREENS + _PRIOR_SCREEN
    if negative or used < 32 or remaining < required or n > _MAX_PRIOR_SIZE:
        return negative
    probes = 0

    def sample(v):
        nonlocal probes
        probes += 1
        return product(v)

    result = _prior_scale(sample, n, scale) if weak else None
    if result is None:
        # The 32 common-scale directions may not resolve more than a
        # few dozen measured modes. When the prior units are unavailable,
        # try a longer common-scale search within the unused allowance.
        # Protect the full final residual cycle, including its check.
        cap = _PRIOR_SCREEN + _EXTRA_DIRECTIONS
        if remaining < _BASE_SCREENS + cap + _RESIDUAL_EXTENSION // 2:
            return False
        directions = min(2 * _PRIOR_PROBES, cap - probes - 1)
        return _long_common_ritz(product, rng, n, scale.min(), directions, confirm)
    units, measured_free = result
    # A missing diagonal prior can split off another eigenvalue
    # from the repeated unit curvature. Allow one extra direction
    # for each such row within the remaining work and memory limits.
    extra = min(measured_free, _EXTRA_DIRECTIONS, remaining - required)
    return _negative_ritz(product, rng, n, units, 64 + extra, confirm)[0]


def _residual_distance_ok(operator, gradient, step, residual, edm, remaining, threshold,
                          *, projected_product=None, extend=None, spare=None):
    """Look for a larger quadratic decrease along a weak combination.

    For r = g - Hs the decrease at s + a*d, maximized over a, is
    (s @ (g + r) + (r @ d)**2 / (d @ H @ d)) / 2. This lower bound on
    the optimum uses any direction with positive curvature. Even a
    truncated CG search can disprove stationarity. Never substitute its
    approximate solution into the original EDM or residual checks.
    """
    from scipy.sparse.linalg import LinearOperator, cg, gmres

    # Leave 44 products for the first two screens and one for checking
    # the direction. Skip negligible residuals, weighting by how close
    # the inferred distance is to the limit. This is a screening rule,
    # not a bound on the conditioning of an unseen direction.
    budget = min(1024, remaining - _BASE_SCREENS - 1)
    if budget <= 0:
        return True
    score = np.linalg.norm(gradient)
    weight = np.sqrt(edm / threshold)
    residual_norm = np.linalg.norm(residual)
    size = residual_norm * weight
    if not np.isfinite(score) or not np.isfinite(size):
        return False
    resolution = np.finfo(float).eps**(2./3.)
    floor = resolution * score
    if size <= floor:
        return True

    # Target the same absolute floor that triggered the search. A
    # relative tolerance on r alone can hide a weak score a second
    # time behind an intermediate mode. Check the resulting direction
    # with an independent HVP even if the search hit its budget.
    # Near the trigger, rounding floor/weight back into score units
    # must not let CG accept a zero direction without iterating.
    tolerance = min(floor / weight, .5 * residual_norm)
    # A few large eigenvalues can keep recurring in CG before it
    # reaches a very weak combination. Orthogonalize when space and
    # remaining products permit. Each cycle reserves two residual
    # products and one independent curvature check.
    initial = current = .5 * (step @ (gradient + residual))
    width = min(_cycle_width(len(step)), budget - 2)

    # GMRES can return a partial direction before using its full
    # restart width. Count actual products so the unused work can
    # resolve other weak combinations. Always reserve the independent
    # product, even if GMRES reports convergence.
    def counted(v):
        nonlocal budget
        if budget <= 0:
            raise np.linalg.LinAlgError("Residual search product limit reached")
        budget -= 1
        response = operator @ v
        if final_cycle:
            # Deflate previously measured directions inside the last
            # Krylov search. For H-conjugate p this is H applied to the
            # projected vector. Only use this to choose a direction.
            # Every gain uses a fresh product with the original Hessian.
            for _, hp, cost in previous:
                response = response - hp * ((hp @ v) / cost)
        return response

    if width >= 80:
        search = LinearOperator((len(step), len(step)), matvec=counted, dtype=np.float64)
    previous = []
    pair = None
    extended = final_cycle = False
    cycles = 12
    for attempt in range(cycles):
        if pair is not None:
            # Test the exact contrast directly on the updated residual.
            # Projecting it could mix the measured modes back in.
            direction = pair
        else:
            if width >= 80:
                tolerance = min(tolerance, 1.e-6 * residual_norm)
                direction, info = gmres(search, residual, restart=width, maxiter=1,
                                        atol=tolerance, rtol=0.)
            else:
                direction, info = cg(operator, residual, maxiter=budget, atol=tolerance, rtol=0.)
            peak = np.max(np.abs(direction))
            if info < 0 or not 0. < peak < np.inf:
                return False
            direction = direction / peak
            # A partial solve can point back along a mode already tested.
            # Subtract its H-projection using stored products. The line
            # gain below uses a fresh product on the resulting direction
            # and does not assume exact conjugacy.
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for p, hp, cost in previous:
                    direction = direction - p * ((hp @ direction) / cost)
        # CG and GMRES still use the strict curvature guard. A new
        # projected direction can fall in the null space, so inspect
        # its fresh, budgeted product here before testing the sign.
        if previous and projected_product is not None:
            image = projected_product(direction)
        else:
            image = operator @ direction
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            curvature = direction @ image
            force = direction @ residual
            if previous:
                # After the first line minimum, subtracting measured
                # components can leave just a null direction (e.g. two
                # identical rates). Dividing by a dot product at its
                # roundoff floor can turn tiny score noise into a large
                # spurious gain. Require both tests before stopping.
                size = np.hypot.reduce(direction)
                response = np.hypot.reduce(image)
                if not (0. < size < np.inf and np.isfinite(response) and np.isfinite(force)):
                    return False
                if (abs(curvature) / size <= resolution * response
                        and abs(force) / size * weight <= floor):
                    break
            if not 0. < curvature < np.inf:
                return False
            gain = force / np.sqrt(curvature)
            current += .5 * gain * gain
            if not 0. <= current < threshold:
                return False
            if pair is not None or final_cycle or info == 0 or width < 80 or attempt + 1 == cycles:
                break
            # Charge the independent product. After two partial cycles
            # leave room for a further pair if both can use at least
            # 80 directions. The saved directions and their images
            # share the 16 MiB basis allowance with GMRES.
            budget -= 1
            previous.append((direction, image, curvature))
            width = min(width, budget - 2, _cycle_width(len(step), 2 * len(previous)))
            pair_width = (budget + 1) // 2 - 3
            if attempt == 1 and pair_width >= 80:
                width = min(width, pair_width)
            if width < 80:
                # A trace of a measured combination in a partial direction
                # can hide the gain along a difference of two rates. If two
                # entries dominate, spend one unused product on the exact
                # signed pair. A zero balance still leaves the one
                # independent product reserved before entering the loop.
                mask = np.abs(direction) >= .5 * np.max(np.abs(direction))
                if budget >= 0 and np.count_nonzero(mask) == 2:
                    pair = np.where(mask, np.sign(direction), 0.)
                elif ((extend is None and not (extended and spare is not None))
                      or len(previous) < 3
                      or current - initial <= 1.e-6 * threshold):
                    break
            residual = residual - (force / curvature) * image
            residual_norm = np.linalg.norm(residual)
            if not np.isfinite(residual_norm):
                return False
            if residual_norm <= tolerance:
                break
            if width < 80 and pair is None:
                # A shortened cycle can fit too few measured directions
                # to reach a second weak combination. Keep every previous
                # line gain and try larger cycles once if the score would
                # still trigger the search. Keep the same memory limit.
                width = _cycle_width(len(step), 2 * len(previous))
                if width < 80 or residual_norm * weight <= floor:
                    break
                if extend is not None:
                    budget = extend() - 1
                    extended = True
                    extend = None
                else:
                    # Run all curvature screens first. Only spend what
                    # they leave, including the independent product.
                    budget = spare() - 1
                    width = min(width, budget - 2)
                    if width < 80:
                        break
                    final_cycle = True
    return True


def _stationary(fit, block, spectral=None):
    """Check a precision-limited optimizer stop without publishing a covariance.

    Reuse the optimizer curvature when available. Otherwise check small
    active blocks directly and use bounded CG for larger models. A flat
    direction is acceptable only if it also carries no score.
    """
    result = fit.minimizer_result
    if result is None or not np.isfinite(getattr(result, "fun", np.nan)):
        return False
    active = np.flatnonzero(~fit.frozen_mask)
    value, gradient = fit.loss_val_grad()
    gradient = gradient[active]
    if not np.isfinite(gradient).all():
        return False
    if not active.size:
        return True
    if block is None:
        block = getattr(result, "hess", None)
    # A complete floating block tests flat and negative directions missed
    # by CG. Bound it to 8 MiB (1024 doubles per dimension), independently
    # of the number of frozen parameters. Larger solves stay matrix-free.
    budget = 512
    if block is None and active.size <= 1024:
        assemble = getattr(fit, "_stationarity_block", None)
        # Reuse the compiled single product on small fits. Compiling a
        # new batched function can take longer than the whole check.
        if assemble is not None and active.size >= 256:
            block = assemble(active)
        if block is None:
            block = np.empty((active.size, active.size))
            direction = np.zeros(fit.npar)
            for j, idx in enumerate(active):
                direction[idx] = 1.
                block[:, j] = fit.loss_hessp(direction)[active]
                direction[idx] = 0.
    if block is None:
        from scipy.sparse.linalg import LinearOperator, cg

        # Keep the total work bound including the independent check.
        remaining_products = budget + 1 + 48 + 1024 + 1

        def multiply(v):
            nonlocal remaining_products
            if not remaining_products:
                raise np.linalg.LinAlgError("Stationarity product limit reached")
            remaining_products -= 1
            if not np.isfinite(v).all():
                raise np.linalg.LinAlgError("Non-finite Hessian direction")
            direction = np.zeros(fit.npar)
            direction[active] = v
            product = fit.loss_hessp(direction)[active]
            if not np.isfinite(product).all():
                raise np.linalg.LinAlgError("Non-finite Hessian product")
            return product

        def apply(v):
            product = multiply(v)
            curvature = v @ product
            if not np.isfinite(curvature) or (v.any() and curvature <= 0.):
                raise np.linalg.LinAlgError("Invalid curvature along a CG direction")
            return product

        operator = LinearOperator((len(active), len(active)), matvec=apply, dtype=np.float64)
        # Use a bounded number of products even on production-sized models.
        # Check the actual residual as the CG recurrence can lose precision.
        try:
            step, failed = cg(operator, gradient, maxiter=budget, atol=0., rtol=1.e-7)
            small = False
            status = failed
            scale = delta = None
            if failed in (0, budget) and np.isfinite(step).all():
                residual = gradient - apply(step)
                norm, remaining = np.linalg.norm(gradient), np.linalg.norm(residual)
                small = remaining <= 1.e-6 * norm
                # A tiny score in a weakly measured coordinate can carry
                # substantial EDM. If half of any nonzero component is
                # unresolved despite norm convergence, retry once.
                weak = (gradient != 0.) & (np.abs(residual) >= .5 * np.abs(gradient))
                if failed or (small and np.any(weak)):
                    logger.info("Checking scaled stationarity residual (CG status %s).", failed)
                    delta, failed, scale = _retry_scaled_cg(
                        operator, residual, gradient, converged=(failed == 0),
                        spare=remaining_products - (48 + 1024 + 1))
                    if delta is not None:
                        step = step + delta
                        status = f"{status} then {failed}"
            if failed:
                logger.warning("Matrix-free stationarity check failed (CG status %s). "
                               "If a dense Hessian fits in memory, try SciPy without preconditioning "
                               "(RABBIT_SCIPY_TRUST_EXACT=1 and --minimizerMethod trust-exact). "
                               "If already using that configuration, inspect the optimizer stop "
                               "and parameter scales before retrying.",
                               status)
                return False
            if not np.isfinite(step).all():
                logger.warning("Matrix-free stationarity check returned a non-finite step.")
                return False
            if delta is not None:
                residual = gradient - apply(step)
                # A correction must satisfy both the original equation
                # and the same relative residual in equilibrated units.
                small = (np.linalg.norm(residual) <= 1.e-6 * norm and
                         _scaled_residual_ok(scale, gradient, residual))
            if not small:
                logger.warning("Matrix-free stationarity check failed the residual test.")
                return False
        except (np.linalg.LinAlgError, FloatingPointError):
            logger.warning("Matrix-free stationarity check found invalid curvature.")
            return False
    else:
        block = np.asarray(block)
        if block.shape != (len(active), len(active)) or not np.isfinite(block).all():
            return False
        eig, vectors, cutoff, units = _spectral_block(block) if spectral is None else spectral
        if eig[0] < -cutoff:
            return False
        pos = eig > cutoff
        score = vectors.T @ (gradient / units)
        eps = len(eig) * np.finfo(float).eps
        if np.linalg.norm(score[~pos]) > np.sqrt(eps * max(1., np.max(np.abs(eig)))):
            return False
        gradient = score[pos]
        step = gradient / eig[pos]
    edm = float(vk.edm_dot_half(jnp.asarray(gradient), jnp.asarray(step)))
    threshold = 1.e-5
    if not 0. <= edm < threshold:
        return False
    if block is None:
        try:
            def extend_residual():
                nonlocal remaining_products
                remaining_products = max(remaining_products, _BASE_SCREENS + _RESIDUAL_EXTENSION)
                return _RESIDUAL_EXTENSION

            def downhill(direction, curvature):
                # A quadratic along this direction would fall by at least
                # threshold on one side. Keep frozen coordinates untouched.
                # With access only to products keep the curvature rejection.
                if not hasattr(fit, "loss_val") or not np.isfinite(value):
                    return True
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    offset = direction * (np.sqrt(2. * threshold) / np.sqrt(-curvature))
                for change in (offset, -offset):
                    trial = fit.x.copy()
                    trial[active] += change
                    if not np.isfinite(trial).all():
                        continue
                    loss = fit.loss_val(trial)
                    if np.isfinite(loss) and value - loss >= .5 * threshold:
                        return True
                return False

            negative = None

            def screen(reclaim=True):
                # Do not take the cost of the optional prior screen
                # from the residual search. Use unspent products first,
                # up to 217 extra. Return any unused allowance once.
                nonlocal remaining_products, negative
                if len(active) <= _MAX_PRIOR_SIZE and remaining_products >= _BASE_SCREENS:
                    extra = _PRIOR_SCREEN + _EXTRA_DIRECTIONS
                    if reclaim:
                        remaining_products += extra
                    else:
                        remaining_products = max(remaining_products, _BASE_SCREENS + extra)
                negative = _negative_curvature(multiply, len(active), scale, remaining_products, downhill)
                return 0 if negative else remaining_products

            if not _residual_distance_ok(operator, gradient, step, residual, edm,
                                         remaining_products, threshold, projected_product=multiply,
                                         extend=extend_residual, spare=screen):
                logger.warning("Matrix-free residual search failed the distance test.")
                return False

            if negative is None:
                screen(reclaim=False)
            if negative:
                logger.warning("Matrix-free stationarity check found negative curvature.")
                return False
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            logger.warning("Matrix-free curvature check failed (%s).", exc)
            return False
    return True


def run(parent, output_indices, n_groups=None, *, mapping_tag="projected",
        parent_snapshot_path=None, channel_info=None, no_hessian=False):
    """Fit a nested alternative and return the likelihood ratio and diagnostics."""
    from .fitter import CurvatureError

    if parent.mcStatDebias == "continuousM":
        raise ValueError("Free projected bin scales can make the continuousM objective unbounded")
    ids = _indices(parent, output_indices)
    if n_groups is not None and n_groups != sum(int(a.max()) + 1 for a in ids.values()):
        raise ValueError("n_groups does not match the projected channels")
    if parent.mcstat_debias_active and no_hessian:
        raise ValueError("MC-stat saturated tests require a Hessian")
    fit, psi = _augment(parent, ids, mapping_tag, parent_snapshot_path,
                        channel_info if channel_info is not None else parent.indata.channel_info)
    main, warm = parent.reduced_nll(), fit.reduced_nll()
    if not np.isfinite(warm) or not np.isclose(warm, main, rtol=1.e-10, atol=1.e-8):
        raise ValueError("Saturated fit at unit bin scales does not reproduce the parent likelihood")
    result = dict(fitter=fit, nll_main=main, nll_warm=warm, nll_sat=np.nan,
                  deviance=np.nan, ndf=len(psi), snapshot_path=fit.snapshot_file,
                  ran_blinded=fit.blinding.armed, covariance=None, edm=None)
    if fit.mcstat_debias_active:
        result["mcstat_pvalue"] = np.nan
        try:
            if not _projection_check(fit, psi):
                logger.warning("Skipping %s, debiasing lifts an unidentifiable scale", mapping_tag)
                return result
            bread, meat = _null_curvature(fit)
        except np.linalg.LinAlgError as exc:
            logger.warning("Skipping singular projected null for %s (%s)", mapping_tag, exc)
            return result
    fit.minimize(mcstat_warm_start=False, compute_postfit=False)
    minimum = fit.reduced_nll()
    if not np.isfinite(minimum) or minimum > main + 1.e-8:
        logger.warning("Skipping %s, saturated minimization failed to improve the parent", mapping_tag)
        return result
    optimizer_status = fit.status
    block = spectral = None
    if not no_hessian:
        try:
            edm, cov = fit._compute_cov_and_edm()
            block = fit.bread
            if fit._has_frozen:
                active = np.flatnonzero(~fit.frozen_mask)
                block = block[np.ix_(active, active)]
            # Avoid a second decomposition on well-conditioned fits.
            cond = np.linalg.norm(block, 1) * np.linalg.norm(fit.cov_curv, 1)
            if np.isfinite(cond) and cond * _FLAT_RTOL < 1.:
                result["edm"], result["covariance"] = edm, cov
            else:
                spectral = _spectral_block(block)
                eig, _, cutoff, _ = spectral
                if eig[0] > cutoff and np.isfinite(cond):
                    result["edm"], result["covariance"] = edm, cov
        except CurvatureError as exc:
            block = exc.failed_block
            if block is None or not np.isfinite(block).all():
                logger.warning("Invalid projected curvature for %s (%s)", mapping_tag, exc)
                return result
            spectral = _spectral_block(block)
            eig, _, cutoff, _ = spectral
            if abs(eig[0]) > cutoff:
                logger.warning("Indefinite projected curvature for %s", mapping_tag)
                return result
        if result["edm"] is None:
            fit.status = optimizer_status
            fit.cov = fit.cov_curv = None
            fit.edmval = np.nan
            logger.warning("Covariance numerically singular for %s", mapping_tag)
    if no_hessian:
        converged = optimizer_status == 0 or _stationary(fit, None)
    elif result["edm"] is None:
        converged = _stationary(fit, block, spectral)
    else:
        converged = 0. <= result["edm"] < 1.e-5
    if not converged:
        logger.warning("Skipping %s, saturated optimizer has not converged", mapping_tag)
        return result
    dq = float(vk.profile_q_stat(main, minimum, 1.))
    result.update(deviance=dq, nll_sat=minimum)
    if fit.mcstat_debias_active:
        try:
            p, _ = mcstat_projection_test(
                dq, psi, bread, meat, floating_indices=np.flatnonzero(~fit.frozen_mask))
            result["mcstat_pvalue"] = float(p)
        except np.linalg.LinAlgError as exc:
            logger.warning("MC-stat reference unavailable for %s (%s)", mapping_tag, exc)
    return result
