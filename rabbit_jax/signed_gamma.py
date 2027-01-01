"""Profile full gamma auxiliary measurements when some process yields are signed.

Only used for a Poisson data term. A masked process contributes its fixed
rate but has zero response to the scalar multiplier. The other processes
share one Poisson multiplier q = y / R - 1, where R is the profiled rate.
At an interior solution beta_i = beta0_i / (1 - n_i q / k_i).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import _verified_kernels as vk


def _divide(x, y):
    return vk.bb_gamma_pole_ratio(x, y, 0.)


@jax.custom_jvp
def _coordinates(w, t, top, d, y, endpoint):
    """Return s = abs(q) and v = 1 - top*s, retaining both near a pole.

    Choose direction d toward the root of the increasing score equation.
    Include the data as a term with weight -d*y and pole coefficient -d.
    With top = max(0, max(t)), set s=r/(1+top*r). Each term of the
    transformed equation is w*(1+top*r)/(1+(top-t)*r). Its derivative
    w*t/(1+(top-t)*r)^2 is nonnegative and nonincreasing. Thus Newton
    from r=0 approaches the unique interior solution from below.
    """
    weights = jnp.concatenate((w, -d*y), axis=1)
    slopes = jnp.concatenate((t, -d), axis=1)
    gaps = top - slopes
    weights = jnp.where(endpoint, 0., weights)

    def step(state):
        it, r, _ = state
        inv = vk.bb_signed_inv(gaps, r)
        parts = weights * inv
        total = parts.sum(axis=1, keepdims=True)
        deriv = (parts * (slopes*inv)).sum(axis=1, keepdims=True)
        more = jnp.abs(total) > 1.e-15 * jnp.abs(parts).sum(axis=1, keepdims=True)
        r = jnp.where(more, vk.bb_signed_newton(r, total, top, deriv), r)
        return it + 1, r, jnp.any(more)

    def cond(state):
        it, _, more = state
        return (it < 192) & more

    _, r, _ = jax.lax.while_loop(cond, step, (0, jnp.zeros_like(y), jnp.asarray(True)))
    # A stalled solve must not leave a plausible finite profile. Compare
    # against the sum of absolute terms, including when the data are zero.
    parts = weights * vk.bb_signed_inv(gaps, r)
    scale = jnp.abs(parts).sum(axis=1, keepdims=True)
    converged = jnp.abs(parts.sum(axis=1, keepdims=True)) <= 1.e-12 * scale
    valid = converged & jnp.isfinite(scale) & jnp.isfinite(r) & jnp.isfinite(top*r)
    r = jnp.where(valid, r, jnp.nan)
    v = vk.bb_signed_inv(top, r)
    return jnp.where(endpoint, _divide(1., top), r*v), jnp.where(endpoint, 0., v)


@_coordinates.defjvp
def _coordinate_jvp(primals, tangents):
    w, t, top, d, y, endpoint = primals
    dw, dt, dtop, _, dy, _ = tangents
    s, v = _coordinates(*primals)
    gap = top - t
    den = vk.bb_signed_den(v, s, gap)
    scale = vk.bb_signed_den(v, s, top + d)
    # Differentiate (1+d*s) sum(w/den) = d*y. This form also gives
    # the right derivative at the data pole where y=0 and 1+d*s=0.
    rate = d*_divide(w, den).sum(axis=1, keepdims=True)
    k = _divide(_divide(w, den), den)
    slope = rate + scale*(k*t).sum(axis=1, keepdims=True)
    shift = d*dy - scale*_divide(dw, den).sum(axis=1, keepdims=True)
    ds = vk.bb_signed_ds(shift, s, scale, (k*dt).sum(axis=1, keepdims=True), slope)
    # Group the common-pole terms before the reduction, so the leading
    # pole cancels algebraically instead of subtracting two large tangents.
    common = (k*vk.bb_signed_centered(gap, top, dt, dtop)).sum(axis=1, keepdims=True)
    dv = vk.bb_signed_dv(top, shift, s, scale, common, rate, dtop, slope)
    return (s, v), (ds, dv)


def profile(kstat, beta0, norm, y, mask):
    """Evaluate a batch of signed bins, including active zero-centre faces."""
    y = y[:, None]
    initial = (norm*beta0).sum(axis=1, keepdims=True)
    d = jnp.where(initial <= y, 1., -1.)
    t = jnp.where(mask, 0., _divide(d*norm, kstat))
    w = d*norm*beta0
    top = jnp.maximum(jnp.maximum(t.max(axis=1, keepdims=True), -d), 0.)
    # If all leading residues vanish, the KKT solution may lie on a
    # zero-centre face. Compute the other contributions there first.
    at = t == top
    hits_data = top == -d
    full = jnp.any(at & (w != 0.), axis=1, keepdims=True) | (hits_data & (y > 0.))
    edge = jnp.where(at, 0., _divide(w, top - t)).sum(axis=1, keepdims=True)
    edge = edge - jnp.where(hits_data, 0., _divide(d*y, top + d))
    endpoint = (top > 0.) & ~full & (edge <= 0.)
    face = endpoint & ~hits_data
    fixed = jnp.where(t == 0., w, 0.).sum(axis=1, keepdims=True)
    impossible = (top == 0.) & (fixed <= 0.) & (initial < y)
    s, v = _coordinates(w, t, top, d, y, endpoint | impossible)
    # Only the data endpoint has an implicit right derivative.
    s = jnp.where(face, _divide(1., top), s)
    v = jnp.where(face, 0., v)
    beta = _divide(beta0, vk.bb_signed_den(v, s, top - t))
    target = _divide(y, vk.bb_signed_den(v, s, top + d))
    rest = jnp.sum(norm * beta, axis=1, keepdims=True)
    on_pole = face & at
    n_min = jnp.where(on_pole, norm, 0.).sum(axis=1, keepdims=True)
    moved = vk.bb_gamma_full_thresh_beta_min(target, rest, n_min, face)
    # A strictly nonpositive ceiling with no positive adjustable
    # process admits no finite positive-count Poisson profile.
    return jnp.where(impossible | ~jnp.isfinite(s), jnp.nan, jnp.where(on_pole, moved, beta))
