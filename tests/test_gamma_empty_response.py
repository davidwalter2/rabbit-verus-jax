"""Right derivatives of the full Poisson gamma profile at zero observed count."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit.inputdata import FitInputData
from rabbit_jax.param_models import Mu


def model(norm, variance):
    norm, variance = np.array(norm, float), np.array(variance, float)
    names = [f"p{i}" for i in range(norm.shape[1])]
    data = np.zeros(len(norm))
    card = FitInputData.from_arrays(procs=names, signals=names[:1],
                                    data_obs=data, norm=norm, sumw2=variance)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
        binByBinStatMode="full", binByBinStatType="gamma", allowNegativeParam=True,
    ))
    fit.set_nobs(data)
    return fit


def rate(bb, norm, y, beta0=None):
    return bb.profile_and_apply(norm.sum(-1), norm, y, beta0=beta0, full=False)[0]


def test_empty_profile_implicit_response():
    norm = np.array([[30., 70.], [120., 9.], [1., 90.], [0., 14.], [6., 3.]])
    variance = np.array([[100., 50.], [0., 44.], [1., 900.], [0., 8.], [0., 0.]])
    fit = model(norm, variance)
    b = fit.bbstat
    point = jnp.zeros(len(norm))
    # At y=0 the profiled yield is R=sum(n_i/(1+r_i)), r_i=sumw2_i/n_i.
    # Implicit differentiation wrt y gives R' = sum(n_i*r_i/(1+r_i)^2)/R.
    # For R'' the terms include the derivative of the common denominator R.
    r = np.divide(variance, norm, out=np.zeros_like(norm), where=norm>0)
    base = norm/(1. + r)
    frac = r/(1. + r)
    pred = base.sum(-1)
    first = (base*frac).sum(-1)/pred
    second = 2.*((base*frac**2).sum(-1)/pred - first**2)/pred

    def solve(y):
        return rate(b, jnp.asarray(norm), y)

    np.testing.assert_allclose(solve(point), pred, rtol=1e-13)
    for derivative in (jax.jacrev, jax.jacfwd):
        actual = jax.jit(derivative(solve))(point)
        np.testing.assert_allclose(actual, np.diag(first), rtol=1.e-12, atol=1.e-14)
    actual2 = jax.jit(jax.hessian(lambda y: jnp.sum(solve(y))))(point)
    np.testing.assert_allclose(actual2, np.diag(second), rtol=1.e-11, atol=1.e-13)
    s, _ = fit._mcstat_gof_bin_inputs()
    np.testing.assert_allclose(s, 1. - first, atol=1.e-13)
    assert np.all((s >= 0.) & (s <= 1.))
    # One-sided difference, evaluated by actually re-profiling.
    h = 0.001
    fd = (-3*solve(point)+4*solve(point+h)-solve(point+2*h))/(2*h)
    np.testing.assert_allclose(fd, first, rtol=1.e-6, atol=1.e-7)


def test_empty_mixed_response_and_unchanged_value():
    norm = jnp.array([[27., 4.]])
    fit = model(norm, [[81., 0.]])
    b = fit.bbstat

    def solve(a, y):
        return rate(b, norm.at[0, 0].set(a), jnp.array([y]))[0]

    def exact(a):
        # k is fixed at 9 and the second process has no MC variance.
        return a*9./(9.+a) + 4.

    def exact_dy(a):
        return 9.*(a/(9.+a))**2/exact(a)

    a = 33.
    np.testing.assert_allclose(jax.grad(solve, 0)(a, 0.), jax.grad(exact)(a), atol=1.e-13)
    np.testing.assert_allclose(jax.grad(jax.grad(solve, 0), 0)(a, 0.),
                               jax.grad(jax.grad(exact))(a), atol=1.e-13)
    for i, j in ((0, 1), (1, 0)):
        np.testing.assert_allclose(jax.grad(jax.grad(solve, i), j)(a, 0.),
                                   jax.grad(exact_dy)(a), atol=1.e-13)


@pytest.mark.parametrize("norm,var", [([30., 10.], [15., 40.]), ([10., 20.], [10., 20.])])
def test_all_gamma_centres_at_zero(norm, var):
    b = model([norm], [var]).bbstat
    grid = jnp.array([norm])
    def solve(y):
        return rate(b, grid, jnp.array([y]), beta0=jnp.zeros_like(grid))[0]
    # The profiled optimum is at the threshold for all positive y.
    slope = 1./(1.+min(np.asarray(norm)/var))
    np.testing.assert_allclose(solve(0.), 0.)
    np.testing.assert_allclose(solve(1.), slope, atol=1.e-13)
    np.testing.assert_allclose(jax.grad(solve)(0.), slope, atol=1.e-13)
    np.testing.assert_allclose(jax.grad(jax.grad(solve))(0.), 0., atol=1.e-13)


def test_initial_log_coordinate_guards():
    from rabbit_jax import _verified_kernels as vk
    y = jnp.array([0., 0., 0., 0.5, 1., 2., 2.])
    r = jnp.array([8., 0., -2., 20., 3., 11., 0.])
    seed = vk.bb_gamma_full_poisson_initial_u
    np.testing.assert_allclose(seed(y, r), [np.log(8.), 0., 0., np.log(20.), 0., 0., 0.])
    np.testing.assert_allclose(jax.grad(lambda z: seed(y,z).sum())(r),
                               [1./8., 0., 0., 1./20., 0., 0., 0.])
    assert np.isfinite(jax.hessian(lambda z: seed(y,z).sum())(r)).all()


def test_rate_at_a_pole_and_tied_poles():
    # With common r=variance/norm the exact solution is
    # (sum(norm) + r*y) / (1+r), including when the distance to
    # the pole is smaller than one ulp of the profiled rate.
    norm = np.array([[1.e-16, 2.e-16], [1.e-12, 0.], [30., 60.], [1.e-11, 2.e-11]])
    r = np.array([1., 1.5, 2., 1.])
    b = model(norm, norm * r[:, None]).bbstat
    y = jnp.array([1.e5, 1.e5, .03, 0.])
    def solve(counts):
        return rate(b, jnp.asarray(norm), counts)
    np.testing.assert_allclose(solve(y), (norm.sum(1) + r*y)/(1.+r), rtol=2.e-14)
    np.testing.assert_allclose(jax.jacrev(solve)(y), np.diag(r/(1.+r)), atol=2.e-14)


def test_signed_empty_bin_and_neighbouring_positive_rates():
    original = np.array([[20., 3.], [1.e-12, 0.], [30., 10.]])
    b = model(original, [[40., 0.], [1.5e-12, 0.], [60., 0.]]).bbstat
    n = jnp.asarray(original).at[0, 1].set(-3.)
    def solve(counts):
        return rate(b, n, counts)
    y = jnp.array([0., 1.e5, 0.])
    pred = np.array([20./3.-3., (1.e-12 + 1.5e5)/2.5, 20.])
    dy = np.array([40./9./pred[0], .6, 1./3.])
    np.testing.assert_allclose(solve(y), pred, rtol=2.e-14)
    np.testing.assert_allclose(jax.jacrev(solve)(y), np.diag(dy), atol=1.e-13)
    second = jax.hessian(lambda t: solve(t).sum())(y)
    d2 = 2.*(dy*(2./3.) - dy**2)/pred
    d2[1] = 0.
    np.testing.assert_allclose(second, np.diag(d2), atol=1.e-12)
