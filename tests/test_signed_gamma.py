"""Independent stationary profiles, including signed yields on either side of a pole."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from tests.test_gamma_empty_response import model
from rabbit_jax import signed_gamma


def test_from_likelihood_with_fixed_and_negative_processes():
    # The legacy solver can start outside the domain of the positive process.
    n = np.array([[20., -3.], [20., -3.], [30., -19.], [20., -3.]])
    k = np.array([[10., 20.], [10., 20.], [5., 3.], [10., 20.]])
    var = n*n/k
    var[1, 1] = 0.
    f = model(np.abs(n), var).bbstat
    y = jnp.array([20., 73., 5., 0.])

    def solve(rate, counts):
        return f.profile_and_apply(rate.sum(-1), rate, counts, full=False)

    r, _, beta = jax.jit(solve)(jnp.asarray(n), y)
    assert (r > 0.).all() and (beta > 0.).all()
    assert beta[1, 1] == 1.
    score = (1.-y[:, None]/r[:, None])*n + k*(1.-1./beta)
    np.testing.assert_allclose(score[var > 0.], 0., atol=3.e-12)
    np.testing.assert_allclose((beta*n).sum(axis=1), r, atol=1.e-13)


@pytest.mark.parametrize("count", [0., .2, 1., 8., 100., 1.e8])
def test_signed_stationary_point_and_two_derivatives(count):
    # Manufacture a known interior solution using stationarity:
    #    beta0 = beta * (1 - q*n/k), y = (1+q)*sum(n*beta).
    # Choose a multiplier first, then generate the other inputs. Independent
    # of how the profiler searches for the root.
    rng = np.random.default_rng(123)
    n = rng.uniform(.1, 7., (160, 5))
    n[:, 1:3] *= -.4
    n[:, 0] += 13.
    b = rng.uniform(.8, 1.1, n.shape)
    pred = (n*b).sum(axis=1, keepdims=True)
    y = np.full(len(n), count)
    q = y[:, None]/pred - 1.
    k = (1.+np.abs(n*q))*rng.uniform(1.01, 5., n.shape)
    mask = rng.random(n.shape) < .24
    t = np.where(mask, 0., n/k)
    denom = 1.-q*t
    b0 = b*denom

    def calculate(value):
        return signed_gamma.profile(k, b0, n, value, mask)

    def derivative(fun):
        return lambda value: jax.jvp(fun, (value,), (jnp.ones_like(value),))[1]

    @jax.jit
    def solve(value):
        d = derivative(calculate)
        return calculate(value), d(value), derivative(d)(value)

    got, first, second = solve(jnp.asarray(y))
    slope = b*t/denom
    accel = 2.*slope*t/denom
    dq = 1./(pred + (1.+q)*(n*slope).sum(axis=1, keepdims=True))
    d2q = -dq**3*(n*(2.*slope+(1.+q)*accel)).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(got, b, rtol=2.e-12)
    np.testing.assert_allclose(first, slope*dq, rtol=3.e-11, atol=1.e-13)
    np.testing.assert_allclose(second, accel*dq**2+slope*d2q, rtol=3.e-10, atol=1.e-13)


def test_exact_zero_centres_at_either_bound_and_ties():
    # First row is limited by positive processes, second by negative ones.
    n = jnp.array([[10., 20., -1.], [-10., -20., 8.]])
    k = jnp.array([[5., 10., 4.], [5., 10., 4.]])
    mask = jnp.array([[False, False, True]]*2)
    b0 = jnp.array([[0., 0., 1.]]*2)
    y = jnp.array([90., 1.])
    beta = signed_gamma.profile(k, b0, n, y, mask)
    np.testing.assert_allclose(n*beta, n*np.asarray([[61./30, 61./30, 1.], [.2, .2, 1.]]))
    np.testing.assert_allclose((n*beta).sum(axis=1), [60., 2.])
    derivative = jax.jacrev(lambda data: signed_gamma.profile(k, b0, n, data, mask))(y)
    np.testing.assert_allclose(derivative[:, 0], np.diag([1./45., -1./15.]), atol=1.e-14)


def test_coupled_jvp_and_tied_poles():
    def profile(x):
        n = jnp.array([[9.+x, 9.-x, -4.+x, -4.-x]])
        k = jnp.array([[2., 2., 1., 1.]])
        b = jnp.array([[1.+x, 1.5-.7*x, .3+x**2, .4-x]])
        q = .222 + .001*x
        b0 = b*(1. - q*n/k)
        y = (n*b).sum(axis=1)*(1.+q)
        return signed_gamma.profile(k, b0, n, y, jnp.zeros_like(b, dtype=bool))-b

    for f in (profile, jax.jacfwd(profile), jax.jacrev(profile),
              jax.jacfwd(jax.jacrev(profile))):
        np.testing.assert_allclose(f(0.), 0., atol=5.e-10)



def test_masked_process_ignores_stale_centre():
    # Fixed beta is never applied to the yield, even for a non-unit centre
    # left in a manually supplied buffer. Exercise both branches together.
    n = jnp.array([[25., -3.], [25., 3.]])
    bb = model(abs(n), [[50., 0.], [50., 0.]]).bbstat
    y = jnp.array([40., 32.])

    def solve(value):
        c = jnp.array([[1., value], [1., value]])
        return bb.profile_and_apply(n.sum(-1), n, y, beta0=c, full=False)

    expected = solve(1.)
    actual = jax.jit(solve)(8.)
    for i in (0, 1):
        np.testing.assert_allclose(actual[i], expected[i], rtol=1.e-13)
    np.testing.assert_allclose(actual[2][:, 0], expected[2][:, 0], rtol=1.e-13)
    np.testing.assert_array_equal(actual[2][:, 1], 8.)


def test_infeasible_positive_count_is_nonfinite():
    norm = jnp.array([[-7., -1.]])
    beta = signed_gamma.profile(jnp.ones_like(norm), jnp.ones_like(norm), norm,
                                jnp.array([3.]), jnp.zeros_like(norm, dtype=bool))
    assert jnp.isnan(beta).all()


def test_nonnegative_and_mixed_batches_match_known_profile():
    # Check the fast solver against manufactured optima, both on its own
    # and with a signed row in the same batch.
    rng = np.random.default_rng(651)
    n = rng.uniform(.03, 80., (192, 5))
    fraction = rng.uniform(.001, .9, n.shape)
    k = n/fraction
    q = rng.uniform(-1., .99, (len(n), 1))
    q[::16] = -1.
    beta = rng.uniform(.01, 3., n.shape)
    for mixed in (False, True):
        if mixed:
            n[-1, 2] *= -.001
        b0 = beta*(1.-q*n/k)
        rate = (n*beta).sum(axis=1)
        y = rate*(1.+q[:, 0])
        bb = model(np.abs(n), n*n/k).bbstat
        actual, _, profiled = bb.profile_and_apply(
            n.sum(-1), n, y, beta0=b0, full=False
        )
        np.testing.assert_allclose(actual, rate, rtol=5.e-13)
        np.testing.assert_allclose(profiled, beta, rtol=5.e-13)


def test_empty_bin_with_only_negative_yield_identifies_failed_profile():
    from rabbit_jax.fitter import CurvatureError

    # The signal has a positive centre and nonzero variance. At mu=-1
    # the fixed background in bin 0 still permits a finite profile.
    fit = model([[1., 3.], [1., 0.], [0., 4.]], [[1., 0.], [1., 0.], [0., 1.]])
    fit.x[0] = -1.
    values = np.asarray(fit.expected_yield())
    np.testing.assert_array_equal(np.isfinite(values), [True, False, True])
    with pytest.raises(CurvatureError, match=r"full gamma Poisson prediction in observed bin\(s\) 1 \(zero-based\)"):
        fit.compute_postfit_covariances()
    assert fit.status == 1


def test_zero_centre_allows_empty_negative_process():
    norm = jnp.array([[-7.]])
    beta = signed_gamma.profile(jnp.ones_like(norm), jnp.zeros_like(norm), norm,
                                jnp.array([0.]), jnp.zeros_like(norm, dtype=bool))
    np.testing.assert_array_equal(beta, [[0.]])


def test_poisson_failure_report_limits_indices_and_keeps_original_error(monkeypatch):
    fit = model([[1.], [2.]], [[1.], [2.]])
    prefix = "Non-finite postfit gradient or curvature on floating parameters"

    def prediction(*, profile):
        assert profile
        return np.array([4., np.inf, -np.inf] + [np.nan] * 7)

    monkeypatch.setattr(fit, "expected_yield", prediction)
    msg = fit._nonfinite_postfit_message()
    assert msg.startswith(prefix)
    assert "bin(s) 1, 2, 3, 4, 5, 6, 7, 8, ... (zero-based)" in msg

    def unavailable(*, profile):
        raise RuntimeError("secondary failure")

    monkeypatch.setattr(fit, "expected_yield", unavailable)
    assert fit._nonfinite_postfit_message() == prefix
