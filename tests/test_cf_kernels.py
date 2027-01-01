"""Numerical oracles for the unbinned characteristic-function primitives."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import wofz

from rabbit_jax import _verified_kernels as vk


def test_complex_integrand():
    gen = np.random.default_rng(201)
    args = gen.normal(size=(8, 37, 9))
    t, delta, sr, si, re, im, wr, wi = args
    expected = np.exp(sr + 1j*(si - t*delta)) * (re + 1j*im) * (1. + wr + 1j*wi)
    f = lambda x: vk.cf_mass_integrand(t, x, sr, si, re, im, wr, wi)
    derivative = lambda x: jax.jvp(f, (x,), (jnp.ones_like(x),))[1]
    actual, d = jax.jvp(f, (delta,), (np.ones_like(delta),))
    d2 = jax.jvp(derivative, (delta,), (np.ones_like(delta),))[1]
    for result, target in ((actual, expected.real), (d, t*expected.imag),
                           (d2, -t**2 * expected.real)):
        np.testing.assert_allclose(result, target, rtol=1.e-13, atol=5.e-14)


@pytest.mark.parametrize("gamma", [0., .4, 1.3])
def test_voigt_oracle(gamma):
    # Independent complex error function, including first and second
    # derivatives with respect to the mass displacement.
    x, w = np.polynomial.legendre.leggauss(192)
    t, w = 15.*(1. + x), jnp.asarray(15. * w / np.pi)
    sigma = .84
    a = np.sqrt(2.) * sigma
    norm = 1. / (np.sqrt(np.pi) * a)
    z = (np.array([-5., -1., 0., 1., 5.]) + 1j * gamma) / a
    f = wofz(z)
    d = -2. * z * f + 2j / np.sqrt(np.pi)
    d2 = -2. * (f + z * d)

    def density(delta):
        log_phi = vk.cf_resolution_log(sigma**2, t)
        val = vk.cf_mass_integrand(t, delta, log_phi, 0., np.exp(-gamma*t), 0., 0., 0.)
        return jnp.dot(w, val)

    for fn, oracle in [(density, f), (jax.grad(density), d/a),
                       (jax.grad(jax.grad(density)), d2/a**2)]:
        actual = jax.jit(jax.vmap(fn))(z.real*a)
        np.testing.assert_allclose(actual, norm*oracle.real, atol=2.e-13, rtol=1.e-11)


def test_density_mixture_and_floor():
    x = jnp.array([-1., -1.e-9, 0., 1.e-9, .02])
    s = 1.e-9
    y = vk.cf_soft_floor(x, s)
    np.testing.assert_allclose(y, s * np.logaddexp(0., np.asarray(x) / s), atol=1.e-20)
    weight = np.array([.25, -1., 2., 0., .5])
    f = lambda frac: vk.cf_candidate_nll(vk.cf_mixture(y, .1, frac), -.1, weight).sum()
    den = .65 * y + .035
    r = (.1 - y) / den
    np.testing.assert_allclose(f(.35), -np.dot(weight, np.log(den)-.1), atol=1.e-14)
    np.testing.assert_allclose(jax.grad(f)(.35), -weight @ r, atol=1.e-14)
    np.testing.assert_allclose(jax.grad(jax.grad(f))(.35), weight @ r**2, atol=1.e-14)
    # Invalid candidates are rejected by the evaluator. Inactive primitive
    # branches must still have finite first and second derivatives.
    for fn in [lambda x: vk.cf_soft_floor(x, 0.), lambda x: vk.cf_candidate_nll(x, 0., 1.)]:
        for g in (fn, jax.grad(fn), jax.grad(jax.grad(fn))):
            assert np.isfinite(g(0.))


def test_quadratic_change_of_variables():
    mass, var = 91.1876, .002
    def disc(x):
        return vk.cf_jensen_disc(x, mass, var, .1)
    def residual(x):
        return vk.cf_jensen_residual(disc(x), mass, 0.)
    for expected in [-7., 0., 3.]:
        x = expected + expected**2 / mass + mass * var / 2.
        np.testing.assert_allclose(residual(x), expected, atol=1.e-13)
        np.testing.assert_allclose(jax.grad(residual)(x), 1./(1.+2.*expected/mass), atol=1.e-13)
        np.testing.assert_allclose(vk.cf_jensen_logjac(disc(x), 0.),
                                   np.log(jax.grad(residual)(x)), atol=1.e-13)
    assert disc(-mass) == .1
    assert vk.cf_jensen_logjac(disc(-mass), 1.) == 0.
    assert jax.grad(residual)(-mass) == 0.
