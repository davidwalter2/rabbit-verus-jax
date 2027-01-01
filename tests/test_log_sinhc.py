"""Independent quadrature of the log mean and its first two derivatives."""
import jax
import jax.numpy as jnp
import numpy as np

from rabbit_jax._verified_kernels import log_sinhc


def test_jit_sinhc_moments_agree_with_integrals():
    x, w = np.polynomial.legendre.leggauss(120)
    t = np.array([-40., -1., -.01, -.00999, -1.e-7, 0., 1.e-7, .00999, .01, 1., 40.])
    density = .5 * w * np.exp(t[:, None] * x)
    mean = density.sum(axis=1)
    first = density @ x / mean
    second = density @ (x**2) / mean - first**2
    for fn, expected in [
        (log_sinhc, np.log(mean)), (jax.grad(log_sinhc), first),
        (jax.grad(jax.grad(log_sinhc)), second),
    ]:
        actual = jax.jit(jax.vmap(fn))(jnp.asarray(t, dtype=jnp.float64))
        np.testing.assert_allclose(actual, expected, atol=1.e-10, rtol=1.e-10)
    np.testing.assert_allclose(jax.grad(jax.grad(log_sinhc))(0.), 1./3., atol=1.e-14)
    np.testing.assert_allclose(log_sinhc(1.e4), 1.e4 - np.log(2.e4))
