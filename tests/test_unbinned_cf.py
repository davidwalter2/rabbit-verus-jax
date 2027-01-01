"""Analytic and numerical oracles for chunked candidate likelihoods."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from scipy.special import voigt_profile

from rabbit_jax import unbinned_cf as cf


def gaussian(n=17, chunk=6, **kwargs):
    return cf.MassCFTerm(
        "test", sigma=np.linspace(.4, 1., n), mobs=np.linspace(-.83, .9, n),
        tgrid=np.linspace(0., 13., 320), m_ref=45., scale_param="scale",
        families=[dict(name="res", kind="gauss", param="res")],
        vgf=np.linspace(.7, 1., n), chunk=chunk, **kwargs)


@pytest.mark.parametrize("size,chunk", [(0, 1), (1, 1), (17, 4), (17, 17), (17, 100)])
def test_gaussian_likelihood(size, chunk):
    weights = np.linspace(-.1, 2., size)
    term = gaussian(size, chunk, weights=weights)
    sigma, mobs, v = [term._rows[key] for key in ("sigma", "mobs", "vgf")]
    def closed(x):
        width = sigma * jnp.sqrt(v * x[1])
        delta = mobs - .045*x[0]
        return jnp.sum(weights * (jnp.log(np.sqrt(2.*np.pi)*width) + .5*(delta / width)**2))
    p = jnp.array([.4, 1.27])
    args = term.operands()
    f = lambda p, a: term.nll(p, buffers=a)
    for fun, oracle in [(f, closed), (jax.grad(f), jax.grad(closed)),
                        (jax.hessian(f), jax.hessian(closed))]:
        np.testing.assert_allclose(jax.jit(fun)(p, args), oracle(p), atol=1.e-11)


def test_bw_and_bernstein():
    term = gaussian(kernel=cf.BreitWignerKernel("w", "dm", .01, .001),
                    bkg_frac_param="b", background=cf.BernsteinBackground(
                        (42.,48.), ["p0", "p1", "p2"]))
    assert term.param_names == ["scale", "res", "dm", "w", "p0", "p1", "p2", "b"]
    p = jnp.array([.4, 1.27, .65, .03, -.7, .35, 1., 80.])
    sigma, mobs, v = [term._rows[key] for key in ("sigma", "mobs", "vgf")]
    sig = voigt_profile(mobs-.045*.4-.00065, sigma*np.sqrt(1.27*v), .00015)
    x = (mobs + 3.) / 6.
    a,b,c = np.logaddexp(0., p[4:7])
    bkg = (a*(1-x)**2 + 2*b*x*(1-x) + c*x**2) / (2.*(a+b+c))
    np.testing.assert_allclose(term.raw_density(p), sig, atol=1.e-7)
    np.testing.assert_allclose(term.nll(p), -np.log(.92*sig + .08*bkg).sum(), atol=3.e-6)
    assert np.isfinite(jax.jit(jax.hessian(term.nll))(p)).all()


def test_reader(tmp_path):
    from tests.test_unbinned_writer import card
    from rabbit.inputdata import FitInputData
    data = FitInputData(card(tmp_path))
    terms = cf.bind(data.unbinned_terms, ["width", "alpha"], chunk=5)
    x = jnp.array([1., .5])
    assert all(t.chunk == 5 and list(idx) == [1,0] for t, idx in terms)
    buf = tuple(t.operands() for t, _ in terms)
    got = cf.compute_unbinned_nll(terms, x, buf)
    m = np.linspace(-.05, .05, 24) - 3.0969 * .5 * .001
    expected = np.log(np.sqrt(2.*np.pi)*.025) + .5*(m/.025)**2
    np.testing.assert_allclose(got, 2*expected.sum(), atol=1.e-11)
    with pytest.raises(ValueError, match="Missing parameter"):
        cf.bind(data.unbinned_terms, ["alpha"])
    data.unbinned_terms[0].param_names.reverse()
    with pytest.raises(ValueError, match="order"):
        cf.from_record(data.unbinned_terms[0])


def test_exact_knot_conventions():
    from rabbit_jax import _verified_kernels as vk
    for limit in (-1., 1.):
        assert jax.grad(lambda x: cf._clip(x, -1., 1.))(limit) == 1.
    assert jax.grad(lambda x: vk.cf_jensen_disc(x, 2., 0., 1.))(0.) == 2.
    t, r = jnp.arange(4.), jnp.array([1., 3., 7., 16.])
    table = (t, r, jnp.zeros_like(r))
    derivative = jax.vmap(jax.grad(lambda x: cf._uniform_phi(x, table)[0]))
    np.testing.assert_allclose(derivative(jnp.arange(-1., 5.)), [0., 2., 4., 9., 9., 0.])
    term = gaussian()
    assert term.graph_chunkable and term.rechunk(3) is term
    with pytest.raises(ValueError):
        term.chunk_mode = "invalid"
