"""Independent Fourier and analytic checks of the fluctuation correction."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit_jax import unbinned_cf as cf
from .test_unbinned_cf import gaussian


@pytest.mark.parametrize("power", [None, 0., .5, 1.])
def test_analytic_gaussian(power):
    # Fourier transform of a Gaussian times its linear and cubic phases.
    mass = np.linspace(44., 46., 17)
    slope = np.linspace(-.04, .12, 17)
    s2 = np.linspace(.00003, .0001, 17)
    term = gaussian(corr_form="fluctuation", corr_mass=mass, vpow=power, a_res=slope,
                    jensen_s2=s2, jensen_scale=1.35, corr_coeff_max=.028, corr_a_max=.045)
    sigma, mobs, v = [term._rows[key] for key in ("sigma", "mobs", "vgf")]
    p = power or 0.
    ratio = sigma * mass**p / mass
    a = np.clip(slope - p * ratio, -.045, .045)
    g = np.clip((1. - .5 * p) * ratio - a, -.028, .028)
    def oracle(x):
        d = (mobs - x[0] * 45. * cf.ALPHA_UNIT - .5 * 1.35 * s2 * mass**(1. - p)) / sigma
        var = x[1] * v
        gaussian_pdf = jnp.exp(-.5 * d**2 / var) / (sigma * jnp.sqrt(2.*np.pi*var))
        return gaussian_pdf * (1. - a*d + g*(d**3/var - 2.*d))
    x = jnp.array([.6, 1.1])
    np.testing.assert_allclose(term.raw_density(x), oracle(x), atol=3.e-14, rtol=2.e-13)
    expected = lambda arg: -jnp.log(oracle(arg)).sum()
    for op in (lambda f: f, jax.grad, jax.hessian):
        np.testing.assert_allclose(op(term.nll)(x), op(expected)(x), atol=2.e-11)
    term.rechunk(1)
    np.testing.assert_allclose(term.nll(x), expected(x), atol=2.e-11)


def test_fluct_disabled_and_phase_only():
    # The no-correction limit must preserve the exact residual-mode output.
    none = gaussian(corr_form="fluctuation", jensen_mode="off", a_res=np.zeros(17))
    assert "derivatives" not in none._aux
    x = jnp.array([.01, 1.])
    np.testing.assert_array_equal(none.raw_density(x), gaussian().raw_density(x))
    t = np.linspace(0., 10., 121)
    term = cf.MassCFTerm(
        "phase", sigma=np.ones(2), mobs=np.array([.1, -.05]), tgrid=t,
        corr_form="fluctuation", a_res=np.array([.01, -.02]),
        families=[dict(kind="tab", name="one", param="a", im=np.stack([t, -t]))],
        phik_grid=(np.broadcast_to(np.exp(-t*t*.5), (2, t.size)), np.zeros((2, t.size))))
    # S(t) = i b t, so the centered slope vanishes and W = i g t b^2.
    z = np.array([.2])
    delta = np.array([.1, -.05]) - np.array([z[0], -z[0]])
    ref = np.exp(-delta**2/2)/np.sqrt(2.*np.pi)
    ref *= 1. + np.array([-.01, .02]) * delta * z[0]**2
    np.testing.assert_allclose(term.raw_density(z), ref, atol=2.e-14)


def test_roundtrip(tmp_path):
    from rabbit.inputdata import FitInputData
    from rabbit.tensorwriter import TensorWriter
    from .test_unbinned_writer import CONFIG, DATA, PARAMS
    w = TensorWriter()
    w.add_dummy_channel()
    cfg = dict(CONFIG, corr_form="fluctuation", vpow=.5, corr_coeff_max=.025)
    arrays = dict(DATA, corr_mass=3.0969 + DATA["mobs"], a_res=np.full(24, .02),
                  jensen_s2=np.full(24, .002))
    w.add_unbinned_term("mass", cfg, PARAMS, arrays)
    term = cf.from_record(FitInputData(w.write(tmp_path)).unbinned_terms[0])
    assert term.corr_form == "fluctuation" and term.vpow == .5
    assert set(term._rows) >= {"slope", "mean_scale", "quadratic"}
    assert np.isfinite(jax.hessian(term.nll)(jnp.array([0., 1.]))).all()


@pytest.mark.parametrize("kw", [
    {"corr_form": "other"}, {"corr_form": "residual", "vpow": .5},
    {"jensen_mode": "shift"}, {"vpow": 1.}, {"vpow": .5, "corr_mass": np.zeros(17)},
    {"vpow": np.nan, "corr_mass": np.ones(17)}, {"corr_coeff_max": np.inf}])
def test_invalid(kw):
    with pytest.raises(ValueError):
        gaussian(**dict({"corr_form": "fluctuation"}, **kw))
    with pytest.raises(ValueError, match="starting at zero"):
        cf.MassCFTerm("bad", np.ones(1), np.ones(1), [.1, .3], [],
                      corr_form="fluctuation", a_res=[.1])
