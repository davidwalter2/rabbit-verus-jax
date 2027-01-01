"""Line-shape matrix elements, transforms and card-level AD in JAX."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.lineshapes import ZGammaLineshape, make_provider
from rabbit.lineshapes.zgamma import QUARKS, GEV2PB
from rabbit.param_models.unbinned_params import UnbinnedParams
from rabbit.tensorwriter import TensorWriter
from rabbit_jax import cf_window, unbinned_cf as cf
from rabbit_jax.fitter import JaxFitter, _default_options

from .check_zgamma import sample


@pytest.mark.parametrize("scheme", ["fixed", "running"])
@pytest.mark.parametrize("terms", [("gamma",), ("z",), ("int",), ("gamma", "int", "z")])
def test_complex_amplitude(scheme, terms):
    z = ZGammaLineshape(width_scheme=scheme, terms=terms, nm=128)
    s = z.m_grid**2
    m, g, t = 91.3, 2.56, .231
    prop = 1. / (s - m*m + 1j * (m if scheme == "fixed" else s/m)*g)
    # Independent complex propagator and sums of left/right quark couplings.
    expected = np.zeros_like(s)
    for lum, (_, charge, i3) in zip(np.asarray(z._lumis), QUARKS, strict=True):
        amp = np.zeros_like(s)
        if "gamma" in terms:
            amp += (charge / s)**2/2.
        if "z" in terms:
            couplings = (charge*t)**2 + (i3-charge*t)**2
            amp += abs(prop)**2 * couplings * (1.+(1.-4.*t)**2)/(32.*(t*(1.-t))**2)
        if "int" in terms:
            amp += prop.real / s * charge * (i3 - 2.*charge*t) * (1.-4.*t)/(4.*t*(1.-t))
        expected += lum * amp
    np.testing.assert_allclose(z.dsigma_dm_np(m, g, t), expected*2.*z.m_grid*GEV2PB,
                               rtol=2.e-13, atol=1.e-14)


@pytest.mark.parametrize("power", [None, .5, 1.])
def test_fourier_integral(power):
    z = ZGammaLineshape(nm=257, nfft=8192, tau_max=28., vpow=power,
                        shape=2, width_scheme="running")
    values = dict(m_Z=57., Gamma_Z=-3., shape1=.35, shape2=-.07)
    if power is None:
        u, ref, step, density = z.m_grid, z.m_ref, z.dm, z.pdf(values)
    else:
        u, ref, step, density = z.v_grid, z.v_ref, z.dv, z.pdf_v(values)
    np.testing.assert_allclose(density.sum()*step, 1., atol=1.e-14)
    re, im = z.cf_tab(values)
    freq = z.tau_tab[:16]
    tab = np.exp(1j * np.outer(freq, u-ref)) @ np.asarray(density)
    exact = step * tab * np.sinc(.5*step*freq/np.pi)**2
    np.testing.assert_allclose(re[:16]+1j*im[:16], exact, rtol=1.e-12, atol=1.e-13)
    # The stencil at the origin uses the conjugate at -dtau.
    logabs, angle = z(values, freq)
    np.testing.assert_allclose(np.exp(logabs+1j*angle), exact, atol=1.e-13)


@pytest.mark.parametrize("mode", ["fixed", "running", "window", "power", "power_fsr"])
def test_roundtrip_and_ad(mode):
    term, point = sample(cf, mode)
    z = term.kernel.provider
    cfg = json.loads(json.dumps(z.config()))
    other = make_provider(cfg)
    assert other.param_names == z.param_names and other.vpow == z.vpow
    pars = dict(zip(term.param_names, point, strict=True))
    np.testing.assert_allclose(other.pdf(pars), z.pdf(pars), rtol=1.e-14, atol=1.e-14)
    direction = jnp.linspace(-.03, .06, len(point))
    x = jnp.asarray(point)
    with jax.checking_leaks():
        grad = jax.jit(jax.grad(term.nll))
        tangent = jax.jit(lambda a: jax.jvp(grad, (a,), (direction,))[1])(x)
        step = 1.e-4
        fd = (grad(x + step*direction) - grad(x - step*direction))/(2.*step)
    np.testing.assert_allclose(tangent, fd, rtol=3.e-6, atol=2.e-10)


def test_window_shares_table_in_checkpointed_loop(monkeypatch):
    term, x = sample(cf, "window")
    baseline = jax.value_and_grad(term.nll)(x)
    provider = term.kernel.provider
    original = provider.cf_tab_ext
    calls = []

    def count(values, **kwargs):
        calls.append(True)
        return original(values, **kwargs)

    monkeypatch.setattr(provider, "cf_tab_ext", count)
    monkeypatch.setattr(cf_window, "_VECTOR_LIMIT", 1)
    got = jax.jit(jax.value_and_grad(term.nll))(x)
    assert calls == [True]
    for v, ref in zip(got, baseline, strict=True):
        np.testing.assert_allclose(v, ref, atol=3.e-13, rtol=1.e-12)


@pytest.mark.parametrize("power", [None, .5])
def test_fitter_from_hdf5(tmp_path, power):
    writer = TensorWriter()
    writer.add_dummy_channel()
    m = np.linspace(87.5, 94., 17)
    sigma = np.linspace(1., 1.9, m.size)
    provider = ZGammaLineshape(m_ref=91., nm=512, vpow=power, nfft=8192, tau_max=140.)
    kernel = cf.TabulatedLineshapeKernel(provider=provider)
    config = dict(families=[dict(name="res", kind="gauss", param="k")],
                  m_ref=91., corr_form="fluctuation", chunk=5)
    data = dict(mobs=m-91., sigma=sigma, tgrid=np.linspace(0., 12., 96), vgf=np.ones(m.size))
    if power is not None:
        config.update(vpow=power)
        data.update(corr_mass=m, mobs=2.*(np.sqrt(m)-np.sqrt(91.)), sigma=sigma/np.sqrt(m))
    term = cf.MassCFTerm("z", kernel=kernel, **config, **data)
    defaults = dict(k=1., m_Z=0., Gamma_Z=0.)
    writer.add_unbinned_term("z", dict(config, kernel=kernel.config()), term.param_names, data,
                             param_defaults=[defaults[p] for p in term.param_names],
                             param_is_poi=[int(p != "k") for p in term.param_names])
    card = FitInputData(writer.write(tmp_path))
    fit = JaxFitter(card, UnbinnedParams(card), _default_options())
    loaded, positions = fit.unbinned_terms[0]
    assert loaded.corr_form == "fluctuation"
    assert loaded.kernel.provider.vpow == power
    x = jnp.asarray([dict(k=1.05, m_Z=-1.3, Gamma_Z=2.8)[p] for p in fit.parms])
    value = lambda v: term.nll(v[jnp.asarray(positions)])
    f, grad = jax.value_and_grad(value)(x)
    got = fit.loss_val_grad_hess(x)
    for actual, expected in zip(got, (f, grad, jax.hessian(value)(x)), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2.e-11, atol=1.e-12)


def test_fail_closed_and_parameter_order():
    with pytest.raises(ValueError, match="unknown lineshape"):
        cf.TabulatedLineshapeKernel(provider={"type":"bad"})
    with pytest.raises(ValueError, match="disagree"):
        cf.TabulatedLineshapeKernel(param_names=["Gamma_Z", "m_Z"],
                                   provider={"type":"zgamma", "nm":128})


@pytest.mark.parametrize("power, grid", [(None, .5), (.5, None), (.5, .4)])
def test_incompatible_coordinate_systems(power, grid):
    provider = ZGammaLineshape(nm=128, vpow=grid)
    kernel = cf.TabulatedLineshapeKernel(provider=provider.config())
    with pytest.raises(ValueError, match="same vpow") as caught:
        cf.MassCFTerm(
            "z", kernel=kernel, tgrid=np.linspace(0., 2., 8),
            families=[], sigma=np.ones(2), mobs=np.zeros(2), m_ref=91.,
            vpow=power, corr_form="fluctuation", corr_mass=np.full(2, 91.),
        )
    assert "term 'z'" in str(caught.value)
    assert f"provider={grid!r}, term={power!r}" in str(caught.value)


@pytest.mark.parametrize("mode", ["running", "window", "power_fsr"])
def test_radiation_table_is_runtime_operand(mode):
    term, x = sample(cf, mode)
    rows, aux = term.operands()
    original = term.kernel.provider._fsr_mat
    assert aux["lineshape"]["fsr_matrix"] is original

    def loss(point, buffers):
        return term.nll(point, buffers=buffers)

    traced = jax.make_jaxpr(jax.value_and_grad(loss))(x, (rows, aux))
    assert all(getattr(a, "shape", ()) != original.shape for a in traced.consts)
    run = jax.jit(jax.value_and_grad(loss))
    v, g = run(x, (rows, aux))
    ref = jax.value_and_grad(term.nll)(x)
    np.testing.assert_allclose(v, ref[0], atol=2.e-12)
    np.testing.assert_allclose(g, ref[1], atol=2.e-12)
    # The same executable must evaluate changed operands and leave
    # the original provider untouched.
    other = dict(aux, lineshape=dict(fsr_matrix=jnp.roll(original, 3, axis=0)))
    shifted, _ = run(x, (rows, other))
    assert np.isfinite(shifted) and abs(shifted - v) > 1.e-4
    assert term.kernel.provider._fsr_mat is original


def test_card_construction_exports():
    from rabbit import unbinned as public
    assert public.FBKG_UNIT == public.ALPHA_UNIT == .001
    assert public.SIGMA_FLOOR == .2 and public.FLOOR_SCALE == 1.e-9
    assert issubclass(public.TabulatedLineshapeKernel, public.PhysicsKernel)
    assert issubclass(public.BernsteinBackground, public.BackgroundPdf)
