"""A delta-kernel card with a candidate in the tail of a narrow peak."""
import logging
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.param_models.unbinned_params import UnbinnedParams
from rabbit.tensorwriter import TensorWriter
from rabbit_jax import unbinned_cf as cf
from rabbit_jax.fitter import JaxFitter, _default_options
from .test_unbinned_writer import CONFIG, DATA, PARAMS


def tail_card(out, form="fluctuation"):
    writer = TensorWriter()
    writer.add_dummy_channel()
    cfg = dict(CONFIG, corr_form=form, floor="none")
    dy = DATA["mobs"].copy()
    dy[0] = -5.3 * DATA["sigma"][0]
    cols = dict(DATA, mobs=dy, a_res=np.full(len(dy), -.012))
    writer.add_unbinned_term("narrow", cfg, PARAMS, cols, param_defaults=[0.,1.],
                             param_prior_sigmas=[np.nan, .1], param_prior_means=[0., 1.],
                             param_is_poi=[0,1])
    return writer.write(out)


def configured(data, **opts):
    return JaxFitter(data, UnbinnedParams(data), _default_options(**opts))


def test_narrow_tail(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    data = FitInputData(tail_card(tmp_path))
    x = np.array([1., 0.])
    original = cf.from_record(data.unbinned_terms[0])
    assert original.corr_form == "fluctuation"
    assert original.raw_density(x[::-1])[0] < 0.
    fit = configured(data)
    auto, positions = fit.unbinned_terms[0]
    assert "switches from fluctuation to residual" in caplog.text
    assert auto.corr_form == "residual" and auto._dyn_sigma
    np.testing.assert_array_equal(positions, [1,0])
    assert auto.raw_density(x[::-1])[0] > 0.
    ref = configured(data, unbinnedDeltaKernelForm="residual")
    for got, expected in zip(fit.loss_val_grad_hess(x), ref.loss_val_grad_hess(x)):
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, expected, atol=1.e-12)
    off = configured(data, unbinnedDeltaKernelForm="off")
    assert off.unbinned_terms[0][0].corr_form == "fluctuation"
    assert np.isinf(off.loss_val_grad(x)[0])
    assert data.unbinned_terms[0].structure["corr_form"] == "fluctuation"
    # Preconstructed terms must also be isolated from their source model.
    live = cf.bind([original], PARAMS)[0][0]
    assert live.corr_form == "residual" and live._dyn_sigma and "slope" not in live._rows
    assert "slope" in original._rows and original.corr_form == "fluctuation"
    assert live._rows["sigma"] is original._rows["sigma"]
    np.testing.assert_allclose(live.raw_density(x[::-1]), auto.raw_density(x[::-1]))


def test_overrides(tmp_path, caplog):
    data = FitInputData(tail_card(tmp_path, "residual"))
    caplog.set_level(logging.INFO)
    fit = configured(data, unbinnedDeltaKernelForm="fluctuation",
                     unbinnedCorrAMax=.005, unbinnedCorrCoeffMax=.003)
    term = fit.unbinned_terms[0][0]
    assert term.corr_form == "fluctuation" and not term._dyn_sigma
    np.testing.assert_array_equal(term._rows["slope"], -.005)
    np.testing.assert_array_equal(term._rows["quadratic"], .003)
    assert "bounds slope for 24 of 24" in caplog.text
    assert "bounds quadratic for 24 of 24" in caplog.text
    unbounded = cf.bind([term], PARAMS, delta_form="off", corr_a_max=0., corr_coeff_max=0.)[0][0]
    np.testing.assert_array_equal(unbounded._rows["slope"], -.012)
    np.testing.assert_array_equal(term._rows["slope"], -.005)
    assert configured(data).unbinned_terms[0][0].corr_form == "residual"


def test_wide_and_transformed():
    kw = dict(DATA, families=CONFIG["families"], corr_form="fluctuation",
              a_res=np.full(24, .01), m_ref=3.0969)
    wide = cf.MassCFTerm("wide", **kw, kernel=cf.BreitWignerKernel("width", None, .01))
    transformed = cf.MassCFTerm("v", **kw, vpow=.5, corr_mass=DATA["mobs"] + 3.0969)
    for form, expected in [("auto","fluctuation"), ("residual","residual"),
                           ("off","fluctuation"), ("fluctuation","fluctuation")]:
        terms = cf.bind([wide, transformed], ["width"], delta_form=form)
        assert terms[0][0].corr_form == expected
        assert terms[1][0].corr_form == "fluctuation"
    assert not wide._dyn_sigma and "slope" in wide._rows


@pytest.mark.parametrize("opts", [{"delta_form":"bad"}, {"corr_a_max": np.nan},
                                  {"corr_coeff_max": -1.}, {"corr_a_max":np.inf}])
def test_invalid_overrides(opts):
    with pytest.raises(ValueError):
        cf.bind([], PARAMS, **opts)
