"""Profiled saturated test with a split signal and a shared background."""
import numpy as np
import pytest
from scipy.stats import chi2

from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu
from tests.test_loo_parity import _card


def _model(k=4, **overrides):
    data = _card(k)
    kwargs = dict(mcStatDebias="kfold", mcStatDebiasCov="sandwich",
                  binByBinStatMode="lite", binByBinStatType="gamma",
                  mcStatFoldMinKstat=0., mcStatFoldMaxDeviation=0.)
    kwargs.update(overrides)
    fit = JaxFitter(data, Mu(data), _default_options(**kwargs))
    fit.set_nobs(data.data_obs)
    return fit


@pytest.mark.parametrize("k", [2, 3, 8])
def test_partial_split_reference(k):
    fit = _model(k, noBinByBinStat=True)
    s, rho, split = map(np.asarray, fit._mcstat_gof_bin_inputs(with_split=True))
    sig, bkg = fit.indata.norm.T
    np.testing.assert_allclose(s, 1.)
    np.testing.assert_allclose(rho, (sig + 0.7 * bkg) / (sig + bkg))
    np.testing.assert_allclose(split, sig / (sig + bkg))
    q = 5.
    ref = fit.mcstat_gof(q, trace_AinvH=1.5)
    mean1 = (1. + rho).sum() + 1 - 1.5
    c = (np.square(1. + rho).sum() + 1) / ((1. + rho).sum() + 1)
    gvar = 2 * np.square(split).sum() / (k - 1)
    np.testing.assert_allclose(ref["mean"], mean1 - split.sum())
    np.testing.assert_allclose(ref["var"], 2. * c * mean1 + gvar)
    # Independent Gaussian quadrature of the reference convolution.
    from scipy.integrate import quad
    from scipy.stats import norm
    p = quad(lambda z: norm.pdf(z) * chi2.sf((q + split.sum() - np.sqrt(gvar)*z)/c, mean1/c),
             -10., 10., epsabs=1.e-11)[0]
    np.testing.assert_allclose(ref["pvalue"], p, atol=2.e-9)


def test_bb_profile_compensator_and_floating_trace():
    fit = _model()
    fit.x = np.array([1.07, 0.65])
    fit.compute_postfit_covariances()
    value = fit.reduced_nll()
    out = fit.saturated_test(value)
    correction = fit.mcstat_bb_compensator_value()
    assert abs(correction) > 1e-6
    np.testing.assert_allclose(out["mcstat_gof_q"], 2 * (value - correction))
    trace = np.trace(fit.cov_curv @ fit.mcstat_meat())
    expected = fit.mcstat_gof(out["chi2"], trace)
    for field in ("mean", "var", "pvalue"):
        np.testing.assert_allclose(out["mcstat_gof_" + field], expected[field], rtol=1e-9)
    assert out["ndfsat"] == 3
    s, rho, split = fit._mcstat_gof_bin_inputs(with_split=True)
    assert np.all(split < rho)
    assert np.all((s > 0) & (s < 1))


def test_unsplit_variance_has_no_contrast_term():
    fit = _model(mcStatFoldMinKstat=1.e8)
    _, _, split = fit._mcstat_gof_bin_inputs(with_split=True)
    np.testing.assert_array_equal(split, 0.)
    ref = fit.mcstat_gof(1.)
    assert ref["g_sigma"] == ref["g_mean"] == 0.
    assert fit.saturated_test(no_hessian=True)["mcstat_gof_pvalue"] >= 0.


@pytest.mark.parametrize("mode,factor", [("sandwich", 0.25), ("curvature", 1.)])
def test_adjusted_scans_use_global_minimum_even_between_grid_points(monkeypatch, mode, factor):
    fit = _model(mcStatDebiasCov=mode)
    fit.cov_curv = np.diag([0.25, 0.1])
    fit.cov = np.diag([1., 0.1]) if mode == "sandwich" else fit.cov_curv.copy()
    fit.x = np.array([1., 0.])
    # An exactly quadratic profile gives a known adjusted Wald statistic.
    monkeypatch.setattr(fit, "reduced_nll", lambda: 10. + 2. * (fit.x[0] - 1.)**2)

    def minimize(**kwargs):
        assert fit.frozen_mask[0]
        fit.cov = np.zeros((2, 2))
        fit.cov_curv = None
        fit.edmval = 1.e-12

    monkeypatch.setattr(fit, "minimize", minimize)
    grid, q, _ = fit.nll_scan("sig", scan_range=1., n_points=4)
    np.testing.assert_allclose(q, factor * 4. * (grid - 1.)**2)
    assert np.min(q) > 0.
    assert fit.significance("sig")["q0"] == 4. * factor
    np.testing.assert_allclose(fit.cov_curv, np.diag([0.25, 0.1]))


def test_sandwich_profile_requires_covariance():
    fit = _model()
    fit.cov_curv = None
    with pytest.raises(ValueError, match="postfit curvature"):
        fit.significance("sig")
    with pytest.raises(ValueError, match="postfit curvature"):
        fit.nll_scan("sig")
