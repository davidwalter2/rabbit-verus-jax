"""A zero gradient alone cannot establish a postfit minimum."""
import numpy as np
import pytest

from rabbit_jax.fitter import CurvatureError, JaxFitter, _default_options
from rabbit_jax.param_models import Mu
from tests.test_loo_parity import _card


def _with_curvature(value, grad=0.):
    card = _card(2)
    fit = JaxFitter(card, Mu(card), _default_options(covMode="observed"))
    fit.loss_val_grad_hess = lambda: (
        0., np.array([0., grad]), np.diag([2., value]))
    return fit


@pytest.mark.parametrize("value", [0., -1., np.inf, np.nan])
def test_invalid_curvature_fails_closed(value):
    fit = _with_curvature(value)
    with pytest.raises(CurvatureError):
        fit.compute_postfit_covariances()
    assert fit.status != 0 and fit.cov_curv is None


def test_only_floating_parameters_enter_postfit_checks():
    fit = _with_curvature(-1.)
    fit.freeze_params("tilt")
    edm, _, cov, _ = fit.compute_postfit_covariances()
    np.testing.assert_allclose(cov, np.diag([0.5, 0.]))
    assert edm == 0.


def test_nonfinite_gradient_is_not_a_minimum():
    with pytest.raises(CurvatureError, match="gradient"):
        _with_curvature(1., np.nan).compute_postfit_covariances()


def test_zero_signal_profile_with_flat_nuisance_preserves_main_fit():
    card = _card(2)
    card.logk = card.logk.at[:, 1, 0].set(0.)  # only signal depends on the unconstrained tilt
    card.constraintweights = np.zeros(1)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(noBinByBinStat=True))
    fit.set_nobs(card.norm.sum(axis=1))
    fit.minimize()
    assert fit.status == 0
    # Use a unit scan scale to place the endpoint exactly at zero.
    fit.cov = fit.cov.copy()
    fit.cov[0, 0] = 1.
    before = (fit.x.copy(), fit.cov.copy(), fit.cov_curv.copy(), fit.bread.copy(), fit.edmval)
    result = fit.significance("sig")
    data = card.norm.sum(axis=1)
    null = card.norm[:, 1]
    expected = 2 * np.sum(null - data + data * np.log(data / null))
    np.testing.assert_allclose(result["q0"], expected, rtol=1.e-10)
    grid, q, edm = fit.nll_scan("sig", scan_range=fit.x[0], n_points=3)
    assert grid[0] == 0. and np.isnan(edm[0])
    np.testing.assert_allclose(q[0], expected, rtol=1.e-10)
    assert np.isfinite(q).all() and np.isfinite(edm[1:]).all()
    for value, original in zip((fit.x, fit.cov, fit.cov_curv, fit.bread, fit.edmval), before):
        np.testing.assert_array_equal(value, original)
    assert not fit._has_frozen and not fit.frozen_mask.any() and fit.status == 0


def test_profile_exception_restores_beta_and_snapshot(monkeypatch):
    card = _card(2)
    fit = JaxFitter(card, Mu(card), _default_options(snapshotFile="global.h5"))
    fit._profile_beta()
    saved = fit.bbstat.beta
    def crash(**kwargs):
        assert fit.snapshot_file is None and fit.frozen_mask[0]
        fit.bbstat.beta = None
        raise RuntimeError("failed point")
    monkeypatch.setattr(fit, "minimize", crash)
    with pytest.raises(RuntimeError, match="failed point"):
        fit.nll_scan("sig")
    assert fit.bbstat.beta is saved
    assert fit.snapshot_file == "global.h5" and not fit._has_frozen


def test_failed_significance_profile_restores_nominal_state(monkeypatch):
    from rabbit_jax.fitter import ProfileFitError

    card = _card(2)
    fit = JaxFitter(card, Mu(card), _default_options(snapshotFile="nominal.h5"))
    fit._profile_beta()
    state = (fit.x, fit.cov, fit.bbstat.beta, fit.frozen_mask, fit.minimizer_result)

    def stop(**kwargs):
        assert fit.snapshot_file is None and fit.frozen_mask[0]
        fit.status = 1
        fit.cov = fit.bbstat.beta = None

    monkeypatch.setattr(fit, "minimize", stop)
    with pytest.raises(ProfileFitError, match="conditional fit"):
        fit.significance("sig")
    assert fit.status == 0 and fit.snapshot_file == "nominal.h5"
    after = (fit.x, fit.cov, fit.bbstat.beta, fit.frozen_mask, fit.minimizer_result)
    assert all(left is right for left, right in zip(state, after))
    fit.status = 1
    with pytest.raises(ProfileFitError, match="nominal fit"):
        fit.significance("sig")
