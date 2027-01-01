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


def test_matrix_free_stationarity(monkeypatch, caplog):
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    # One more floating parameter than the budget for the spectral check.
    n = 513
    weights = np.geomspace(1., 1.e3, n)
    mask = np.zeros(n + 1, dtype=bool)
    mask[0] = True
    grad = np.full(n + 1, 1.e-4)
    grad[0] = np.nan
    calls = []

    def hvp(direction):
        assert direction[0] == 0.
        calls.append(1)
        return np.r_[np.nan, weights * direction[1:]]

    fit = SimpleNamespace(npar=n + 1, frozen_mask=mask, loss_hessp=hvp,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., grad))
    assert .5 * np.sum(grad[1:]**2 / weights) < 1.e-5
    assert _stationary(fit, None)
    assert 64 < len(calls) <= 513
    grad[1:] = 1.
    assert not _stationary(fit, None)
    grad[1:] = 0.
    grad[1] = 1.e-4
    for bad in (np.nan, 0., -1.):
        weights[0] = bad
        assert not _stationary(fit, None)
    assert "invalid curvature" in caplog.text
    weights[0] = 1.
    # This step solves the system exactly. Reject the nonzero CG status
    # independently of the residual and EDM checks.
    monkeypatch.setattr("scipy.sparse.linalg.cg",
                        lambda op, g, **kw: (g.copy(), kw["maxiter"]))
    assert not _stationary(fit, None)
    assert "CG status 512" in caplog.text
    assert "--minimizerMethod trust-exact" in caplog.text
    assert "RABBIT_SCIPY_TRUST_EXACT=1" in caplog.text
    assert "without preconditioning" in caplog.text
    assert "postfit Hessian enabled" not in caplog.text
    caplog.clear()
    monkeypatch.setattr("scipy.sparse.linalg.cg", lambda op, g, **kw: (np.full_like(g, np.nan), 0))
    assert not _stationary(fit, None)
    assert "non-finite step" in caplog.text
    assert "CG status 0" not in caplog.text
    monkeypatch.setattr("scipy.sparse.linalg.cg", lambda op, g, **kw: (np.zeros_like(g), 0))
    assert not _stationary(fit, None)
    assert "failed the residual test" in caplog.text


def test_precision_limited_conditional_refit(monkeypatch):
    from types import SimpleNamespace
    from rabbit_jax.fitter import ProfileFitError

    card = _card(2)
    fit = JaxFitter(card, Mu(card), _default_options(noBinByBinStat=True))
    # Exercise the optimizer-stop policy independently of SciPy's stop messages.
    result = SimpleNamespace(success=False, fun=1., jac=np.array([.01]),
                             hess=np.array([[1.e8]]), nit=1)
    monkeypatch.setattr(fit, "_minimize_unconstrained_leg", lambda *a, **kw: result)
    monkeypatch.setattr(fit, "loss_val_grad", lambda: (1., np.array([1., .01])))
    assert np.isfinite(fit.profiled_nll_at_poi("sig", 0.))
    fit.options.minimizerMaxiter = 1
    with pytest.raises(ProfileFitError, match="conditional"):
        fit.profiled_nll_at_poi("sig", 0.)
    # Invalid trust-region trials can have an infinite loss and a zero Jacobian.
    result.fun, result.jac[:] = np.inf, 0.
    with pytest.raises(ProfileFitError, match="conditional"):
        fit.profiled_nll_at_poi("sig", 0.)


@pytest.mark.parametrize("n", [64, 124, 512])
def test_stationarity_for_mixed_curvature_scales(n):
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    # The condition number is large enough that CG can need more than
    # two products per parameter. Both the optimum and its distance are known.
    diagonal = np.geomspace(1., 1.e6, n)
    gradient = np.full(n, 1.e-4)
    frozen = np.zeros(n + 1, dtype=bool)
    frozen[2] = True
    calls = []

    def hvp(direction):
        assert direction[2] == 0.
        calls.append(1)
        return np.insert(diagonal * direction[~frozen], 2, np.nan)

    fit = SimpleNamespace(npar=n + 1, frozen_mask=frozen, loss_hessp=hvp,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., np.insert(gradient, 2, np.nan)))
    assert .5 * np.sum(gradient**2 / diagonal) < 1.e-5
    assert _stationary(fit, None)
    assert len(calls) <= n
    gradient[0] = .01
    assert not _stationary(fit, None)


def test_stationarity_checks_flat_and_invalid_hvp_directions():
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    grad = np.array([1.e-4, 0.])
    weights = np.array([1., 0.])

    def hvp(p):
        return np.multiply(weights, p, out=np.zeros_like(p), where=p != 0.)

    fit = SimpleNamespace(npar=2, frozen_mask=np.zeros(2, bool), loss_hessp=hvp,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., grad))
    assert _stationary(fit, None)
    grad[1] = 1.e-4
    assert not _stationary(fit, None)
    grad[1] = 0.
    # The score does not probe this direction, but it can hide a saddle.
    for bad in (-1., np.nan, np.inf):
        weights[1] = bad
        assert not _stationary(fit, None)
