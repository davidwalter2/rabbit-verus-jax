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
