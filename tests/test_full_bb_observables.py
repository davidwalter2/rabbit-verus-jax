"""Cross-process BB uncertainty propagation against a dense independent solve."""

import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu


@pytest.mark.parametrize("kind,chisq", [
    ("normal-multiplicative", False), ("normal-additive", False),
    ("normal-multiplicative", True), ("normal-additive", True), ("gamma", False),
])
@pytest.mark.parametrize("profile", [False, True])
def test_process_covariance_and_impacts(kind, chisq, profile):
    norm = np.array([[30., 70.], [90., 20.], [12., 14.]])
    var = np.array([[25., 40.], [60., 0.], [0., 5.]])
    data = norm[:2].sum(axis=1)
    data_var = np.array([45., 63.]) if chisq else data
    compact = kind == "normal-multiplicative"
    card = FitInputData.from_arrays(
        procs=["sig", "bg"], signals=["sig"], data_obs=data, norm=norm,
        sumw2=var, data_var=data_var if chisq else None,
        betavar=np.array([[[2.], [-3.]]]) if compact else None,
        betavar_procs=np.array([0]) if compact else None,
    )
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
        binByBinStatMode="full", binByBinStatType=kind, chisqFit=chisq,
        allowNegativeParam=True,
    ))
    fit.set_nobs(data)
    # Use unit-normal constraint coordinates. At the Asimov point each
    # derivative is sqrt(MC variance), including for the gamma constraint.
    jac = np.diag(np.sqrt(var.ravel()))
    if compact:
        jac[4, [0, 2]] = [2., -3.]
    pred = jac[:4].reshape(2, 2, -1).sum(axis=1)
    precision = np.eye(6)
    if profile:
        precision += pred.T @ np.diag(1. / data_var) @ pred
    response = np.linalg.solve(precision, jac.T).T
    expected = response @ jac.T
    opts = dict(profile=profile, cov=np.zeros((1, 1)), chunk_size=2)
    obs, variances, actual, _, grouped, *_ = fit.expected_with_variance(
        lambda x, y: y, inclusive=False, compute_cov=True,
        compute_global_impacts=True, **opts,
    )
    np.testing.assert_allclose(obs, norm, atol=1.e-10)
    np.testing.assert_allclose(actual, expected, atol=1.e-10)
    np.testing.assert_allclose(variances.ravel(), np.diag(expected), atol=1.e-10)
    impacts = np.linalg.norm(response.reshape(6, 3, 2), axis=1)
    np.testing.assert_allclose(grouped[..., -2:].reshape(6, 2), impacts, atol=1.e-10)
    _, incl_var, *_ = fit.expected_with_variance(lambda x, y: y, inclusive=True, **opts)
    np.testing.assert_allclose(incl_var, np.diag(expected.reshape(3, 2, 3, 2).sum((1, 3))), atol=1.e-10)
