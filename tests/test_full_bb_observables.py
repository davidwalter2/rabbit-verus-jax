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


@pytest.mark.parametrize("k,mode,kind,legacy", [
    (2, "lite", "gamma", False),
    (4, "lite", "normal-multiplicative", False),
    (3, "full", "normal-additive", False),
    (4, "full", "gamma", False),
    (3, "lite", "gamma", True),
])
def test_jackknife_conditional_covariance(k, mode, kind, legacy):
    """Artificial partitions cannot change the full template's precision."""
    from tests.test_loo_parity import _card

    card = _card(k)
    if legacy:
        card.mcstat_fold_logk = None
    fit = JaxFitter(card, Mu(card), _default_options(
        mcStatDebias="kfold", binByBinStatMode=mode, binByBinStatType=kind,
        mcStatFoldMinKstat=0., mcStatFoldMaxDeviation=0.,
    ))
    counts = card.norm.sum(axis=1)
    variance = card.sumw2.sum(axis=1)
    fit.set_nobs(counts)
    # With the fit parameters fixed and Asimov counts, the prediction has
    # precision 1 / variance + 1 / counts for the same auxiliary measurement.
    single = variance * counts / (variance + counts)
    opts = dict(cov=np.zeros((fit.npar, fit.npar)), chunk_size=3)

    def check(profile, expect):
        _, var, cov, *_ = fit.expected_with_variance(
            lambda x, y: y, profile=profile, compute_cov=True, **opts
        )
        np.testing.assert_allclose(var, expect, rtol=1.e-11)
        np.testing.assert_allclose(cov, np.diag(expect), rtol=1.e-11, atol=1.e-12)

    check(False, variance)
    with fit._ordinary_likelihood():
        check(True, single)
    check(True, single)


@pytest.mark.parametrize("k", [2, 4])
def test_fold_covariance_from_fluctuations(k):
    """Propagate independent data and template fluctuations at fixed parameters."""
    norm = np.array([[90., 10.], [60., 30.], [20., 40.]])
    var = np.array([[30., 10.], [55., 35.], [16., 20.]])
    mu = norm.sum(axis=1)
    d = np.array([20., 52.])  # The last bin has no observation.
    card = FitInputData.from_arrays(
        procs=["sig", "bg"], signals=["sig"], data_obs=mu[:2],
        norm=norm, sumw2=var, data_var=d,
    )
    card.norm_folds = np.repeat(norm[None] / k, k, axis=0)
    card.sumw2_folds = np.repeat(var[None] / k, k, axis=0)
    card.mcstat_fold_k = k
    card.mcstat_fold_logk = "leave_one_out"
    fit = JaxFitter(card, Mu(card), _default_options(
        mcStatDebias="kfold", chisqFit=True,
        binByBinStatMode="full", binByBinStatType="normal-additive",
    ))
    fit.set_nobs(mu[:2], d)
    # Symmetric points with exactly unit covariance. Each total template is
    # the sum over k independent subsamples, regardless of the partition.
    n = len(d) + k * var.size
    shifts = np.vstack((np.eye(n), -np.eye(n))) * np.sqrt(n)
    obs = mu[:2] + shifts[:, :2] * np.sqrt(d)
    samples = shifts[:, 2:].reshape(2*n, k, *var.shape) * np.sqrt(var / k)
    templates = mu + samples.sum(axis=(1, 3))
    v = var.sum(axis=1)[:2]
    templates[:, :2] += (obs - templates[:, :2]) * (v / (v + d))
    expected = np.cov(templates, rowvar=False, ddof=0)
    np.testing.assert_allclose(expected[2, 2], var[2].sum())
    _, variances, actual, *_ = fit.expected_with_variance(
        lambda x, y: y, profile=True, compute_cov=True, cov=np.zeros((1, 1)),
    )
    np.testing.assert_allclose(variances[2], var[2].sum(), atol=1.e-11)
    np.testing.assert_allclose(actual, expected, atol=1.e-11)


@pytest.mark.parametrize("k", [2, 4, 8])
def test_masked_lite_gamma_fold_variance(k):
    """In the masked channel no data update can shrink the template error."""
    means = np.array([80., 120., 36.])
    norm = means[:, None]
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], norm=norm, sumw2=norm, data_obs=means[:2],
    )
    card.norm_folds = np.repeat(norm[None] / k, k, axis=0)
    card.sumw2_folds = card.norm_folds.copy()
    card.mcstat_fold_k = k
    card.mcstat_fold_logk = "leave_one_out"
    fit = JaxFitter(card, Mu(card), _default_options(
        mcStatDebias="kfold", binByBinStatMode="lite", binByBinStatType="gamma",
    ))
    fit.set_nobs(means[:2])
    for profile, expected in [(False, means), (True, [40., 60., 36.])]:
        _, var, cov, *_ = fit.expected_with_variance(
            lambda x, y: y, profile=profile, full=True, compute_cov=True, cov=np.zeros((1, 1)),
        )
        np.testing.assert_allclose(var, expected, atol=1.e-11, rtol=1.e-12)
        np.testing.assert_allclose(cov, np.diag(expected), atol=1.e-11, rtol=1.e-12)
