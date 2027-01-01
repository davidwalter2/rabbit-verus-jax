"""Compare mapping residual tests with independent Gaussian projections."""
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu


class Sum:
    def compute_flat(self, x, y):
        return y.sum().reshape((1,))


@pytest.mark.parametrize("bb", ["none", "lite", "full"])
@pytest.mark.parametrize("dense", [False, True])
def test_gaussian_mapping(bb, dense):
    norm = np.array([[40., 60.], [30., 30.]])
    var = np.array([[20., 80.], [18., 0.]])
    data = np.array([110., 55.])
    v = np.diag([100., 60.])
    if dense:
        v[0, 1] = v[1, 0] = 15.
    card = FitInputData.from_arrays(
        procs=["sig", "bg"], signals=["sig"], norm=norm, sumw2=var, data_obs=data,
        data_cov_inv=np.linalg.inv(v) if dense else None,
    )
    fit = JaxFitter(card, Mu(card), _default_options(
        chisqFit=not dense, covarianceFit=dense, noBinByBinStat=bb == "none",
        binByBinStatMode="full" if bb == "full" else "lite",
        binByBinStatType="normal-additive",
    ))
    fit.set_nobs(data, None if dense else np.diag(v))
    fit.freeze_params("sig")
    # Conditioning independent data and MC errors on their difference gives
    # aligned residuals V (V+S)^-1 r with covariance V (V+S)^-1 V.
    r = norm.sum(axis=1) - data
    total = v if bb == "none" else v + np.diag(var.sum(axis=1))
    residual = v @ np.linalg.solve(total, r)
    covariance = v @ np.linalg.solve(total, v)
    result = fit.chi2_mapping_response()
    np.testing.assert_allclose(result["res"], residual, atol=1.e-11)
    np.testing.assert_allclose(result["cov"], covariance, atol=1.e-10)
    np.testing.assert_allclose(result["chi2"], r @ np.linalg.solve(total, r))
    assert result["ndf"] == 2
    chi2, ndf = fit.mapping_chi2(Sum())
    np.testing.assert_allclose(chi2, residual.sum()**2 / covariance.sum())
    assert ndf == 1


def test_poisson_zero_observations_retain_mixed_derivative():
    n = np.array([0., 50.])
    mu = np.array([20., 40.])
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], norm=mu[:, None], sumw2=mu[:, None], data_obs=n,
    )
    fit = JaxFitter(card, Mu(card), _default_options(binByBinStatType="gamma"))
    fit.set_nobs(n)
    fit.freeze_params("sig")
    result = fit.chi2_mapping_response()
    pred = (n + mu) / 2.
    np.testing.assert_allclose(result["reference_variance"], pred)
    np.testing.assert_allclose(result["cov"], np.diag(pred * mu / (pred + mu)))
    assert result["ndf"] == len(mu)


@pytest.mark.parametrize("linear", [False, True])
def test_floating_parameter_removes_one_direction_and_requires_minimum(linear):
    n = np.array([22., 38.])
    mu = np.array([20., 40.])
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], norm=mu[:, None], data_obs=n, sumw2=mu[:, None],
    )
    fit = JaxFitter(card, Mu(card, allowNegativeParam=linear), _default_options(
        binByBinStatType="gamma", chisqFit=True, allowNegativeParam=linear,
    ))
    fit.set_nobs(n, mu)
    # For a gamma constraint the beta score at fixed x is a quadratic
    # x^2 beta^2 + (1 - x n/mu) beta - 1 = 0. Project the Gaussian
    # observation and local constraint fluctuations in joint score space.
    from scipy.optimize import brentq

    def conditional(x):
        linear = 1. - x * n / mu
        return 2. / (linear + np.sqrt(linear**2 + 4. * x**2))

    def gradient(x):
        beta = conditional(x)
        return np.dot(x * mu * beta - n, beta)

    optimum = brentq(gradient, .9, 1.1)
    for x in [1., optimum]:
        # Mu stores sqrt(signal strength) for nonnegative POIs.
        fit.x = np.array([x if linear else np.sqrt(x)])
        beta = conditional(x)
        residual = x * mu * beta - n
        root = np.sqrt(mu)
        # Independent dense reference, retaining both BB scores.
        scores = np.zeros((3, 4))
        scores[0, :2] = -beta * root
        scores[1:, :2] = np.diag(-x * root)
        scores[1:, 2:] = np.diag(root / beta)
        project = np.eye(4) - scores.T @ np.linalg.solve(scores @ scores.T, scores)
        expected = np.diag(root) @ project[:2, :2] @ np.diag(root)
        result = fit.chi2_mapping_response()
        assert result["ndf"] == 1
        np.testing.assert_allclose(result["res"], residual, atol=1.e-12)
        np.testing.assert_allclose(result["cov"], expected, atol=1.e-12)
        whitened = residual / root
        value = whitened @ np.linalg.pinv(project[:2, :2], hermitian=True) @ whitened
        np.testing.assert_allclose(result["chi2"], value, atol=1.e-12)
    fit.x = np.array([2.])
    with pytest.raises(ValueError, match="minimum"):
        fit.chi2_mapping_response()


def test_gaussian_floating_parameter_removes_one_direction_and_requires_minimum():
    n = np.array([22., 38.])
    mu = np.array([20., 40.])
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], norm=mu[:, None], data_obs=n, sumw2=mu[:, None],
    )
    fit = JaxFitter(card, Mu(card), _default_options(binByBinStatType="normal-additive", chisqFit=True))
    fit.set_nobs(n, mu)
    result = fit.chi2_mapping_response()
    assert result["ndf"] == 1
    np.testing.assert_allclose(result["chi2"], np.sum((n - mu)**2 / (2. * mu)))
    fit.x = np.array([2.])
    with pytest.raises(ValueError, match="minimum"):
        fit.chi2_mapping_response()


@pytest.mark.parametrize("factor", [.227, 34., 760.])
@pytest.mark.parametrize("bb", ["none", "lite", "full"])
def test_poisson_mapping_ignores_saved_data_variance(factor, bb):
    n = np.array([15., 30., 21., 11.])
    mu = np.array([17., 27., 22., 10.])
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], norm=mu[:, None], sumw2=mu[:, None],
        data_obs=n,
    )
    opts = _default_options(noBinByBinStat=bb == "none",
                            binByBinStatMode="lite" if bb == "none" else bb,
                            binByBinStatType="gamma")
    bare = JaxFitter(card, Mu(card), opts)
    bare.freeze_params("sig")
    expected = bare.chi2_mapping_response()
    card.data_var = n * factor
    fit = JaxFitter(card, Mu(card), opts)
    fit.freeze_params("sig")
    for load in (False, True):
        if load:
            fit.set_nobs(n, card.data_var)
        assert fit.varnobs_np is None and fit._varnobs_j is None
        result = fit.chi2_mapping_response()
        for key in ("reference_variance", "cov", "chi2"):
            np.testing.assert_allclose(result[key], expected[key], atol=1.e-10)
        if bb == "none":
            np.testing.assert_allclose(result["chi2"], np.sum((mu - n)**2 / mu))
        np.testing.assert_allclose(fit.mapping_chi2(Sum()), bare.mapping_chi2(Sum()))
    np.testing.assert_array_equal(card.data_var, n * factor)


@pytest.mark.parametrize("mode", ["mc", "data"])
def test_gaussian_mapping_uses_selected_variance_across_datasets(mode):
    n = np.array([15., 30.])
    mc_var = np.array([25., 40.])
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], norm=n[:, None], sumw2=mc_var[:, None],
        data_obs=n,
    )
    card.data_var = n * 3.
    fit = JaxFitter(card, Mu(card), _default_options(
        chisqFit=True, chisqVariance=mode, noBinByBinStat=True,
    ))
    fit.freeze_params("sig")
    for data_var in (card.data_var, n * .227, None):
        fit.set_nobs(n, data_var)
        expected = mc_var if mode == "mc" else (n if data_var is None else data_var)
        np.testing.assert_allclose(fit.varnobs_np, expected)
        np.testing.assert_allclose(fit.chi2_mapping_response()["reference_variance"], expected)
