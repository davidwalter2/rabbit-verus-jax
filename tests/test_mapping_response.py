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


class _Identity:
    key = "bins"

    def compute_flat(self, x, y):
        return y


def _debiased(k, bb):
    from tests.test_loo_parity import _card

    card = _card(k)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
        mcStatDebias="kfold", mcStatDebiasCov="sandwich", allowNegativeParam=True,
        binByBinStatMode="lite" if bb == "none" else bb, binByBinStatType="gamma",
        noBinByBinStat=bb == "none", hvpBatch=1,
    ))
    fit.set_nobs(card.data_obs)
    return fit


@pytest.mark.parametrize("k,bb,state,expected", [
    (2, "none", "shift", 176.87703486184154),
    (2, "full", "shift", 150.94536239389274),
    (4, "lite", "shift", 410.83101626352004),
    (4, "lite", "fit", .3710851138415703),
    (4, "lite", "scaled", 3.785145724937366),
    (4, "lite", "aux", 60.99721844146883),
])
def test_debiased_mapping_covariance(k, bb, state, expected):
    """TF Rabbit 180879f1 _residuals_profiled on the partial-split card.

    The displaced points have both positive and negative eigenvalues in
    C - Sigma_prop. The fit has none positive and the halved covariance
    has two, testing the projection independently of the active rank.
    """
    fit = _debiased(k, bb)
    if state == "shift":
        fit.x = np.array([1.25, .45])
    elif state == "fit":
        fit.x = np.array([1.0366833687077666, -.6584976868680664])
    elif state == "aux":
        b0 = np.asarray(fit.bbstat.beta0)
        fit.bbstat.set_beta0(b0 * np.linspace(.8, 1.25, b0.size).reshape(b0.shape))
    cov = fit.compute_postfit_covariances("fisher")[-1]
    if state == "scaled":
        cov = .5 * cov
    chi2, ndf = fit.mapping_chi2(_Identity(), cov=cov)
    assert ndf == 4
    np.testing.assert_allclose(chi2, expected, rtol=1.e-10, atol=1.e-12)


def test_mapping_noise_is_shared_only_within_one_output(monkeypatch):
    from types import SimpleNamespace
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    args = SimpleNamespace(
        computeHistErrors=False, computeHistCov=False, computeHistImpacts=False,
        computeHistGaussianImpacts=False, saveHistsPerProcess=False, computeVariations=False,
        noChi2=False,
    )
    fit = _debiased(4, "lite")
    fit.x = np.array([1.25, .45])
    fit.cov = fit.compute_postfit_covariances("fisher")[-1]
    modes = fit._residual_template_modes
    calls = []

    def record(cov):
        calls.append(cov)
        return modes(cov)

    monkeypatch.setattr(fit, "_residual_template_modes", record)
    monkeypatch.setattr(cli, "_add_expected_hists_to_bucket", lambda *a, **kw: None)
    total = Sum()
    total.key = "sum"

    def run():
        output = {}
        cli._save_hists(args, [_Identity(), total], fit, output, prefit=False, profile=True)
        return output

    output = run()
    assert len(calls) == 1
    np.testing.assert_allclose(output["bins"]["chi2"], 410.83101626352004, rtol=1.e-10)
    np.testing.assert_allclose(output["sum"]["chi2"], 386.3115229990398, rtol=1.e-10)
    fit.x = np.array([1., 0.])
    fit.cov = .5 * fit.compute_postfit_covariances("fisher")[-1]
    np.testing.assert_allclose(run()["sum"]["chi2"], 1.085844059108624, rtol=1.e-10)
    assert len(calls) == 2
    args.noChi2 = True
    run()
    assert len(calls) == 2


def test_residual_modes_correlated_gaussian():
    """At fixed slope J, the completed residual covariance is V - J C J^T."""
    mu = np.array([10., 20.])
    observed = np.array([11., 17.])
    v = np.array([[12., 3.], [3., 18.]])
    precision = np.linalg.inv(v)
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], data_obs=observed, data_cov_inv=precision,
        norm=mu[:, None], sumw2=mu[:, None],
    )
    card.norm_folds = np.repeat(mu[None, :, None] / 2., 2, axis=0)
    card.sumw2_folds = card.norm_folds.copy()
    card.mcstat_fold_k = 2
    card.mcstat_fold_logk = "leave_one_out"
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
        covarianceFit=True, noBinByBinStat=True, mcStatDebias="kfold", allowNegativeParam=True,
    ))
    fit.set_nobs(observed)
    # For C below the inverse Fisher information I^-1, the response
    # accounts for C I C and leaves a positive remainder C - C I C.
    c = .25 / (mu @ precision @ mu)
    response = v - c * np.outer(mu, mu)
    residual = mu - observed
    expected = residual @ np.linalg.solve(response, residual)
    chi2, ndf = fit.mapping_chi2(_Identity(), cov=np.array([[c]]))
    assert ndf == 2
    np.testing.assert_allclose(chi2, expected, rtol=1.e-11)
    assert fit._residual_template_modes(np.zeros((1, 1))).shape == (1, 0)
