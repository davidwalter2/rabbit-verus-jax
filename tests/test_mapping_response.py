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


def _debiased(k, bb, batch=1):
    from tests.test_loo_parity import _card

    card = _card(k)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
        mcStatDebias="kfold", mcStatDebiasCov="sandwich", allowNegativeParam=True,
        binByBinStatMode="lite" if bb == "none" else bb, binByBinStatType="gamma",
        noBinByBinStat=bb == "none", hvpBatch=batch,
    ))
    fit.set_nobs(card.data_obs)
    return fit


@pytest.mark.parametrize("k,bb,state,stock,expected", [
    (2, "none", "shift", 176.87703486184154, 167.24267665232935),
    (2, "full", "shift", 150.94536239389274, 153.41964909865385),
    (4, "lite", "shift", 410.83101626352004, 392.0837655732777),
    (4, "lite", "fit", .3710851138415703, .4553579243945278),
    (4, "lite", "scaled", 3.785145724937366, 565.3067095743212),
    (4, "lite", "aux", 60.99721844146883, 91.02169631575973),
])
def test_debiased_mapping_covariance(k, bb, state, stock, expected):
    """Four-bin partial split. First reference is TensorFlow Rabbit 180879f1.

    For the second, evaluate TF _dxdvars at the inverse Fisher bread
    and restore the reported covariance before evaluating the remainder.
    The scaled case changes only the reported covariance.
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
    # Negative control. Substituting the sandwich for the fit response
    # must reproduce the unmodified TF calculation, including the PSD cut.
    fit.cov_curv = cov
    wrong, ndf = fit.mapping_chi2(_Identity(), cov=cov)
    assert ndf == 4
    np.testing.assert_allclose(wrong, stock, rtol=1.e-10, atol=1.e-12)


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
    modes = fit._residual_response_modes
    calls = []

    def record(cov):
        calls.append(cov)
        return modes(cov)

    monkeypatch.setattr(fit, "_residual_response_modes", record)
    monkeypatch.setattr(cli, "_add_expected_hists_to_bucket", lambda *a, **kw: None)
    total = Sum()
    total.key = "sum"

    def run():
        output = {}
        cli._save_hists(args, [_Identity(), total], fit, output, prefit=False, profile=True)
        return output

    output = run()
    assert len(calls) == 1
    np.testing.assert_allclose(output["bins"]["chi2"], 392.0837655732777, rtol=1.e-10)
    np.testing.assert_allclose(output["sum"]["chi2"], 383.6425276741691, rtol=1.e-10)
    fit.x = np.array([1., 0.])
    fit.cov = .5 * fit.compute_postfit_covariances("fisher")[-1]
    np.testing.assert_allclose(run()["sum"]["chi2"], 258.90733144924144, rtol=1.e-10)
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
    assert fit._residual_response_modes(np.zeros((1, 1)))[1].shape == (1, 0)


@pytest.mark.parametrize("k", [2, 4, 8])
def test_quadratic_response_from_refits(k):
    """One strength, Gaussian data, fixed background and no BB parameters."""
    t = np.array([100., 80., 60.])
    background = np.array([150., 130., 155.])
    d = np.full_like(t, 100.)
    gap = .45 * t / k
    folds = t / k + (-1.) ** np.arange(k)[:, None] * gap
    # The observed sum of squared contrasts equals (k-1) v in each bin.
    v = k / (k - 1) * gap**2
    a = t @ (t / d)
    weight = k / (k - 1)
    h = a - weight * np.sum((folds - t / k)**2 / d)
    data = background + (h / a) * t + np.array([-4., 5., 0.])
    card = FitInputData.from_arrays(
        procs=["sig", "bkg"], signals=["sig"], data_obs=data,
        norm=np.stack([t, background], axis=-1), sumw2=np.stack([k * v, 0. * v], axis=-1),
    )
    card.norm_folds = np.stack([folds, np.broadcast_to(background / k, folds.shape)], axis=-1)
    card.sumw2_folds = np.stack([np.broadcast_to(v, folds.shape), np.zeros_like(folds)], axis=-1)
    card.mcstat_fold_k = k
    card.mcstat_fold_logk = "leave_one_out"
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
        chisqFit=True, noBinByBinStat=True, allowNegativeParam=True,
        mcStatDebias="kfold", mcStatDebiasCov="sandwich", covMode="fisher",
    ))
    fit.set_nobs(data, d)
    fit.minimize(mcstat_warm_start=False)
    chi2, ndf = fit.mapping_chi2(_Identity())
    assert ndf == 3
    np.testing.assert_allclose(fit.x, [1.], rtol=1.e-10)
    stat = fit.gaussian_global_impact_group_labels().index("stat")
    impact = fit.gaussian_global_impacts_parms()[1][0, stat]
    _, hist = fit.expected_events(_Identity(), compute_gaussian_global_impacts=True)
    # The six data fluctuations have exactly the input covariance. The
    # minimizing strength is linear in the data, so refitting is exact.
    shifts = np.vstack([np.eye(3), -np.eye(3)]) * np.sqrt(3 * d)
    residuals = []
    for delta in shifts:
        fit.set_nobs(data + delta, d)
        fit.minimize(mcstat_warm_start=False, compute_postfit=False)
        np.testing.assert_allclose(fit.x, [(data + delta - background) @ (t / d) / h], atol=1.e-11, rtol=1.e-10)
        residuals.append(t * (fit.x[0] - 1.) - delta)
    shifted = np.asarray(residuals) + shifts
    width = np.std(shifted, axis=0)
    np.testing.assert_allclose(impact, width[0] / t[0], rtol=1.e-9)
    np.testing.assert_allclose(hist[5][:, stat], width, rtol=1.e-9)
    # In addition the score contains -weight times the sum of the
    # squared MC contrasts divided by d. Each square has variance 2 v^2.
    split = 2 * weight**2 * (k - 1) * np.sum((v / d)**2)
    covariance = np.asarray(residuals).T @ residuals / len(shifts) + np.outer(t, t) * split / h**2
    r = t + background - data
    np.testing.assert_allclose(chi2, r @ np.linalg.solve(covariance, r), rtol=1.e-10)


def test_external_residual_response_and_batching(tmp_path):
    import h5py

    fit = _debiased(4, "lite", batch=None)
    fit.covMode = "fisher"
    fit.x = np.array([1.25, .45])
    fit.compute_postfit_covariances()
    param = fit.gaussian_global_impacts_parms()[0]
    path = tmp_path / "saved.h5"
    with h5py.File(path, "w") as saved:
        saved["x"] = fit.x
        saved["parms"] = np.asarray(fit.parms, dtype="S")
        saved["cov"] = fit.cov
    fit.x = np.array([1., 0.])
    fit.compute_postfit_covariances()
    fit.load_fitresult(path)
    assert fit.cov_curv is None and fit.bread is None
    fit.edmval, fit.status = 7., 1
    original = fit.cov
    chi2, ndf = fit.mapping_chi2(_Identity())
    assert ndf == 4
    np.testing.assert_allclose(chi2, 392.0837655732777, rtol=1.e-10)
    np.testing.assert_allclose(fit.gaussian_global_impacts_parms()[0], param, rtol=1.e-11)
    assert fit.cov is original and fit.cov_curv is None and fit.bread is None
    assert fit.edmval == 7. and fit.status == 1
    fit.options.noHessian = True
    with pytest.raises(ValueError, match="needs curvature"):
        fit.mapping_chi2(_Identity())
    with pytest.raises(ValueError, match="Gaussian impact calculation needs curvature"):
        fit.gaussian_global_impacts_parms()
    fit.external_cov_mask[0] = False
    with pytest.raises(ValueError, match="Incomplete external"):
        fit.gaussian_global_impacts_parms()
    with pytest.raises(ValueError, match="Incomplete external"):
        fit.mapping_chi2(_Identity())
    fit.external_cov_loaded = False
    fit.cov = np.zeros_like(original)
    with pytest.raises(ValueError, match="floating parameters"):
        fit.mapping_chi2(_Identity())


def test_residual_eigh_and_fallback(monkeypatch):
    import jax
    from rabbit_jax import observables as obs

    # Off-diagonal response, mixed-sign remainder. Compare the projection
    # matrices since eigenvectors need not agree in sign.
    c = np.array([[2., .4], [.4, 1.]])
    response = np.array([[.25, .125], [.125, .5]])
    v = np.array([[2., 1.], [1., 12.]])
    device = jax.local_devices()[0]
    monkeypatch.setattr(obs, "_residual_device", lambda n, opts: device)
    eigenvalues, q = obs._device_spectrum(c, response, v, None)
    want = c - response @ v @ response.T
    assert eigenvalues[0] < 0. < eigenvalues[1]
    np.testing.assert_allclose((q * eigenvalues) @ q.T, want, rtol=1.e-12, atol=1.e-14)
    np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1.e-14)
    fit = _debiased(4, "lite")
    fit.x = np.array([1.25, .45])
    fit.compute_postfit_covariances("fisher")
    _, reference = fit._residual_response_modes(fit.cov)
    assert reference.shape[1] > 0

    def fail(*args):
        raise RuntimeError("RESOURCE_EXHAUSTED")

    for eig in (fail, lambda *args: (np.ones(2), np.full((2, 2), np.nan))):
        monkeypatch.setattr(obs, "_residual_eigh", eig)
        _, actual = fit._residual_response_modes(fit.cov)
        np.testing.assert_allclose(actual @ actual.T, reference @ reference.T, rtol=1.e-11, atol=1.e-14)

    def unrelated(*args):
        raise RuntimeError("unrelated")

    monkeypatch.setattr(obs, "_residual_eigh", unrelated)
    with pytest.raises(RuntimeError, match="unrelated"):
        obs._device_spectrum(c, response, v, None)


def test_residual_budget_and_device(monkeypatch):
    from types import SimpleNamespace
    from rabbit_jax import observables as obs
    gpu = SimpleNamespace(platform="gpu")
    other = SimpleNamespace(platform="gpu")
    cpu = SimpleNamespace(platform="cpu")
    calls = []

    def memory(devices):
        calls.append(devices)
        return free

    monkeypatch.setattr(obs._shards, "devices", lambda opts: opts)
    monkeypatch.setattr(obs._shards, "free_memory", memory)
    assert obs._residual_device(511, (gpu,)) is None
    assert obs._residual_device(512, (cpu,)) is None
    assert obs._residual_device(16384, (gpu,)) is None
    assert not calls
    budget = 24 * 512**2 * 8
    for free in (None, 0, budget - 1):
        assert obs._residual_device(512, (gpu, other)) is None
    free = budget
    assert obs._residual_device(512, (gpu, other)) is gpu
    assert len(calls) == 4
    assert all(len(selected) == 1 and selected[0] is gpu for selected in calls)


def test_residual_score_reuse_and_invalidation():
    fit = _debiased(4, "lite")
    fit.x = np.array([1.25, .45])
    fit.compute_postfit_covariances("fisher")
    scorer = fit._jit_residual_scores
    _, modes0 = fit._residual_response_modes(fit.cov)
    fit.set_nobs(.8 * fit.nobs_np)
    _, modes1 = fit._residual_response_modes(fit.cov)
    assert fit._jit_residual_scores is scorer
    assert not np.allclose(modes0 @ modes0.T, modes1 @ modes1.T)
    fit._build_jit_kernels()
    assert fit._jit_residual_scores is not scorer
    _, rebuilt = fit._residual_response_modes(fit.cov)
    np.testing.assert_allclose(modes1 @ modes1.T, rebuilt @ rebuilt.T, rtol=1.e-12, atol=1.e-15)


@pytest.mark.parametrize("mode", ["observed", "fisher"])
@pytest.mark.parametrize("bb", ["full", "lite"])
def test_gaussian_impact_parameter_and_yield_response(mode, bb):
    fit = _debiased(4, bb)
    fit.x = np.array([1.25, .45])
    _, _, a, c = fit.compute_postfit_covariances(mode)
    assert not np.allclose(a[:, 1], c[:, 1])
    # The gradient w.r.t. the centre of a unit Gaussian prior is -e_1.
    np.testing.assert_array_equal(fit.cw_np, [0., 1.])
    param = fit.gaussian_global_impacts_parms()[0]
    np.testing.assert_allclose(param[:, 1], a[:1, 1], rtol=1.e-11)
    # Test the implicit shift of the fitted prediction, including the
    # BB response, by differentiating along the inverse-curvature column.
    step = 1.e-5
    dy = (fit.expected_yield(fit.x + step * a[:, 1], profile=True)
          - fit.expected_yield(fit.x - step * a[:, 1], profile=True)) / (2 * step)
    fun = _Identity().compute_flat
    out = fit.expected_with_variance(fun, profile=True, compute_cov=True,
                                     compute_gaussian_global_impacts=True)
    np.testing.assert_allclose(out[-2][:, 1], dy, rtol=1.e-7, atol=1.e-8)
    usual = fit.expected_with_variance(fun, profile=True, compute_cov=True)
    np.testing.assert_array_equal(out[2], usual[2])
    # A caller can provide an explicit response independently of fit state.
    custom = fit.expected_with_variance(fun, profile=True, cov=a * .5,
                                        compute_gaussian_global_impacts=True)
    np.testing.assert_allclose(custom[-2][:, 1], .5 * dy, rtol=1.e-7, atol=1.e-8)
    np.testing.assert_allclose(fit.gaussian_global_impacts_parms(cov=a * .5)[0], .5 * param)
    np.testing.assert_array_equal(fit.cov, c)


def test_saved_gaussian_impact_cli_reuses_response(tmp_path, monkeypatch):
    import h5py
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    fit = _debiased(4, "lite", batch=None)
    fit.covMode = "fisher"
    fit.x = np.array([1.25, .45])
    fit.compute_postfit_covariances()
    expected = fit.gaussian_global_impacts_parms()
    ref = fit.expected_with_variance(_Identity().compute_flat, profile=True,
                                     compute_gaussian_global_impacts=True)
    saved_cov = fit.cov.copy()
    path = tmp_path / "external.h5"
    with h5py.File(path, "w") as saved:
        saved["x"] = fit.x
        saved["parms"] = np.asarray(fit.parms, dtype="S")
        saved["cov"] = saved_cov

    args = cli.make_parser().parse_args([
        "input.hdf5", "--externalPostfit", str(path), "--noFit", "--saveHists",
        "--mcStatDebias", "kfold", "--mcStatDebiasCov", "sandwich", "--covMode", "fisher",
        "--gaussianGlobalImpacts", "--computeHistGaussianImpacts",
    ])

    calls, hists = [], {}
    recover = fit.compute_postfit_covariances

    def count(*a, **kw):
        calls.append(kw.get("keep_external_cov"))
        return recover(*a, **kw)

    class Bins(_Identity):
        def get_data(self, counts, **kwargs):
            return counts, counts, np.diag(counts)

    def capture(*a, **kw):
        hists[kw["prefit"]] = kw

    monkeypatch.setattr(fit, "compute_postfit_covariances", count)
    monkeypatch.setattr(cli, "_save_observed_hists", lambda *a: None)
    monkeypatch.setattr(cli, "_add_expected_hists_to_bucket", capture)
    result = cli._run_single_jax_dataset(
        fit, fit.indata, args, dataset_kind="data", nobs=fit.indata.data_obs,
        varnobs=None, do_blinding=False, mappings=[Bins()],
    )
    assert calls == [True]
    assert fit.cov_curv is None and fit.bread is None
    np.testing.assert_array_equal(fit.cov, saved_cov)
    np.testing.assert_allclose(result["gaussian_global_impacts"], expected[0], rtol=1.e-11)
    np.testing.assert_allclose(result["gaussian_global_impacts_grouped"], expected[1], rtol=1.e-11)
    np.testing.assert_allclose(hists[False]["gaussian_impacts"], ref[-2], rtol=1.e-11)
    np.testing.assert_allclose(hists[False]["gaussian_impacts_grouped"], ref[-1], rtol=1.e-11)
    assert np.all(np.isfinite(hists[True]["gaussian_impacts"]))
    np.testing.assert_allclose(result["mappings"]["bins"]["chi2"], 392.0837655732777, rtol=1.e-10)


@pytest.mark.parametrize("case", ["partial_scan", "partial_significance", "partial_fixed", "snapshot_no_hessian",
                                  "snapshot_no_edm", "refit_no_hessian", "refit", "frozen"])
def test_profiled_chi2_needs_a_postfit_response(case, tmp_path, monkeypatch, caplog):
    import h5py
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    fit = _debiased(4, "lite", batch=None)
    fit.covMode = "fisher"
    if case == "refit_no_hessian":
        fit.mcStatDebiasCov = "curvature"
    path = tmp_path / "previous.h5"
    n = 1 if case.startswith("partial") or case == "refit" else fit.npar
    with h5py.File(path, "w") as saved:
        saved["x"] = fit.x[:n]
        saved["parms"] = np.asarray(fit.parms[:n], dtype="S")
        if not case.startswith("snapshot"):
            saved["cov"] = np.eye(n) * .25

    extras = {
        "partial_scan": ["--noFit", "--scan", "sig", "--scanPoints", "1"],
        "partial_significance": ["--noFit", "--significance", "sig"],
        "partial_fixed": ["--noFit", "--noPostfitProfileBB"],
        "snapshot_no_hessian": ["--noFit", "--noHessian"],
        "snapshot_no_edm": ["--noFit", "--noEDM"],
        "refit_no_hessian": ["--noHessian"], "refit": [],
        "frozen": ["--noFit"],
    }
    args = cli.make_parser().parse_args([
        "input.hdf5", "--saveHists", "--externalPostfit", str(path), "--covMode", "fisher",
        "--mcStatDebias", "kfold", "--mcStatDebiasCov", fit.mcStatDebiasCov, *extras[case],
    ])
    fit.options.noHessian = args.noHessian
    fit.options.noEDM = args.noEDM
    if case == "frozen":
        fit.freeze_params("tilt")

    class Bins(_Identity):
        def get_data(self, counts, **kwargs):
            return counts, counts, np.diag(counts)

    monkeypatch.setattr(cli, "_save_observed_hists", lambda *a: None)
    monkeypatch.setattr(cli, "_add_expected_hists_to_bucket", lambda *a, **kw: None)
    result = cli._run_single_jax_dataset(
        fit, fit.indata, args, dataset_kind="data", nobs=fit.indata.data_obs,
        varnobs=None, do_blinding=False, mappings=[Bins()],
    )
    output = result["mappings"]["bins"]
    assert np.isfinite(output["chi2_prefit"])
    if case == "refit":
        assert np.isfinite(output["chi2"])
        assert not fit.external_cov_loaded and fit.external_cov_mask is None
    else:
        assert "chi2" not in output
        assert result["cov"] is None and result["covstatus"] == 0
        if case.startswith("snapshot"):
            assert np.isnan(result["variances"]).all()
        if case.startswith("partial"):
            assert np.isfinite(result["variances"][0]) and np.isnan(result["variances"][1])
        assert "Failed to compute chi2" in caplog.text
        if case == "refit_no_hessian":
            assert not fit.external_cov_loaded and fit.external_cov_mask is None
            assert np.isnan(result["variances"]).all()
        if case.startswith("partial"):
            assert fit.external_cov_loaded
            np.testing.assert_array_equal(fit.external_cov_mask, [True, False])
        # A second pass must not reinterpret the missing rows as a
        # complete postfit covariance. Exercise both HDF5 backends.
        from rabbit import io_tools
        exported = tmp_path / "copy.hdf5"
        io_tools.write_fitresults_hdf5(exported, {"results": result}, {})
        with h5py.File(exported) as saved:
            reread = io_tools.get_fitresult(saved)
            assert "cov" not in reread
            if case == "refit_no_hessian":
                assert np.isnan(reread["parms"].get().variances()).all()
            if case.startswith("partial"):
                widths = reread["parms"].get().variances()
                assert np.isfinite(widths[0]) and np.isnan(widths[1])
        fit.load_fitresult(exported)
        assert not fit.external_cov_loaded and fit.external_cov_mask is None


@pytest.mark.parametrize("debias,mode,cov_mode", [
    ("kfold", "curvature", "fisher"), ("kfold", "sandwich", "fisher"),
    ("none", "curvature", "fisher"), ("none", "curvature", "sandwich"),
])
@pytest.mark.parametrize("fixed_beta,free_tilt", [(False, False), (True, False), (True, True)])
def test_reload_impact_consistency(debias, mode, cov_mode, fixed_beta, free_tilt, tmp_path, monkeypatch):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    import h5py
    import hist
    from rabbit import io_tools
    cli = _load_rabbit_fit_module()
    captured = {}

    add_hist = cli._add_expected_hists_to_bucket

    class Bins(_Identity):
        channel_info = {"ch0": {"axes": [hist.axis.Integer(0, 4, name="bin", flow=False)]}}

        def get_data(self, counts, **kwargs):
            return counts, counts, np.diag(counts)

    def capture(*a, **kw):
        if not kw["prefit"]:
            captured.update(kw, central=np.asarray(a[3]).copy())
        add_hist(*a, **kw)

    monkeypatch.setattr(cli, "_save_observed_hists", lambda *a: None)
    monkeypatch.setattr(cli, "_add_expected_hists_to_bucket", capture)

    def run(extras):
        from tests.test_loo_parity import _card
        captured.clear()
        card = _card(4)
        if free_tilt:
            # Include a nonlinear direction in the fixed-beta statistical block.
            card.constraintweights = np.zeros(1)
        fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
            mcStatDebias=debias, mcStatDebiasCov=mode, covMode=cov_mode, allowNegativeParam=True,
            binByBinStatMode="lite", binByBinStatType="gamma",
        ))
        fit.set_nobs(card.data_obs)
        args = cli.make_parser().parse_args([
            "input.hdf5", "--saveHists", "--covMode", cov_mode,
            *(["--noPostfitProfileBB"] if fixed_beta else []),
            "--mcStatDebias", debias, "--mcStatDebiasCov", mode,
            "--doImpacts", "--globalImpacts", "--computeHistImpacts",
            "--computeHistErrors", "--computeHistCov", "--computeHistGaussianImpacts",
            "--gaussianGlobalImpacts", *extras,
        ])
        out = cli._run_single_jax_dataset(
            fit, fit.indata, args, dataset_kind="data", nobs=fit.indata.data_obs,
            varnobs=None, do_blinding=False, mappings=[Bins()],
        )
        return fit, out, captured.copy()

    original, control, h0 = run([])
    if fixed_beta:
        centre = original._expected_yield_at(
            original.x, profile=False, fixed_beta=original.bbstat.beta0,
        )
        np.testing.assert_allclose(h0["central"], centre, rtol=1.e-12)
        # A fresh fit still holds its profiled beta after saving these plots.
        beta = np.asarray(original.bbstat.beta).copy()
        assert not np.allclose(beta, original.bbstat.beta0)
        original._profile_beta()
        np.testing.assert_array_equal(original.bbstat.beta, beta)
    path = tmp_path / "results.h5"
    io_tools.write_fitresults_hdf5(path, {"results": control}, {})

    for flags in ([], ["--scan", "sig", "--scanPoints", "1"]):
        restored, result, h1 = run(["--externalPostfit", str(path), "--noFit", *flags])
        np.testing.assert_array_equal(restored.x, original.x)
        np.testing.assert_array_equal(restored.cov, original.cov)
        assert h1["has_mcstat_extra"] == h0["has_mcstat_extra"] == (debias == "kfold")
        for key in ("impact_group_labels", "global_impact_group_labels"):
            assert result[key] == control[key]
            if debias == "kfold":
                assert result[key][-2:] == ["mcStatDebias", "mcStat"]
        for key in ("impacts", "impacts_grouped", "global_impacts", "global_impacts_grouped",
                    "gaussian_global_impacts", "gaussian_global_impacts_grouped"):
            np.testing.assert_allclose(result[key], control[key], rtol=1.e-10, atol=1.e-13)
        for key in ("central", "impacts", "impacts_grouped", "gaussian_impacts", "gaussian_impacts_grouped",
                    "var", "cov"):
            np.testing.assert_allclose(h1[key], h0[key], rtol=1.e-10, atol=1.e-13)
        assert result["mappings"]["bins"]["chi2"] == pytest.approx(
            control["mappings"]["bins"]["chi2"], rel=1.e-10)

    copy = tmp_path / "copy.h5"
    io_tools.write_fitresults_hdf5(copy, {"results": result}, {})
    with h5py.File(copy) as f:
        saved_result = io_tools.get_fitresult(f)
        channel = saved_result["mappings"]["bins"]["channels"]["ch0"]
        for key, labels in (("impacts_grouped", "impact_group_labels"),
                            ("global_impacts_grouped", "global_impact_group_labels")):
            grouped = saved_result[key].get()
            assert list(grouped.axes["impacts"]) == control[labels]
            np.testing.assert_allclose(grouped.values(), control[key], rtol=1.e-10, atol=1.e-13)
        hist_imp = channel["hist_postfit_inclusive_global_impacts_grouped"].get()
        assert list(hist_imp.axes["impacts"]) == original.global_impact_group_labels(
            has_mcstat_extra=(debias == "kfold"))
        np.testing.assert_allclose(hist_imp.values(), h0["impacts_grouped"], rtol=1.e-10, atol=1.e-13)

    # These outputs require the full matrix, even when a scan only uses
    # one target and its coverage check has succeeded.
    path = tmp_path / "partial.h5"
    with h5py.File(path, "w") as saved:
        saved["x"] = original.x[:1]
        saved["parms"] = np.asarray(original.parms[:1], dtype="S")
        saved["cov"] = original.cov[:1, :1]
    with pytest.raises(ValueError, match="complete postfit covariance"):
        run(["--externalPostfit", str(path), "--noFit", "--scan", "sig", "--scanPoints", "1"])


def test_saved_frozen_parameter_cannot_be_released_without_refit(tmp_path, monkeypatch, caplog):
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    path = tmp_path / "frozen.h5"
    monkeypatch.setattr(cli, "_save_observed_hists", lambda *a: None)
    monkeypatch.setattr(cli, "_add_expected_hists_to_bucket", lambda *a, **kw: None)

    class Bins(_Identity):
        def get_data(self, counts, **kwargs):
            return counts, counts, np.diag(counts)

    def run(freeze, flags):
        fit = _debiased(4, "lite", batch=None)
        fit.covMode = "fisher"
        if freeze:
            fit.freeze_params("tilt")
        args = cli.make_parser().parse_args([
            "input.hdf5", "--saveHists", "--covMode", "fisher", "--mcStatDebias", "kfold",
            "--mcStatDebiasCov", "sandwich", *flags,
        ])
        return cli._run_single_jax_dataset(
            fit, fit.indata, args, dataset_kind="data", nobs=fit.indata.data_obs,
            varnobs=None, do_blinding=False, mappings=[Bins()],
        )

    original = run(True, [])
    assert original["cov"][1, 1] == 0.
    io_tools.write_fitresults_hdf5(path, {"results": original}, {})
    restore = ["--externalPostfit", str(path), "--noFit"]
    same = run(True, restore)
    np.testing.assert_array_equal(same["cov"], original["cov"])
    assert same["mappings"]["bins"]["chi2"] == pytest.approx(
        original["mappings"]["bins"]["chi2"], rel=1.e-10)
    released = run(False, restore)
    assert "chi2" not in released["mappings"]["bins"]
    assert "frozen parameters" in caplog.text
    assert released["cov"] is None and released["covstatus"] == 0
    assert np.isnan(released["variances"][1])
    with pytest.raises(ValueError, match="complete postfit covariance"):
        run(False, restore + ["--globalImpacts"])
    refit = run(False, ["--externalPostfit", str(path)])
    assert refit["covstatus"] == 3 and refit["cov"][1, 1] > 0.
    assert np.isfinite(refit["mappings"]["bins"]["chi2"])


@pytest.mark.parametrize("debias", ["none", "continuousM"])
def test_sandwich_impact_response(tmp_path, debias):
    """The covariance of a misspecified fit differs from its sensitivity."""
    import h5py
    from tests.test_loo_parity import _card

    card = _card(4)

    if debias == "continuousM":
        card.external_terms = [dict(name="mcstat", params=["tilt"], grad_values=None,
                                    hess_dense=np.array([[-.02]]), hess_sparse=None,
                                    const=0., lognorm=0., mcstat_variance="bare")]

    def make_fit():
        fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
            covMode="sandwich" if debias == "none" else "observed",
            mcStatDebias=debias, mcStatDebiasCov="sandwich",
            allowNegativeParam=True, noBinByBinStat=True,
        ))
        fit.set_nobs(card.data_obs)
        return fit

    fit = make_fit()
    fit.minimize(method="trust-exact")
    assert fit.status == 0 and fit.mcstat_debias_active == (debias != "none")
    a, c = fit.cov_curv.copy(), fit.cov.copy()
    # The tilt has a unit Gaussian prior. Moving its centre shifts
    # the score by -e_1 and moves the optimum by A e_1.
    np.testing.assert_array_equal(fit.cw_np, [0., 1.])
    assert not np.isclose(a[0, 1], c[0, 1])
    shift, step = a[:, 1], 1.e-5
    delta = (fit.expected_yield(fit.x + step * shift)
             - fit.expected_yield(fit.x - step * shift)) / (2 * step)
    path = tmp_path / "sandwich.h5"
    with h5py.File(path, "w") as h:
        h["parms"] = np.asarray(fit.parms, dtype="S")
        h["x"] = fit.x
        h["cov"] = c
    restored = make_fit()
    restored.load_fitresult(path)
    assert restored.cov_curv is None
    for f in (fit, restored):
        params = f.gaussian_global_impacts_parms()[0]
        np.testing.assert_allclose(params[0, 1], shift[0], rtol=1.e-10)
        likelihood = f.global_impacts_parms()[0]
        np.testing.assert_allclose(likelihood[0, 1], shift[0], rtol=1.e-10)
        fun = _Identity().compute_flat
        hists = f.expected_with_variance(fun, profile=True, compute_cov=True,
                                         compute_gaussian_global_impacts=True, compute_global_impacts=True)
        np.testing.assert_allclose(hists[-2][:, 1], delta, rtol=1.e-7, atol=1.e-8)
        np.testing.assert_allclose(hists[3][:, 1], delta, rtol=1.e-7, atol=1.e-8)
        alone = f.expected_with_variance(fun, profile=True, compute_global_impacts=True)
        np.testing.assert_allclose(alone[3][:, 1], delta, rtol=1.e-7, atol=1.e-8)
        unchanged = f.expected_with_variance(fun, profile=True, compute_cov=True)
        np.testing.assert_array_equal(hists[2], unchanged[2])
        np.testing.assert_array_equal(f.cov, c)
        manual = f.gaussian_global_impacts_parms(cov=c)[0]
        np.testing.assert_allclose(manual[0, 1], c[0, 1], rtol=1.e-10)
    assert restored.cov_curv is None


@pytest.mark.parametrize("no_hessian", [False, True])
def test_prefit_only_omits_parameter_impacts(no_hessian, monkeypatch):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    fit = _debiased(4, "lite", batch=None)
    args = cli.make_parser().parse_args([
        "input.h5", "--prefitOnly", "--mcStatDebias", "kfold", "--saveHists",
        "--doImpacts", "--globalImpacts", "--gaussianGlobalImpacts",
        "--computeHistErrors", "--computeHistGaussianImpacts",
        *(["--noHessian"] if no_hessian else []),
    ])
    cli._check_hessian_options(args, cli.make_parser())
    hists = []
    class Bins(_Identity):
        has_data = False

    monkeypatch.setattr(cli, "_save_observed_hists", lambda *a: None)
    monkeypatch.setattr(cli, "_add_expected_hists_to_bucket", lambda *a, **kw: hists.append(kw))
    result = cli._run_single_jax_dataset(
        fit, fit.indata, args, dataset_kind="data", nobs=fit.indata.data_obs,
        varnobs=None, do_blinding=False, mappings=[Bins()],
    )
    assert len(hists) == 1 and hists[0]["prefit"]
    assert np.isfinite(hists[0]["gaussian_impacts"]).all()
    assert np.isfinite(hists[0]["var"]).all()
    assert not any("impacts" in key for key in result)


@pytest.mark.parametrize("outputs", [
    ["--computeHistErrors"], ["--computeHistCov"],
    ["--saveHistsPerProcess", "--computeHistErrorsPerProcess"],
    ["--computeVariations"],
])
@pytest.mark.parametrize("missing_kind", ["prior", "fixed", "free", "configured"])
def test_partial_covariance_transfer(outputs, missing_kind, tmp_path, monkeypatch, caplog):
    """Predict a new observable from a fitted signal and an independent tilt."""
    import h5py
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    from tests.test_loo_parity import _card
    cli = _load_rabbit_fit_module()
    path = tmp_path / "source.h5"
    with h5py.File(path, "w") as h:
        h["parms"] = [b"sig"]
        h["x"] = [1.04]
        h["cov"] = [[.04]]

    card = _card(4)
    if missing_kind in ("free", "configured"):
        card.constraintweights = np.zeros(1)
    uncertainty = .7 if missing_kind == "configured" else 0.
    tilt_sigma = 1. if missing_kind == "prior" else uncertainty
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
        allowNegativeParam=True, noBinByBinStat=True,
        prefitUnconstrainedNuisanceUncertainty=uncertainty,
    ))
    if missing_kind == "fixed":
        fit.freeze_params("tilt")
    captured = {}

    class Bins(_Identity):
        def compute_flat_per_process(self, x, y):
            return y

        def get_data(self, counts, **kwargs):
            return counts, counts, np.diag(counts)

    def capture(*a, **kw):
        if not kw["prefit"]:
            kind = "shifts" if kw.get("variations") else ("process" if kw.get("process_axis") else "total")
            captured[kind] = (a[3], kw)

    monkeypatch.setattr(cli, "_save_observed_hists", lambda *a: None)
    monkeypatch.setattr(cli, "_add_expected_hists_to_bucket", capture)
    args = cli.make_parser().parse_args([
        "input.h5", "--saveHists", "--noFit", "--noPostfitProfileBB",
        "--externalPostfit", str(path), *outputs,
    ])
    result = cli._run_single_jax_dataset(
        fit, card, args, dataset_kind="pseudodata", nobs=card.data_obs,
        varnobs=None, do_blinding=False, mappings=[Bins()],
    )
    if missing_kind == "fixed":
        assert "Holding 1 missing frozen" in caplog.text
    else:
        assert "independent prefit variances for 1" in caplog.text
    assert ("zero prefit variance" in caplog.text) == (missing_kind == "free")
    if missing_kind == "free":
        assert "tilt" in caplog.text
    assert result["cov"] is None and result["covstatus"] == 0
    assert result["variances"][0] == .04 and np.isnan(result["variances"][1])
    assert "chi2" not in result["mappings"]["bins"]
    assert np.isfinite(result["mappings"]["bins"]["chi2_prefit"])
    np.testing.assert_array_equal(fit.cov, np.diag([.04, tilt_sigma**2]))
    norm = np.asarray(card.norm)
    yields = norm * [1.04, 1.]
    shift = tilt_sigma * yields * np.asarray(card.logk)[..., 0]
    jac = np.column_stack([.2 * norm[:, 0], shift.sum(axis=1)])
    central, info = captured["total"]
    np.testing.assert_allclose(central, yields.sum(axis=1), rtol=1.e-12)
    if "--computeHistErrors" in outputs:
        np.testing.assert_allclose(info["var"], (jac ** 2).sum(axis=1), rtol=1.e-12)
    if "--computeHistCov" in outputs:
        np.testing.assert_allclose(info["cov"], jac @ jac.T, rtol=1.e-12)
    if "--computeHistErrorsPerProcess" in outputs:
        process_variance = shift ** 2
        process_variance[:, 0] += (.2 * norm[:, 0]) ** 2
        np.testing.assert_allclose(captured["process"][1]["var"], process_variance, rtol=1.e-12)
    if "--computeVariations" in outputs:
        expected = np.stack([central[:, None] - jac, central[:, None] + jac], axis=-1)
        np.testing.assert_allclose(captured["shifts"][0], expected, rtol=1.e-12)


@pytest.mark.parametrize("mode", [
    "empty", "missing", "frozen", "released", "impact", "gaussian", "hist", "hist_gaussian",
])
def test_partial_covariance_transfer_rejects_unusable_matrix_or_impact(mode, monkeypatch, tmp_path):
    import h5py
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    fit = _debiased(4, "none", batch=None)
    path = tmp_path / "previous.h5"
    with h5py.File(path, "w") as h:
        h["parms"] = [b"other" if mode == "empty" else b"sig"]
        h["x"] = [1.]
        if mode != "missing":
            h["cov"] = [[0. if mode == "released" else .04]]
    flags = dict(impact="--globalImpacts", gaussian="--gaussianGlobalImpacts",
                 hist="--computeHistImpacts", hist_gaussian="--computeHistGaussianImpacts",
                 missing="--noEDM")
    args = cli.make_parser().parse_args([
        "input.h5", "--noFit", "--externalPostfit", str(path), "--saveHists", "--noChi2",
        "--computeHistErrors", "--mcStatDebias", "kfold", "--mcStatDebiasCov", "sandwich",
        *([flags[mode]] if mode in flags else []),
    ])
    if mode == "frozen":
        fit.freeze_params("sig")
    monkeypatch.setattr(cli, "_save_observed_hists", lambda *a: None)
    monkeypatch.setattr(cli, "_add_expected_hists_to_bucket", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="complete postfit covariance"):
        cli._run_single_jax_dataset(
            fit, fit.indata, args, dataset_kind="data", nobs=fit.indata.data_obs,
            varnobs=None, do_blinding=False, mappings=[_Identity()],
        )


def test_ordinary_sandwich_residual_response(tmp_path):
    """Refitting a prior and data must not depend on the covariance estimator."""
    import h5py
    from tests.test_loo_parity import _card

    class FirstTwo:
        def compute_flat(self, x, y):
            return y[:2]

    card = _card(4)
    penalty = .25
    card.external_terms = [dict(name="aux", params=["tilt"], grad_values=None,
                                hess_dense=np.array([[penalty]]), hess_sparse=None,
                                const=0., lognorm=0.)]

    def build(mode):
        fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
            covMode=mode, allowNegativeParam=True, noBinByBinStat=True,
        ))
        fit.set_nobs(card.data_obs)
        return fit

    fit = build("sandwich")
    fit.minimize(method="trust-exact")
    assert fit.status == 0
    c = fit.cov.copy()
    assert np.linalg.norm(c - fit.cov_curv) > 1.e-5

    # Independent response of the Poisson score to the four observations
    # and a shifted unit prior on tilt. The extra penalty is held fixed.
    mu, tilt = fit.x
    k = np.asarray(card.logk).reshape(4, 2)
    data = np.asarray(card.data_obs)
    adjusted = np.asarray(card.norm) * np.exp(k * tilt)
    weights = adjusted * [mu, 1.]
    pred = weights.sum(axis=1)
    jac = np.column_stack((adjusted[:, 0], (weights * k).sum(axis=1)))
    h = (jac.T * (data / pred**2)) @ jac + np.diag([0., 1. + penalty])
    score = 1. - data / pred
    h[0, 1] += score @ (adjusted[:, 0] * k[:, 0])
    h[1, 0] = h[0, 1]
    h[1, 1] += score @ (weights * k**2).sum(axis=1)
    rhs = np.column_stack((jac.T / pred, [0., 1.]))
    dx = np.linalg.solve(h, rhs)
    diff = jac[:2] @ dx - np.eye(2, 5)
    total = (diff * np.r_[data, 1.]) @ diff.T
    residual = (pred - data)[:2]
    expected = residual @ np.linalg.solve(total, residual)
    np.testing.assert_allclose(h, fit.bread, rtol=1.e-11, atol=1.e-12)

    control = build("observed")
    control.x = fit.x.copy()
    control.compute_postfit_covariances()
    alternate = build("observed")
    alternate.x = fit.x.copy()
    alternate.compute_postfit_covariances("sandwich")
    saved = tmp_path / "aux.h5"
    with h5py.File(saved, "w") as f:
        f["parms"] = np.asarray(fit.parms, dtype="S")
        f["x"], f["cov"] = fit.x, c
    restored = build("sandwich")
    restored.load_fitresult(saved)
    for model in (control, fit, restored, alternate):
        value, ndf = model.mapping_chi2(FirstTwo())
        assert ndf == 2
        np.testing.assert_allclose(value, expected, rtol=1.e-10, atol=1.e-12)
    np.testing.assert_array_equal(restored.cov, c)
    np.testing.assert_array_equal(fit.cov, c)
    assert restored.cov_curv is None
    restored.options.noHessian = True
    with pytest.raises(ValueError, match="needs curvature"):
        restored.mapping_chi2(FirstTwo())


@pytest.mark.parametrize("layout", ["stock", "jax", "correlated", "unknown"])
def test_saved_freeze_metadata(tmp_path, layout):
    """Stock can retain an isolated frozen prior. JAX stores a zero row."""
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    from tests.test_loo_parity import _card
    cli = _load_rabbit_fit_module()
    card = _card(4)

    def run(freeze, flags):
        args = cli.make_parser().parse_args([
            "input.h5", "--noBinByBinStat", "--allowNegativeParam",
            "--covMode", "observed", *flags,
        ])
        args.freezeParameters = ["^ti.*"] if freeze else []
        fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
            noBinByBinStat=True, allowNegativeParam=True, covMode="observed",
            freezeParameters=args.freezeParameters,
        ))
        out = cli._run_single_jax_dataset(
            fit, card, args, dataset_kind="data", nobs=card.data_obs,
            varnobs=None, do_blinding=False,
        )
        return fit, out

    fit, result = run(True, [])
    assert fit.frozen_params == ["tilt"]
    assert result["cov"][1, 1] == 0.
    reference = fit.mapping_chi2(_Identity())
    path = tmp_path / "frozen.hdf5"
    if layout == "jax":
        meta = {"frozen_parameters": ["tilt"]}
    else:
        result["cov"][1, 1] = result["variances"][1] = result["prefit_variances"][1]
        assert result["cov"][1, 1] == 1.
        if layout == "correlated":
            result["cov"][0, 1] = result["cov"][1, 0] = .001
        meta = {"meta_info": {"args": {"freezeParameters": ["^ti.*"]}}}
        if layout == "unknown":
            meta = {}
    io_tools.write_fitresults_hdf5(path, {"results": result}, meta)
    load = ["--noFit", "--externalPostfit", str(path)]
    restored, out = run(True, load)
    if layout in ("correlated", "unknown"):
        assert out["cov"] is None and out["covstatus"] == 0
        return
    np.testing.assert_array_equal(out["cov"], fit.cov)
    np.testing.assert_allclose(restored.mapping_chi2(_Identity()), reference, rtol=1.e-10)
    with restored._profile_state():
        restored.defaultassign()
        assert restored._external_frozen_mask is None
    np.testing.assert_array_equal(restored._external_frozen_mask, [False, True])
    _, released = run(False, load)
    assert released["cov"] is None and np.isnan(released["variances"][1])
    for flag in ("--scan", "--significance"):
        with pytest.raises(ValueError, match="same frozen parameters"):
            run(False, load + [flag, "sig"])
    refitted, out = run(False, ["--externalPostfit", str(path)])
    assert refitted._external_frozen_mask is None and out["cov"][1, 1] > 0.


def test_no_global_impact_targets(monkeypatch):
    """An empty result does not need a fitted or recovered curvature."""
    from rabbit_jax.param_models import Ones
    from tests.test_loo_parity import _card

    card = _card(4)
    fit = JaxFitter(card, Ones(card), _default_options(covMode="sandwich"))
    assert fit.npoi == 0 and fit.npar > 0

    def unexpected(*args, **kwargs):
        pytest.fail("Recovered curvature with no POI or NOI")

    monkeypatch.setattr(fit, "_global_impact_response", unexpected)
    for compute, groups in [
        (fit.global_impacts_parms, fit.global_impact_group_labels),
        (fit.gaussian_global_impacts_parms, fit.gaussian_global_impact_group_labels),
    ]:
        matrix, grouped = compute()
        assert matrix.shape == (0, fit.npar)
        assert grouped.shape == (0, len(groups()))


def test_fixed_beta_statistical_block_tracks_toy_centres():
    norm = np.array([[12., 18.], [50., 10.]])
    slopes = np.array([0.2, -0.3])
    card = FitInputData.from_arrays(
        procs=["sig", "bg"], signals=["sig"], systs=["tilt"],
        norm=norm, sumw2=norm, data_obs=np.array([38., 52.]),
        logk=np.broadcast_to(slopes[:, None, None], (2, 2, 1)).copy(),
    )
    card.constraintweights = np.zeros(1)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
        allowNegativeParam=True, binByBinStatMode="lite", binByBinStatType="gamma",
    ))
    fit.set_nobs(card.data_obs)
    fit._profile_beta()
    saved = np.array(fit.bbstat.beta, copy=True)
    # With a common log slope the count term is linear in tilt. Only
    # the exponential prediction contributes to this second derivative.
    for centres in (np.array([0.8, 1.15]), np.array([1.25, 0.9])):
        fit.bbstat.set_beta0(centres)
        expected = np.sum(norm.sum(axis=1) * centres * slopes**2)
        block = fit.hess_stat_no_bbb([1], at_centres=True)
        np.testing.assert_allclose(block, [[expected]], rtol=1.e-12)
        np.testing.assert_array_equal(fit.bbstat.beta, saved)
    default = fit.hess_stat_no_bbb([1])
    expected = np.sum(norm.sum(axis=1) * saved * slopes**2)
    np.testing.assert_allclose(default, [[expected]], rtol=1.e-12)


@pytest.mark.parametrize("flag", ["--noHessian", "--noEDM"])
@pytest.mark.parametrize("source", ["snapshot", "incomplete", "output", "different_freeze", "failed"])
def test_ordinary_score_from_saved_parameters(source, flag, tmp_path, monkeypatch):
    """An ordinary profiled residual test needs the point but no parameter errors."""
    import h5py
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    from tests.test_loo_parity import _card

    cli = _load_rabbit_fit_module()

    class Bins(_Identity):
        def get_data(self, counts, **kwargs):
            return counts, counts, np.diag(counts)

    def never(*a, **kw):
        pytest.fail("A parameter-only score test must not recompute the covariance")

    monkeypatch.setattr(cli, "_save_observed_hists", lambda *a: None)
    monkeypatch.setattr(cli, "_add_expected_hists_to_bucket", lambda *a, **kw: None)
    card = _card(4)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
        allowNegativeParam=True, noHessian=flag == "--noHessian", noEDM=flag == "--noEDM",
    ))
    monkeypatch.setattr(fit, "compute_postfit_covariances", never)
    path = tmp_path / "point.h5"
    fit.set_nobs(card.data_obs)
    fit.minimize(method="trust-exact", compute_postfit=False)
    point = fit.x.copy()
    control = fit.mapping_chi2(Bins())
    assert control[0] > 0. and control[1] > 0
    if source in ("snapshot", "incomplete"):
        n = 1 if source == "incomplete" else fit.npar
        with h5py.File(path, "w") as saved:
            saved["x"] = point[:n][::-1]
            saved["parms"] = np.asarray(fit.parms[:n][::-1], dtype="S")
    else:
        result = dict(param_names=list(fit.parms), params=point, variances=np.full(2, np.nan),
                      prefit_params=np.array([1., 0.]), prefit_variances=np.array([0., 1.]),
                      nllvalreduced=fit.reduced_nll(), edmval=0.,
                      status=int(source == "failed"), covstatus=0, cov=None)
        frozen = ["tilt"] if source == "different_freeze" else []
        io_tools.write_fitresults_hdf5(path, {"results": result}, {"frozen_parameters": frozen})

    args = cli.make_parser().parse_args([
        "input.h5", "--noFit", "--externalPostfit", str(path), "--saveHists", flag,
    ])
    out = cli._run_single_jax_dataset(
        fit, card, args, dataset_kind="data", nobs=card.data_obs,
        varnobs=None, do_blinding=False, mappings=[Bins()],
    )
    bins = out["mappings"]["bins"]
    assert np.isfinite(bins["chi2_prefit"])
    assert out["cov"] is None and out["covstatus"] == 0
    assert np.isnan(out["variances"]).all()
    if source in ("snapshot", "output"):
        assert bins["ndf"] == control[1]
        np.testing.assert_allclose(bins["chi2"], control[0], rtol=1.e-12)
    else:
        assert "chi2" not in bins


@pytest.mark.parametrize("fault", ["name", "value", "covariance"])
def test_invalid_snapshot_layout(fault, tmp_path):
    import h5py
    fit = _debiased(2, "none", batch=None)
    path = tmp_path / "snapshot.h5"
    with h5py.File(path, "w") as saved:
        saved["parms"] = [b"sig", b"sig" if fault == "name" else b"tilt"]
        saved["x"] = [0.] if fault == "value" else [0., 0.]
        if fault == "covariance":
            saved["cov"] = np.eye(3)
    initial = fit.x.copy()
    with pytest.raises(ValueError, match="distinct parameter name|covariance shape"):
        fit.load_fitresult(path)
    np.testing.assert_array_equal(fit.x, initial)


def _external_term_card(tmp_path):
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_writer_external import histogram

    w = TensorWriter()
    w.add_channel([SimpleAxis(name="a", size=2), SimpleAxis(name="b", size=2)])
    w.add_data(np.array([144., 92., 160., 124.]), "ch0")
    w.add_process(np.array([78., 84., 105., 97.]), "signal", signal=True)
    w.add_process(np.array([52., 18., 40., 27.]), "background")
    w.add_norm_systematic("tilt", "background", "ch0", 1.26)
    w.add_external_likelihood_term(hess=histogram(np.array([[.25]]), ("tilt",)), lognorm=0.)
    return str(w.write(tmp_path))


def test_saved_sandwich_requires_matching_response_mode(tmp_path):
    """A saved spread cannot stand in for the response to data or a prior."""
    import h5py
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    card = _external_term_card(tmp_path)

    def run(label, *opts):
        dest = tmp_path / label
        assert cli.main([card, "-t", "0", "-o", str(dest), "--unblind", ".*",
                         "--saveHists", "-m", "Project", "ch0", "a", "--noBinByBinStat", "--allowNegativeParam", *opts]) == 0
        with h5py.File(dest / "fitresults.hdf5") as h:
            result = io_tools.get_fitresult(h)
            assert result["status"] == 0
            return result["mappings"]["Project ch0 a"].get("chi2")

    sandwich = ["--covMode", "sandwich"]
    fresh = run("fresh", *sandwich)
    external = ["--externalPostfit", str(tmp_path / "fresh" / "fitresults.hdf5")]
    replay = ["--noFit", *external]
    assert fresh > 0.
    assert run("restored", *replay, *sandwich) == pytest.approx(fresh, rel=1.e-10)
    with pytest.raises(ValueError, match="--covMode sandwich"):
        run("wrong", *replay)
    assert run("refitted", *external) == pytest.approx(fresh, rel=1.e-6)
    # Plain predictions do not need an inverse curvature. The saved spread
    # retains its original interpretation if it is exported a second time.
    assert run("copy", *replay, "--noChi2") is None
    copy = ["--noFit", "--externalPostfit", str(tmp_path / "copy" / "fitresults.hdf5")]
    with pytest.raises(ValueError, match="--covMode sandwich"):
        run("wrong_again", *copy)
    assert run("copy_matching", *copy, *sandwich) == pytest.approx(fresh, rel=1.e-10)


@pytest.mark.parametrize("source", ["stock", "jax"])
def test_declared_external_covariance_settings(tmp_path, source):
    from rabbit import io_tools
    from tests.test_loo_parity import _card

    card = _card(4)
    opts = _default_options(allowNegativeParam=True, noBinByBinStat=True)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), opts)
    result = dict(param_names=list(fit.parms), params=fit.x, variances=np.ones(fit.npar),
                  prefit_params=fit.x, prefit_variances=np.ones(fit.npar),
                  nllvalreduced=0., edmval=0., status=0, covstatus=3, cov=np.eye(fit.npar))
    path = tmp_path / "saved.h5"

    def load(options):
        meta = ({"meta_info": {"args": options}} if source == "stock" else
                {"engine": "rabbit_verus_jax", "args": options})
        io_tools.write_fitresults_hdf5(path, {"results": result}, meta)
        fit.load_fitresult(path)

    load({"covMode": "sandwich"})
    with pytest.raises(ValueError, match="--covMode sandwich"):
        fit._global_impact_response()
    with fit._profile_state():
        fit.defaultassign()
        fit._check_external_response()
    with pytest.raises(ValueError, match="--covMode sandwich"):
        fit._check_external_response()
    np.testing.assert_array_equal(fit._global_impact_response(cov=np.eye(2)), np.eye(2))
    load({"mcStatDebias": "kfold"})
    with pytest.raises(ValueError, match="--mcStatDebias kfold"):
        fit._check_external_response()
    # A dormant debias covariance option has no effect on ordinary fits.
    load({"mcStatDebias": "none", "mcStatDebiasCov": "curvature"})
    fit._check_external_response()
    fit.defaultassign()
    assert not fit.external_cov_loaded

    opts = _default_options(mcStatDebias="kfold", mcStatDebiasCov="sandwich")
    fit = JaxFitter(card, Mu(card), opts)
    load({"mcStatDebias": "kfold", "mcStatDebiasCov": "curvature"})
    with pytest.raises(ValueError, match="--mcStatDebiasCov curvature"):
        fit.mapping_chi2(_Identity())
    load({"mcStatDebias": "kfold", "mcStatDebiasCov": "sandwich"})
    fit._check_external_response()


@pytest.mark.parametrize("with_cov", [True, False])
@pytest.mark.parametrize("target", ["--scan", "--significance", "--globalAsymImpacts",
                                    "--computeSaturatedProjectionTests"])
def test_saved_profile_rejects_changed_frozen_set(tmp_path, target, with_cov):
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    from tests.test_loo_parity import _card

    cli = _load_rabbit_fit_module()
    card = _card(4)
    path = tmp_path / "fit.h5"

    def run(fixed, *opts):
        flags = ["--freezeParameters", "tilt"] if fixed else []
        args = cli.make_parser().parse_args([
            "input.h5", "--noBinByBinStat", "--allowNegativeParam", "--scanPoints", "1",
            *flags, *opts,
        ])
        fit = JaxFitter(card, Mu(card, allowNegativeParam=True), args)
        return cli._run_single_jax_dataset(
            fit, card, args, dataset_kind="data", nobs=card.data_obs,
            varnobs=None, do_blinding=False,
        )

    for frozen in (True, False):
        result = run(frozen)
        assert result["status"] == 0
        if not with_cov:
            result.update(cov=None, covstatus=0, variances=np.full(2, np.nan))
        io_tools.write_fitresults_hdf5(path, {"results": result},
                                       {"frozen_parameters": ["tilt"] if frozen else []})
        load = ["--externalPostfit", str(path), "--noFit"]
        with pytest.raises(ValueError, match="same frozen parameters"):
            run(not frozen, *load, target)


def test_freeze_layout_survives_parameter_snapshots(tmp_path):
    import h5py
    from types import SimpleNamespace
    from rabbit_jax.fitter import _FitterCallback
    from tests.test_loo_parity import _card

    card = _card(4)
    path = tmp_path / "checkpoint.h5"
    fit = JaxFitter(card, Mu(card), _default_options(freezeParameters=["tilt"]))
    fit.set_nobs(card.data_obs)
    fit.snapshot_file = str(path)
    fit.minimize(method="trust-exact")
    assert fit.status == 0
    released = JaxFitter(card, Mu(card), _default_options())

    def check(reason):
        with h5py.File(path) as f:
            assert f.attrs["reason"] == reason
            np.testing.assert_array_equal(f["frozen_mask"][...], [False, True])
        fit.load_fitresult(path)
        assert fit._external_point_complete == (reason == "converged")
        assert fit._external_point_failed == (reason != "converged")
        with fit._profile_state():
            fit._clear_external_covariance()
            assert not fit._external_point_failed
        assert fit._external_point_failed == (reason != "converged")
        released.load_fitresult(path)
        assert not released._external_point_complete
        np.testing.assert_array_equal(released._external_frozen_mask, [False, True])

    check("converged")
    cb = _FitterCallback(fit.x, snapshot_file=str(path), snapshot_interval_hours=.1,
                         parms=fit.parms, frozen_mask=fit.frozen_mask)
    cb._last_snap_t -= 400.
    cb(SimpleNamespace(x=fit.x, fun=0.))
    check("periodic")

    with h5py.File(path, "w") as f:
        f["x"], f["parms"] = fit.x[::-1], np.asarray(fit.parms[::-1], dtype="S")
        f["frozen_mask"] = np.array([True, False])
    fit.load_fitresult(path)
    assert fit._external_point_complete
    np.testing.assert_array_equal(fit._external_frozen_mask, [False, True])
    with h5py.File(path, "w") as f:
        f["x"], f["parms"] = fit.x, np.asarray(fit.parms, dtype="S")
        f["frozen_mask"] = np.array([True])
    with pytest.raises(ValueError, match="frozen mask"):
        fit.load_fitresult(path)


@pytest.mark.parametrize("fixed", [True, False])
def test_frozen_prefit_prediction_retains_parameter_prior(tmp_path, fixed):
    import h5py
    from rabbit import io_tools
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    sig, bg = np.array([60., 80., 50., 120.]), np.array([160., 140., 220., 180.])
    alt_s, alt_b = np.array([71., 84., 51., 111.]), np.array([143., 131., 223., 195.])
    data = np.array([229., 201., 310., 286.])
    w = TensorWriter()
    w.add_channel([SimpleAxis(name="x", size=4)])
    w.add_process(sig, "sig", signal=True)
    w.add_process(bg, "bkg")
    w.add_systematic(alt_s, "tilt1", "sig", "ch0", mirror=True)
    w.add_systematic(alt_b, "slope", "bkg", "ch0", mirror=True)
    w.add_data(data, "ch0")
    card = str(w.write(tmp_path))
    flags = ["--freezeParameters", "^tilt.*"] if fixed else []
    assert cli.main([
        card, "-o", str(tmp_path), "-t", "0", "--unblind", ".*", "--prefitOnly",
        "--noBinByBinStat", "--allowNegativeParam", "--saveHists", "--saveHistsPerProcess",
        "--computeHistErrors", "--computeHistErrorsPerProcess", "--computeHistCov",
        "--computeVariations", "--computeHistImpacts", "--computeHistGaussianImpacts", *flags,
    ]) == 0
    ds, db = sig * np.log(alt_s / sig), bg * np.log(alt_b / bg)
    if fixed:
        ds.fill(0.)
    expected = np.outer(ds, ds) + np.outer(db, db)
    delta = sig + bg - data
    chi2 = delta @ np.linalg.solve(expected + np.diag(data), delta)
    with h5py.File(tmp_path / "fitresults.hdf5") as f:
        out = io_tools.get_fitresult(f)
        pars = out["parms_prefit"].get()
        assert pars.variances()[pars.axes["parms"].index("tilt1")] == 1.
        mapping = out["mappings"]["BaseMapping"]
        ch = mapping["channels"]["ch0"]
        name = "hist_prefit_inclusive"
        inc = ch[name].get()
        np.testing.assert_allclose(inc.values(), sig + bg)
        np.testing.assert_allclose(inc.variances(), np.diag(expected), rtol=1.e-12)
        np.testing.assert_allclose(mapping[name + "_cov"].get().values(), expected, rtol=1.e-12)
        assert mapping["chi2_prefit"] == pytest.approx(chi2, rel=1.e-12)
        proc = ch["hist_prefit"].get()
        for label, gradient in (("sig", ds), ("bkg", db)):
            j = proc.axes["processes"].index(label)
            np.testing.assert_allclose(proc.variances()[:, j], gradient**2, rtol=1.e-12)
        for suffix in ("_global_impacts", "_gaussian_global_impacts"):
            impacts = ch[name + suffix].get()
            for label, gradient in (("tilt1", ds), ("slope", db)):
                j = impacts.axes["impacts"].index(label)
                np.testing.assert_allclose(impacts.values()[:, j], gradient, rtol=1.e-12, atol=1.e-12)
        variations = ch[name + "_variations"].get()
        j = variations.axes["vars"].index("tilt1")
        np.testing.assert_allclose(variations.values()[:, j, :],
                                   np.stack((sig + bg - ds, sig + bg + ds), axis=-1))


def test_unfreeze_restores_the_yield_derivative():
    from tests.test_loo_parity import _card

    card = _card(4)
    fit = JaxFitter(card, Mu(card), _default_options(noBinByBinStat=True))
    fit.x[fit._parm_to_idx["tilt"]] = .75
    fun = _Identity().compute_flat

    def evaluate():
        return fit.expected_with_variance(fun, profile=False, full=False, compute_cov=True)[:3]

    original = evaluate()
    assert np.max(original[1]) > 0.
    fit.freeze_params("tilt")
    fixed = evaluate()
    np.testing.assert_array_equal(fixed[0], original[0])
    np.testing.assert_array_equal(fixed[1], np.zeros_like(original[1]))
    np.testing.assert_array_equal(fixed[2], np.zeros_like(original[2]))
    # A parameter mapping reports the prior directly, independent of whether
    # the parameter is allowed to vary the histogram.
    _, widths, *_ = fit.expected_with_variance(lambda x: x, need_observables=False)
    assert widths[fit._parm_to_idx["tilt"]] == 1.
    fit.unfreeze_params("tilt")
    for new, old in zip(evaluate(), original):
        np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize("from_frozen", [True, False])
@pytest.mark.parametrize("route", ["direct", "copy", "snapshot"])
def test_saved_point_covariance_requires_same_freeze(tmp_path, from_frozen, route):
    """A changed free set requires a refit before computing a postfit covariance."""
    import h5py
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    card = _external_term_card(tmp_path)

    def run(label, frozen, *opts):
        dest = tmp_path / label
        flags = ["--freezeParameters", "tilt"] if frozen else []
        assert cli.main([card, "-t", "0", "-o", str(dest), "--unblind", ".*", "--noBinByBinStat",
                         "--allowNegativeParam", "--saveHists", "-m", "Project", "ch0", "a",
                         *flags, *opts]) == 0
        return dest / "fitresults.hdf5"

    path = run("fit", from_frozen, "--noHessian", "--noChi2")
    with h5py.File(path) as f:
        result = io_tools.get_fitresult(f)
        assert result["status"] == 0 and "cov" not in result
        p = result["parms"].get()
        names = list(p.axes["parms"])
        values = p.values().copy()
    if route == "snapshot":
        path = tmp_path / "point.h5"
        with h5py.File(path, "w") as f:
            f["x"] = values
            f["parms"] = np.asarray(names, dtype="S")
            f["frozen_mask"] = np.isin(names, ["tilt"] if from_frozen else [])
    if route == "copy":
        path = run("copy", not from_frozen, "--noFit", "--noHessian", "--noChi2",
                   "--externalPostfit", str(path))
    reload = ["--externalPostfit", str(path)]
    with pytest.raises(ValueError, match="same frozen parameters"):
        run("changed", not from_frozen, "--noFit", *reload)
    for name, frozen, extra in (("same", from_frozen, ["--noFit"]), ("refit", not from_frozen, [])):
        valid = run(name, frozen, *reload, *extra)
        with h5py.File(valid) as f:
            result = io_tools.get_fitresult(f)
            assert result["covstatus"] == 3
            assert np.isfinite(result["mappings"]["Project ch0 a"]["chi2"])
            variances = result["parms"].get().variances()
            assert (variances[names.index("tilt")] == 0.) == frozen


def test_inherit_fisher_only_for_ordinary_saved_fit(tmp_path):
    """Omitted covariance mode may reuse inverse curvature without a new fit."""
    import h5py
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    card = _external_term_card(tmp_path)

    def run(label, *opts):
        dest = tmp_path / label
        assert cli.main([card, "-t", "0", "-o", str(dest), "--unblind", ".*", "--noBinByBinStat",
                         "--allowNegativeParam", "--globalImpacts", "--saveHists",
                         "-m", "Project", "ch0", "a", *opts]) == 0
        with h5py.File(dest / "fitresults.hdf5") as f:
            result, meta = io_tools.get_fitresult(f, meta=True)
            assert result["covstatus"] == 3
            mode = io_tools.saved_covariance_options(meta)["covMode"]
            assert mode == meta["args"]["covMode"]
            return mode, result["mappings"]["Project ch0 a"]["chi2"], result["cov"].get().values().copy()

    mode, chi2, matrix = run("source", "--covMode", "fisher")
    assert mode == "fisher" and chi2 > 0.
    source = ["--externalPostfit", str(tmp_path / "source" / "fitresults.hdf5")]
    for label, request in (("implicit", []), ("explicit", ["--covMode=fisher"])):
        mode, test, covariance = run(label, "--noFit", *source, *request)
        assert mode == "fisher" and test == pytest.approx(chi2, rel=1.e-10)
        np.testing.assert_array_equal(covariance, matrix)
    for incompatible in ("observed", "sandwich"):
        with pytest.raises(ValueError, match="--covMode fisher"):
            run(incompatible, "--noFit", *source, "--covMode", incompatible)
    # A fit started from a saved result still uses the ordinary CLI default.
    assert run("refit", *source)[0] == "observed"


@pytest.mark.parametrize("source", ["stopped", "displaced", "missing_signal", "missing_tilt"])
def test_reloaded_point_must_be_stationary_for_mapping_chi2(tmp_path, capsys, source):
    """A new covariance at a displaced point does not establish convergence."""
    import h5py
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    card = _external_term_card(tmp_path)

    def run(label, *opts):
        dest = tmp_path / label
        assert cli.main([card, "-t", "0", "-o", str(dest), "--unblind", ".*", "--noBinByBinStat",
                         "--allowNegativeParam", "--saveHists", "-m", "Project", "ch0", "a",
                         *opts]) == 0
        path = dest / "fitresults.hdf5"
        with h5py.File(path) as f:
            result = io_tools.get_fitresult(f)
            m = result["mappings"]["Project ch0 a"]
            assert "--noChi2" in opts or np.isfinite(m["chi2_prefit"])
            assert "channels" in m
            pars = result["parms"].get()
            values = dict(zip(pars.axes["parms"], pars.values()))
            return (path, values, result["status"], result["covstatus"], result["edmval"],
                    (m.get("chi2"), m.get("ndf")))

    fit, best, status, covstatus, edm, reference = run("fresh")
    assert (status, covstatus) == (0, 3) and edm < 1.e-8
    if source == "stopped":
        src, _, status, *_ = run("short", "--minimizerMaxiter", "1", "--noHessian", "--noChi2")
        assert status != 0
    else:
        keep = "tilt" if source == "missing_signal" else "signal"
        src = tmp_path / "snapshot.h5"
        with h5py.File(src, "w") as f:
            if source == "displaced":
                f["parms"] = np.asarray(["signal", "tilt"], dtype="S")
                f["x"] = [best["signal"], 0.]
            else:
                f["parms"] = np.asarray([keep], dtype="S")
                f["x"] = [best[keep]]

    prior = src
    for label in ("reload", "again"):
        capsys.readouterr()
        prior, _, status, covstatus, edm, test = run(label, "--noFit", "--externalPostfit", str(prior))
        assert edm > .01
        assert test == (None, None)
        assert (status, covstatus) == (1, 0)
        warning = capsys.readouterr().err
        assert "minimum" in warning and "refit" in warning.lower()
    for label, restore, extra in (("refit", src, []), ("restored", fit, ["--noFit"])):
        _, _, status, covstatus, edm, test = run(label, "--externalPostfit", str(restore), *extra)
        assert (status, covstatus) == (0, 3)
        assert test == pytest.approx(reference, rel=1.e-6)


def test_interrupted_checkpoint_is_not_a_minimum(tmp_path, monkeypatch):
    """The convergence decision belongs to the fit, including its EDM check."""
    import h5py
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    path = tmp_path / "trial.h5"
    fit = _debiased(4, "none")
    fit.snapshot_file = str(path)
    fit.x[:] = [1.4, -.6]
    fit.minimize(method="trust-exact", maxiter=1, no_hessian=True)
    assert fit.status != 0
    with h5py.File(path) as f:
        assert f.attrs["reason"] == "stopped"
        np.testing.assert_array_equal(f["x"][...], fit.x)

    args = cli.make_parser().parse_args([
        "model.h5", "--noFit", "--externalPostfit", str(path), "--noHessian",
        "--mcStatDebias", "kfold", "--noChi2",
    ])
    card = fit.indata
    restored = _debiased(4, "none")
    out = cli._run_single_jax_dataset(
        restored, card, args, dataset_kind="data", nobs=card.data_obs,
        varnobs=None, do_blinding=False, mappings=[],
    )
    assert out["status"] == 1 and out["covstatus"] == 0
    assert not restored._external_point_complete
    np.testing.assert_array_equal(restored.x, fit.x)

    def reject():
        raise RuntimeError("interrupted before checking curvature")

    with monkeypatch.context() as m:
        m.setattr(fit, "_compute_cov_and_edm", reject)
        with pytest.raises(RuntimeError, match="interrupted"):
            fit.minimize(method="trust-exact", mcstat_warm_start=False)
    with h5py.File(path) as f:
        assert f.attrs["reason"] == "unchecked"
        np.testing.assert_array_equal(f["x"][...], fit.x)
    restored.load_fitresult(path)
    assert not restored._external_point_complete
    restored.snapshot_file = str(path)
    restored.minimize(method="trust-exact", mcstat_warm_start=False)
    assert restored.status == 0
    with h5py.File(path) as f:
        assert f.attrs["reason"] == "converged"
    restored.load_fitresult(path)
    assert restored._external_point_complete


@pytest.mark.parametrize("reason", ["periodic", b"periodic", b"warm_start", "warm_start", b"unchecked",
                                   b"stopped", "minimizer-failed", b"signal-SIGTERM",
                                   "unknown", b"converged", None])
def test_snapshot_reason_survives_central_copies(tmp_path, reason):
    """A copy without a distance check cannot certify an intermediate iterate."""
    import h5py
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    card = _external_term_card(tmp_path)
    src = tmp_path / "restart.h5"
    with h5py.File(src, "w") as f:
        f["parms"] = np.asarray(["signal", "tilt"], dtype="S")
        f["x"] = [1., 0.]
        if reason is not None:
            f.attrs["reason"] = np.bytes_(reason) if isinstance(reason, bytes) else reason

    expected = 0 if reason in (None, b"converged") else 1
    for step, flag in (("first", "--noHessian"), ("second", "--noEDM")):
        dest = tmp_path / step
        assert cli.main([card, "-t", "0", "-o", str(dest), "--unblind", ".*",
                         "--noBinByBinStat", "--allowNegativeParam", "--noFit",
                         "--externalPostfit", str(src), flag, "--noChi2"]) == 0
        src = dest / "fitresults.hdf5"
        with h5py.File(src) as f:
            result = io_tools.get_fitresult(f)
            assert (result["status"], result["covstatus"]) == (expected, 0)
            assert np.isnan(result["edmval"])


@pytest.mark.parametrize("external,distance,accepted,quiet_copy", [
    (True, 2.e-3, False, False), (True, 2.e-3, False, True),
    (True, 2.e-5, True, False), (False, 2.e-3, True, False),
])
def test_reloaded_mapping_distance(tmp_path, external, distance, accepted, quiet_copy):
    """Covariance-based residuals can amplify even small parameter errors."""
    import h5py
    from rabbit import io_tools
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    from tests.test_writer_external import histogram

    # The signal MLE is exactly 1. The fixed external penalty has its
    # minimum there too, so the observed curvature is known independently.
    writer = TensorWriter()
    writer.add_channel([SimpleAxis(name="a", size=2), SimpleAxis(name="b", size=2)])
    writer.add_data(np.array([48., 52., 45., 55.]), "ch0")
    writer.add_process(np.full(4, 50.), "signal", signal=True)
    if external:
        writer.add_external_likelihood_term(hess=histogram(np.array([[.25]]), ("signal",)),
                                            mean=np.ones(1), lognorm=0.)
    card = str(writer.write(tmp_path))
    src = tmp_path / "point.hdf5"
    with h5py.File(src, "w") as f:
        f["parms"] = np.array(["signal"], dtype="S")
        f["x"] = [1. + distance / np.sqrt(200. + (.25 if external else 0.))]

    cli = _load_rabbit_fit_module()
    for label in ("reload", "copy"):
        dest = tmp_path / label
        opts = ["--noChi2"] if label == "reload" and quiet_copy else []
        assert cli.main([card, "-t", "0", "-o", str(dest), "--allowNegativeParam",
                         "--unblind", ".*", "--noBinByBinStat", "--covMode", "observed",
                         "--noFit", "--externalPostfit", str(src), "--saveHists",
                         "-m", "Project", "ch0", "a", *opts]) == 0
        src = dest / "fitresults.hdf5"
        with h5py.File(src) as h:
            out = io_tools.get_fitresult(h)
            if label == "reload" or not accepted:
                assert np.sqrt(2. * out["edmval"]) == pytest.approx(distance, rel=1.e-5)
            projection = out["mappings"]["Project ch0 a"]
            assert "channels" in projection
            if not opts:
                assert np.isfinite(projection["chi2_prefit"])
            if accepted:
                assert (out["status"], out["covstatus"]) == (0, 3)
                assert np.isfinite(projection["chi2"])
            else:
                assert (out["status"], out["covstatus"]) == (1, 0)
                assert "chi2" not in projection and "ndf" not in projection
