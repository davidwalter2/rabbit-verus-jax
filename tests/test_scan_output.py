"""Exercise the 1D likelihood scan schema read by rabbit_plot_likelihood_scan.py."""
import os
import sys

import h5py
import numpy as np
import pytest

from rabbit import io_tools
from tests.test_debiased_diagnostics import _model


@pytest.mark.parametrize("fallback", [True, False])
@pytest.mark.parametrize("mode", ["sandwich", "curvature"])
def test_scan_histograms(tmp_path, monkeypatch, mode, fallback):
    if fallback:
        monkeypatch.setitem(sys.modules, "wums", None)
    fit = _model(mcStatDebiasCov=mode)
    fit.x = np.array([1., 0.])
    fit.cov_curv = np.diag([0.25, 0.1])
    fit.cov = np.diag([1., 0.1]) if mode == "sandwich" else fit.cov_curv.copy()
    factor = fit.cov_curv[0, 0] / fit.cov[0, 0]
    fit.edmval = 2.e-12
    points = []

    def minimize(**kwargs):
        assert fit.frozen_mask[0]
        points.append(fit.x[0])
        fit.cov = fit.cov_curv = None
        fit.edmval = 1.e-12

    # Include a refit below the starting minimum. Only the test statistic is clipped.
    monkeypatch.setattr(fit, "minimize", minimize)
    monkeypatch.setattr(fit, "reduced_nll", lambda: 10. + (fit.x[0] - 1.) * fit.x[0])
    scan = fit.nll_scan_result("sig", scan_range=1., n_points=4)
    assert len(points) == 4 and 1. not in points
    grid = np.linspace(1. - np.sqrt(fit.cov[0, 0]), 1. + np.sqrt(fit.cov[0, 0]), 5)
    raw = (grid - 1.) * grid
    np.testing.assert_array_equal(scan["grid"], grid)
    np.testing.assert_array_equal(scan["edms"], [1.e-12, 1.e-12, 2.e-12, 1.e-12, 1.e-12])
    np.testing.assert_array_equal(scan["delta_2nll"], np.maximum(0., 2 * factor * raw))
    assert scan["delta_nll"][1] < 0.
    result = dict(param_names=["sig", "bkg"], params=fit.x, variances=np.diag(fit.cov),
                  prefit_params=fit.x, prefit_variances=np.ones(2), status=0, covstatus=0,
                  nllvalreduced=10., edmval=fit.edmval, scans={"sig": scan})
    path = tmp_path / "results.hdf5"
    io_tools.write_fitresults_hdf5(path, {"results": result}, {})
    with h5py.File(path) as f:
        out = io_tools.get_fitresult(f)
        h = out["nll_scan_sig"].get()
        if fallback:
            assert isinstance(h, io_tools._SimpleHistView)
        elif os.environ.get("RABBIT_TEST_WUMS") == "1":
            import hist
            assert isinstance(h, hist.Hist)
        np.testing.assert_array_equal(np.asarray(h.axes["scan"], dtype=float), grid)
        np.testing.assert_array_equal(h.values(), factor * raw)
        np.testing.assert_array_equal(out["scans"]["sig"]["delta_2nll"], scan["delta_2nll"])
        if mode == "sandwich":
            unadjusted = out["nll_scan_unadjusted_sig"].get()
            np.testing.assert_array_equal(unadjusted.values(), raw)
        else:
            assert "nll_scan_unadjusted_sig" not in out


def test_scan_legacy_units_and_ambiguous_labels():
    old = dict(grid=[0., 1., 2.], delta_2nll=[2., 0., 4.])
    specs = dict(io_tools._scan_histograms({"sig": old}))
    np.testing.assert_equal(specs["nll_scan_sig"]["values"], [1., 0., 2.])
    with pytest.raises(ValueError, match="one value"):
        list(io_tools._scan_histograms({"sig": dict(old, grid=[0.])}))
    with pytest.raises(ValueError, match="distinct finite"):
        list(io_tools._scan_histograms({"sig": dict(old, grid=[0., 1., 1.])}))
    with pytest.raises(ValueError, match="Duplicate"):
        list(io_tools._scan_histograms({"unadjusted_sig": old,
                                       "sig": dict(old, delta_nll_unadjusted=old["delta_2nll"])}))


@pytest.mark.parametrize("options,reason", [
    (["--noHessian"], "Remove --noHessian"),
    (["--prefitOnly"], "Remove --prefitOnly"),
    (["--noHessian", "--snapshot", "initial.hdf5"], "Remove --noHessian"),
    (["--noHessian", "--noFit"], "Remove --noHessian"),
    (["--scanPoints", "0"], "--scanPoints must be positive"),
    (["--scanRange", "-2"], "--scanRange must be finite and positive"),
    (["--scanRange", "0"], "--scanRange must be finite and positive"),
    (["--scanRange", "nan"], "--scanRange must be finite and positive"),
    (["--scanRange", "inf"], "--scanRange must be finite and positive"),
])
def test_scan_options_before_card_loading(options, reason, capsys):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    with pytest.raises(SystemExit) as exc:
        cli.main(["missing.hdf5", "--scan", *options])
    assert exc.value.code == 2
    assert reason in capsys.readouterr().err


@pytest.mark.parametrize("state", ["snapshot", "partial", "complete"])
def test_scan_external_covariance_coverage(monkeypatch, state):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    fit = _model(mcStatDebias="none")

    def load(*args, **kwargs):
        if state != "snapshot":
            fit.cov = np.eye(fit.npar) * 0.64
            fit.external_cov_loaded = True
            fit.external_cov_mask = np.ones(fit.npar, dtype=bool)
            if state == "partial":
                i = fit._parm_to_idx["tilt"]
                fit.external_cov_mask[i] = False
                fit.cov[i, i] = 1.

    def run(args, parser, argv):
        return cli._run_single_jax_dataset(
            fit, fit.indata, args, dataset_kind="data",
            nobs=fit.indata.data_obs, varnobs=None, do_blinding=False,
        )

    monkeypatch.setattr(fit, "load_fitresult", load)
    monkeypatch.setattr(cli, "_run", run)
    argv = ["in.hdf5", "--scan", "tilt", "--noHessian", "--externalPostfit",
            "saved.hdf5", "--noFit", "--scanPoints", "3", "--scanRange", "1.5"]
    if state == "complete":
        result = cli.main(argv)
        scan = result["scans"]["tilt"]
        np.testing.assert_allclose(scan["grid"], [-1.2, 0., 1.2], atol=1.e-14)
        assert scan["delta_2nll"][1] == 0.
        assert np.isnan(scan["edms"]).all()
    else:
        with pytest.raises(ValueError, match="covariance"):
            cli.main(argv)


@pytest.mark.parametrize("mode", ["observed", "fisher"])
def test_scan_uses_one_solve_per_refit(monkeypatch, mode):
    """Compare the isolated scan with full covariance refits on the same model."""
    fit = _model(covMode=mode)
    fit.minimize()
    saved = fit.x.copy(), fit.cov.copy(), fit.cov_curv.copy(), fit.edmval
    original = fit.minimize

    def slow(**kwargs):
        kwargs.pop("_scan_edm_only", None)
        return original(**kwargs)

    options = dict(scan_range=.5, n_points=3, centered=True)
    monkeypatch.setattr(fit, "minimize", slow)
    expected = fit.nll_scan_result("sig", **options)
    assert np.all(np.isfinite(expected["edms"]))
    monkeypatch.setattr(fit, "minimize", original)

    def unexpected(*args, **kwargs):
        pytest.fail("scan refits should not compute an inverse or sandwich covariance")

    calls = []
    solve = fit._scan_point_edm

    def count(active):
        calls.append(active.copy())
        return solve(active)

    monkeypatch.setattr(fit, "_scan_point_edm", count)
    monkeypatch.setattr(fit, "_compute_cov_and_edm", unexpected)
    monkeypatch.setattr(fit, "mcstat_meat", unexpected)
    actual = fit.nll_scan_result("sig", **options)
    assert len(calls) == 2 and all(idx.tolist() == [1] for idx in calls)
    for name, values in expected.items():
        np.testing.assert_allclose(actual[name], values, atol=1.e-13, rtol=1.e-10)
    for got, want in zip((fit.x, fit.cov, fit.cov_curv, fit.edmval), saved):
        np.testing.assert_array_equal(got, want)


def test_scan_point_curvature_and_device_fallback(monkeypatch):
    from types import SimpleNamespace
    from rabbit_jax import fitter as mod

    fit = _model()
    # Simulate a nonzero gradient and a non-finite frozen coordinate.
    h = np.array([[np.nan, np.nan], [np.nan, 2.]])
    g = np.array([np.nan, 3.])
    active = np.array([1])
    monkeypatch.setattr(fit, "_postfit_bread", lambda plan: (1., g, h, "observed"))
    assert fit._scan_point_edm(active) == pytest.approx(2.25)
    h[1, 1] = -2.
    with pytest.raises(mod.CurvatureError, match="not positive definite"):
        fit._scan_point_edm(active)
    h[1, 1] = np.inf
    with pytest.raises(mod.CurvatureError, match="Non-finite"):
        fit._scan_point_edm(active)

    # Exercise the large device solve on virtual CPU devices as well.
    h = np.eye(256) * 2.
    g = np.arange(256, dtype=np.float64)
    active = np.arange(g.size)
    expected = np.dot(g, g) / 4.
    monkeypatch.setattr(mod._shards, "devices", lambda opts: (SimpleNamespace(platform="gpu"),))
    assert fit._scan_point_edm(active) == pytest.approx(expected)
    monkeypatch.setattr(mod, "_scan_cholesky", lambda a, b: np.nan)
    assert fit._scan_point_edm(active) == pytest.approx(expected)

    def failed(reason):
        def call(a, b):
            raise RuntimeError(reason)
        return call

    monkeypatch.setattr(mod, "_scan_cholesky", failed("RESOURCE_EXHAUSTED: out of memory"))
    assert fit._scan_point_edm(active) == pytest.approx(expected)
    monkeypatch.setattr(mod, "_scan_cholesky", failed("unrelated"))
    with pytest.raises(RuntimeError, match="unrelated"):
        fit._scan_point_edm(active)


@pytest.mark.parametrize("mode", ["observed", "fisher"])
def test_scan_edm_at_displaced_point(mode):
    """Check both formulas on exactly the same non-stationary point."""
    fit = _model(covMode=mode)
    fit.x = np.array([1.12, .35])
    with fit._profile_state("sig"):
        active = np.flatnonzero(~fit.frozen_mask)
        assert active.tolist() == [1]
        expected = fit.compute_postfit_covariances()[0]
        assert np.isfinite(expected) and expected > 1.e-3
        actual = fit._scan_point_edm(active)
        np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=0.)


def test_no_edm_skips_scan_point_solve(monkeypatch):
    fit = _model(covMode="fisher", noEDM=True)
    fit.minimize()
    saved = fit.cov.copy()
    assert np.all(np.diag(saved) > 0.)
    monkeypatch.setattr(fit, "_scan_point_edm", lambda *args: pytest.fail("EDM disabled"))
    scan = fit.nll_scan_result("sig", scan_range=.5, n_points=3, centered=True)
    np.testing.assert_array_equal(scan["edms"], np.zeros(3))
    assert np.all(np.isfinite(scan["delta_nll"]))
    np.testing.assert_array_equal(saved, fit.cov)


@pytest.mark.parametrize("options,flag", [
    (["--doImpacts"], "--doImpacts"),
    (["--noFit", "--externalPostfit", "fit.h5", "--doImpacts"], "--doImpacts"),
    (["--computeSaturatedProjectionTests", "--mcStatDebias", "kfold"], "--computeSaturatedProjectionTests"),
    (["--globalImpacts"], "--globalImpacts"),
    (["--gaussianGlobalImpacts"], "--gaussianGlobalImpacts"),
    (["--computeVariations"], "--computeVariations"),
    (["--saveHists", "--mcStatDebias", "kfold"], "--noChi2"),
    (["--saveHists", "--noPostfitProfileBB"], "--noChi2"),
    (["--saveHists", "--noFit"], "--noChi2"),
    (["--saveHists", "--noChi2", "--computeHistErrors"], "--computeHistErrors"),
    (["--computeHistErrorsPerProcess"], "--computeHistErrorsPerProcess"),
    (["--computeHistCov"], "--computeHistCov"),
    (["--computeHistImpacts"], "--computeHistImpacts"),
    (["--mcStatDebias", "kfold", "--saveHists", "--noChi2", "--computeHistGaussianImpacts"],
     "--computeHistGaussianImpacts"),
    (["--mcStatDebias", "continuousM", "--mcStatDebiasCov", "dataPropagated"], "dataPropagated"),
    (["--globalAsymImpacts", "--globalAsymImpactsLinearWarmstart"], "--globalAsymImpactsLinearWarmstart"),
    (["--noFit", "--externalPostfit", "fit.h5", "--covMode", "sandwich",
      "--computeHistGaussianImpacts"], "--computeHistGaussianImpacts"),
    (["--noFit", "--externalPostfit", "fit.h5", "--covMode", "sandwich", "--computeHistImpacts"],
     "--computeHistImpacts"),
    (["--noFit", "--externalPostfit", "fit.h5", "--mcStatDebias", "kfold", "--computeHistImpacts"],
     "--computeHistImpacts"),
])
def test_missing_postfit_uncertainty_rejected_early(options, flag, capsys):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    with pytest.raises(SystemExit) as exc:
        cli.main(["missing.hdf5", "--noHessian", *options])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert flag in err and "Remove --noHessian" in err


@pytest.mark.parametrize("options", [
    ["--saveHists", "--noChi2"],
    ["--saveHists"],
    ["--saveHists", "--computeHistErrors", "--prefitOnly"],
    ["--globalAsymImpacts"],
    ["--computeSaturatedProjectionTests"],
    ["--noFit", "--externalPostfit", "fit.h5", "--doImpacts", "--noBinByBinStat"],
    ["--noFit", "--externalPostfit", "fit.h5", "--doImpacts", "--covMode", "sandwich"],
    ["--noFit", "--externalPostfit", "fit.h5", "--scan", "sig"],
    ["--noFit", "--externalPostfit", "fit.h5", "--saveHists", "--computeHistCov",
     "--computeHistErrors", "--computeHistGaussianImpacts"],
])
def test_no_hessian_permitted_outputs(options):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    parser = cli.make_parser()
    args = parser.parse_args(["input.h5", "--noHessian", *options])
    cli._check_hessian_options(args, parser)


def test_prefit_only_rejects_significance_before_loading_card(capsys):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    with pytest.raises(SystemExit) as exc:
        cli.main(["missing.h5", "--prefitOnly", "--significance"])
    assert exc.value.code == 2
    assert "--significance requires a postfit point" in capsys.readouterr().err


@pytest.mark.parametrize("bb", ["none", "lite", "lite_ncg", "full"])
def test_ordinary_histogram_chi2_without_postfit_hessian(bb, tmp_path, monkeypatch):
    """The profiled score projection uses no parameter covariance."""
    import hist
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.fitter import JaxFitter
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    writer = TensorWriter()
    axis = hist.axis.Integer(0, 4, name="bin", flow=False)

    def sample(values):
        data = hist.Hist(axis, storage=hist.storage.Weight())
        data.view().value[:] = data.view().variance[:] = values
        return data

    writer.add_channel([axis], "obs")
    writer.add_data(sample([110., 72., 103., 95.]), "obs")
    writer.add_process(sample([60., 37., 43., 65.]), "sig", "obs", signal=True)
    writer.add_process(sample([40., 40., 58., 33.]), "bg", "obs")
    writer.add_norm_systematic("bkg", "bg", "obs", 1.15)
    path = writer.write(tmp_path, "ordinary")
    mode = "lite" if bb == "lite_ncg" else bb
    opts = ["--noBinByBinStat"] if bb == "none" else ["--binByBinStatMode", mode]
    if bb == "lite_ncg":
        # Compare both the default precision-limited stop and Newton-CG.
        opts += ["--minimizerMethod", "trust-ncg", "--minimizerGtol", "1.e-8"]

    def run(label, *flags):
        dest = tmp_path / label
        assert cli.main([str(path), "-o", str(dest), "-t", "0", "--unblind", ".*",
                         "--saveHists", "--noEDM", *opts, *flags]) == 0
        with h5py.File(dest / "fitresults.hdf5") as f:
            result = io_tools.get_fitresult(f)
            assert result["status"] == 0
            if "--noHessian" in flags:
                assert "cov" not in result and result["covstatus"] == 0
                assert np.isnan(result["parms"].get().variances()).all()
            else:
                assert "cov" in result
            base = result["mappings"]["BaseMapping"]
            return base["chi2"], base["ndf"]

    control, ndf = run("reference")
    assert np.isfinite(control) and control > 0 and ndf > 0

    def unexpected(*args, **kwargs):
        pytest.fail("The ordinary score projection must not compute postfit covariance")

    monkeypatch.setattr(JaxFitter, "compute_postfit_covariances", unexpected)
    actual, rank = run("no_hessian", "--noHessian")
    assert rank == ndf
    np.testing.assert_allclose(actual, control, rtol=1.e-11, atol=1.e-13)


def test_unbinned_histogram_chi2_requires_postfit_covariance(tmp_path, monkeypatch, capsys):
    from rabbit_jax.fitter import JaxFitter
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    from tests.test_unbinned_writer import card

    cli = _load_rabbit_fit_module()
    monkeypatch.setattr(JaxFitter, "minimize", lambda *a, **kw: pytest.fail("unexpected fit"))
    with pytest.raises(SystemExit) as exc:
        cli.main([str(card(tmp_path)), "-o", str(tmp_path), "-t", "0", "--unblind", ".*",
                  "--noBinByBinStat", "--paramModel", "UnbinnedParams",
                  "--noHessian", "--saveHists"])
    assert exc.value.code == 2
    assert "postfit covariance for histogram chi2" in capsys.readouterr().err
    assert not (tmp_path / "fitresults.hdf5").exists()


@pytest.mark.parametrize("mode", ["truncated", "disabled", "ordinary", "reloaded", "prefit"])
def test_stored_edm_availability(mode, tmp_path):
    """A skipped convergence check must not be reported as an exact optimum."""
    import hist
    from rabbit.tensorwriter import TensorWriter
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    axis = hist.axis.Integer(0, 2, name="bin", flow=False)

    def sample(values):
        data = hist.Hist(axis, storage=hist.storage.Weight())
        data.view().value[:] = data.view().variance[:] = values
        return data

    writer = TensorWriter()
    writer.add_channel([axis], "obs")
    writer.add_data(sample([205., 329.]), "obs")
    writer.add_process(sample([50., 80.]), "sig", "obs", signal=True)
    writer.add_process(sample([5., 9.]), "bg", "obs")
    writer.add_norm_systematic("bkg", "bg", "obs", 1.15)
    path = writer.write(tmp_path, "edm")
    common = [str(path), "-t", "0", "--unblind", ".*", "--noBinByBinStat", "--noChi2"]
    scan = ["--scan", "bkg", "--scanPoints", "3", "--scanRange", "0.5"]
    source = tmp_path / "saved"
    if mode == "reloaded":
        assert cli.main([*common, "-o", str(source)]) == 0
    args = {
        "truncated": ["--noHessian", "--minimizerMaxiter", "1"],
        "disabled": ["--noEDM", *scan],
        "ordinary": scan,
        "reloaded": ["--noFit", "--externalPostfit", str(source / "fitresults.hdf5"), *scan],
        "prefit": ["--prefitOnly"],
    }[mode]
    dest = tmp_path / "result"
    assert cli.main([*common, "-o", str(dest), *args]) == 0
    with h5py.File(dest / "fitresults.hdf5") as saved:
        result = io_tools.get_fitresult(saved)
        if mode == "truncated":
            assert result["status"] != 0
        if mode == "ordinary":
            assert 0. <= result["edmval"] < 1.e-5
        else:
            assert np.isnan(result["edmval"])
        if "--scan" in args:
            edms = np.asarray(result["scans"]["bkg"]["edms"])
            assert edms.shape == (3,)
            np.testing.assert_equal(edms[1], result["edmval"])
            if mode == "disabled":
                assert np.isnan(edms).all()
            else:
                assert np.isfinite(edms[[0, 2]]).all()


@pytest.mark.parametrize("folded", [False, True])
def test_recomputed_edm_on_reload(folded, tmp_path):
    """At a displaced point the scan centre keeps the recalculated distance."""
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    from tests.test_loo_writer import Sample

    cli = _load_rabbit_fit_module()
    axis = SimpleAxis(name="x", size=2)
    w = TensorWriter()
    w.add_channel([axis], "obs")
    w.add_data(np.array([96., 144.]), "obs")
    signal = np.array([80., 120.])
    if folded:
        # Identical splits give the full rate in every delete-one replica.
        folds = SimpleAxis(name="fold", size=4)
        cells = np.repeat(signal[:, None] / 4., 4, axis=1)
        w.add_process(Sample([axis, folds], cells), "sig", "obs", signal=True, fold_axis=-1)
    else:
        w.add_process(signal, "sig", "obs", signal=True)
    card = w.write(tmp_path, "model")
    snapshot = tmp_path / "point.hdf5"
    with h5py.File(snapshot, "w") as f:
        f["parms"] = [b"sig"]
        f["x"] = [1.25]
        if folded:
            f["cov"] = [[.01]]

    opts = ["--mcStatDebias", "kfold", "--mcStatDebiasCov", "sandwich"] if folded else []
    out = tmp_path / "out"
    assert cli.main([str(card), "-o", str(out), "-t", "0", "--unblind", ".*",
                     "--allowNegativeParam", "--noBinByBinStat", "--noChi2", "--covMode", "fisher",
                     "--externalPostfit", str(snapshot), "--noFit", "--scan", "sig",
                     "--scanPoints", "3", "--scanRange", "0.5", *opts]) == 0
    with h5py.File(out / "fitresults.hdf5") as f:
        result = io_tools.get_fitresult(f)
        # Poisson rate mu*s has score sum(s)-sum(y)/mu and Fisher information sum(s)/mu.
        expected = .5 * (200. - 240. / 1.25)**2 / (200. / 1.25)
        assert result["edmval"] == pytest.approx(expected, rel=1.e-12)
        assert (result["status"], result["covstatus"]) == (1, 0)
        assert result["scans"]["sig"]["edms"][1] == result["edmval"]
        variance = .01 if folded else 1.25 / 200.
        assert result["cov"].get().values()[0, 0] == pytest.approx(variance, rel=1.e-12)


@pytest.mark.parametrize("case, scale", [
    ("converged", 1), ("stopped_null", 1), ("stopped_main", 1), ("periodic", 1), ("displaced", 1),
    # At 1.3 million events the default null fit can stop at floating-point precision.
    ("converged", 10_000), ("stopped_null", 10_000),
])
def test_significance_needs_both_minima(tmp_path, case, scale):
    """The two signal strengths have independent bins. Only sig needs a nuisance refit."""
    from scipy.optimize import brentq
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    w = TensorWriter()
    w.add_channel([SimpleAxis(name="x", size=2)], "obs")
    w.add_process(np.array([30. * scale, 0.]), "sig", "obs", signal=True)
    w.add_process(np.array([0., 10.]), "other", "obs", signal=True)
    w.add_process(np.array([100. * scale, 0.]), "bkg", "obs")
    w.add_process(np.array([0., 50.]), "fixed", "obs")
    w.add_norm_systematic("tilt", "bkg", "obs", 1.2)
    w.add_data(np.array([250. if case == "stopped_main" else 130. * scale, 60.]), "obs")
    path = w.write(tmp_path, "model")
    args = [] if case == "converged" else ["--minimizerMaxiter", "1"]
    if case == "stopped_main":
        args.append("--noHessian")
    if case in ("periodic", "displaced"):
        checkpoint = tmp_path / "point.h5"
        with h5py.File(checkpoint, "w") as f:
            f["x"] = [1.25 if case == "displaced" else 1., 1., 0.]
            f["parms"] = [b"sig", b"other", b"tilt"]
            f.attrs["reason"] = "converged" if case == "displaced" else "periodic"
        args = ["--noFit", "--externalPostfit", str(checkpoint)]
    if case == "periodic":
        from rabbit.inputdata import FitInputData
        from rabbit_jax.fitter import JaxFitter, ProfileFitError, _default_options
        from rabbit_jax.param_models import Mu

        card = FitInputData(path)
        fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(noBinByBinStat=True))
        fit.load_fitresult(checkpoint)
        with pytest.raises(ProfileFitError, match="nominal fit"):
            fit.significance("sig")
        args.append("--noHessian")
    assert cli.main([str(path), "-o", str(tmp_path), "-t", "0", "--unblind", ".*", "--noChi2",
                     "--noBinByBinStat", "--allowNegativeParam", "--significance", "sig", "other", *args]) == 0
    with h5py.File(tmp_path / "fitresults.hdf5") as f:
        result = io_tools.get_fitresult(f)
        failed = case in ("stopped_main", "periodic", "displaced")
        if case == "displaced":
            assert result["edmval"] > 1.e-3 and result["covstatus"] == 0
        assert result["status"] == int(failed)
        estimates = result.get("significance", {})
        if failed:
            assert not estimates
            return

        def z(target):
            value = estimates[target]
            return value["Z"] if isinstance(value, dict) else value

        # The fit with other fixed at zero already starts at its exact minimum.
        np.testing.assert_allclose(z("other")**2, 2 * (60 * np.log(1.2) - 10), rtol=1.e-10)
        if case == "stopped_null":
            assert "sig" not in estimates
            return
        logk = np.log(1.2)
        t = brentq(lambda a: scale * (100 * np.exp(a * logk) - 130) * logk + a, 0., 10.)
        # The remaining fractional difference is tiny at high statistics.
        residual = (100 * np.exp(t * logk) - 130) / 130
        q0 = 2 * scale * 130 * (residual - np.log1p(residual)) + t**2
        np.testing.assert_allclose(z("sig")**2, q0, rtol=1.e-9)


@pytest.mark.parametrize("n, seed", [(64, 1), (124, 2)])
def test_significance_with_different_nuisance_scales(tmp_path, n, seed):
    """Solve the coupled Poisson score without the fitter."""
    from scipy.optimize import root
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    rng = np.random.default_rng(seed)
    m = 80
    slopes = rng.standard_normal((m, n)) * np.geomspace(1.e-4, .05, n)
    b = np.full(m, 1.e6)
    signal = rng.uniform(.01, .05, m) * b
    data = b + signal
    w = TensorWriter()
    w.add_channel([SimpleAxis(name="x", size=m)], "obs")
    w.add_process(signal, "sig", "obs", signal=True)
    w.add_process(b, "bkg", "obs")
    for i, slope in enumerate(slopes.T):
        up = b * np.exp(slope)
        w.add_systematic(up, f"b{i:03d}", "bkg", "obs")
    w.add_data(data, "obs")
    path = w.write(tmp_path, "model")
    assert cli.main([str(path), "-o", str(tmp_path), "-t", "0", "--unblind", ".*",
                     "--noBinByBinStat", "--noChi2", "--significance", "sig"]) == 0

    # At signal=1 and all nuisances zero the nominal NLL is minimized exactly.
    def score(theta):
        return theta + slopes.T @ (b * np.expm1(slopes @ theta) - signal)

    def jac(theta):
        return np.eye(n) + slopes.T @ ((b * np.exp(slopes @ theta))[:, None] * slopes)

    fit = root(score, np.zeros(n), jac=jac, tol=1.e-11)
    theta = fit.x
    assert np.max(np.abs(score(theta))) < 1.e-6
    residual = (b * np.expm1(slopes @ theta) - signal) / data
    q0 = 2. * (data @ (residual - np.log1p(residual))) + theta @ theta
    with h5py.File(tmp_path / "fitresults.hdf5") as f:
        result = io_tools.get_fitresult(f)
        assert result["status"] == 0
        assert "sig" in result.get("significance", {})
        z = result["significance"]["sig"]
        z = z["Z"] if isinstance(z, dict) else z
        np.testing.assert_allclose(z**2, q0, rtol=1.e-9)
