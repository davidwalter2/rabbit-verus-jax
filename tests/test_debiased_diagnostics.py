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


@pytest.mark.parametrize("k", [2, 4])
def test_direct_construction_includes_compensator_without_set_nobs(k):
    data = _card(k)
    fit = JaxFitter(data, Mu(data), _default_options(
        mcStatDebias="kfold", mcStatDebiasCov="sandwich",
        binByBinStatMode="lite", binByBinStatType="gamma",
        mcStatFoldMinKstat=0., mcStatFoldMaxDeviation=0.,
    ))
    fit.x = np.array([1.2, 0.2])
    v, g = fit.loss_val_grad()
    correction = fit.mcstat_bb_compensator_value()
    assert abs(correction) > 1.e-6
    q = fit.saturated_test(no_hessian=True)["mcstat_gof_q"]
    fit.set_nobs(data.data_obs)
    v2, g2 = fit.loss_val_grad()
    np.testing.assert_allclose([v, correction, q], [
        v2, fit.mcstat_bb_compensator_value(),
        fit.saturated_test(no_hessian=True)["mcstat_gof_q"],
    ], atol=1.e-12)
    np.testing.assert_allclose(g, g2, atol=1.e-12)


@pytest.mark.parametrize("option", ["--scan", "--significance"])
def test_invalid_profiles_rejected_before_card_read(option, capsys):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    with pytest.raises(SystemExit) as e:
        cli.main(["missing.hdf5", "--mcStatDebias", "kfold",
                  "--mcStatDebiasCov", "sandwich", "--noHessian", option])
    assert e.value.code == 2
    assert "Remove --noHessian" in capsys.readouterr().err


@pytest.mark.parametrize("names", [[], ["sig"]])
def test_cli_skips_frozen_profiles(names, caplog):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    fit = _model()
    fit.freeze_params("sig")
    args = cli.make_parser().parse_args([
        "input.hdf5", "--prefitOnly", "--scan", *names, "--significance", *names,
    ])
    result = cli._run_single_jax_dataset(
        fit, fit.indata, args, dataset_kind="data",
        nobs=fit.indata.data_obs, varnobs=None, do_blinding=False,
    )
    assert result["scans"] == result["significance"] == {}
    assert "Skipping frozen" in caplog.text


def test_external_scan_recovers_curvature_without_overwriting_covariance(monkeypatch):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    fit = _model()
    fit.minimize()
    best = fit.x.copy()
    expected = fit.cov_curv.copy()
    saved = 1.25 * fit.cov
    fit.cov_curv = np.full_like(saved, np.nan)

    def load(*args, **kwargs):
        fit.x = best.copy()
        fit.cov = saved.copy()
        fit.external_cov_loaded = True
        fit.external_cov_mask = np.ones(fit.npar, dtype=bool)

    monkeypatch.setattr(fit, "load_fitresult", load)
    args = cli.make_parser().parse_args([
        "input.hdf5", "--externalPostfit", "saved.hdf5", "--noFit",
        "--mcStatDebias", "kfold", "--mcStatDebiasCov", "sandwich",
        "--scan", "sig", "--scanPoints", "3",
    ])
    result = cli._run_single_jax_dataset(
        fit, fit.indata, args, dataset_kind="data",
        nobs=fit.indata.data_obs, varnobs=None, do_blinding=False,
    )
    np.testing.assert_allclose(fit.cov_curv, expected, rtol=1.e-9)
    np.testing.assert_equal(fit.cov, saved)
    scan = result["scans"]["sig"]
    assert np.isfinite(scan["delta_2nll"]).all()
    assert scan["delta_2nll"][1] == pytest.approx(0., abs=1.e-8)
    np.testing.assert_allclose(fit._profile_adjustments(0, [1.]), expected[0, 0] / saved[0, 0])


def test_invalid_reference_keeps_the_saturated_statistic(caplog):
    fit = _model()
    fit.compute_postfit_covariances()
    expected = 2.*(fit.reduced_nll() - fit.mcstat_bb_compensator_value())
    # An extreme sandwich trace makes the effective degrees of freedom
    # negative. In the old CLI, logging sqrt(var) aborted the whole fit.
    fit.cov = np.eye(len(fit.x))*1.e6
    with caplog.at_level("WARNING"):
        result = fit.saturated_test()
    np.testing.assert_allclose(result["chi2"], expected)
    np.testing.assert_allclose(result["mcstat_gof_q"], expected)
    assert np.isnan(result["mcstat_gof_pvalue"])
    assert np.isnan(result["mcstat_gof_var"])
    assert "Invalid MC-stat goodness-of-fit reference" in caplog.text


def test_no_chi_square_reference_at_zero_effective_dof():
    from rabbit_jax.mcstat import mcstat_gof
    result = mcstat_gof(1., np.ones(2), np.ones(2), (1, 1), trace_AinvH=4.)
    assert result["nu"] == 0.
    assert np.isnan(result["pvalue"]) and np.isnan(result["var"])


@pytest.mark.parametrize("flags", [[], ["--noPostfitProfileBB"], ["--noChi2"], ["--prefitOnly"]])
def test_saturated_plot_metadata(flags, tmp_path):
    """The default histogram plot must retain the calibrated probability."""
    import h5py
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    fit = _model(4)
    args = cli.make_parser().parse_args([
        "input.hdf5", "--mcStatDebias", "kfold", "--mcStatDebiasCov", "sandwich",
        "--covMode", "fisher", *flags,
    ])
    result = cli._run_single_jax_dataset(
        fit, fit.indata, args, dataset_kind="data", nobs=fit.indata.data_obs,
        varnobs=None, do_blinding=False,
    )
    path = tmp_path / "folded.h5"
    io_tools.write_fitresults_hdf5(path, {"results": result}, {})
    with h5py.File(path, "r") as saved:
        r = io_tools.get_fitresult(saved)
        if "--noChi2" in flags or "--prefitOnly" in flags:
            assert not r["postfit_profile"]
            assert "chi2_saturated" not in r and "ndfsat" not in r
            return
        assert r["mcstat_gof_q"] == r["chi2"]
        assert r["ndfsat"] == r["ndf"]
        p = r["mcstat_gof_pvalue"]
        assert np.isfinite(p) and abs(p - chi2.sf(r["chi2"], r["ndf"])) > 1.e-5
        if "--noPostfitProfileBB" in flags:
            assert not r["postfit_profile"]
            assert r["chi2_saturated"] == r["chi2"]
            assert r["ndf_saturated"] == r["ndfsat"]
            assert r["mcstat_pvalue_saturated"] == p
        else:
            assert r["postfit_profile"]
            assert p == result["mcstat_gof_pvalue"]


@pytest.mark.parametrize("folded", [False, True])
def test_saved_saturated_plot_replay(tmp_path, folded, monkeypatch):
    """Only a replay of the same fitted sample may reuse its plot statistic."""
    import h5py
    from rabbit import io_tools
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    from tests.test_loo_writer import Sample

    cli = _load_rabbit_fit_module()
    axis = SimpleAxis(name="x", size=4)
    fold = SimpleAxis(name="fold", size=2)

    def write(name):
        w = TensorWriter()
        w.add_channel([axis], "obs")
        n = np.array([[51., 49.], [42., 38.], [39., 41.], [60., 60.]])
        w.add_process(Sample([axis, fold], n), "sig", "obs", signal=True, fold_axis=-1)
        w.add_process(np.array([26., 18., 41., 12.]), "bg", "obs")
        w.add_data(np.array([132., 93., 125., 126.]), "obs")
        w.add_norm_systematic("tilt", "bg", "obs", 1.08)
        return str(w.write(tmp_path, name))

    path = write("model")
    opts = ["--mcStatDebias", "kfold", "--mcStatDebiasCov", "sandwich"] if folded else []
    common = ["--unblind", ".*", "--covMode", "fisher", *opts]

    def run(label, card, *flags, sample="0"):
        dest = tmp_path / label
        assert cli.main([card, "-o", str(dest), "-t", sample, *common, *flags]) == 0
        with h5py.File(dest / "fitresults.hdf5") as saved:
            result = io_tools.get_fitresult(saved)
            return {key: result[key] for key in (
                "chi2", "ndfsat", "mcstat_gof_q", "mcstat_gof_pvalue",
                "postfit_profile", "chi2_saturated", "mcstat_pvalue_saturated",
            ) if key in result}

    reference = run("source", path)
    assert reference["postfit_profile"] and reference["ndfsat"] > 0
    load = ["--noFit", "--externalPostfit", str(tmp_path / "source" / "fitresults.hdf5")]
    replay = run("replay", path, *load, "--saveHists")
    assert replay["postfit_profile"]
    assert replay["chi2"] == reference["chi2"]
    assert replay["ndfsat"] == reference["ndfsat"]
    # A projection changes the presentation and its own mapping statistic,
    # but the fitted sample still has exactly one global test.
    projected = run("projected", path, *load, "--saveHists", "-m", "Project", "obs", "x")
    composite = run("composite", path, *load, "--saveHists", "-m", "BaseMapping", "--compositeMapping")
    assert projected == composite == replay
    fixed = run("fixed", path, *load, "--noPostfitProfileBB")
    assert not fixed["postfit_profile"] and fixed["chi2_saturated"] == reference["chi2"]
    if folded:
        p = reference["mcstat_gof_pvalue"]
        assert np.isfinite(p) and replay["mcstat_gof_pvalue"] == p
        assert replay["mcstat_gof_q"] == reference["mcstat_gof_q"]
        assert fixed["mcstat_pvalue_saturated"] == p
        # Keep sample, likelihood and NLL fixed and change only the saved estimator.
        from rabbit_jax.fitter import JaxFitter
        load_result = JaxFitter.load_fitresult

        def different_estimator(self, *args, **kwargs):
            load_result(self, *args, **kwargs)
            self._external_fold_estimator = "two_group/2"

        with monkeypatch.context() as patch:
            patch.setattr(JaxFitter, "load_fitresult", different_estimator)
            assert run("old_estimator", path, *load) == {"postfit_profile": False}
    for omitted in (
        run("off", path, *load, "--noChi2"),
        run("different_input", write("copy"), *load),
        run("different_dataset", path, *load, sample="-1"),
        run("different_model", path, *load, "--noBinByBinStat"),
    ):
        assert omitted == {"postfit_profile": False}

    # Replacing the card at the old path can preserve even the likelihood
    # value. A different input must not inherit the original plot label.
    from pathlib import Path
    Path(write("replacement")).replace(path)
    assert run("replaced", path, *load) == {"postfit_profile": False}


@pytest.mark.parametrize("mode", ["ordinary", "folded", "fixed", "score", "no_edm"])
def test_unfinished_fit_has_no_postfit_statistic(tmp_path, mode):
    """No automatic or saturated p-value may be based on a stopped fit."""
    import h5py
    from rabbit import io_tools
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    from tests.test_loo_writer import Sample

    cli = _load_rabbit_fit_module()
    axis, fold = SimpleAxis(name="x", size=4), SimpleAxis(name="fold", size=2)
    w = TensorWriter()
    w.add_channel([axis], "obs")
    n = np.array([[51., 49.], [42., 38.], [39., 41.], [60., 60.]])
    w.add_process(Sample([axis, fold], n), "sig", "obs", signal=True, fold_axis=-1)
    w.add_process(np.array([26., 18., 41., 12.]), "bg", "obs")
    w.add_data(np.array([226., 178., 201., 252.]), "obs")
    w.add_norm_systematic("tilt", "bg", "obs", 1.08)
    path = str(w.write(tmp_path, "model"))
    flags = {"ordinary": [], "folded": ["--mcStatDebias", "kfold"],
             "fixed": ["--noPostfitProfileBB"], "score": ["--noHessian"], "no_edm": ["--noEDM"]}[mode]
    common = [path, "--unblind", ".*", "--covMode", "fisher", "--saveHists", "-t", "0", *flags]
    for label, args in (("fresh", []), ("limited", ["--minimizerMaxiter", "1"])):
        dest = tmp_path / label
        assert cli.main([*common, "-o", str(dest), *args]) == 0
        with h5py.File(dest / "fitresults.hdf5") as f:
            out = io_tools.get_fitresult(f)
            m = out["mappings"]["BaseMapping"]
            assert "channels" in m and np.isfinite(m["chi2_prefit"])
            assert np.isfinite(out["nllvalreduced"])
            if label == "fresh":
                assert out["status"] == 0 and "ndfsat" in out
                assert np.isfinite(m["chi2"])
                assert ("mcstat_gof_pvalue" in out) == (mode == "folded")
            else:
                assert (out["status"], out["covstatus"]) == (1, 0)
                assert not out["postfit_profile"]
                assert not {"chi2", "ndf", "ndfsat", "chi2_saturated", "mcstat_gof_pvalue"} & set(out)
                assert "chi2" not in m and "ndf" not in m
