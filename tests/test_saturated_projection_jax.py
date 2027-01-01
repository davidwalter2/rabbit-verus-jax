"""Tests for independently saturated projected output bins."""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.special import xlogy

from rabbit import io_tools
from rabbit.inputdata import FitInputData
from rabbit.tensorwriter import TensorWriter
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.io_and_aux import SimpleAxis
from rabbit_jax.param_models import Mu
from rabbit_jax import saturated_projection as sat
from tests.test_loo_parity import _card


DATA = np.array([30., 18., 12., 8.])
YIELD = np.array([10., 30., 20., 5.])
GROUPS = np.array([0, 0, 1, 1])


def expected():
    obs, y = (a.reshape(2, 2).sum(axis=1) for a in (DATA, YIELD))
    return np.sqrt(obs / y), 2 * np.sum(xlogy(obs, obs / y) - obs + y)


def fixed(blind=False):
    card = FitInputData.from_arrays(
        procs=["testsignal"], signals=["testsignal"], systs=[],
        data_obs=DATA, norm=YIELD[:, None], sumw2=YIELD[:, None],
        logk=np.zeros((4, 1, 0)))
    fit = JaxFitter(card, Mu(card), _default_options(noBinByBinStat=True), do_blinding=blind)
    fit.freeze_params("testsignal")
    return fit


@pytest.mark.parametrize("hessian", [True, False])
def test_exact_poisson_groups(hessian):
    fit = fixed()
    result = fit.run_projected_saturated_fit(
        GROUPS, 2, no_hessian=not hessian, mapping_tag="first", parent_snapshot_path=None)
    child = result["fitter"]
    scales, dq = expected()
    np.testing.assert_allclose(child.x[1:], scales, atol=2.e-6)
    np.testing.assert_allclose(result["deviance"], dq, atol=1.e-9)
    np.testing.assert_array_equal(child.frozen_mask, [True, False, False])
    assert child._has_frozen and child.frozen_params == fit.frozen_params
    assert result["nll_warm"] == pytest.approx(result["nll_main"])
    if hessian:
        np.testing.assert_allclose(np.diag(result["covariance"])[1:],
                                   .25 / YIELD.reshape(2, 2).sum(-1), rtol=1.e-5)
    else:
        assert result["covariance"] is None


def test_blinding_and_snapshot(tmp_path):
    card = _card(2)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True),
                    _default_options(binByBinStatMode="lite"), do_blinding=True)
    fit.blinding.values_poi_add[:] = .2
    fit.blinding.arm(True)
    fit.x0[-1] = -.27
    fit.bbstat.beta0 = fit.bbstat.beta0 * 1.1
    fit.minimize()
    before = fit.x.copy(), fit.x0.copy(), fit.cov.copy()
    path = tmp_path / "main.hdf5"
    path.write_bytes(b"parent")
    for arm in (True, False):
        fit.blinding.arm(arm)
        fit.tau = -.9
        child, psi = sat._augment(fit, {"ch0": GROUPS}, "map / two", path, card.channel_info)
        assert child.blinding.armed == arm
        assert child.snapshot_file == str(tmp_path / "main_map_two.hdf5")
        assert child.tau == -.9
        np.testing.assert_array_equal(psi, [1, 2])
        np.testing.assert_array_equal(child.bbstat.beta0, fit.bbstat.beta0)
        assert child.reduced_nll() == pytest.approx(fit.reduced_nll(), rel=1.e-11)
        np.testing.assert_allclose(child.loss_val_grad()[1][[0, 3]], fit.loss_val_grad()[1],
                                   atol=1.e-10)
    assert path.read_bytes() == b"parent"
    for orig, current in zip(before, (fit.x, fit.x0, fit.cov)):
        np.testing.assert_array_equal(orig, current)


@pytest.mark.parametrize("bbb", [False, True])
def test_debiased_projection(bbb):
    card = _card(4)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True),
                    _default_options(mcStatDebias="kfold", noBinByBinStat=not bbb))
    fit.freeze_params("sig")
    fit.minimize()
    result = fit.run_projected_saturated_fit(GROUPS, 2)
    assert 0. < result["mcstat_pvalue"] <= 1.
    assert result["deviance"] > 0.
    fit.set_mcstat_asimov(True)
    asimov = fit.run_projected_saturated_fit(GROUPS, 2)
    assert asimov["deviance"] == pytest.approx(0., abs=1.e-8)
    assert asimov["mcstat_pvalue"] == pytest.approx(1., abs=1.e-5)
    with pytest.raises(ValueError, match="Hessian"):
        fit.run_projected_saturated_fit(GROUPS, 2, no_hessian=True)


def test_projection_lifting_a_null_direction():
    card = _card(4)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True),
                    _default_options(mcStatDebias="kfold", noBinByBinStat=True))
    fit.minimize()
    r = fit.run_projected_saturated_fit(np.arange(4), 4)
    assert r["fitter"].minimizer_result is None
    assert np.isnan(r["deviance"]) and np.isnan(r["mcstat_pvalue"])


@pytest.mark.parametrize("ids", [[1, 1, 1, 1], [1, 1], [-2, 1, 0, 1],
                                 [0., 1., 2., 3.], {"unknown": GROUPS}])
def test_bad_indices(ids):
    with pytest.raises(ValueError):
        fixed().run_projected_saturated_fit(ids, 2)


@pytest.mark.parametrize("hessian", [True, False])
def test_projection_cli(tmp_path, hessian):
    w = TensorWriter()
    w.add_channel([SimpleAxis.integer(0, 2, name=name) for name in ("a", "b")])
    w.add_data(DATA.reshape(2, 2), "ch0")
    w.add_process(YIELD.reshape(2, 2), "testsignal", signal=True,
                  variances=YIELD.reshape(2, 2))
    path = w.write(tmp_path)
    cmd = [sys.executable, "-B", str(Path(__file__).parents[1] / "bin/rabbit_fit.py"),
           str(path), "-o", str(tmp_path), "-t", "0", "--unblind", ".*",
           "--noBinByBinStat", "--freezeParameters", "testsignal",
           "-m", "Project", "ch0", "a", "--computeSaturatedProjectionTests"]
    if not hessian:
        cmd.append("--noHessian")
    subprocess.run(cmd, check=True)
    result = io_tools.get_fitresult(tmp_path / "fitresults.hdf5")
    projection = result["mappings"]["Project ch0 a"]
    scales, dq = expected()
    assert projection["ndf_saturated"] == 2
    assert projection["chi2_saturated"] == pytest.approx(dq)
    alt = projection["saturated_fit"]
    assert ("cov" in alt) == hessian
    assert ("edmval" in alt) == hessian
    assert "minimizer_status" in alt
    hist = alt["parms"].get()
    if os.getenv("RABBIT_TEST_WUMS"):
        assert not isinstance(hist.axes, dict)
    np.testing.assert_allclose(hist.values()[1:], scales, atol=2.e-6)

@pytest.mark.parametrize("mode", ["poisson", "chisq"])
def test_bare_mc_variance(mode):
    card = _card(2)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(
        mcStatDebias="kfold", noBinByBinStat=True, chisqFit=mode == "chisq"))
    if mode == "chisq":
        fit.set_nobs(fit.nobs_np, np.linspace(100., 250., 4))
    def prediction(x):
        return np.asarray(fit._expected_norm_jax(x)).sum(-1)
    eps = 1.e-5 * np.eye(fit.npar)
    jac = np.stack([(prediction(fit.x + u) - prediction(fit.x - u)) / 2.e-5
                    for u in eps], axis=1)
    var = fit.varnobs_np if mode == "chisq" else prediction(fit.x)
    weight = np.asarray(card.sumw2).sum(-1) / var**2
    np.testing.assert_allclose(sat._extra_variance(fit), jac.T @ (weight[:, None] * jac),
                               atol=2.e-8, rtol=1.e-9)


def test_penalty_and_anchors():
    card = _card(2)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True),
                    _default_options(noBinByBinStat=True),
                    regularizer=lambda x: (x[1] - .2)**2)
    fit.minimize()
    child, _ = sat._augment(fit, {"ch0": GROUPS}, "penalty", None, card.channel_info)
    np.testing.assert_allclose(child.reduced_nll(), fit.reduced_nll(), atol=1.e-10)
    np.testing.assert_allclose(child.loss_val_grad()[1][[0, 3]], fit.loss_val_grad()[1],
                               atol=1.e-10)
    with pytest.raises(ValueError, match="n_groups"):
        fit.run_projected_saturated_fit(GROUPS, 3)


@pytest.mark.parametrize("debiased", [False, True])
def test_flat_scale(debiased):
    # The yield depends on mu times the two bin scales. At the Asimov
    # point the gradient vanishes and the floating Hessian is singular.
    norm = np.full((4, 1), 16.)
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], data_obs=norm[:, 0], norm=norm,
        sumw2=norm, logk=np.zeros((4, 1, 0)))
    if debiased:
        card.norm_folds = np.repeat(norm[None] / 4, 4, axis=0)
        card.sumw2_folds = card.norm_folds.copy()
        card.mcstat_fold_k = 4
        card.mcstat_fold_logk = "leave_one_out"
        card.mcstat_fold_variation_policy = "shared_per_bin"
    opts = _default_options(noBinByBinStat=True, mcStatDebias="kfold" if debiased else "none")
    fit = JaxFitter(card, Mu(card), opts)
    fit.minimize()
    result = fit.run_projected_saturated_fit(GROUPS, 2)
    assert result["fitter"].status == 0
    assert result["edm"] is None and result["covariance"] is None
    assert result["deviance"] == pytest.approx(0., abs=1.e-9)
    assert np.isfinite(result["nll_sat"])
    if debiased:
        assert result["mcstat_pvalue"] == pytest.approx(1., abs=1.e-6)


def test_unbounded_continuous_m():
    fit = fixed()
    fit.mcStatDebias = "continuousM"
    with pytest.raises(ValueError, match="continuousM"):
        fit.run_projected_saturated_fit(GROUPS)
    for options, text in [
        (["--mcStatDebias", "continuousM"], "continuousM"),
        (["--noFit"], "--externalPostfit"),
    ]:
        result = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).parents[1] / "bin/rabbit_fit.py"),
             "unused-input", "--computeSaturatedProjectionTests", *options],
            capture_output=True, text=True)
        assert result.returncode == 2
        assert text in result.stderr.splitlines()[-1]


def test_reuse_prefit_anchors():
    from rabbit.mappings.mapping import BaseMapping
    from rabbit.regularization.insitu import InSituEfficiencyBound
    from rabbit.regularization.svd import SVD
    from tests.test_insitu_bound import data as bundle

    card = _card(2)
    card.auxiliary = bundle(2, labels=["sig", "tilt"]).auxiliary
    mapping = BaseMapping(card)
    svd = SVD(mapping)
    bound = InSituEfficiencyBound(mapping, card.dtype, indata=card)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True),
                    _default_options(noBinByBinStat=True), regularizers=[svd, bound])
    fit.defaultassign()
    anchor = svd.nexp0
    fit.x[:] = [1.1, -.45]
    assert not np.allclose(anchor, fit.expected_yield(profile=False))
    child, _ = sat._augment(fit, {"ch0": GROUPS}, "penalty", None, card.channel_info)
    svdc, boundc = child.regularizers
    assert svdc is not svd and boundc is not bound
    assert svdc.indata is card and svdc.mapping is boundc.mapping is mapping
    assert svdc.nexp0 is svd.nexp0 is anchor
    np.testing.assert_array_equal(bound._sorted_pos_np, [0, 1])
    np.testing.assert_array_equal(boundc._sorted_pos_np, [0, 3])
    np.testing.assert_allclose(child.reduced_nll(), fit.reduced_nll(), atol=1.e-10)
    np.testing.assert_allclose(child.loss_val_grad()[1][[0, 3]], fit.loss_val_grad()[1],
                               atol=1.e-10)


@pytest.mark.parametrize("failure", ["negative", "nonfinite", "optimizer"])
def test_failed_fit_without_curvature(monkeypatch, failure):
    from rabbit_jax.fitter import CurvatureError
    parent = fixed()
    child, psi = sat._augment(parent, {"ch0": GROUPS}, "bad", None, parent.indata.channel_info)
    monkeypatch.setattr(sat, "_augment", lambda *a: (child, psi))

    def fail():
        child.status = 1
        error = CurvatureError("test")
        if failure == "negative":
            error.failed_block = np.diag([1., -1.])
        elif failure == "optimizer":
            error.failed_block = np.diag([1., 0.])
        raise error

    if failure == "optimizer":
        monkeypatch.setattr(child, "minimize", lambda **kw: setattr(child, "status", 1))
    monkeypatch.setattr(child, "_compute_cov_and_edm", fail)
    result = parent.run_projected_saturated_fit(GROUPS)
    assert np.isnan(result["deviance"]) and result["covariance"] is None


@pytest.mark.parametrize("factor", [1.e3, 1.e5])
def test_precision_limited_no_hessian(factor, monkeypatch):
    # The trust solver can stop with ||grad|| > 1e-6 even at EDM 2e-13.
    card = FitInputData.from_arrays(
        procs=["signal"], signals=["signal"], data_obs=DATA*factor,
        norm=YIELD[:, None]*factor, sumw2=YIELD[:, None]*factor,
        logk=np.zeros((4, 1, 0)))
    fit = JaxFitter(card, Mu(card), _default_options(noHessian=True, noBinByBinStat=True))
    fit.freeze_params("signal")
    def forbidden(*a, **kw):
        pytest.fail("Projection requested an extra postfit covariance with --noHessian")
    monkeypatch.setattr(JaxFitter, "_compute_cov_and_edm", forbidden)
    r = fit.run_projected_saturated_fit(GROUPS, no_hessian=True)
    assert r["edm"] is None and r["covariance"] is None
    assert r["deviance"] == pytest.approx(expected()[1]*factor, rel=1.e-11)
    child = r["fitter"]
    child.minimizer_result.hess = None
    assert sat._stationary(child, None)
    child.x[1] += .01
    assert not sat._stationary(child, None)


@pytest.mark.parametrize("debiased", [True, False])
@pytest.mark.parametrize("scale", [1., 1.e5])
def test_empty_projected_bin(debiased, scale):
    norm = scale*np.array([[20.], [31.], [11.], [0.]])
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], data_obs=scale*np.array([19., 35., 11., 0.]),
        norm=norm, sumw2=norm, logk=np.zeros((4, 1, 0)))
    if debiased:
        card.norm_folds = np.repeat(norm[None]/4, 4, axis=0)
        card.sumw2_folds = card.norm_folds.copy()
        card.mcstat_fold_k = 4
        card.mcstat_fold_logk = "leave_one_out"
        card.mcstat_fold_variation_policy = "shared_per_bin"
    fit = JaxFitter(card, Mu(card), _default_options(
        noBinByBinStat=True, mcStatDebias="kfold" if debiased else "none"))
    fit.freeze_params("sig")
    r = fit.run_projected_saturated_fit(np.array([0,0,1,2]))
    assert r["edm"] is None and r["covariance"] is None
    assert r["deviance"] == pytest.approx(2.*scale*(54.*np.log(54./51.) - 3.), rel=1.e-9)
    if debiased:
        assert np.isfinite(r["mcstat_pvalue"])
        if scale > 1.:
            assert r["mcstat_pvalue"] == 0.


def test_projection_cli_exception_isolated(tmp_path):
    w = TensorWriter()
    w.add_channel([SimpleAxis.integer(0, 2, name=name) for name in ("a", "b")])
    w.add_data(DATA.reshape(2, 2), "ch0")
    w.add_process(YIELD.reshape(2, 2), "testsignal", signal=True,
                  variances=YIELD.reshape(2, 2))
    path = w.write(tmp_path)
    # Exercise the real CLI, including the serializer. Fail one child only.
    # Its sibling should be released after the summary arrays have been saved.
    code = """
import runpy, sys, weakref
from rabbit_jax.fitter import JaxFitter
call = JaxFitter.run_projected_saturated_fit
refs = []
def invoke(self, *a, **kw):
    if kw['mapping_tag'].endswith(' a'):
        raise RuntimeError('sensitive detail')
    r = call(self, *a, **kw)
    refs.append(weakref.ref(r['fitter']))
    return r
JaxFitter.run_projected_saturated_fit = invoke
main = runpy.run_path(sys.argv[1])['main']
assert main(sys.argv[2:]) == 0
assert len(refs) == 1 and refs[0]() is None
"""
    cmd = [sys.executable, "-B", "-c", code,
           str(Path(__file__).parents[1] / "bin/rabbit_fit.py"), str(path), "-o", str(tmp_path),
           "-t", "0", "--unblind", ".*", "--noBinByBinStat", "--freezeParameters", "testsignal",
           "-m", "Project", "ch0", "b", "-m", "Project", "ch0", "a",
           "--computeSaturatedProjectionTests"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    log = proc.stdout + proc.stderr
    assert "sensitive detail" not in log and "Saving the nominal fit" in log
    result = io_tools.get_fitresult(tmp_path / "fitresults.hdf5")
    assert np.isfinite(result["nllvalreduced"])
    assert np.isnan(result["mappings"]["Project ch0 a"]["chi2_saturated"])
    assert np.isfinite(result["mappings"]["Project ch0 b"]["chi2_saturated"])


@pytest.mark.parametrize("rate,seed,debiased,no_hessian", [
    (1.e2, 0, False, False), (1.e4, 0, False, False),
    (1.e6, 1, False, False), (1.e6, 3, True, False),
    (1.e4, 3, False, True),
])
def test_fluctuated_flat_scale(rate, seed, debiased, no_hessian):
    norm = rate * np.array([1., 1.35, .91, 1.14])[:, None]
    data = np.random.default_rng(seed).poisson(norm[:, 0]).astype(float)
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], data_obs=data, norm=norm,
        sumw2=norm, logk=np.zeros((4, 1, 0)))
    if debiased:
        card.norm_folds = np.repeat(norm[None] / 4, 4, axis=0)
        card.sumw2_folds = card.norm_folds.copy()
        card.mcstat_fold_k = 4
        card.mcstat_fold_logk = "leave_one_out"
        card.mcstat_fold_variation_policy = "shared_per_bin"
    opts = _default_options(noBinByBinStat=True, noHessian=no_hessian,
                            mcStatDebias="kfold" if debiased else "none")
    fit = JaxFitter(card, Mu(card), opts)
    fit.minimize()
    r = fit.run_projected_saturated_fit(GROUPS, no_hessian=no_hessian)
    assert r["covariance"] is None and r["edm"] is None
    # Closed-form likelihood ratio for a profiled normalization and two free rates.
    obs = np.bincount(GROUPS, weights=data)
    y = np.bincount(GROUPS, weights=norm[:, 0]) * (data.sum()/norm.sum())
    q = 2. * np.sum(xlogy(obs, obs / y) - obs + y)
    assert r["deviance"] == pytest.approx(q, abs=1.e-7)
    if debiased:
        assert np.isfinite(r["mcstat_pvalue"])


def test_projected_rank_is_independent_of_units():
    block = np.diag([1.e10, 1.e-10, 0.])
    eig, _, cutoff, _ = sat._spectral_block(block)
    np.testing.assert_array_equal(eig > cutoff, [False, True, True])
    eig, _, cutoff, _ = sat._spectral_block(np.diag([1.e10, -1.e-10]))
    assert eig[0] < -cutoff


def test_stationarity_requires_a_vanishing_null_score():
    from types import SimpleNamespace
    fit = SimpleNamespace(minimizer_result=SimpleNamespace(fun=1.),
                          frozen_mask=np.zeros(2, bool))
    block = np.array([[1., 1.], [1., 1.]])
    fit.loss_val_grad = lambda: (1., np.array([.001, -.001]))
    assert not sat._stationary(fit, block)
    fit.loss_val_grad = lambda: (1., np.array([.001, .001]))
    assert sat._stationary(fit, block)
    assert not sat._stationary(fit, np.diag([-1.e-11, 1.e11]))


@pytest.mark.parametrize("kind", ["displaced", "periodic", "minimum"])
def test_projected_test_needs_a_successful_parent(tmp_path, kind):
    """A failed reference fit cannot define a projected likelihood ratio."""
    import h5py
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    writer = TensorWriter()
    writer.add_channel([SimpleAxis.integer(0, 2, name=s) for s in ("a", "b")])
    writer.add_data(DATA.reshape(2, 2), "ch0")
    writer.add_process(YIELD.reshape(2, 2), "testsignal", signal=True)
    card = writer.write(tmp_path)
    src = tmp_path / "point.hdf5"
    with h5py.File(src, "w") as f:
        f["parms"] = np.array(["testsignal"], dtype="S")
        f["x"] = [DATA.sum() / YIELD.sum() if kind == "minimum" else 1.25]
        if kind == "periodic":
            f.attrs["reason"] = "periodic"

    flags = ["--noHessian"] if kind == "periodic" else []
    cli = _load_rabbit_fit_module()
    assert cli.main([str(card), "-o", str(tmp_path), "-t", "0", "--unblind", ".*",
                     "--noBinByBinStat", "--allowNegativeParam",
                     "--externalPostfit", str(src), "--noFit", "--saveHists",
                     "-m", "Project", "ch0", "a", "--computeSaturatedProjectionTests",
                     *flags]) == 0
    out = io_tools.get_fitresult(tmp_path / "fitresults.hdf5")
    bucket = out["mappings"]["Project ch0 a"]
    assert "channels" in bucket
    if kind == "minimum":
        assert out["status"] == 0
        assert np.isfinite(bucket["chi2_saturated"])
        assert "saturated_fit" in bucket
    else:
        assert (out["status"], out["covstatus"]) == (1, 0)
        assert "chi2" not in bucket
        assert not any("saturated" in key for key in bucket)


@pytest.mark.parametrize("flags", [[], ["--noEDM"], ["--noHessian"], ["--noHessian", "--noEDM"]])
def test_high_statistics_parent(tmp_path, flags):
    """An absolute gradient threshold can reject a very precise Poisson minimum."""
    import h5py
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    scale = 1.e7
    w = TensorWriter()
    w.add_channel([SimpleAxis.integer(0, 2, name=s) for s in ("a", "b")])
    w.add_data(scale * DATA.reshape(2, 2), "ch0")
    w.add_process(scale * YIELD.reshape(2, 2), "testsignal", signal=True)
    card = w.write(tmp_path)
    common = [str(card), "-t", "0", "--unblind", ".*", "--noBinByBinStat",
              "-m", "Project", "ch0", "a", "--saveHists"]
    totals = scale * np.array([48., 20.])
    main = scale * np.array([40., 25.]) * (68. / 65.)
    deviance = 2 * np.sum(xlogy(totals, totals / main) - totals + main)
    for label, extra in (("early", ["--minimizerMaxiter", "1"]), ("done", [])):
        dest = tmp_path / label
        snap = tmp_path / (label + ".hdf5")
        assert cli.main([*common, "-o", str(dest), "--snapshotFile", str(snap),
                         "--computeSaturatedProjectionTests", *flags, *extra]) == 0
        with h5py.File(dest / "fitresults.hdf5") as f, h5py.File(snap) as s:
            result = io_tools.get_fitresult(f)
            group = result["mappings"]["Project ch0 a"]
            if label == "early":
                assert result["status"] == 1 and s.attrs["reason"] == "stopped"
                assert "chi2_saturated" not in group and "chi2" not in group
            else:
                assert result["status"] == 0 and s.attrs["reason"] == "converged"
                assert group["chi2_saturated"] == pytest.approx(deviance, rel=1.e-10)
                assert np.isfinite(group["chi2"])
                if flags:
                    assert np.isnan(result["edmval"])
                if "--noHessian" in flags:
                    assert "cov" not in result and result["covstatus"] == 0

    # A converged point remains usable for a covariance-free score test.
    dest = tmp_path / "reload"
    assert cli.main([*common, "-o", str(dest), "--noFit", "--noHessian",
                     "--externalPostfit", str(snap)]) == 0
    with h5py.File(dest / "fitresults.hdf5") as f:
        result = io_tools.get_fitresult(f)
        assert result["status"] == 0
        assert np.isfinite(result["mappings"]["Project ch0 a"]["chi2"])
