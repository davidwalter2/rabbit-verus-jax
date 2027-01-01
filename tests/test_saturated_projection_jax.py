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
