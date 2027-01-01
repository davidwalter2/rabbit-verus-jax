"""Independent auxiliary-measurement shifts, grouping and fit state."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from rabbit import io_tools
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.global_asym_impacts import _envelope
from rabbit_jax.param_models import Mu
from tests.test_absolute_nll import card
from tests.test_loo_parity import _card


def model(folds=False, *, frozen=False, free=False):
    data = _card(2)
    data.constraintweights = np.array([0. if free else 4.])
    data.systgroups = [b"shape"]
    data.systgroupidxs = [np.array([0])]
    pm = Mu(data, allowNegativeParam=True)
    pm.prior_sigmas = np.array([.7])
    label = np.asarray(pm.params).astype(str)[0]
    pm.param_impact_groups = {"calibration": [label], "shape": [label]}
    fit = JaxFitter(data, pm, _default_options(
        allowNegativeParam=True, binByBinStatMode="lite", minimizerGtol=1.e-8,
        mcStatDebias="kfold" if folds else "none"))
    if frozen:
        fit.freeze_params("tilt")
    fit.minimize(method="trust-exact", mcstat_warm_start=False)
    return fit


@pytest.mark.parametrize("folds", [False, True])
def test_refits_and_covariance_start(folds):
    fit = model(folds)
    x, x0, beta, cov = fit.x.copy(), fit.x0.copy(), fit.bbstat.beta.copy(), fit.cov.copy()
    result = fit.minimizer_result
    labels, shifts, groups, grouped = fit.global_asym_impacts_parms(sigma=.8)
    assert list(labels) == [b"tilt", fit.parms[0].encode() + b"_prior"]
    assert list(groups) == [b"shape", b"calibration", b"Total"]
    assert np.isfinite(shifts).all()
    ref = model(folds)
    for row, (idx, width) in enumerate([(1, .5), (0, .7)]):
        for side, sign in enumerate((-1, 1)):
            ref.x = x.copy()
            ref.x0 = x0.copy()
            ref.x0[idx] += sign * .8 * width
            ref.minimize(method="trust-exact", mcstat_warm_start=False)
            np.testing.assert_allclose(shifts[row, side], ref.x - x, atol=2.e-7)
    np.testing.assert_allclose(grouped[0], grouped[-1])
    np.testing.assert_allclose(grouped[1], _envelope(shifts[1:]))
    a, fast, g, fast_groups = fit.global_asym_impacts_parms(
        include=["til.*", str(fit.parms[0])], sigma=.8, linear_warmstart=True)
    np.testing.assert_array_equal(a, labels)
    np.testing.assert_array_equal(g, groups)
    np.testing.assert_allclose(fast, shifts, atol=2.e-7)
    np.testing.assert_allclose(fast_groups, grouped, atol=2.e-7)
    for before, after in [(x, fit.x), (x0, fit.x0), (beta, fit.bbstat.beta), (cov, fit.cov)]:
        np.testing.assert_array_equal(before, after)
    assert fit.minimizer_result is result


def test_filter_free_and_frozen():
    f = model(free=True)
    names, shifts, groups, grouped = f.global_asym_impacts_parms(include="tilt")
    assert not len(names) and not len(groups)
    assert shifts.shape == grouped.shape == (0, 2, 2)
    f = model(frozen=True)
    names, shifts, groups, grouped = f.global_asym_impacts_parms(exclude=str(f.parms[0]))
    assert list(names) == [b"tilt"]
    np.testing.assert_allclose(shifts, 0., atol=1.e-7)
    np.testing.assert_allclose(grouped, 0., atol=1.e-7)
    for sigma in (np.nan, np.inf, -1., 0.):
        with pytest.raises(ValueError, match="Sigma"):
            f.global_asym_impacts_parms(sigma=sigma)


def test_exception_isolation_and_failed_groups(monkeypatch):
    f = model()
    x, x0 = f.x.copy(), f.x0.copy()
    f.snapshot_file = "never_write"
    def step(**kwargs):
        assert f.snapshot_file is None
        if f.x0[1] > x0[1]:
            f.x[:] = 111.
            raise ValueError("injected")
        f.status = 0
    monkeypatch.setattr(f, "minimize", step)
    _, v, _, groups = f.global_asym_impacts_parms()
    assert np.isnan(v[0, 1]).all()
    assert np.isfinite(v[0, 0]).all() and np.isfinite(v[1]).all()
    assert np.isnan(groups[[0, 2]]).all()
    assert np.isfinite(groups[1]).all()
    assert f.snapshot_file == "never_write"
    np.testing.assert_array_equal(f.x, x)
    np.testing.assert_array_equal(f.x0, x0)


def test_envelope():
    v = np.array([[[1., -2.], [3., -1.]], [[-4., 3.], [-2., 4.]]])
    np.testing.assert_array_equal(_envelope(v), [[-4., -2.], [3., 4.]])


@pytest.mark.parametrize("linear", [False, True])
def test_cli(tmp_path, linear):
    cmd = [sys.executable, "-B", str(Path(__file__).parents[1] / "bin/rabbit_fit.py"),
           str(card(tmp_path)), "-o", str(tmp_path), "-t", "-1", "--noBinByBinStat",
           "--globalAsymImpacts", "--globalAsymImpactsInclude", "r.*",
           "--globalAsymImpactsExclude", "unused", "--globalAsymImpactsSigma", ".7"]
    cmd += ["--globalAsymImpactsLinearWarmstart"] if linear else ["--noHessian"]
    subprocess.run(cmd, check=True)
    result = io_tools.get_fitresult(tmp_path / "fitresults.hdf5", result="asimov")
    for key in ("global_impacts_asym", "global_impacts_asym_grouped"):
        h = result[key].get()
        if os.getenv("RABBIT_TEST_WUMS"):
            assert not isinstance(h.axes, dict), "requested real WUMS histograms"
        names = tuple(h.axes) if isinstance(h.axes, dict) else tuple(h.axes.name)
        assert names == ("impacts", "downUpVar", "parms")
        assert h.values().shape[1:] == (2, 2)
        assert np.isfinite(h.values()).all()
    np.testing.assert_allclose(result["global_impacts_asym"].get().values()[0, :, 1],
                               [-.35, .35], atol=1.e-6)


@pytest.mark.parametrize("events, no_hessian, no_edm", [
    (1.e4, False, False), (1.e6, False, False),
    (1.e6, True, False), (1.e6, False, True), (1.e6, True, True),
])
def test_default_tolerances_at_high_statistics(events, no_hessian, no_edm, monkeypatch):
    from rabbit.inputdata import FitInputData
    rng = np.random.default_rng(141)
    n, p = 35, 10
    nominal = rng.uniform(.3, 1.5, (n, 2)) * events
    card = FitInputData.from_arrays(
        procs=["s", "b"], signals=["s"], systs=[f"u{i}" for i in range(p)],
        data_obs=rng.poisson(nominal.sum(axis=1)).astype(float), norm=nominal,
        logk=rng.normal(0., .03, (n, 2, p)), sumw2=nominal)
    card.systgroups, card.systgroupidxs = ["all"], [np.arange(p)]
    def fitter():
        return JaxFitter(card, Mu(card, allowNegativeParam=True),
                         _default_options(allowNegativeParam=True))
    fit = fitter()
    fit.options.noHessian = no_hessian
    fit.options.noEDM = no_edm
    fit.minimize()
    assert fit.status == 0
    if no_hessian or no_edm:
        # The impact calculation must not request a fresh dense postfit Hessian.
        monkeypatch.setattr(fit, "_postfit_bread",
                            lambda *args, **kwargs: pytest.fail("dense postfit curvature"))
    nominal_x = fit.x.copy()
    labels, shifts, groups, grouped = fit.global_asym_impacts_parms()
    assert len(labels) == p and len(groups) == 2
    assert np.isfinite(shifts).all() and np.isfinite(grouped).all()
    np.testing.assert_array_equal(fit.x, nominal_x)
    # Explicit postfits at both shifts of every source. The EDM, in
    # contrast to an absolute gradient, accounts for the scale of the fit.
    ref = fitter()
    for i in range(p):
        for j, sign in enumerate((-1, 1)):
            ref.x, ref.x0 = nominal_x.copy(), fit.x0.copy()
            ref.x0[1 + i] += sign
            ref.x[1 + i] += sign
            ref.minimize(mcstat_warm_start=False)
            assert ref.status == 0
            np.testing.assert_allclose(shifts[i, j], ref.x - nominal_x, atol=2.e-8)


def test_refit_edm_distinguishes_bad_displacements(monkeypatch):
    fit = model()
    x, centre = fit.x.copy(), fit.x0.copy()
    minimize = fit.minimize
    def interrupted(**kwargs):
        minimize(**kwargs)
        fit.status = 1
        if fit.x0[1] > centre[1]:
            fit.x[0] += .3
    monkeypatch.setattr(fit, "minimize", interrupted)
    _, shifts, _, _ = fit.global_asym_impacts_parms(include="tilt")
    assert np.isfinite(shifts[0, 0]).all()
    assert np.isnan(shifts[0, 1]).all()
    np.testing.assert_array_equal(fit.x, x)
    fit.options.noHessian = True
    _, shifts, _, _ = fit.global_asym_impacts_parms(include="tilt")
    assert np.isnan(shifts).all()


@pytest.mark.parametrize("flag", ["noHessian", "noEDM"])
def test_impact_stop_with_no_postfit_distance(flag, monkeypatch):
    """Distinguish an unchecked stop from an explicit iteration cap."""
    from types import SimpleNamespace

    fit = model()
    setattr(fit.options, flag, True)
    x, x0 = fit.x.copy(), fit.x0.copy()
    result = SimpleNamespace(success=False, fun=1., jac=np.full(fit.npar, .01), nit=1,
                             hess=np.eye(fit.npar))
    monkeypatch.setattr(fit, "_minimize_unconstrained_leg", lambda *args, **kwargs: result)

    def gradient():
        # A small distance on the down shift, a large one on the up shift.
        return 1., np.full(fit.npar, 1.e-4 if fit.x0[1] < x0[1] else 1.)

    monkeypatch.setattr(fit, "loss_val_grad", gradient)
    _, shifts, _, _ = fit.global_asym_impacts_parms(include="tilt")
    assert np.isfinite(shifts[0, 0]).all() and np.isnan(shifts[0, 1]).all()
    fit.options.minimizerMaxiter = 1
    _, shifts, _, _ = fit.global_asym_impacts_parms(include="tilt")
    assert np.isnan(shifts).all()
    np.testing.assert_array_equal(fit.x, x)
    np.testing.assert_array_equal(fit.x0, x0)
