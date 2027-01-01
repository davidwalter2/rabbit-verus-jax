"""Coordinate, optimizer and CLI parity for JAX preconditioning."""

from pathlib import Path
import subprocess
import sys

import h5py
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit import io_tools
from rabbit.preconditioner import Preconditioner
from rabbit_jax import preconditioning as pc
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu
from tests.test_absolute_nll import card
from tests.test_loo_parity import _card


def _fit(**options):
    data = _card(2)
    data.systgroups = np.array([b"group"])
    data.systgroupidxs = [[0]]
    opts = dict(precondition=True, preconditionParams=[".*"], preconditionBlocks="none",
                binByBinStatMode="lite", minimizerGtol=1.e-7)
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), _default_options(**(opts | options)))
    fit.set_nobs(data.data_obs)
    fit.x[:] = [1.17, -.45]
    return fit


def test_device_transform_with_unequal_blocks_and_triangular_fallback():
    rng = np.random.default_rng(149)
    x = rng.normal(size=(9, 9))
    p = Preconditioner.from_hessian(x @ x.T + np.eye(9), np.zeros(9),
                                    [[0, 6], [8, 2], [1, 3, 4]])
    assert p.nblock == 7
    for force in (False, True):
        if force:
            p.blocks[0].linv = None
        h = rng.normal(size=(9, 9))
        got = pc.transform_hessian(jnp.asarray(h), pc.device_groups(p))
        np.testing.assert_allclose(got, p.hess_to_internal(h), atol=1.e-13)
    with pytest.raises(ValueError, match="Overlapping"):
        Preconditioner.from_hessian(np.eye(3), np.zeros(3), [[0, 1], [1, 2]])


def test_selection_and_no_reference_for_empty_scope(monkeypatch):
    fit = _fit(preconditionParams=["group"])
    p = fit._build_preconditioner()
    np.testing.assert_array_equal(p.blocks[0].idx, [1])
    fit.frozen_mask[1] = True
    monkeypatch.setattr(fit, "loss_hess", lambda *a: pytest.fail("empty reference"))
    assert fit._build_preconditioner() is None


@pytest.mark.parametrize("chisq", [False, True])
def test_reference_restores_observations_on_failure(monkeypatch, chisq, caplog):
    fit = _fit(preconditionFrom="gaussnewton", chisqFit=chisq)
    saved = fit.nobs_np.copy()
    pred = np.asarray(fit.expected_yield(profile=False))
    assert not np.allclose(saved, pred)
    loss, gradient = fit.loss_val_grad()

    def broken(point):
        np.testing.assert_allclose(fit.nobs_np, pred)
        if chisq:
            np.testing.assert_allclose(fit.varnobs_np, saved)
        raise RuntimeError("injected reference failure")

    monkeypatch.setattr(fit, "loss_hess", broken)
    with pytest.raises(RuntimeError, match="injected"):
        pc.reference_matrix(fit, fit.x, "gaussnewton")
    np.testing.assert_array_equal(fit.nobs_np, saved)
    assert fit._build_preconditioner() is None
    assert "injected reference failure" in caplog.text
    assert "Running without preconditioning" in caplog.text
    np.testing.assert_array_equal(fit.nobs_np, saved)
    val, grad = fit.loss_val_grad()
    assert val == loss
    np.testing.assert_array_equal(grad, gradient)


@pytest.mark.parametrize("method,source,transform,grouping", [
    ("trust-exact", "hessian", "ridge", "auto"),
    ("trust-krylov", "gaussnewton", "ridge", "expressions"),
    ("jax-trust-exact", "hessian", "spectral", "none"),
    ("trust-ncg", "gaussnewton", "spectral", "auto"),
    ("BFGS", "hessian", "ridge", "none"),
])
def test_physical_fit_and_snapshot(method, source, transform, grouping, tmp_path):
    ref = _fit(precondition=False)
    ref.minimize(method="trust-exact")
    snap = tmp_path / "snapshot.hdf5"
    fit = _fit(preconditionFrom=source, preconditionTransform=transform,
               preconditionBlocks=grouping, snapshotFile=str(snap))
    assert fit._build_preconditioner().nblock == 2
    res = fit.minimize(method=method)
    assert fit.edmval < 1.e-11
    np.testing.assert_allclose(fit.x, ref.x, atol=1.e-6, rtol=0.)
    np.testing.assert_allclose(fit.cov, ref.cov, atol=1.e-7)
    np.testing.assert_array_equal(res.x, fit.x)
    np.testing.assert_allclose(res.jac, fit.loss_val_grad()[1], atol=1.e-13)
    if method == "jax-trust-exact":
        assert res.optimality == np.max(np.abs(res.jac))
    with h5py.File(snap) as f:
        np.testing.assert_array_equal(f["x"][...], fit.x)


def test_restart_and_frozen_parameter(monkeypatch):
    from rabbit_jax import fitter
    fit = _fit()
    fit.frozen_mask[1] = True
    start = fit.x.copy()
    actual_minimize = fitter.scipy.optimize.minimize
    seen = []

    def minimize(fun, x, **kw):
        callback = kw["callback"]
        seen.append(callback.xval.copy())
        np.testing.assert_array_equal(x, np.zeros(1))
        if len(seen) == 1:
            from types import SimpleNamespace
            step = np.array([-.25])
            callback(SimpleNamespace(fun=fun(step)[0], x=step))
            callback.stopped_early = True
            raise ValueError("injected restart")
        return actual_minimize(fun, x, **kw)

    monkeypatch.setattr(fitter.scipy.optimize, "minimize", minimize)
    result = fit.minimize(method="trust-exact")
    assert len(seen) == 2 and seen[0][0] != seen[1][0]
    assert fit.x[1] == start[1]
    np.testing.assert_array_equal(result.x, fit.x[:1])
    assert fit.edmval < 1.e-11


def test_constraint_hessian_and_postfit_in_fit_coordinates():
    from rabbit_jax.constraints import solve_trust_constr, Bounds
    h = np.array([[20., 3.], [3., 4.]])
    p = Preconditioner.from_hessian(h, np.array([.5, .2]), [[0, 1]])
    def run(transform):
        return solve_trust_constr(
            lambda x: .5 * (x - 2.) @ jnp.asarray(h) @ (x - 2.), x0=[.5, .2],
            constraints=[Bounds(names=["a"], lower=[-np.inf], upper=[1.])],
            parms=["a", "b"], preconditioner=transform, gtol=1.e-13,
            xtol=1.e-13, barrier_tol=1.e-13, initial_barrier_parameter=1.e-8,
            initial_barrier_tolerance=1.e-9)
    a, b = run(None), run(p)
    for result in (a, b):
        np.testing.assert_allclose(result["x"], [1., 2.75], rtol=0., atol=1.e-7)
        np.testing.assert_allclose(result["multipliers"], [17.75], rtol=0., atol=1.e-6)
    np.testing.assert_allclose(a["x"], b["x"], atol=1.e-5)
    np.testing.assert_allclose(b["hess"], h, atol=1.e-12)
    kkt = b["grad"] + np.array([b["multipliers"][0], 0.])
    np.testing.assert_allclose(b["optimality"], np.max(np.abs(kkt)), atol=1.e-14)
    np.testing.assert_allclose(a["multipliers"], b["multipliers"], atol=1.e-4)


def test_public_cli_precondition(tmp_path):
    cmd = [sys.executable, "-B", str(Path(__file__).parents[1] / "bin/rabbit_fit.py"),
           str(card(tmp_path)), "-o", str(tmp_path), "-t", "-1", "--noBinByBinStat",
           "--precondition", "--preconditionParams", ".*", "--preconditionBlocks",
           "--preconditionFrom", "gaussnewton", "--preconditionTransform", "spectral",
           "--preconditionRidge", "1e-7", "--preconditionBlockThreshold", "0.15"]
    subprocess.run(cmd, check=True)
    result = io_tools.get_fitresult(tmp_path / "fitresults.hdf5", result="asimov")
    assert abs(result["nllvalreduced"]) < 1.e-12


@pytest.mark.parametrize("mode", ["lite", "full"])
@pytest.mark.parametrize("chisq", [False, True])
def test_gaussnewton_uses_auxiliary_observations(monkeypatch, mode, chisq):
    fit = _fit(preconditionFrom="gaussnewton", binByBinStatMode=mode, chisqFit=chisq)
    point = fit.x.copy()
    point[1] = 0.  # no prior gradient
    pred = np.asarray(fit.expected_yield(point, profile=False))
    var = fit.varnobs_np
    fit.set_nobs(pred, var)
    expected = fit.loss_hess(point)
    previous = fit.bbstat.beta0 * 1.7
    fit.bbstat.beta = previous
    hess = fit.loss_hess

    def check_asimov(x):
        np.testing.assert_allclose(fit.nobs_np, pred, atol=1.e-12)
        np.testing.assert_allclose(fit.loss_val_grad(x)[1], 0., atol=1.e-9)
        return hess(x)

    monkeypatch.setattr(fit, "loss_hess", check_asimov)
    for scale in (.4, 2.):
        observed = pred * scale
        fit.set_nobs(observed, var)
        got = pc.reference_matrix(fit, point, "gaussnewton")
        np.testing.assert_allclose(got, expected, atol=1.e-10)
        np.testing.assert_array_equal(fit.nobs_np, observed)
        np.testing.assert_array_equal(fit.bbstat.beta, previous)
        if chisq:
            np.testing.assert_array_equal(fit.varnobs_np, var)


def test_singular_frozen_rows_still_whiten_active_hessian(monkeypatch):
    from rabbit_jax import fitter
    fit = _fit()
    fit.frozen_mask[1] = True
    p = fit._build_preconditioner()
    expected = p.hess_to_internal(np.diag([5., 0.]))[0, 0]
    assert not np.isclose(expected, 5.)
    monkeypatch.setattr(fit, "_build_preconditioner", lambda *a: p)
    monkeypatch.setattr(fit, "loss_hess", lambda *a, **kw: np.array([[5., np.nan], [np.nan, np.nan]]))

    def check(fun, x, **kw):
        np.testing.assert_allclose(kw["hess"](x), [[expected]], atol=1.e-14)
        raise RuntimeError("checked Hessian")

    monkeypatch.setenv("RABBIT_SCIPY_TRUST_EXACT", "1")
    monkeypatch.setattr(fitter.scipy.optimize, "minimize", check)
    with pytest.raises(RuntimeError, match="checked Hessian"):
        fit.minimize(method="trust-exact")


def test_empty_replica_in_empty_data_bin_skips_asimov_reference(caplog):
    data = _card(2)
    data.norm_folds[0, 0] += data.norm_folds[1, 0]
    data.norm_folds[1, 0] = 0.
    data.data_obs = np.asarray(data.data_obs).copy()
    data.data_obs[0] = 0.
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), _default_options(
        precondition=True, preconditionParams=[".*"], preconditionFrom="gaussnewton",
        mcStatDebias="kfold", noBinByBinStat=True))
    assert fit._loo_empty[0]
    before = fit.loss_val_grad()
    assert fit._build_preconditioner() is None
    assert "temporary Asimov" in caplog.text
    assert "Positive Poisson data" not in caplog.text
    assert "Running without preconditioning" in caplog.text
    np.testing.assert_array_equal(fit.nobs_np, data.data_obs)
    after = fit.loss_val_grad()
    assert np.isfinite(after[0]) and after[0] == before[0]
    np.testing.assert_array_equal(after[1], before[1])


def test_hessian_fallback_does_not_swallow_actual_fit_errors(monkeypatch):
    ref, fit = _fit(precondition=False), _fit()
    ref.minimize(method="trust-exact")
    orig = fit.loss_hess
    calls = []

    def once(*args, **kw):
        calls.append(True)
        if len(calls) == 1:
            raise MemoryError("temporary matrix")
        return orig(*args, **kw)

    monkeypatch.setattr(fit, "loss_hess", once)
    fit.minimize(method="trust-exact")
    assert len(calls) > 1
    np.testing.assert_allclose(fit.x, ref.x, atol=1.e-10)
    np.testing.assert_allclose(fit.cov, ref.cov, atol=1.e-10)
    fit.options.preconditionFrom = "bad"
    with pytest.raises(ValueError, match="source"):
        fit._build_preconditioner()


def test_reference_restore_failure_is_fatal(monkeypatch):
    fit = _fit(preconditionFrom="gaussnewton")
    saved, setter = fit.nobs_np.copy(), fit.set_nobs

    def fail_restore(data, variance):
        if np.array_equal(data, saved):
            raise RuntimeError("injected restore failure")
        setter(data, variance)

    monkeypatch.setattr(fit, "set_nobs", fail_restore)
    with pytest.raises(RuntimeError, match="Could not restore observations"):
        fit._build_preconditioner()
