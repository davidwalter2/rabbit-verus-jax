"""Gauss-Newton warm start compared with a dense yield-Jacobian calculation."""
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit_jax import _verified_kernels as vk
from rabbit_jax import direct_loo
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu
from tests.test_loo_parity import _card
from tests.test_absolute_nll import card as cli_card


def model(zero=False, **kw):
    data = _card(4)
    if zero:
        var = np.array(data.sumw2)
        var[:, 1] = 0.
        data.sumw2 = var
    args = dict(gnWarmStart=True, binByBinStatMode="lite", minimizerGtol=1.e-8,
                gnWarmStartMaxiter=3, allowNegativeParam=True) | kw
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), _default_options(**args))
    fit.x[:] = [1.19, -.46]
    return fit


def reference(fit, zero):
    point = jnp.asarray(fit.x)
    obs, log, var, _, beta0, mt = fit._current_args()
    def forward(p):
        return fit._expected_norm_jax(p, mt)
    norm = forward(point)
    jac = np.asarray(jax.jacrev(forward)(point))
    def profile(n):
        return fit._profile_single_term(n.sum(axis=1), n, obs, log, var, beta0)
    h = np.asarray(jax.hessian(profile)(norm))
    out = np.diag(np.asarray(fit.cw)).copy()
    for i, j in enumerate(jac):
        w = h[i, :, i, :].copy()
        np.fill_diagonal(w, np.maximum(np.diag(w), 0.))
        if not zero:
            # Both process directions describe the same active yield.
            np.testing.assert_allclose(w, w[0, 0], atol=1.e-12)
        else:
            bound = np.sqrt(w[0,0] * w[1,1])
            w[1,0] = w[0,1] = np.clip(w[0,1], -bound, bound)
        out += j.T @ w @ j
    return out


@pytest.mark.parametrize("zero,kind,chisq,folded", [
    (False, "gamma", False, True), (True, "gamma", False, False),
    (False, "normal-multiplicative", True, False),
    (True, "normal-additive", True, False),
    (True, "normal-multiplicative", False, True),
    (False, "none", False, False),
])
def test_projected_weights(zero, kind, chisq, folded, monkeypatch):
    fit = model(zero, binByBinStatType=kind if kind != "none" else "gamma",
                noBinByBinStat=kind == "none", chisqFit=chisq,
                mcStatDebias="kfold" if folded else "none", forceBinDgemm=True)
    assert not zero or fit.bbstat.proc_zero_var_mask is not None
    expected = reference(fit, zero)
    got = fit.gauss_newton_hess()
    assert "gn" in fit._direct_loo_builders
    np.testing.assert_allclose(got, expected, rtol=1.e-10, atol=1.e-10)
    assert np.linalg.eigvalsh(got).min() >= -1.e-11
    monkeypatch.setattr(direct_loo, "_MAX_LOCAL_BYTES", 0)
    np.testing.assert_allclose(fit.gauss_newton_hess(), expected, rtol=1.e-10, atol=1.e-10)


def test_psd_projection_of_indefinite_blocks():
    for a,b,c in ((-2., 5., 3.), (4., -1.e5, 9.), (7., 99., .01), (0., 0., 0.)):
        fun = lambda v: vk.direct_gn_quadratic(v[0], v[1], a, b, c)
        h = jax.hessian(fun)(jnp.zeros(2))
        limit = np.sqrt(max(a, 0.) * max(c, 0.))
        cross = np.clip(b, -limit, limit)
        np.testing.assert_allclose(h, [[max(a, 0.), cross], [cross, max(c, 0.)]])
        assert np.linalg.eigvalsh(h).min() > -1.e-12


@pytest.mark.parametrize("method", ["trust-exact", "jax-trust-exact", "dogleg"])
def test_exact_polish_with_frozen_parameter(method, monkeypatch):
    ref = model(gnWarmStart=False)
    fit = model(precondition=True, preconditionParams=[".*"])
    for f in [ref, fit]:
        f.frozen_mask[1] = True
    seen = []
    def track(which, f):
        def wrapped(*a, **kw):
            seen.append(which)
            return f(*a, **kw)
        return wrapped
    monkeypatch.setattr(fit, "loss_hess", track("exact", fit.loss_hess))
    monkeypatch.setattr(fit, "gauss_newton_hess", track("gn", fit.gauss_newton_hess))
    ref.minimize(method="trust-exact")
    fit.minimize(method=method)
    assert "gn" in seen and "exact" in seen[seen.index("gn")+1:]
    np.testing.assert_allclose(fit.x, ref.x, rtol=0., atol=1.e-7)
    np.testing.assert_allclose(fit.cov, ref.cov, rtol=1.e-6)
    assert fit.x[1] == -.46


def test_guard_and_recovery(monkeypatch, caplog):
    with pytest.raises(ValueError, match="gnWarmStartGtol"):
        model(gnWarmStartGtol=np.nan)
    with pytest.raises(ValueError, match="gnWarmStartMaxiter"):
        model(gnWarmStartMaxiter=0)
    fit = model(noDirectHessian=True, forceBinDgemm=True)
    with pytest.raises(ValueError, match="unavailable"):
        fit.gauss_newton_hess()
    fit.minimize(method="trust-exact")
    assert "No direct Gauss-Newton" in caplog.text
    assert not fit._can_use_linearized_hvp() and not fit._direct_loo_builders
    other = model()
    def broken(*a, **kw):
        raise RuntimeError("GN failure")
    monkeypatch.setattr(other, "gauss_newton_hess", broken)
    other.minimize(method="trust-exact")
    assert "GN failure" in caplog.text
    np.testing.assert_allclose(other.x, fit.x, rtol=0., atol=1.e-7)


def test_cli(tmp_path):
    cmd = [sys.executable, "-B", str(Path(__file__).parents[1] / "bin/rabbit_fit.py"),
           str(cli_card(tmp_path)), "-o", str(tmp_path), "-t", "-1", "--noBinByBinStat",
           "--gnWarmStart", "--gnWarmStartGtol", "0.1", "--gnWarmStartMaxiter", "5"]
    subprocess.run(cmd, check=True)
    assert (tmp_path / "fitresults.hdf5").exists()


@pytest.mark.parametrize("kind,covered,signed", [
    ("normal", True, True),
    ("log_normal", False, False),
    ("normal", False, False),
])
def test_squared_poi_bound_and_model_rows(kind, covered, signed, monkeypatch):
    from tests.test_direct_regularizers import _make
    base = _make(4, kind, True, covered, signed=signed)
    opt = _default_options(gnWarmStart=True, forceBinDgemm=True,
                           binByBinStatType="normal-multiplicative",
                           binByBinStatMode="lite", allowNegativeParam=signed,
                           mcStatDebias="kfold")
    fit = JaxFitter(base.indata, base.param_model, opt, regularizers=base._regularizers)
    fit.defaultassign()
    fit.set_nobs(base.indata.data_obs)
    fit.x = base.x.copy()
    fit.tau = -.3
    first = fit.gauss_newton_hess()
    assert "gn" in fit._direct_loo_builders and fit._direct_penalty is not None
    fit.tau = .4
    second = fit.gauss_newton_hess()
    assert abs(second[-1, -1] - first[-1, -1]) > .001
    monkeypatch.setattr(direct_loo, "_MAX_LOCAL_BYTES", 0)
    np.testing.assert_allclose(fit.gauss_newton_hess(), second, atol=1.e-9, rtol=1.e-10)
    fit.tau = -.3
    np.testing.assert_allclose(fit.gauss_newton_hess(), first, atol=1.e-9, rtol=1.e-10)
