"""Budgeting the BB-frozen block of the traditional impact Hessian."""

import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu


def _fit():
    norm = np.array([[10., 20.], [12., 40.], [21., 15.]])
    card = FitInputData.from_arrays(
        procs=["sig", "bg"], signals=["sig"], norm=norm, sumw2=norm,
        data_obs=norm.sum(axis=1), systs=["a", "b", "c", "d"],
        logk=np.arange(24).reshape(3, 2, 4) * 0.01,
    )
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options())
    fit.set_nobs(card.data_obs)
    return fit


def test_stat_hessian_order_and_partial_chunk(monkeypatch):
    fit = _fit()
    fit.freeze_params("a")
    monkeypatch.setattr(fit, "_choose_hvp_chunk_size", lambda n, **kw: min(n, 2))
    # Asimov likelihood with beta held fixed.
    norm = np.asarray(fit.indata.norm)
    jac = np.column_stack((norm[:, 0], np.einsum("bp,bps->bs", norm, fit.indata.logk)))
    h = jac.T @ (jac / norm.sum(axis=1)[:, None]) + np.diag(fit.cw_np)
    block = [3, 0, 2]
    np.testing.assert_allclose(fit.hess_stat_no_bbb(block), h[np.ix_(block, block)], atol=1.e-10)


def test_oom_halves_only_requested_block(monkeypatch):
    fit = _fit()
    calls = []
    h = np.arange(25.).reshape(5, 5)
    h = h + h.T

    def fake(x, e, *args):
        calls.append(len(e))
        if len(e) > 1:
            raise RuntimeError("RESOURCE_EXHAUSTED: test")
        return np.asarray(e) @ h

    monkeypatch.setattr(fit, "_choose_hvp_chunk_size", lambda n, **kw: n)
    fit._jit_hessp_no_bbb_chunk = fake
    block = [4, 2, 0, 3]
    np.testing.assert_array_equal(fit.hess_stat_no_bbb(block), h[np.ix_(block, block)])
    assert calls == [4, 2, 1, 1, 1, 1]
    with pytest.raises(ValueError, match="Invalid Hessian"):
        fit.hess_stat_no_bbb([-1])


@pytest.mark.parametrize("error", ["RESOURCE_EXHAUSTED", "invalid value"])
def test_single_column_failure_propagates(error):
    fit = _fit()

    def fail(*args):
        raise RuntimeError(error)

    fit._jit_hessp_no_bbb_chunk = fail
    with pytest.raises(RuntimeError, match=error):
        fit.hess_stat_no_bbb([0])
