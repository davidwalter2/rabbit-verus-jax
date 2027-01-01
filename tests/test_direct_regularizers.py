"""The local shift Hessian also covers additive and parameter-bound fits."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from rabbit.regularization import helpers
from rabbit_jax import direct_loo
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu, LogLinearJacobianTable
from tests.test_insitu_bound import data as bundle
from tests.test_loo_parity import _card


class _Rate(Mu):
    def compute(self, param, full=False):
        return super().compute(jnp.exp(param), full=full)

    def linear_log_jacobian_table(self, full=False):
        n = self.indata.nbins
        return LogLinearJacobianTable(
            np.array([True]), np.array([0]), np.array([0]),
            np.zeros((n, 1, 1), dtype=np.int32), np.ones((n, 1, 1)),
        )


def _make(folds, kind, bound, covered, *, signed=True):
    data = _card(folds or 2)
    data.systematic_type = kind
    model = (_Rate if covered else Mu)(data, allowNegativeParam=signed)
    params = [str(x.decode() if isinstance(x, bytes) else x) for x in model.params]
    data.auxiliary = bundle(labels=[params[0], "tilt"],
                            coeff_index=np.array([[0, 1, 0], [1, 0, 1]])).auxiliary
    regs = (helpers.load_regularizers(
        [["InSituEfficiencyBound", "passFloor=0"]], data) if bound else [])
    options = _default_options(
        allowNegativeParam=signed,
        mcStatDebias="kfold" if folds else "none", binByBinStatMode="full",
        binByBinStatType="normal-multiplicative", forceBinDgemm=True,
    )
    fit = JaxFitter(data, model, options, regularizers=regs)
    fit.defaultassign()
    fit.set_nobs(data.data_obs)
    fit.x = np.array([.98, 1.24])
    fit.tau = -.25
    return fit


@pytest.mark.parametrize("folds,kind,bound,covered,signed", [
    (0, "normal", False, False, True),
    (0, "normal", True, True, True),
    (0, "log_normal", True, False, False),
    (2, "normal", False, True, True),
    (2, "log_normal", True, False, True),
    (3, "log_normal", True, True, True),
    (4, "normal", True, False, False),
])
def test_exact_projected_curvature(folds, kind, bound, covered, signed, monkeypatch):
    fit = _make(folds, kind, bound, covered, signed=signed)

    def matrices():
        results = [fit.loss_hess(return_jax=True), fit.fisher_curvature(),
                   fit.fisher_curvature(debiased=False), fit.hess_ordinary_meat()]
        if folds:
            results.append(fit.mcstat_split_meat())
            with fit._ordinary_likelihood():
                results.append(fit.loss_hess())
        return results

    fast = matrices()
    assert len(fit._direct_loo_kernels) == len(fast)
    assert (fit._direct_penalty is not None) == bound
    fit.tau = .3
    scaled = fit.loss_hess()
    if bound:
        assert abs(scaled[-1, -1] - fast[0][-1, -1]) > .001
    monkeypatch.setattr(direct_loo, "_MAX_LOCAL_BYTES", 0)
    assert direct_loo.assemble(fit, jnp.asarray(fit.x), "observed") is None
    np.testing.assert_allclose(scaled, fit.loss_hess(), atol=1.e-9, rtol=1.e-10)
    fit.tau = -.25
    for actual, expected in zip(fast, matrices()):
        np.testing.assert_allclose(actual, expected, atol=1.e-9, rtol=1.e-10)


def test_observable_regularizers_stay_on_general_graph():
    fit = _make(0, "normal", False, False)
    fit._regularizers = [SimpleNamespace(needs_observables=True)]
    fit._regularizers_armed = True
    assert direct_loo.assemble(fit, jnp.asarray(fit.x), "observed") is None
