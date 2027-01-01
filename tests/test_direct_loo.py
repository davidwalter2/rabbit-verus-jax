"""Compare streamed curvature with full differentiation of the original loss."""
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit_jax import direct_loo
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu
from tests.test_loo_parity import _card, _REFERENCE, _assert_matrix


def make_fit(k, **kwargs):
    data = _card(k)
    fit = JaxFitter(
        data, Mu(data, allowNegativeParam=True),
        _default_options(mcStatDebias="kfold", mcStatDebiasCov="sandwich",
                         binByBinStatMode="lite", binByBinStatType="gamma",
                         allowNegativeParam=True, forceBinDgemm=True, **kwargs),
    )
    fit.set_nobs(data.data_obs)
    fit.x = np.array([1.07, 0.65])
    return fit


@pytest.mark.parametrize("k", [4, 8])
def test_independent_tf(k, monkeypatch):
    fit = make_fit(k)
    # A fallback would silently stop exercising the new algorithm.
    def fail(*args, **kwargs):
        raise AssertionError("unexpected generic HVP")
    monkeypatch.setattr(fit, "_assemble_hessian_chunked", fail)
    ref = _REFERENCE[k]
    _assert_matrix(fit.loss_val_grad_hess(return_jax=True)[2], ref["observed"])
    _assert_matrix(fit.mcstat_split_meat(), ref["split_meat"])
    _assert_matrix(fit.fisher_curvature(), ref["fisher"])
    _assert_matrix(fit.mcstat_meat("fisher"), ref["fisher_meat"])
    _assert_matrix(fit.mcstat_meat("observed"), ref["observed_meat"])
    assert len(fit._direct_loo_kernels) == 5


@pytest.mark.parametrize("form", ["taper", "tanh"])
def test_coupled_bound(form, monkeypatch):
    fit = make_fit(3, mcStatFoldBound=0.11, mcStatFoldBoundForm=form)
    monkeypatch.setattr(direct_loo, "_CHUNK_BYTES", 768)
    def matrices():
        return [fit.loss_hess(), fit.fisher_curvature(), fit.mcstat_split_meat()]
    direct = matrices()
    assert ("observed", 3) in fit._direct_loo_kernels
    monkeypatch.setattr(direct_loo, "_MAX_LOCAL_BYTES", 0)
    assert direct_loo.assemble(fit, jnp.asarray(fit.x), "observed") is None
    for actual, expected in zip(direct, matrices()):
        np.testing.assert_allclose(actual, expected, atol=1.e-10, rtol=1.e-10)


@pytest.mark.parametrize("kind,split,symmetric", [
    ("normal", True, True), ("log_normal", False, False), ("log_normal", True, False),
])
def test_hybrid_asymmetric_model(kind, split, symmetric, monkeypatch):
    from rabbit.inputdata import FitInputData
    from rabbit_jax.param_models import LogLinearJacobianTable

    class LogScale(Mu):
        def compute(self, param, full=False):
            return super().compute(jnp.exp(param), full=full)

        def linear_log_jacobian_table(self, full=False):
            # Both terms select one parameter, as in a shared polynomial model.
            return LogLinearJacobianTable(
                np.array([True]), np.array([0]), np.array([0]),
                np.zeros((self.indata.nbins, 1, 2), dtype=np.int32),
                np.full((self.indata.nbins, 1, 2), 0.5),
            )

    rng = np.random.default_rng(787)
    k, n, p, ns = 4, 7, 2, 5
    nf = rng.uniform(20, 40, size=(k, n, p))
    norm = nf.sum(axis=0)
    shape = (n, p, ns) if symmetric else (n, p, 2, ns)
    design = rng.normal(scale=.03, size=shape)
    fields = design + rng.normal(scale=.02, size=(k, *shape))
    # A dense process and sparse rows spanning chunk and fold boundaries.
    design[1:, 1] = 0
    fields[:, 1:, 1] = 0
    fields[-1, -1, 1, ..., -1] = 0.12
    data = FitInputData.from_arrays(
        procs=["sig", "bg"], signals=["sig"], systs=list("abcde"),
        norm=norm, data_obs=norm.sum(axis=1) * 1.05,
        sumw2=norm, logk=design, systematic_type=kind, symmetric_tensor=symmetric,
    )
    data.norm_folds = nf
    data.sumw2_folds = nf.copy()
    data.logk_folds = fields if split else None
    data.mcstat_fold_k = k
    data.mcstat_fold_logk = "leave_one_out"
    data.mcstat_fold_variation_policy = "shared_per_bin"
    fit = JaxFitter(data, LogScale(data, allowNegativeParam=True), _default_options(
        mcStatDebias="kfold", mcStatDebiasCov="sandwich", mcStatFoldBound=0.1,
        binByBinStatMode="full", binByBinStatType="normal-multiplicative",
        allowNegativeParam=True, forceBinDgemm=True, forceHybridLogk=True,
    ))
    fit.set_nobs(data.data_obs)
    fit.x = np.linspace(-.15, .36, ns + 1)
    assert fit._logk_hybrid_spec is not None
    monkeypatch.setattr(direct_loo, "_CHUNK_BYTES", 10_700)
    def matrices():
        return [fit.loss_hess(), fit.fisher_curvature(), fit.mcstat_split_meat(),
                fit.fisher_curvature(debiased=False), fit.hess_ordinary_meat()]
    direct = matrices()
    assert len(fit._direct_loo_kernels) == 5
    monkeypatch.setattr(direct_loo, "_MAX_LOCAL_BYTES", 0)
    for actual, expected in zip(direct, matrices()):
        np.testing.assert_allclose(actual, expected, atol=3.e-10, rtol=2.e-10)


def test_oom_reduces_window_and_preserves_fallback(monkeypatch):
    fit = make_fit(4)
    attempted = []
    def fail(*args):
        attempted.append(args[-2])
        raise RuntimeError("RESOURCE_EXHAUSTED: out of memory")
    monkeypatch.setattr(direct_loo, "_evaluate", fail)
    assert direct_loo.assemble(fit, jnp.asarray(fit.x), "observed") is None
    assert attempted == [4, 2, 1]
    def unexpected(*args):
        raise RuntimeError("bad index")
    monkeypatch.setattr(direct_loo, "_evaluate", unexpected)
    with pytest.raises(RuntimeError, match="bad index"):
        direct_loo.assemble(fit, jnp.asarray(fit.x), "observed")
