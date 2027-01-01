"""Support, CSR windows and derivatives for opt-in full-sample packing."""
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.parsing import common_parser
from rabbit_jax import direct_loo, packed_hessian as packed
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.io_and_aux import SimpleAxis
from rabbit_jax.param_models import Mu
from tests.test_loo_parity import _card


def test_options():
    parser = common_parser()
    assert parser.get_default("hessianPacking") == "off"
    assert any("--packedHessian" in a.option_strings and a.const == "compact"
               for a in parser._actions)
    data = _card(2)
    with pytest.raises(ValueError, match="hessianPacking"):
        JaxFitter(data, Mu(data), _default_options(hessianPacking="other"))
    fit = JaxFitter(data, Mu(data), _default_options(
        hessianPacking="channel", forceBinDgemm=True))
    assert fit._packing_support is None  # ordinary small cards keep existing dispatch


def test_eight_block_limit_and_cost_model():
    arr = np.ones((6001, 1, 4))
    support = packed.scan(arr, "channel", {i: {"stop": i} for i in range(1, 16)})
    assert len(support.edges) == 9
    assert packed.plan(support, 128) is None
    assert packed.plan(packed.scan(arr * 0, "compact", {}), 128) == ()
    assert not packed.large_enough(4095, 1024)
    assert not packed.large_enough(4096, 1023)
    assert packed.large_enough(4096, 1024)


def test_model_terms_and_partial_channels():
    rng = np.random.default_rng(42)
    n, cut = 4097, 1939
    x = np.zeros((n, 2, 16))
    x[:cut:2, 1, :8] = rng.normal(size=(len(x[:cut:2]), 8))
    x[cut::3, 0, 8:] = rng.normal(size=(len(x[cut::3]), 8))
    ids = np.zeros((n, 1, 2), np.int32)
    ids[cut:, 0, 0] = 2
    values = np.zeros_like(ids, dtype=np.float64)
    values[::4, 0, 0] = 1.
    values[cut - 1, 0, 1] = -1.  # duplicate parameter index
    table = (None, np.arange(3), None, None, ids, values)
    support = packed.with_model(packed.scan(x, "channel", {"a": {"stop": cut}}), table)
    dim = support.columns.shape[1]
    w = rng.normal(size=(n, 3, 3))
    design = np.pad(x, ((0, 0), (0, 1), (3, 0)))
    np.add.at(design, (np.arange(n)[:, None], 2, ids[:, 0]), values[:, 0])
    ref = design.reshape(-1, dim).T @ (w @ design).reshape(-1, dim)
    cb = 128
    blocks = packed.plan(support, cb)
    assert len(blocks) == 2
    def chunk(arr):
        return jnp.asarray(np.pad(arr, ((0, -n % cb), (0, 0), (0, 0)))).reshape(
            -1, cb, *arr.shape[1:])
    a, b = chunk(design), chunk(w)
    got = packed.project(blocks, lambda i: (a[i], b[i]), dim, a.dtype)
    np.testing.assert_allclose(got, ref, atol=5.e-12)


@pytest.mark.parametrize("hybrid,choice", [(True, "channel"), (False, "compact")])
def test_streamed_matrix(monkeypatch, hybrid, choice):
    rng = np.random.default_rng(230)
    n, width, cut = 4109, 18, 2011
    norm = rng.uniform(10., 20., (n, 2))
    logk = np.zeros((n, 2, width))
    for j in range(width):
        sl = slice(0, cut) if j < 9 else slice(cut, n)
        logk[sl, 0, j] = rng.normal(size=len(norm[sl])) * .1
        if j % 3 == 0:
            logk[sl, 0, j][::2] = 0.
        else:
            logk[sl, 0, j][1:] = 0.
    logk[cut - 1, 1, 2] = .03
    logk[cut, 1, 11] = -.1
    logk[-1, 1, 14] = .04
    data = FitInputData.from_arrays(
        procs=["sig", "bkg"], signals=["sig"], systs=[f"p{i}" for i in range(width)],
        data_obs=rng.poisson(norm.sum(axis=1)).astype(np.float64),
        norm=norm, sumw2=norm * .3, logk=logk,
        channel_info={ch: {"axes": [SimpleAxis.integer(0, size, name="obs")],
                           "masked": False, "flow": False}
                      for ch, size in (("a", cut), ("b", n - cut))})
    monkeypatch.setattr(packed, "large_enough", lambda *args: True)
    monkeypatch.setattr(direct_loo, "_CHUNK_BYTES", 128 * 2 * width * 8 * 4)
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), _default_options(
        forceHybridLogk=hybrid, disableHybridLogk=not hybrid, forceBinDgemm=True,
        binByBinStatMode="lite", allowNegativeParam=True, hessianPacking=choice))
    fit.x[1:] = np.linspace(-.4, .3, width)
    assert (fit._logk_hybrid_spec is not None) == hybrid
    def matrices():
        return fit.loss_hess(), fit.gauss_newton_hess(), fit.fisher_curvature()
    fast = matrices()
    cb = next(iter(fit._packing_plans))
    assert ("observed", cb) in fit._direct_loo_kernels
    assert ("gn", cb) in fit._direct_loo_kernels
    assert ("fisher", cb) in fit._direct_loo_kernels
    with monkeypatch.context() as m:
        m.setattr(fit, "_assemble_hessian_bin_dgemm", lambda *a, **kw: pytest.fail("bypassed packing"))
        m.setattr(fit, "loss_val_grad", lambda *a: pytest.fail("repeated gradient"))
        np.testing.assert_allclose(fit.loss_hess(return_jax=True), fast[0], rtol=1.e-12)
    assert len(fit._packing_plans) == 1
    plan = next(iter(fit._packing_plans.values()))
    assert len(plan) == (2 if hybrid else 1)
    fit.use_direct_hessian = False
    for got, want in zip(fast[::2], (fit.loss_hess(), fit.fisher_curvature())):
        np.testing.assert_allclose(got, want, atol=1.e-8, rtol=1.e-10)
    fit.use_direct_hessian = True
    monkeypatch.setattr(direct_loo, "_MAX_LOCAL_BYTES", 0)
    np.testing.assert_allclose(fast[1], fit.gauss_newton_hess(), atol=1.e-8, rtol=1.e-10)


@pytest.mark.parametrize("k", [2, 4])
def test_replica_support_is_never_inferred_from_the_full_sample(monkeypatch, k):
    data = _card(k)
    monkeypatch.setattr(packed, "large_enough", lambda *args: True)
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), _default_options(
        mcStatDebias="kfold", hessianPacking="compact", forceBinDgemm=True))
    assert fit._packing_support is not None
    for mode in ("ordinary", "gn", "meat", "fisher_full"):
        assert direct_loo._packable(fit, mode)
    for mode in ("observed", "fisher", "split"):
        assert not direct_loo._packable(fit, mode)
    # This tiny card would normally be rejected by the cost model.
    # Supply an all-rows packing plan and exercise the real projection.
    def full(support, cb):
        cols = jnp.arange(support.columns.shape[1], dtype=jnp.int32)
        assert cb >= fit.nbins
        rows = jnp.arange(support.rows.size, dtype=jnp.int32)[None, :]
        return ((0, cols, rows, cols),)
    monkeypatch.setattr(packed, "plan", full)
    observed = fit.loss_hess()
    assert not fit._packing_plans
    with fit._ordinary_likelihood():
        warm = fit.loss_hess()
        assert any(mode == "ordinary" for mode, _ in fit._direct_loo_kernels)
    fit.use_direct_hessian = False
    np.testing.assert_allclose(observed, fit.loss_hess(), rtol=1.e-10, atol=1.e-10)
    with fit._ordinary_likelihood():
        np.testing.assert_allclose(warm, fit.loss_hess(), rtol=1.e-10, atol=1.e-10)
