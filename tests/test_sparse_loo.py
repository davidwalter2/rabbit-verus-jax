"""Differential checks on compact COO supports, using dense fits as a reference."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from rabbit.inputdata import FitInputData
from rabbit.tensorwriter import TensorWriter
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.io_and_aux import SparseTensorData, SimpleAxis
from rabbit_jax.param_models import Mu, _norm_process
from tests.test_loo_writer import Sample


def card(path, sparse, kind, k, no_shift=False):
    w = TensorWriter(sparse=sparse, systematic_type=kind)
    for ch, masked in (("tail", True), ("obs", False)):
        x = SimpleAxis(name="x", size=7)
        f = SimpleAxis(name="fold", size=k)
        w.add_channel([x], ch, masked=masked)
        background = np.arange(7.) + 15.
        if masked:
            background[2:] = 0.
        sig = np.array([0., 2., 37., 59., 33., 0., 43.])[:, None] * np.linspace(.9, 1.2, k)
        w.add_process(Sample([x, f], sig), "signal", ch, signal=True, fold_axis=-1)
        w.add_process(Sample([x], background), "bg", ch)
        if not no_shift:
            shift = np.array([0., .1, .16, .002, .05, 0., .001])[:, None]
            up = sig * (1 + shift * np.linspace(-1., 1., k))
            w.add_systematic(Sample([x, f], up), "s", "signal", ch, fold_axis=-1)
            w.add_systematic([background * 1.03, background * .96], "b", "bg", ch,
                             symmetrize=None)
        if not masked:
            w.add_data(background + sig.sum(axis=1) * 1.1, ch)
    return FitInputData(w.write(path, "sparse" if sparse else "dense"))


def fit(card, mode):
    options = _default_options(mcStatDebias="kfold", mcStatFoldMinKstat=20.,
                               mcStatFoldMaxDeviation=.06, mcStatFoldBound=.08,
                               binByBinStatType="gamma", binByBinStatMode=mode if mode != "none" else "lite",
                               noBinByBinStat=mode == "none", allowNegativeParam=True)
    return JaxFitter(card, Mu(card, allowNegativeParam=True), options)


def permute(card):
    order = np.arange(card.norm.nnz)[::-1]
    card.norm.indices = card.norm.indices[order].copy()
    card.norm.values = card.norm.values[order].copy()
    card.logk.indices[:, 0] = np.argsort(order)[card.logk.indices[:, 0]]
    card.norm_folds = card.norm_folds[:, order]
    card.sumw2_folds = card.sumw2_folds[:, order]
    if card.logk_folds_delta is not None:
        card.logk_folds_delta = card.logk_folds_delta[:, order]


@pytest.mark.parametrize("k,kind,mode,unordered,no_shift", [
    (4, "normal", "lite", True, False),
    (2, "log_normal", "full", False, False),
    (8, "log_normal", "lite", True, False),
    (4, "log_normal", "none", False, True),
])
def test_sparse_derivatives(k, kind, mode, unordered, no_shift, tmp_path, monkeypatch):
    a, b = [card(tmp_path, sparse, kind, k, no_shift) for sparse in (False, True)]
    if unordered:
        permute(b)
    ref = fit(a, mode)
    raw = b.norm_folds.copy()
    monkeypatch.setattr(SparseTensorData, "to_dense_numpy", lambda *_: pytest.fail("dense COO"))
    got = fit(b, mode)
    np.testing.assert_array_equal(b.norm_folds, raw)
    row, col = b.norm.indices.T
    nobs = (row < b.nbins).sum()
    assert got._norm_folds_j.shape == got._sumw2_folds_j.shape == (k, nobs)
    assert got._norm_dense_j is None and got._norm_dense_np is None
    if b.logk_folds_delta is not None:
        assert got._logk_folds_obs_2d_j.shape[:2] == (k, nobs)
    for name in ("mcstat_fold_optout_templates", "mcstat_fold_shared_templates"):
        np.testing.assert_array_equal(getattr(got, name), getattr(ref, name)[row, col])
    assert got.mcstat_fold_optout_templates.any()
    if not no_shift:
        assert got.mcstat_fold_shared_templates.any()
    for proc in range(2):
        np.testing.assert_array_equal(_norm_process(b, proc), a.norm[:, proc])
    x = jnp.array([1.06] if no_shift else [1.06, .21, -.16])
    for obj in (ref, got):
        obj.x = np.asarray(x).copy()
    for full in (False, True):
        np.testing.assert_allclose(got.expected_yield(full=full), ref.expected_yield(full=full),
                                   rtol=2.e-12, atol=1.e-11)
    for name in ("loss_val_grad_hess", "fisher_curvature", "hess_ordinary_meat",
                 "mcstat_split_meat", "_mcstat_gof_bin_inputs"):
        actual, reference = [getattr(obj, name)(**({"with_split": True} if name == "_mcstat_gof_bin_inputs" else {}))
                             for obj in (got, ref)]
        for u, v in zip(jax.tree.leaves(actual), jax.tree.leaves(reference), strict=True):
            np.testing.assert_allclose(u, v, rtol=2.e-10, atol=1.e-9, err_msg=name)


def test_reject_bad_coordinates(tmp_path):
    data = card(tmp_path, True, "log_normal", 2)
    data.norm.indices[1] = data.norm.indices[0]
    with pytest.raises(ValueError, match="duplicate"):
        fit(data, "lite")
    data = card(tmp_path, True, "log_normal", 2)
    data.logk.indices[0, 0] = data.norm.nnz
    with pytest.raises(ValueError, match="systematic response coordinates"):
        fit(data, "lite")
