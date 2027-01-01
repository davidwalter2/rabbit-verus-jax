"""Bounded reads and contractions on the sparse (bin, process) support."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit_jax import _verus_native as native, fold_input, hybrid_logk
from tests.test_fold_input import blocks
from tests.test_sparse_loo import card, fit, permute


@pytest.mark.parametrize("flat", [True, False])
def test_gather_tiles(flat, monkeypatch, tmp_path):
    arr = np.arange(4*23*9., dtype=np.float64).reshape(4, 23, 9)
    data = blocks(tmp_path, monkeypatch, arr, flat)
    ix = np.array([0, 3, 4, 5, 7, 9, 12, 20, 22])
    selected = data.select(ix)
    np.testing.assert_array_equal(selected[:, :], arr[:, ix])
    np.testing.assert_array_equal(selected[2, 2::3], arr[2, ix[2::3]])
    np.testing.assert_array_equal(selected.matrix(4, len(ix), 1, 9)[:, 2:5], arr[:, ix[2:5], None])
    for bad in ([2, 2], [1, 0], [-1], [23], [1.5], [[1]]):
        with pytest.raises(ValueError):
            data.select(np.asarray(bad))


@pytest.mark.parametrize("k,kind,unsorted", [(2, "log_normal", False), (4, "normal", True),
                                             (8, "log_normal", True)])
def test_compact_delta(k, kind, unsorted, monkeypatch, tmp_path):
    raw = card(tmp_path, True, kind, k)
    if unsorted:
        permute(raw)
    ref = fit(raw, "lite")
    if unsorted:
        raw.logk_folds_delta = blocks(tmp_path, monkeypatch, raw.logk_folds_delta)
        obj = raw
        monkeypatch.setattr(native, "_LIB", None)
    else:
        monkeypatch.setattr(fold_input, "_AUTO_BYTES", 1)
        obj = FitInputData(next(tmp_path.glob("sparse*.hdf5")), fold_read_mode="auto")
    assert isinstance(obj.logk_folds_delta, fold_input.FoldBlocks)
    monkeypatch.setattr(hybrid_logk, "_STREAM_NNZ", 1)
    monkeypatch.setattr(hybrid_logk, "_WINDOW_NNZ", 3)
    got = fit(obj, "lite")
    assert got._logk_folds_obs_2d_j is None
    assert got._logk_folds_hybrid_spec.nbins == np.sum(~np.asarray(got._loo_shared)) > 0
    for name in ("mcstat_fold_optout_templates", "mcstat_fold_shared_templates"):
        np.testing.assert_array_equal(getattr(got, name), getattr(ref, name))
    # The COO arrays are dynamic operands, even for full predictions.
    assert got._model_tensors()[1] is got._sparse_logk
    assert got._loo_delta_rows is not None
    for obj in (ref, got):
        obj.x = np.array([1.06, .21, -.16])
    for full in (False, True):
        np.testing.assert_allclose(got.expected_yield(full=full), ref.expected_yield(full=full),
                                   rtol=1.e-12, atol=1.e-11)
    for name in ("loss_val_grad_hess", "fisher_curvature", "mcstat_split_meat", "hess_ordinary_meat"):
        a, b = [getattr(o, name)() for o in (got, ref)]
        for v, w in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            np.testing.assert_allclose(v, w, rtol=2.e-10, atol=1.e-9, err_msg=name)


def test_coo_small_windows(monkeypatch):
    # Unsorted, duplicate indices and a one-element remainder.
    data = jnp.arange(1., 9.)
    cols = jnp.array([0, 2, 2, 1, 2, 1, 2, 1])
    rows = jnp.array([3, 1, 1, 2, 1, 0, 2, 3])
    a = (data, cols, rows)
    dense = jnp.zeros((4, 3)).at[rows, cols].add(data)
    monkeypatch.setattr(hybrid_logk, "_STREAM_NNZ", 2)
    monkeypatch.setattr(hybrid_logk, "_WINDOW_NNZ", 7)
    fun = lambda x: hybrid_logk.coo_matvec(a, x, 4)
    v = jnp.array([1., 2., 3.])
    np.testing.assert_array_equal(jax.jit(fun)(v), dense @ v)
    for diff in (jax.jacfwd, jax.jacrev):
        np.testing.assert_array_equal(jax.jit(diff(fun))(v), dense)


@pytest.mark.parametrize("share_all", [False, True])
def test_no_or_all_shared(share_all, monkeypatch, tmp_path):
    from rabbit_jax.fitter import JaxFitter, _default_options
    from rabbit_jax.param_models import Mu

    obj = card(tmp_path, True, "normal", 2)

    # Give every nominal cell a response, including the background.
    # A tight protection cut must then share all cells.
    obj.logk_folds_delta[0, :, 0] += .01
    obj.logk_folds_delta[1, :, 0] -= .01

    def init(**kw):
        opts = _default_options(mcStatDebias="kfold", allowNegativeParam=True,
                                mcStatFoldMaxDeviation=1.e-8 if share_all else 0., **kw)
        return JaxFitter(obj, Mu(obj, allowNegativeParam=True), opts)

    ref = init()
    obj.logk_folds_delta = blocks(tmp_path, monkeypatch, obj.logk_folds_delta)
    with pytest.raises(ValueError, match="hybrid"):
        init(disableHybridLogk=True)
    got = init()
    assert bool(got._loo_shared.all()) == share_all
    assert (got._logk_folds_j is None) == share_all
    assert got._loo_delta_rows is None
    x = np.array([1.01, -.09, .23])
    for a, b in zip(got.loss_val_grad(x), ref.loss_val_grad(x), strict=True):
        np.testing.assert_allclose(a, b, rtol=2.e-12, atol=2.e-12)
