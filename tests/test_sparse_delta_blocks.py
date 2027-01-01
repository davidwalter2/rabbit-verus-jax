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
    with pytest.raises(ValueError, match="hybrid.*fold_read_mode='dense'"):
        init(disableHybridLogk=True)
    got = init()
    assert bool(got._loo_shared.all()) == share_all
    assert (got._logk_folds_j is None) == share_all
    assert got._loo_delta_rows is None
    x = np.array([1.01, -.09, .23])
    for a, b in zip(got.loss_val_grad(x), ref.loss_val_grad(x), strict=True):
        np.testing.assert_allclose(a, b, rtol=2.e-12, atol=2.e-12)


def test_close_cut_float32(tmp_path, monkeypatch):
    """The threshold lies strictly between the FP32 and FP64 lengths."""
    from rabbit_jax.fitter import JaxFitter, _default_options
    from rabbit_jax.param_models import Mu

    data = card(tmp_path, True, "log_normal", 2)
    values = np.ones((*data.logk_folds_delta.shape[:2], 2), dtype=np.float32)
    values[1] *= -1
    data.mcstat_folded_syst_idx = np.arange(2)
    threshold = .5 * (float(np.sqrt(np.float32(2.))) + np.sqrt(2.))
    assert np.linalg.norm(values[0, 0]).item() < threshold < np.sqrt(2.)
    compact = blocks(tmp_path, monkeypatch, values)
    for limit, shared in [(threshold, True), (np.sqrt(2.), False)]:
        opts = _default_options(mcStatDebias="kfold", allowNegativeParam=True,
                                mcStatFoldMinKstat=0., mcStatFoldMaxDeviation=limit)
        for delta in (values, compact):
            data.logk_folds_delta = delta
            fit_obj = JaxFitter(data, Mu(data, allowNegativeParam=True), opts)
            assert bool(np.any(fit_obj._loo_shared)) == shared


@pytest.mark.parametrize("cap, width, cached", [(96, 33, True), (95, 33, False), (96, 31, False)])
def test_protection_lengths(tmp_path, monkeypatch, cap, width, cached):
    import h5py

    # Force a partial final tile and multiple workers.
    rng = np.random.default_rng(490)
    values = rng.normal(size=(2, 6, width)).astype(np.float32)
    expected = np.linalg.norm(values.astype(np.float64), axis=-1)
    monkeypatch.setattr(fold_input, "_TILE_BYTES", 8 * width * 4)
    monkeypatch.setattr(fold_input, "_READ_BYTES", 8 * width * 8)
    monkeypatch.setattr(fold_input, "_NORM_BYTES", cap)
    monkeypatch.setattr(native, "preprocessing_workers", lambda: 2)
    with h5py.File(tmp_path / "lengths.h5", "w") as root:
        ds = root.create_dataset("delta", data=values.ravel())
        plain = fold_input.read(ds, values.shape, "compact")
        assert plain._norms is None
        store = fold_input.read(ds, values.shape, "compact", cache_norms=True)
    assert (store._norms is not None) == cached
    np.testing.assert_array_equal(store[:, :], values)
    if cached:
        assert not store._norms.flags.writeable
        def unexpected(*args):
            pytest.fail("Protection decoded an already summarized tile")
        monkeypatch.setattr(fold_input.FoldBlocks, "_copy", unexpected)
    for rows in (slice(None), slice(1, None, 2), np.array([0, 2, 3, 5])):
        selected = store.select(rows)
        for part in (slice(0, 2), slice(2, 12), slice(0, 0)):
            result = selected.delta_norms(part)
            np.testing.assert_array_equal(result, expected[:, rows][:, part])
            result[...] = 0.
    np.testing.assert_array_equal(store.delta_norms(slice(None)), expected)


@pytest.mark.parametrize("scales, shared", [
    ([1., 1., 1.], [True, True, True]),
    ([1., .1, .01], [True, False, False]),
])
def test_cli_caches_lengths_for_protected_sparse_folds(tmp_path, monkeypatch, scales, shared):
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    from tests.test_loo_writer import Sample

    cli = _load_rabbit_fit_module()
    writer = TensorWriter(sparse=True)
    x, fold = SimpleAxis(name="x", size=3), SimpleAxis(name="fold", size=2)
    writer.add_channel([x], "obs")
    nominal = np.array([[39., 43.], [36., 41.], [33., 32.]])
    writer.add_data(nominal.sum(axis=1), "obs")
    writer.add_process(Sample([x, fold], nominal), "sig", "obs", signal=True, fold_axis=-1)
    for i in range(32):
        changed = np.asarray(scales)[:, None] * np.array([-.001, .001]) * (1 + i)
        shifted = nominal * (1. + changed)
        writer.add_systematic(Sample([x, fold], shifted), f"s{i}", "sig", "obs", fold_axis=-1)
    path = writer.write(tmp_path, "foldcard")
    seen = []
    original = fold_input.FoldBlocks.delta_norms

    def observe(self, part):
        seen.append(self._norms is not None)
        return original(self, part)

    run = cli._run_single_jax_dataset

    def check_sharing(fitter, *args, **kwargs):
        np.testing.assert_array_equal(fitter._loo_shared, shared)
        return run(fitter, *args, **kwargs)

    monkeypatch.setattr(cli, "_run_single_jax_dataset", check_sharing)
    monkeypatch.setattr(fold_input.FoldBlocks, "delta_norms", observe)
    assert cli.main([str(path), "-o", str(tmp_path), "-t", "0", "--unblind", ".*",
                     "--mcStatDebias", "kfold", "--foldReadMode", "compact",
                     "--mcStatFoldMaxDeviation", ".03", "--prefitOnly"]) == 0
    assert seen and all(seen)
    assert (tmp_path / "fitresults.hdf5").is_file()
