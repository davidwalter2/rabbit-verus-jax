"""Lossless HDF5 snapshots and compact, repeated delete-one fits."""
from types import SimpleNamespace
import zlib

import h5py
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit_jax import _verus_native as native, fold_input
from rabbit_jax.fitter import JaxFitter
from rabbit_jax.param_models import Mu
from tests.test_fold_card_layout import make_card


def blocks(tmp_path, monkeypatch, array, flat=True):
    width = 8 * int(np.prod(array.shape[2:]))
    monkeypatch.setattr(fold_input, "_TILE_BYTES", 5 * width)
    monkeypatch.setattr(fold_input, "_READ_BYTES", 11 * width)
    with h5py.File(tmp_path / "blocks.h5", "w") as h:
        d = h.create_dataset("d", data=array.ravel() if flat else array, compression="gzip")
        class Reader:
            shape, ndim, size = d.shape, d.ndim, d.size

            def __getitem__(self, key):
                data = d[key]
                assert data.size <= 10 * int(np.prod(array.shape[2:]))
                return data
        assert fold_input.read(Reader(), array.shape, "dense") is None
        assert fold_input.read(Reader(), array.shape, "auto") is None
        monkeypatch.setattr(fold_input, "_AUTO_BYTES", 1)
        return fold_input.read(Reader(), array.shape, "auto")


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("dtype", [">f8", np.float32])
@pytest.mark.parametrize("stdlib", [True, False])
def test_strided_views(tmp_path, monkeypatch, flat, dtype, stdlib):
    if stdlib:
        monkeypatch.setattr(fold_input, "_codec", lambda: zlib)
    x = np.random.default_rng(9).normal(size=(2, 43, 3, 2, 7)).astype(dtype)
    x[0, :12] = 0.
    x[1, 5, 0, 0, :4] = np.nan, np.inf, -np.inf, -0.
    src = blocks(tmp_path, monkeypatch, x, flat)
    assert src.nbytes == x.size * 8
    assert any(compressed for group in src.tiles for compressed, _ in group)
    with pytest.raises(TypeError, match="fold_read_mode"):
        np.asarray(src)
    with pytest.raises(ValueError, match="dimensions"):
        src.matrix(2, 42, 3, 14)
    for sl in (slice(None), slice(6, 7), slice(0, 0), slice(3, 28, 9), slice(2, None, 2)):
        assert src[:, sl].tobytes() == x[:, sl].astype(np.float64).tobytes()
        obs = src.select(sl)
        assert obs[1, 1::3].tobytes() == x[1, sl][1::3].astype(np.float64).tobytes()


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("k", [2, 4, 8])
def test_compact_plan(tmp_path, monkeypatch, fallback, k):
    monkeypatch.setenv("RABBIT_PREPROCESS_THREADS", "3")
    x = np.random.default_rng(12).normal(size=(k, 171, 3, 2, 13))
    x[:, :, :, :, 4:] = 0
    x[:, ::21, 1, 0, 5] = 1.
    x[:, -4:] = np.nan  # Masked bins never enter packing or column selection.
    src = blocks(tmp_path, monkeypatch, x).matrix(k, 171, 3, 26)
    if fallback:
        monkeypatch.setattr(native, "_LIB", None)
    for sl in (slice(None, -4), slice(1, -4, 2)):
        ref = native.hybrid_count_and_pack(x.reshape(src.shape)[:, sl], force=True, chunk_rows=13)
        got = native.hybrid_count_and_pack(src.select(sl), force=True, chunk_rows=13)
        for a, b in zip(got, ref):
            if isinstance(a, list):
                assert len(a) == len(b)
                for t, u in zip(a, b):
                    np.testing.assert_array_equal(t, u)
            else:
                np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("k", [2, 4, 8])
def test_end_to_end(tmp_path, monkeypatch, k):
    path = make_card(tmp_path / "card.h5", k=k)
    with h5py.File(path, "a") as h:
        if k == 2:
            del h.attrs["mcstat_fold_logk"]
        h["hlogk_folds"][0] += 0.3
    a = FitInputData(path)
    monkeypatch.setattr(fold_input, "_TILE_BYTES", 112)
    b = FitInputData(path, fold_read_mode="compact")
    with pytest.raises(ValueError, match="fold_read_mode"):
        FitInputData(path, fold_read_mode="other")
    assert isinstance(a.logk_folds, np.ndarray)
    assert isinstance(b.logk_folds, fold_input.FoldBlocks)
    with h5py.File(path, "a") as file:
        file["hlogk_folds"][0] = 200.
    opts = SimpleNamespace(mcStatDebias="kfold", mcStatFoldMaxDeviation=0.05,
                           mcStatFoldMinKstat=1., forceHybridLogk=True)
    ref = JaxFitter(a, Mu(a), opts)
    for _ in range(2):
        fit = JaxFitter(b, Mu(b), opts)
        for name in ("mcstat_fold_shared_templates", "mcstat_fold_optout_templates"):
            np.testing.assert_array_equal(getattr(fit, name), getattr(ref, name))
        point = fit.x + np.random.default_rng(1).normal(scale=0.04, size=fit.x.shape)
        for v, w in zip(ref.loss_val_grad_hess(point), fit.loss_val_grad_hess(point)):
            np.testing.assert_allclose(v, w, atol=1e-10, rtol=1e-12)
    opts.disableHybridLogk = True
    with pytest.raises(ValueError, match="requires hybrid"):
        JaxFitter(b, Mu(b), opts)


def test_cli(tmp_path):
    from tests.test_blind_lifecycle import run, values
    from tests.test_loo_writer import Sample, SimpleAxis, TensorWriter
    x = SimpleAxis(name="pt", size=2)
    f = SimpleAxis(name="fold", size=4)
    w = TensorWriter()
    w.add_channel([x], "ch0")
    w.add_process(Sample([x], [40, 52]), "background")
    nom = np.array([[30., 25., 51., 20.], [20., 40., 35., 30.]])
    w.add_process(Sample([x, f], nom), "sig", signal=True, fold_axis="fold")
    w.add_systematic(Sample([x, f], nom + [[5, 3, 2, 1], [1, 2, 3, 4]]),
                     "shape", "sig", "ch0", fold_axis=-1)
    w.add_data(np.array([172., 186.]), "ch0")
    src = w.write(tmp_path)
    args = ("--mcStatDebias", "kfold", "-t", "0", "--unblind", ".*", "--foldReadMode")
    eager = values(run(src, tmp_path / "eager", *args, "dense"))
    packed = values(run(src, tmp_path / "blocked", *args, "compact"))
    np.testing.assert_allclose(packed, eager, atol=1.e-9, rtol=1.e-10)


def test_legacy_k_gt_2(tmp_path):
    path = make_card(tmp_path / "legacy.h5")
    with h5py.File(path, "a") as file:
        del file.attrs["mcstat_fold_logk"]
    assert isinstance(FitInputData(path, fold_read_mode="compact").logk_folds, np.ndarray)


@pytest.mark.parametrize("mode", ["dense", "compact"])
def test_cli_rejects_invalid_curvature(tmp_path, mode, capfd):
    import subprocess
    from tests.test_blind_lifecycle import run
    src = make_card(tmp_path / "input.h5")
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run(src, tmp_path / mode, "--mcStatDebias", "kfold", "--noFit", "-t", "-1",
            "--foldReadMode", mode)
    assert "Postfit curvature is not positive definite" in capfd.readouterr().err
