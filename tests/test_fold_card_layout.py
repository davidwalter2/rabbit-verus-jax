"""Card compatibility with current dense and sparse MC-stat fold metadata."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit_jax.fitter import JaxFitter
from rabbit_jax.io_and_aux import read_h5_array, write_flat_in_chunks, write_sparse
from rabbit_jax.param_models import Mu
from tests.fuzz_rabbit_adversarial import _write_adversarial_h5


def make_card(path, k=4):
    _write_adversarial_h5(path, rng=np.random.default_rng(15), nfolds=k, symmetric=True)
    with h5py.File(path, "a") as f:
        f.attrs["mcstat_fold_logk"] = np.bytes_("leave_one_out")
        f.attrs["mcstat_fold_variation_policy"] = "shared_per_bin"
    return path


def test_tagged_leave_one_out_uses_matching_fitter(tmp_path):
    path = make_card(tmp_path / "folded.h5")
    card = FitInputData(path)
    assert card.mcstat_fold_logk == "leave_one_out"
    assert card.mcstat_fold_variation_policy == "shared_per_bin"
    # Ordinary fits can still read this file.
    JaxFitter(card, Mu(card), SimpleNamespace(mcStatDebias="none"))
    fit = JaxFitter(card, Mu(card), SimpleNamespace(mcStatDebias="kfold"))
    assert fit._use_loo and fit._fold_debias_active()
    replicas = fit._compute_fold_yields_jax(fit.x, fit._model_tensors())
    assert replicas.shape == (4, card.nbins)
    with pytest.raises(ValueError, match="Cannot pool"):
        fit._compute_fold_yields_jax(fit.x, fit._model_tensors(), halves=True)


def test_two_folds_still_accepted(tmp_path):
    card = FitInputData(make_card(tmp_path / "folded.h5", 2))
    JaxFitter(card, Mu(card), SimpleNamespace(mcStatDebias="kfold"))


@pytest.mark.parametrize("case,match", [
    ("no_nominal","require hnorm_folds"),
    ("no_variance","hsumw2_folds"),
    ("k_mismatch","mcstat_fold_k"),
    ("k_one","mcstat_fold_k"),
    ("wrong_variances","variance shapes"),
    ("bad_size","logical shape"),
    ("bad_layout","dense/sparse"),
    ("bad_logk","hlogk_folds shape"),
])
def test_reject_bad_fold_layout_before_fit(tmp_path, case, match):
    path = make_card(tmp_path / "folded.h5")
    with h5py.File(path, "a") as f:
        if case == "no_nominal":
            del f["hnorm_folds"]
        elif case == "no_variance":
            del f["hsumw2_folds"]
        elif case == "k_mismatch":
            f.attrs["mcstat_fold_k"] = 2
        elif case == "k_one":
            f["hnorm_folds"].attrs["original_shape"] = [1, f["hnorm_folds"].size]
            f.attrs["mcstat_fold_k"] = 1
        elif case == "wrong_variances":
            f["hsumw2_folds"].attrs["original_shape"] = [f["hsumw2_folds"].size]
        elif case == "bad_size":
            f["hlogk_folds"].attrs["original_shape"] = [8, 123456789]
        elif case == "bad_layout":
            f["hlogk_folds_delta"] = f["hlogk_folds"]
        elif case == "bad_logk":
            f["hlogk_folds"].attrs["original_shape"] = [f["hlogk_folds"].size]
    with pytest.raises((ValueError, RuntimeError), match=match):
        FitInputData(path)


def test_sparse_split_logk(tmp_path):
    card = FitInputData()
    card.sparse = True
    card.norm = SimpleNamespace(values=np.ones(5))
    card.nsyst = 3
    card.systematic_type = "normal"
    with h5py.File(tmp_path / "sparse.h5", "w") as f:
        f.attrs["mcstat_fold_variation_policy"] = "shared_per_bin"
        for key in ("hnorm_folds", "hsumw2_folds"):
            write_flat_in_chunks(np.ones((2, 5)), f, key)
        write_flat_in_chunks(np.ones((2, 5, 2)), f, "hlogk_folds_delta")
        f["hmcstat_folded_syst_idx"] = [2, 0]
        with pytest.raises(ValueError, match="full-normalization"):
            card._load_mcstat_folds(f)
        f.attrs["mcstat_fold_additive_delta"] = "full_normalization"
        card._load_mcstat_folds(f)
        np.testing.assert_array_equal(card.mcstat_folded_syst_idx, [2, 0])
        assert card.logk_folds_delta.shape == (2, 5, 2)
        f["hmcstat_folded_syst_idx"][:] = [1, 1]
        with pytest.raises(ValueError, match="mapping"):
            card._load_mcstat_folds(f)


@pytest.mark.parametrize("k", [2, 4])
def test_multiple_processes_sparse_folds(tmp_path, k):
    """There can be many more stored process entries than bins in COO format."""
    path = make_card(tmp_path / "sparse_nominal.h5", k=k)
    with h5py.File(path, "a") as f:
        nominal = read_h5_array(f["hnorm"])
        logk = read_h5_array(f["hlogk"]).reshape(nominal.size, -1)
        for key, arr in [("hnorm", nominal), ("hlogk", logk)]:
            rows, cols = np.nonzero(arr)
            write_sparse(np.column_stack((rows, cols)), arr[rows, cols], arr.shape, f, key + "_sparse")
            del f[key]
        for key in ("hnorm_folds", "hsumw2_folds"):
            f[key].attrs["original_shape"] = [k, nominal.size]
        del f["hlogk_folds"]

    card = FitInputData(path)
    assert card.sparse and card.norm_folds.shape == (k, card.nbinsfull * card.nproc)
    assert card.nproc > 1
    JaxFitter(card, Mu(card), SimpleNamespace(mcStatDebias="none"))
    fit = JaxFitter(card, Mu(card), SimpleNamespace(mcStatDebias="kfold"))
    assert fit._use_loo
    _, norms = fit._compute_fold_yields_jax(fit.x, fit._model_tensors(), return_norm=True)
    raw = card.norm_folds.reshape(norms.shape)
    expected = (raw.sum(axis=0) - raw[::-1]) * (k / (k - 1))
    np.testing.assert_allclose(norms, expected)
    with h5py.File(path, "a") as f:
        del f.attrs["mcstat_fold_logk"]
    legacy = FitInputData(path)
    other = JaxFitter(legacy, Mu(legacy), SimpleNamespace(mcStatDebias="kfold"))
    assert other._use_loo
    _, untagged = other._compute_fold_yields_jax(other.x, other._model_tensors(), return_norm=True)
    np.testing.assert_allclose(untagged, norms)

    if k > 2:
        # A real split column needs the convention to disambiguate its rows.
        with h5py.File(path, "a") as f:
            write_flat_in_chunks(np.full((k, nominal.size, 1), .01), f, "hlogk_folds_delta")
            f["hmcstat_folded_syst_idx"] = [0]
        split = FitInputData(path)
        with pytest.raises(NotImplementedError, match="Sparse MC-stat folds"):
            JaxFitter(split, Mu(split), SimpleNamespace(mcStatDebias="kfold"))


def test_unknown_fold_convention(tmp_path):
    path = make_card(tmp_path / "unknown.h5")
    with h5py.File(path, "a") as f:
        f.attrs["mcstat_fold_logk"] = "unknown"
    with pytest.raises(ValueError, match="mcstat_fold_logk"):
        FitInputData(path)


def test_legacy_estimator_identified(tmp_path, caplog):
    path = make_card(tmp_path / "legacy.h5")
    with h5py.File(path, "a") as f:
        del f.attrs["mcstat_fold_logk"]
    card = FitInputData(path)
    fit = JaxFitter(card, Mu(card), SimpleNamespace(mcStatDebias="kfold"))
    assert fit._fold_debias_active() and not fit._use_loo
    assert "legacy two-group" in caplog.text


@pytest.mark.parametrize("k", [3, 4])
def test_shared_untagged_dense_folds(tmp_path, k):
    """A fold tag has no effect when all response columns are shared."""
    path = make_card(tmp_path / "shared.h5", k=k)
    with h5py.File(path, "a") as f:
        del f["hlogk_folds"]
    options = SimpleNamespace(mcStatDebias="kfold", mcStatFoldMinKstat=0., mcStatFoldMaxDeviation=0.)
    tagged = FitInputData(path)
    reference = JaxFitter(tagged, Mu(tagged), options)
    with h5py.File(path, "a") as f:
        del f.attrs["mcstat_fold_logk"]
        del f.attrs["mcstat_fold_variation_policy"]
    card = FitInputData(path)
    fit = JaxFitter(card, Mu(card), options)
    assert fit._use_loo and fit._fold_debias_active()
    _, norms = fit._compute_fold_yields_jax(fit.x, fit._model_tensors(), return_norm=True)
    raw = card.norm_folds[:, :card.nbins]
    np.testing.assert_allclose(norms, (raw.sum(axis=0) - raw[::-1]) * (k / (k - 1)))
    point = np.asarray(fit.x) + np.linspace(-.015, .025, fit.npar)
    for actual, expected in zip(fit.loss_val_grad_hess(point), reference.loss_val_grad_hess(point)):
        np.testing.assert_array_equal(actual, expected)
