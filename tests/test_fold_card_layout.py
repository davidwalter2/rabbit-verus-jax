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


@pytest.mark.parametrize("with_cov", [False, True])
@pytest.mark.parametrize("scheme", ["old_jax", "two_group/4", "leave_one_out/3"])
def test_saved_jackknife_requires_matching_estimator(tmp_path, with_cov, scheme):
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    path = make_card(tmp_path / "shared.h5")
    with h5py.File(path, "a") as f:
        del f["hlogk_folds"]
        del f.attrs["mcstat_fold_logk"]
    card = FitInputData(path)
    fit = JaxFitter(card, Mu(card), SimpleNamespace(mcStatDebias="kfold"))
    n = fit.npar
    source = tmp_path / "saved.h5"
    result = dict(param_names=list(fit.parms), params=fit.x, variances=np.ones(n),
                  prefit_params=fit.x, prefit_variances=np.ones(n), nllvalreduced=0.,
                  edmval=0., status=0, covstatus=3 if with_cov else 0, cov=np.eye(n) if with_cov else None)
    meta = {"engine": "rabbit_verus_jax", "input_stamp": io_tools.input_stamp(path),
            "args": {"mcStatDebias": "kfold", "noFit": "False"}}
    if scheme != "old_jax":
        meta["mcstat_fold_estimator"] = scheme
    io_tools.write_fitresults_hdf5(source, {"results": result}, meta)
    args = [str(path), "-t", "0", "--unblind", ".*", "--mcStatDebias", "kfold", "--noFit"]
    flags = ["--scan", str(fit.parms[0]), "--scanPoints", "1"] if with_cov else []
    with pytest.raises(ValueError, match="fold estimator"):
        cli.main([*args, "-o", str(tmp_path / "bad"), "--externalPostfit", str(source), *flags])
    fit.load_fitresult(source)
    with pytest.raises(ValueError, match="fold estimator"):
        fit._check_external_response()

    # A pure copy must retain the original estimator for a later response.
    dest = tmp_path / "copy"
    assert cli.main([*args, "-o", str(dest), "--externalPostfit", str(source),
                     "--noHessian", "--noChi2", "--saveHists"]) == 0
    copy = dest / "fitresults.hdf5"
    with h5py.File(copy) as f:
        _, info = io_tools.get_fitresult(f, meta=True)
        assert info["mcstat_fold_estimator"] == ("two_group/4" if scheme == "old_jax" else scheme)
    with pytest.raises(ValueError, match="fold estimator"):
        cli.main([*args, "-o", str(tmp_path / "bad_copy"), "--externalPostfit", str(copy), *flags])

    # The mismatch is isolated during profiling and cleared for fresh fits.
    with fit._profile_state():
        fit.defaultassign()
        fit._check_external_response()
    with pytest.raises(ValueError, match="fold estimator"):
        fit._check_external_response()
    fit.defaultassign()
    fit._check_external_response()
    if scheme == "old_jax":
        # Do not guess an unrecorded convention on a different input.
        meta["input_stamp"] = "other"
        io_tools.write_fitresults_hdf5(source, {"results": result}, meta)
        fit.load_fitresult(source)
        assert fit._external_fold_estimator is None
        fit._check_external_response()


def _shared_fold_card(tmp_path):
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_loo_writer import Sample

    w = TensorWriter()
    axis = SimpleAxis(name="x", size=4)
    fold = SimpleAxis(name="fold", size=4)
    w.add_channel([axis], "obs")
    n = np.array([[24., 25., 26., 25.], [22., 20., 19., 19.],
                  [19., 21., 20., 20.], [29., 31., 29., 31.]])
    w.add_process(Sample([axis, fold], n), "sig", "obs", signal=True, fold_axis=-1)
    w.add_process(np.array([26., 18., 41., 12.]), "bg", "obs")
    w.add_norm_systematic("tilt", "bg", "obs", 1.08)
    w.add_data(np.array([132., 93., 125., 126.]), "obs")
    path = str(w.write(tmp_path, "model"))
    with h5py.File(path, "a") as f:
        if "mcstat_fold_logk" in f.attrs:
            del f.attrs["mcstat_fold_logk"]
        assert "hlogk_folds" not in f
    return path


def test_shared_fold_estimator_roundtrip(tmp_path):
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    path = _shared_fold_card(tmp_path)
    args = [path, "-t", "0", "--unblind", ".*", "--mcStatDebias", "kfold", "--covMode", "fisher"]
    source = tmp_path / "source"
    assert cli.main([*args, "-o", str(source)]) == 0
    saved = source / "fitresults.hdf5"
    with h5py.File(saved) as f:
        result, meta = io_tools.get_fitresult(f, meta=True)
        assert result["covstatus"] == 3 and meta["mcstat_fold_estimator"] == "leave_one_out/4"
    assert cli.main([*args, "-o", str(tmp_path / "restored"), "--externalPostfit", str(saved),
                     "--noFit", "--scan", "sig", "--scanPoints", "1"]) == 0


@pytest.mark.parametrize("kind", ["old_jax", "stock", "copy", "stock_copy", "tagged", "two", "known", "ordinary"])
def test_warn_on_unknown_saved_estimator(tmp_path, kind):
    from rabbit import io_tools
    import logging
    from unittest.mock import patch

    k = 2 if kind == "two" else 4
    path = make_card(tmp_path / "input.h5", k)
    with h5py.File(path, "a") as f:
        del f["hlogk_folds"]
        if kind != "tagged":
            del f.attrs["mcstat_fold_logk"]
    card = FitInputData(path)
    fit = JaxFitter(card, Mu(card), SimpleNamespace(mcStatDebias="kfold"))
    n = fit.npar
    result = dict(param_names=list(fit.parms), params=fit.x, variances=np.ones(n),
                  prefit_params=fit.x, prefit_variances=np.ones(n), nllvalreduced=0.,
                  edmval=0., status=0, covstatus=3, cov=np.eye(n))
    copied = kind in ("copy", "stock_copy")
    opts = {"mcStatDebias": "kfold", "noFit": str(copied)}
    meta = {"engine": "rabbit_verus_jax", "args": opts}
    if kind == "ordinary":
        opts["mcStatDebias"] = "none"
    if kind in ("stock", "stock_copy"):
        meta = {"meta_info": {"args": opts}}
    if copied or kind in ("tagged", "two"):
        meta["input_stamp"] = io_tools.input_stamp(path)
    if kind == "known":
        meta["mcstat_fold_estimator"] = "leave_one_out/4"
    source = tmp_path / "results.hdf5"
    io_tools.write_fitresults_hdf5(source, {"results": result}, meta)
    log = logging.getLogger("rabbit_jax.fitter")
    with patch.object(log, "warning", wraps=log.warning) as warning:
        fit.load_fitresult(source)
    messages = [args[0] % args[1:] for args, _ in warning.call_args_list]
    if copied:
        # A copy carrying a covariance retains the saved settings.
        assert fit.external_cov_loaded and fit._external_cov_options["mcStatDebias"] == "kfold"
    wanted = copied or kind in ("old_jax", "stock")
    notices = [msg for msg in messages if "no fold estimator" in msg]
    assert len(notices) == int(wanted)
    if wanted:
        assert "refit" in notices[0].lower() and f"{k} folds" in notices[0]
    assert fit._external_fold_estimator == meta.get("mcstat_fold_estimator")
    if kind == "ordinary":
        with pytest.raises(ValueError, match="--mcStatDebias none"):
            fit._check_external_response()
    else:
        fit._check_external_response()


@pytest.mark.parametrize("mode", ["none", "kfold"])
def test_parameter_only_debias_mode(tmp_path, mode):
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    cli = _load_rabbit_fit_module()
    path = _shared_fold_card(tmp_path)
    alternate = "kfold" if mode == "none" else "none"
    args = [path, "-t", "0", "--unblind", ".*", "--noChi2", "--noBinByBinStat", "--allowNegativeParam"]

    def run(label, bias, *opts):
        dest = tmp_path / label
        assert cli.main([*args, "--mcStatDebias", bias, "-o", str(dest), *opts]) == 0
        return dest / "fitresults.hdf5"

    snapshot = tmp_path / "point.h5"
    source = run("fit", mode, "--noHessian", "--snapshotFile", str(snapshot))
    with h5py.File(source) as f:
        result = io_tools.get_fitresult(f)
        assert result["status"] == 0 and "cov" not in result
    for label, saved in (("result", source), ("snapshot", snapshot)):
        restore = ["--externalPostfit", str(saved)]
        with pytest.raises(ValueError, match=f"--mcStatDebias {mode}"):
            run("mismatch_" + label, alternate, "--noFit", *restore)
        # Central values may travel without implying a new likelihood minimum.
        copy = run("copy_" + label, alternate, "--noFit", "--noHessian", *restore)
        with pytest.raises(ValueError, match=f"--mcStatDebias {mode}"):
            run("copied_" + label, alternate, "--noFit", "--externalPostfit", str(copy))
        with h5py.File(copy) as f:
            result, meta = io_tools.get_fitresult(f, meta=True)
            assert "cov" not in result and result["covstatus"] == 0
            assert io_tools.saved_covariance_options(meta)["mcStatDebias"] == mode
        # The choice of curvature does not move the minimum.
        matched = run("matched_" + label, mode, "--noFit", "--covMode", "fisher", *restore)
        with h5py.File(matched) as f:
            result = io_tools.get_fitresult(f)
            assert (result["status"], result["covstatus"]) == (0, 3)
    with h5py.File(snapshot) as f:
        assert f.attrs["mcStatDebias"] == mode
        assert f.attrs.get("mcstat_fold_estimator") == ("leave_one_out/4" if mode == "kfold" else None)
    # A refit from the same snapshot is allowed to choose a different likelihood.
    refit = run("refit", alternate, "--externalPostfit", str(snapshot), "--covMode", "fisher")
    with h5py.File(refit) as f:
        assert io_tools.get_fitresult(f)["status"] == 0


def test_periodic_snapshot_records_current_objective(tmp_path):
    from rabbit_jax.minimization import _FitterCallback

    card = FitInputData(make_card(tmp_path / "input.h5"))
    fit = JaxFitter(card, Mu(card), SimpleNamespace(mcStatDebias="kfold"))
    path = tmp_path / "periodic.h5"

    def checkpoint(mode, estimator):
        callback = _FitterCallback(
            fit.x, parms=fit.parms, snapshot_file=str(path), snapshot_interval_hours=.1,
            frozen_mask=fit.frozen_mask, mcstat=fit._snapshot_mcstat(),
        )
        callback._last_snap_t -= 400.
        callback(SimpleNamespace(x=fit.x, fun=0.))
        with h5py.File(path) as h:
            assert h.attrs["reason"] == "periodic"
            assert h.attrs["mcStatDebias"] == mode
            assert h.attrs.get("mcstat_fold_estimator") == estimator

    with fit._ordinary_likelihood():
        checkpoint("none", None)
    checkpoint("kfold", "leave_one_out/4")


@pytest.mark.parametrize("layout", ["stock", "old_jax"])
@pytest.mark.parametrize("copied", [False, True, "True"])
def test_older_parameter_only_provenance(tmp_path, layout, copied):
    from rabbit import io_tools
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    path = _shared_fold_card(tmp_path)
    card = FitInputData(path)
    fit = JaxFitter(card, Mu(card), SimpleNamespace(mcStatDebias="kfold", noBinByBinStat=True))
    result = dict(param_names=list(fit.parms), params=fit.x, variances=np.full(fit.npar, np.nan),
                  prefit_params=fit.x, prefit_variances=np.ones(fit.npar), nllvalreduced=0.,
                  edmval=0., status=0, covstatus=0)
    opts = {"mcStatDebias": "none", "noFit": copied}
    if layout == "stock":
        # Only the nested options record the stock command.
        meta = {"meta_info": {"args": opts}, "args": {"noFit": not copied}}
    else:
        meta = {"engine": "rabbit_verus_jax", "args": opts}
    source = tmp_path / "results.hdf5"
    io_tools.write_fitresults_hdf5(source, {"results": result}, meta)
    fit.load_fitresult(source)
    assert not fit.external_cov_loaded
    if not copied:
        assert not fit._external_point_complete
        with pytest.raises(ValueError, match="--mcStatDebias none"):
            fit._check_external_response()
        return

    # The options of a transfer do not identify the original likelihood.
    assert fit._external_cov_options == {} and fit._external_point_complete
    fit._check_external_response()
    cli = _load_rabbit_fit_module()
    dest = tmp_path / "recopy"
    assert cli.main([path, "-t", "0", "--unblind", ".*", "--noBinByBinStat", "--noChi2",
                     "--noFit", "--noHessian", "--externalPostfit", str(source), "-o", str(dest)]) == 0
    fit.load_fitresult(dest / "fitresults.hdf5")
    assert not fit.external_cov_loaded and fit._external_cov_options == {}
    fit._check_external_response()
