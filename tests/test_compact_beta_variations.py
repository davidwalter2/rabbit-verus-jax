"""Compact and legacy masked-bin MC-stat response cards."""
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit.bbstat.bbstat import BinByBinStat
from rabbit.inputdata import FitInputData


# Two observed and two masked bins. Process 1 has no cross-channel response.
NORM = np.array([[10., 20., 5.], [8., 10., 12.], [6., 15., 9.], [7., 13., 0.]])
PROCS = np.array([2, 0])  # deliberately permuted
COMPACT = np.array([[[0.7, 0.1], [0.5, 0.2]], [[0.4, 0.3], [0.6, 0.1]]])
FULL = np.zeros((4, 2, 3))
FULL[2:, :, PROCS] = COMPACT


def _card(path, response=COMPACT, indices=PROCS):
    with h5py.File(path, "w") as f:
        f["hprocs"] = [b"sig", b"other", b"bkg"]
        f["hsignals"] = [b"sig"]
        for key in ("hsysts", "hsystsnoconstraint", "hsystgroups"):
            f[key] = np.array([], dtype="S1")
        for key in ("hnoiidxs", "hsystgroupidxs"):
            f[key] = np.array([], dtype=np.int32)
        f["hconstraintweights"] = np.array([], dtype=np.float64)
        f["hnorm"] = NORM
        f["hlogk"] = np.zeros((4, 3, 0))
        f["hsumw"] = NORM
        f["hsumw2"] = NORM**2 / 4  # kstat=4 for all nonzero entries
        f["hdata_obs"] = NORM[:2].sum(axis=1)
        if response is not None:
            ds = f.create_dataset("hbetavariations", data=response.ravel())
            ds.attrs["original_shape"] = response.shape
        if indices is not None:
            f["hbetavariationsprocs"] = indices
    return path


def _prediction(card, stat_type, full=True):
    bb = BinByBinStat(card, mode="full", stat_type=stat_type)
    norm = card.norm if full else card.norm[:card.nbins]

    def apply(beta):
        return bb.profile_and_apply(
            norm.sum(axis=1), norm, card.data_obs, profile=False, full=full,
            fixed_beta=beta, compute_norm=True,
        )[1]

    return apply


@pytest.mark.parametrize("stat_type", ["gamma", "normal-multiplicative"])
def test_compact_and_legacy_cards_match_for_yields_and_derivatives(tmp_path, stat_type):
    compact = FitInputData(_card(tmp_path / "new.hdf5"))
    legacy = FitInputData(_card(tmp_path / "old.hdf5", FULL, None))
    np.testing.assert_array_equal(compact.betavar_procs, PROCS)
    np.testing.assert_array_equal(compact.betavar, COMPACT)
    np.testing.assert_array_equal(legacy.betavar_procs, np.arange(NORM.shape[1]))
    np.testing.assert_array_equal(legacy.betavar, FULL[2:])
    beta = jnp.array([[1.2, 0.8, 0.9], [0.7, 1., 1.3], [1., 1., 1.], [1., 1., 1.]])
    # sqrt(kstat) = 2. The zero-nominal destination stays zero.
    expected = np.array([[12., 16., 4.5], [5.6, 10., 15.6], [5.92, 15., 9.16], [7.06, 13., 0.]])
    new = _prediction(compact, stat_type)
    old = _prediction(legacy, stat_type)
    np.testing.assert_allclose(jax.jit(new)(beta), expected, rtol=1e-13)
    np.testing.assert_allclose(new(beta), old(beta), rtol=1e-13)
    np.testing.assert_allclose(jax.jacrev(new)(beta), jax.jacfwd(old)(beta), atol=1e-13)
    observed = _prediction(compact, stat_type, full=False)
    np.testing.assert_allclose(observed(beta), expected[:2], rtol=1e-13)


def test_compact_from_arrays_and_single_process_map():
    card = FitInputData.from_arrays(
        procs=["sig", "other", "bkg"], signals=["sig"], norm=NORM,
        sumw2=NORM**2 / 4, data_obs=NORM[:2].sum(axis=1),
        betavar=COMPACT[:, :, :1], betavar_procs=PROCS[:1],
    )
    beta = jnp.ones_like(card.norm).at[0, 2].set(1.5)
    pred = _prediction(card, "gamma")(beta)
    np.testing.assert_allclose(pred[2:], [[6., 15., 9.7], [7., 13., 0.]], rtol=1e-13)


@pytest.mark.parametrize("indices", [[], [0, 0], [-1, 1], [0, 3], [1., 0.], [[2, 0]]])
def test_invalid_process_map(tmp_path, indices):
    with pytest.raises(ValueError, match="hbetavariationsprocs"):
        FitInputData(_card(tmp_path / "bad.hdf5", indices=indices))


@pytest.mark.parametrize("response,indices", [(None, PROCS), (COMPACT, None), (FULL, PROCS), (COMPACT, [1])])
def test_missing_or_mismatched_map(tmp_path, response, indices):
    with pytest.raises(ValueError, match="hbetavariations"):
        FitInputData(_card(tmp_path / "bad.hdf5", response, indices))


def test_corrupt_flat_size(tmp_path):
    path = _card(tmp_path / "truncated.hdf5", COMPACT[:1])
    with h5py.File(path, "a") as f:
        f["hbetavariations"].attrs["original_shape"] = COMPACT.shape
    with pytest.raises(ValueError, match="hbetavariations"):
        FitInputData(path)


@pytest.mark.parametrize("source", ["flat", "array", "shaped"])
def test_legacy_observed_rows_never_feed_back(tmp_path, source):
    legacy = FULL.copy()
    legacy[:2] = 12345.
    if source == "array":
        card = FitInputData.from_arrays(
            procs=["sig", "other", "bkg"], signals=["sig"], norm=NORM,
            sumw2=NORM**2/4, data_obs=NORM[:2].sum(axis=1), betavar=legacy,
        )
    else:
        path = _card(tmp_path / "legacy.h5", legacy, None)
        if source == "shaped":
            with h5py.File(path, "a") as f:
                del f["hbetavariations"]
                f["hbetavariations"] = legacy
        card = FitInputData(path)
    compact = FitInputData(_card(tmp_path / "compact.h5"))
    np.testing.assert_array_equal(card.betavar, FULL[2:])
    beta = jnp.ones_like(card.norm).at[0, 0].set(1.2)
    old, new = (_prediction(c, "gamma") for c in (card, compact))
    np.testing.assert_allclose(old(beta), new(beta), rtol=1e-13)
    np.testing.assert_allclose(jax.jacfwd(old)(beta), jax.jacrev(new)(beta), atol=1e-13)


@pytest.mark.parametrize("responses,indices", [(FULL, None), (COMPACT, PROCS)])
def test_sparse_beta_rejected_before_densifying(monkeypatch, responses, indices):
    from rabbit_jax.io_and_aux import SparseTensorData

    norm = SparseTensorData(np.argwhere(NORM != 0.), NORM[NORM != 0.], NORM.shape)
    def forbid(*_args, **_kw):
        raise AssertionError("sparse norm densified")
    monkeypatch.setattr(SparseTensorData, "to_dense", forbid)
    with pytest.raises(NotImplementedError, match="Sparse inputs"):
        FitInputData.from_arrays(
            procs=["sig", "other", "bkg"], signals=["sig"], norm=norm,
            sumw2=NORM**2/4, data_obs=NORM[:2].sum(axis=1),
            betavar=responses, betavar_procs=indices,
        )
