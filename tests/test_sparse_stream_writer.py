"""Compare sparse on-disk layouts with independent dense serializations."""
import h5py
import numpy as np
import pytest

from rabbit.tensorwriter import TensorWriter
from rabbit_jax.io_and_aux import SimpleAxis, read_h5_array, read_h5_sparse
from tests.test_loo_writer import Sample


def fixture(sparse, kind, folded, empty=False):
    writer = TensorWriter(sparse=sparse, systematic_type=kind, chunkSize=64)
    x = SimpleAxis(name="x", size=13)
    f = SimpleAxis(name="split", size=4)
    for i, ch in enumerate(("masked", "b", "a")):
        writer.add_channel([x], ch, masked=i == 0)
        if i:
            writer.add_data(np.arange(13.) + 4, ch)
        for j, proc in enumerate(("z", "b", "c", "x", "d")):
            if j == i:
                continue
            keep = (np.arange(13) + i + j) % 3 == 0
            y = (np.arange(13) + 1.) * keep * (not empty)
            if folded and j in (0, 2):
                raw = y[:, None] * np.arange(1., 5.)
                writer.add_process(Sample([x, f], raw), proc, ch, signal=j == 0, fold_axis=-1)
                for z in range(3):
                    shifted = raw + keep[:, None] * (z + 1) * np.array([-.1, .1, .2, -.2])
                    writer.add_systematic(Sample([x, f], shifted), f"f{z}", proc, ch, fold_axis=-1)
            else:
                writer.add_process(y, proc, ch, signal=j == 0, variances=y + 2.)
                writer.add_systematic([y * 1.1, y * .95], "shape", proc, ch, symmetrize=None)
    return writer


def unpack(group):
    tensor = read_h5_sparse(group)
    coords = np.asarray(tensor.indices)
    flat = np.zeros(tuple(tensor.dense_shape))
    if len(coords):
        keys = np.ravel_multi_index(coords.T, flat.shape)
        assert np.all(keys[1:] > keys[:-1])
        flat[tuple(coords.T)] = np.asarray(tensor.values)
    return flat, tuple(coords.T)


@pytest.mark.parametrize("kind", ["normal", "log_normal"])
@pytest.mark.parametrize("folded,empty", [(False, False), (True, False), (False, True)])
def test_stream(tmp_path, kind, folded, empty, monkeypatch):
    dense = fixture(False, kind, folded, empty)
    sparse = fixture(True, kind, folded, empty)
    path = dense.write(tmp_path, "dense")
    # Reject the specific full shapes used by the former implementation.
    for fn in ("zeros", "empty", "ones", "full"):
        def checked(shape, *args, original=getattr(np, fn), **kwargs):
            if isinstance(shape, (list, tuple)):
                assert tuple(shape[:2]) not in ((39, 5), (4, 39))
            return original(shape, *args, **kwargs)
        monkeypatch.setattr(np, fn, checked)
    sparse_path = sparse.write(tmp_path, "sparse")
    monkeypatch.undo()
    with h5py.File(path) as a, h5py.File(sparse_path) as b:
        for key in ("hsumw", "hsumw2", "hdata_obs", "hconstraintweights"):
            np.testing.assert_array_equal(read_h5_array(a[key]), read_h5_array(b[key]))
        norm, (rows, cols) = unpack(b["hnorm_sparse"])
        np.testing.assert_array_equal(norm, read_h5_array(a["hnorm"]))
        responses, _ = unpack(b["hlogk_sparse"])
        ref = read_h5_array(a["hlogk"])[rows, cols].reshape(len(rows), responses.shape[1])
        np.testing.assert_allclose(responses, ref, atol=1.e-13)
        if folded:
            for key in ("hnorm_folds", "hsumw2_folds"):
                np.testing.assert_array_equal(read_h5_array(b[key]), read_h5_array(a[key])[:, rows, cols])
            pick = read_h5_array(b["hmcstat_folded_syst_idx"])
            slopes = read_h5_array(a["hlogk_folds"])[:, rows, cols]
            if slopes.ndim == 4:
                slopes = slopes[:, :, 0]
            if kind == "normal":
                slopes = slopes * (4. / 3.)
            want = slopes[:, :, pick] - responses[None, :, pick]
            np.testing.assert_allclose(read_h5_array(b["hlogk_folds_delta"]), want, atol=1.e-13)
