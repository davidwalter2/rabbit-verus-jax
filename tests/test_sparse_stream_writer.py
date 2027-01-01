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


def wide_input(kind, n, width, k, dtype=np.float64):
    """Synthetic active rows with real dense and CSR reference columns."""
    from scipy.sparse import csr_array
    from rabbit_jax.loo_writer import FoldedProcess
    from rabbit_jax.writer_sparse import Block

    writer = TensorWriter(sparse=True, systematic_type=kind, dtype=dtype)
    writer._fold_count = k
    systs = [f"s{i}" for i in range(width)]
    bins = np.arange(n)
    nominal = np.ones((k, n), dtype=dtype)
    proc = FoldedProcess(None, nominal, nominal, None)
    # Make a wide table without replicating all the source arrays in memory.
    refs = np.array([np.where((bins + j) % 4, j + .125, 0.) for j in range(5)], dtype=dtype)
    data = np.asarray((np.arange(k)[:, None] + .5) * (1 + bins[None, :] % 13), dtype=dtype)
    cols = [csr_array(v[None, :]) if j == 1 else v for j, v in enumerate(refs)]
    for s in systs:
        proc.variations[s, 0] = data
    writer._folded = {("x", "A"): proc}
    writer.dict_logkavg = {"x": {"A": {s: cols[i % 5] for i, s in enumerate(systs)}}}
    args = ([Block("x", "A", bins, bins)], nominal.sum(axis=0), systs)
    return writer, args, data, refs


@pytest.mark.parametrize("kind", ["normal", "log_normal"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wide_folds(tmp_path, kind, dtype, monkeypatch):
    from rabbit_jax import writer_sparse as ws

    n, width, k = 123, 2700, 3
    writer, args, data, refs = wide_input(kind, n, width, k, dtype)
    # The last work tile is short. Even a small HDF5 chunk must not force
    # a fresh walk over all 2700 columns per few active rows.
    writer.chunkSize = 64 * 1024
    monkeypatch.setattr(ws, "_FOLD_TILE_BYTES", 103 * width * writer.dtype.itemsize)
    scale_calls = []
    orig = ws.vk.mcstat_loo_rescale

    def count_scale(value, folds):
        scale_calls.append(np.shape(value))
        return orig(value, folds)

    monkeypatch.setattr(ws.vk, "mcstat_loo_rescale", count_scale)
    visits = []

    class CountVisits(dict):
        def items(self):
            visits.append(1)
            return super().items()

    proc = writer._folded["x", "A"]
    proc.variations = CountVisits(proc.variations)
    with h5py.File(tmp_path / "wide.hdf5", "w") as f:
        ws._write_folds(writer, f, *args)
        ds = f["hlogk_folds_delta"]
        assert ds.chunks[0] == writer.chunkSize // writer.dtype.itemsize
        values = ds[:].reshape(k, n, width)
        factor = k / (k - 1) if kind == "normal" else 1.
        expected = factor * data[:, :, None] - refs[np.arange(width) % 5].T
        np.testing.assert_array_equal(values, expected)
    assert scale_calls == ([()] if kind == "normal" else [])
    assert len(visits) == k * 2


def test_response_order_and_support_without_global_sort(tmp_path, monkeypatch):
    from scipy import sparse
    from rabbit_jax import writer_sparse

    writer = TensorWriter(sparse=True, chunkSize=17)
    x = SimpleAxis(name="x", size=6)
    writer.add_channel([x], "obs")
    writer.add_data(np.ones(6), "obs")
    nominal = np.array([1., 0., 2., 0., 4., 0.])
    for label in ("a", "b"):
        writer.add_process(nominal, label, "obs")
        for name in ("zz", "aa"):
            writer.add_systematic([nominal * 1.1, nominal * .95], name, label, "obs",
                                  symmetrize=None)

    # Deliberately noncanonical CSR with a duplicate, off-support entries
    # above and below the last active bin, and a zero after coalescing.
    data = np.array([5., 3., 7., 1., -3., 6., 2.])
    col = sparse.csr_array((data, [4, 0, 1, 2, 0, 5, 2], [0, 7]), shape=(1, 6))
    writer.dict_logkavg["obs"]["a"]["aa"] = col
    # An absorbed column must never get a storage position.
    writer.dict_logkavg["obs"]["a"]["absorbed"] = col
    writer.dict_logkhalfdiff["obs"]["b"]["zz"] = np.arange(6, dtype=float)
    expected = np.zeros((6, 4))
    for i, component in enumerate((writer.dict_logkavg, writer.dict_logkhalfdiff)):
        for j, proc in enumerate(("a", "b")):
            for k, name in enumerate(("aa", "zz")):
                c = component["obs"][proc][name]
                raw = c.toarray().ravel() if sparse.issparse(c) else c
                expected[j::2, i * 2 + k] = raw[nominal != 0.]

    def unexpected(*args, **kwargs):
        raise AssertionError("Full COO sort or sparse response expansion")

    with monkeypatch.context() as m:
        m.setattr(np, "lexsort", unexpected)
        m.setattr(writer_sparse, "take", unexpected)
        output = writer.write(tmp_path, "ordered")
    assert not col.has_canonical_format
    with h5py.File(output) as f:
        idx = f["hlogk_sparse/indices"][:].reshape(-1, 2)
        values = f["hlogk_sparse/values"][:]
        np.testing.assert_array_equal(idx, np.argwhere(expected))
        np.testing.assert_array_equal(values, expected[expected != 0.])


def test_response_count_rejects_nonunique_rows(monkeypatch):
    from rabbit_jax import writer_sparse

    # A broken block map would make repeated fancy-index increments
    # count only once. Detect the short count before allocating the COO.
    def broken(*args):
        yield np.array([0, 1, 1]), 0, np.array([.3, .4, .5])

    monkeypatch.setattr(writer_sparse, "_responses", broken)
    with pytest.raises(ValueError, match="Duplicate sparse response row"):
        writer_sparse._ordered_responses(TensorWriter(sparse=True), [], {"s": 0}, 2)


@pytest.mark.parametrize("dtype,kind", [(np.float32, "log_normal"), (np.float64, "log_normal"),
                                        (np.float32, "normal"), (np.float64, "normal")])
@pytest.mark.parametrize("k,n,as_difference,calls", [
    (2, 682, False, [2046]), (2, 683, True, [683, 1366]),
    (3, 16384, True, [65536]), (3, 16385, False, [16385, 49155]),
    (9, 8193, True, [8193, 73737]),
])
def test_folded_mirror_reuses_projected_response(dtype, kind, k, n, as_difference, calls, monkeypatch):
    """Both sides of each tile boundary agree with separate full and replica evaluations."""
    from rabbit_jax import _verified_kernels as vk, loo_writer

    x = SimpleAxis(name="x", size=n)
    fold = SimpleAxis(name="f", size=k)
    raw = (8. + np.arange(n * k).reshape(n, k) % 19).astype(dtype)
    raw[::29] = 0.
    raw[1::29] = .01
    shift = raw.copy()
    shift[:, 0] *= 1.06
    shift[2::29, -1] *= -20.
    supplied = shift - raw if as_difference else shift
    writer = TensorWriter(sparse=True, dtype=dtype, systematic_type=kind, clip_syst_variations=.31)
    writer.add_channel([x])
    writer.add_process(Sample([x, fold], raw), "p", fold_axis="f")
    proc = writer._folded["ch0", "p"]
    nominal = writer.dict_norm["ch0"]["p"]
    retained = loo_writer._retained(proc.nominal)
    inputs = supplied.T.copy()
    full, split = inputs.sum(axis=0), loo_writer._retained(inputs)
    if as_difference:
        full, split = nominal + full, retained + split
    common = writer.get_logk(full, nominal, kfac=1.25)
    varied = writer.get_logk(split, retained, kfac=1.25)
    shared = proc.shared.copy()
    fallback = common
    if kind == "log_normal":
        shared |= np.any(retained * split <= 0., axis=0)
    else:
        fallback = vk.mcstat_loo_shared_additive(retained, nominal, k, common)
    expected = np.where(nominal == 0., 0., np.where(shared, fallback, varied)).astype(dtype)
    original = writer.get_logk
    sizes = []

    def count(values, *args, **kwargs):
        sizes.append(values.size)
        return original(values, *args, **kwargs)

    monkeypatch.setattr(writer, "get_logk", count)
    writer.add_systematic(Sample([x, fold], supplied), "s", "p", "ch0", fold_axis=-1,
                          as_difference=as_difference, kfactor=1.25, groups=["g"], noi=True)
    assert sizes == calls
    full_result = writer.dict_logkavg["ch0"]["p"]["s"]
    split_result = proc.variations["s", 0]
    assert full_result.dtype == split_result.dtype == dtype
    assert full_result.base is None or full_result.base.nbytes == full_result.nbytes
    np.testing.assert_array_equal(full_result, common)
    np.testing.assert_array_equal(split_result, expected)
    assert writer.dict_systgroups["g"] == {"s"} and "s" in writer.systsnoi


def test_sparse_mirror_rejects_bad_sizes_and_conflicts_before_booking():
    x, fold = SimpleAxis(name="x", size=4), SimpleAxis(name="f", size=2)
    writer = TensorWriter(sparse=True)
    writer.add_channel([x])
    h = Sample([x, fold], np.ones((4, 2)))
    writer.add_process(h, "p", fold_axis="f")
    with pytest.raises(ValueError, match="size"):
        writer.add_systematic(Sample([x, fold], np.ones((1, 2))), "bad", "p", "ch0", fold_axis="f")
    writer.add_systematic(h, "cov", "p", "ch0", fold_axis="f", add_to_data_covariance=True)
    with pytest.raises(ValueError, match="covariance"):
        writer.add_systematic(h, "cov", "p", "ch0", fold_axis="f")
    assert not writer.systsstandard
    assert not writer._folded["ch0", "p"].variations
