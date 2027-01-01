"""Check sparse booking without requiring the optional WUMS package."""
import h5py
import numpy as np
import pytest
from scipy import sparse

from rabbit.tensorwriter import TensorWriter
from rabbit_jax.io_and_aux import SimpleAxis, read_h5_array
from tests.test_sparse_stream_writer import unpack


def column(a):
    return sparse.coo_array(np.asarray(a).reshape(2, 3))


def book(inputs, sparse_writer, kind):
    w = TensorWriter(sparse=sparse_writer, systematic_type=kind, zero_syst_low_neff=1.,
                     clip_syst_variations=1.5, add_bin_by_bin_stat_to_data_cov=True)
    w.add_channel([SimpleAxis(name="x", size=6)])
    c = column if inputs else np.asarray
    data = np.arange(2., 8.)
    w.add_data(c(data), "ch0", variances=c(data + 1))
    w.add_pseudodata(c(data * 2), "asimov")
    y = np.array([7., 0., 5., 4., 0., .5])
    v = np.array([3., 1., 4., 1., 0., 2.])
    w.add_process(c(y), "sig", variances=c(v))
    w.add_process(y, "bkg", variances=c(v))
    for proc in ("sig", "bkg"):
        w.add_norm_systematic("scale", proc, "ch0", [1.12, .97], symmetrize="linear")
        w.add_norm_systematic("norm", proc, "ch0", .9)
        delta = np.array([.5, 0., 0., 0., 0., 3.])
        other = np.array([0., 0., .3, 0., 0., -.2])
        w.add_systematic([c(delta), c(other)], "delta", proc, "ch0",
                         as_difference=True, symmetrize=None)
        w.add_systematic([c(y - 8 * delta), y + other], "shape", proc, "ch0",
                         symmetrize="quadratic")
        down = y.copy()
        down[2] = 0.
        w.add_systematic(c(down), "hole", proc, "ch0")
        w.add_systematic(c(delta), "cov", proc, "ch0",
                         as_difference=True, add_to_data_covariance=True)
    return w


@pytest.mark.parametrize("kind", ["normal", "log_normal"])
@pytest.mark.parametrize("sparse_writer", [False, True])
def test_sparse_inputs(tmp_path, kind, sparse_writer, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected conversion to dense")

    monkeypatch.setattr(sparse.csr_array, "toarray", forbidden)
    monkeypatch.setattr(sparse.coo_array, "toarray", forbidden)
    ref = book(False, False, kind).write(tmp_path, "reference")
    w = book(True, sparse_writer, kind)
    if sparse_writer:
        assert sparse.issparse(w.dict_norm["ch0"]["sig"])
        assert sparse.issparse(w.dict_sumw2["ch0"]["sig"])
        assert sparse.issparse(w.dict_logkavg["ch0"]["bkg"]["delta"])
        for table in (w.dict_logkavg, w.dict_logkhalfdiff):
            for response in table["ch0"]["sig"].values():
                assert sparse.issparse(response) and response.has_canonical_format
    path = w.write(tmp_path, "actual")
    monkeypatch.undo()
    with h5py.File(ref) as a, h5py.File(path) as b:
        for key in ("hsumw", "hsumw2", "hdata_obs", "hpseudodata", "hdata_cov_inv"):
            np.testing.assert_allclose(read_h5_array(b[key]), read_h5_array(a[key]), atol=1.e-13)
        if sparse_writer:
            values, (rows, procs) = unpack(b["hnorm_sparse"])
            np.testing.assert_array_equal(values, read_h5_array(a["hnorm"]))
            actual, _ = unpack(b["hlogk_sparse"])
            expected = read_h5_array(a["hlogk"])[rows, procs].reshape(actual.shape)
        else:
            actual, expected = read_h5_array(b["hlogk"]), read_h5_array(a["hlogk"])
        np.testing.assert_allclose(actual, expected, atol=1.e-13)


def test_sparse_validation():
    w = TensorWriter(sparse=True)
    w.add_channel([SimpleAxis(name="x", size=6)])
    for values in (sparse.csr_array((1, 7)), column([0., np.inf, 0., 1., 2., 3.])):
        with pytest.raises(ValueError):
            w.add_process(values, "bad")
        assert "bad" not in w.dict_norm["ch0"]
    a = sparse.coo_matrix(([2., 3., 4., -9.], ([0, 1, 0, 1], [2, 1, 2, 2])), shape=(2, 3))
    with pytest.raises(ValueError, match="variance"):
        w.add_process(a, "bad", variances=a)
    w.add_process(a, "ok", variances=np.ones(6))
    row = w.dict_norm["ch0"]["ok"]
    np.testing.assert_array_equal(row.indices, [2, 4])
    np.testing.assert_array_equal(row.data, [6., 3.])
    np.testing.assert_array_equal(a.data, [2., 3., 4., -9.])
    w.add_process(column(np.arange(6)), "counts")
    np.testing.assert_array_equal(w.dict_sumw2["ch0"]["counts"].data, np.arange(1., 6.))
    with pytest.raises(ValueError):
        w.add_systematic(column([0., 0., 1., np.nan, 0., 0.]), "bad", "ok", "ch0")


def test_sparse_booking_beyond_int32():
    # A dense f64 column here would require over 16 GiB.
    n = 2**31 + 54
    w = TensorWriter(sparse=True, zero_syst_low_neff=1.)
    from types import SimpleNamespace
    w.add_channel([SimpleNamespace(name="x", size=n)], masked=True)
    a = sparse.coo_array(([.25, 6.], ([0, 0], [3, n - 1])), shape=(1, n))
    w.add_process(a, "large")
    w.add_systematic(a * 2., "s", "large", "ch0")
    w._zero_low_neff_systematics()
    c = w.dict_logkavg["ch0"]["large"]["s"]
    np.testing.assert_array_equal(c.indices, [n - 1])
    np.testing.assert_allclose(c.data, [np.log(2.)])


@pytest.mark.parametrize("kind", ["normal", "log_normal"])
def test_sparse_differences_have_bounded_compilation(kind, monkeypatch):
    """Vary the number of nonzeros per variation and count actual JIT traces."""
    from collections import defaultdict
    import jax
    from rabbit_jax import writer_sparse as ws

    traces = defaultdict(list)
    def track(fn):
        def wrapper(*args):
            if isinstance(args[0], jax.core.Tracer):
                traces[fn.__name__].append(args[0].shape)
            return fn(*args)
        return wrapper

    # Track each verified program including the paired decomposition.
    names = ["tensor_writer_logk_" + kind, "asym_syst_avg", "asym_syst_halfdiff"]
    for name in names:
        monkeypatch.setattr(ws.vk, name, track(getattr(ws.vk, name)))
    w = TensorWriter(sparse=True, systematic_type=kind)
    size = 65541
    w.add_channel([SimpleAxis(name="x", size=size)])
    y = np.full(size, 5.)
    w.add_process(sparse.csr_array([y]), "P")
    for i in (0, 1, 7, 14, 37, 127, 941, 2048, 2049, 8191, 65541):
        delta = sparse.csr_array((np.full(i, .125), np.arange(i), np.array([0, i])),
                                 shape=(1, size))
        name = f"pair{i}"
        w.add_systematic([delta, -2. * delta], name, "P", "ch0",
                         as_difference=True, symmetrize="quadratic")
        w.add_systematic(delta, f"one{i}", "P", "ch0", as_difference=True)
        ref = np.log1p(.125 / 5.) if kind == "log_normal" else .125
        down = -np.log1p(-.25 / 5.) if kind == "log_normal" else .25
        row = w.dict_logkavg["ch0"]["P"][name + "SymAvg"]
        assert row.nnz == i
        np.testing.assert_allclose(row.data, (ref + down) / 2., atol=2.e-15)
        assert w.dict_logkavg["ch0"]["P"][f"one{i}"].nnz == i
    if not jax.config.jax_disable_jit:
        assert traces == {name: [(2048,), (65536,)] for name in names}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("count", [0, 2048, 65536, 65541, 262144])
def test_contiguous_broadcast_and_strided_tiles(dtype, count):
    from rabbit_jax import writer_sparse as ws

    x = np.linspace(1., 2., 2 * count, dtype=dtype)
    y = np.linspace(4., 5., count, dtype=dtype)
    x.flags.writeable = y.flags.writeable = False
    for a, b in [(x[:count], y), (x[::2], y[::-1]), (x[count:], 1.25),
                 (x[:count].reshape(1, -1).T, np.array([[1., 2.]]))]:
        result = ws.pointwise(ws.vk.asym_syst_avg, a, b, dtype=dtype)
        expected = .5 * (np.asarray(a, np.float64) + np.asarray(b, np.float64))
        assert result.dtype == dtype
        np.testing.assert_array_equal(result, expected.astype(dtype))
