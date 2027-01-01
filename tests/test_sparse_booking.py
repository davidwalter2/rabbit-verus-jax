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
