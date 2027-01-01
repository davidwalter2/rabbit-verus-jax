"""WUMS integration. Run with pytest after sourcing the WUMS environment."""
import numpy as np
import pytest
from scipy import sparse

from rabbit.tensorwriter import SparseHist, TensorWriter
from tests.test_writer_external import H, MU, check_gaussian, histogram, roundtrip


@pytest.mark.parametrize("overflow", [False, True])
def test_sparse_gaussian(tmp_path, monkeypatch, overflow):
    hist = histogram(H, overflow=overflow)
    matrix = sparse.coo_array(hist.values(flow=True))
    h = SparseHist(matrix, hist.axes)

    def forbidden(*args, **kwargs):
        raise AssertionError("writer densified a sparse external Hessian")

    monkeypatch.setattr(SparseHist, "toarray", forbidden)
    w = TensorWriter()
    w.add_external_likelihood_term(hess=h, mean=MU, lognorm=5.)
    data = roundtrip(w, tmp_path)
    assert data.external_terms[0]["hess_dense"] is None
    check_gaussian(data)


def test_sparse_flow():
    dense = histogram(H)
    for value in (0., 3.):
        a = sparse.coo_array(([value, 1.], ([2, 1], [0, 1])), shape=(3, 3))
        h = SparseHist(a, dense.axes)
        w = TensorWriter()
        if value:
            with pytest.raises(ValueError, match="flow"):
                w.add_external_likelihood_term(hess=h)
        else:
            w.add_external_likelihood_term(hess=h)
            rows, cols, vals = w.external_terms[0]["hess_sparse"]
            np.testing.assert_array_equal(rows, [1])
            np.testing.assert_array_equal(cols, [1])
            np.testing.assert_array_equal(vals, [1.])
