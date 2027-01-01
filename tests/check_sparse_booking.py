"""Optional integration checks with WUMS multi-axis SparseHist."""
import hist
import numpy as np
import pytest
from scipy import sparse

from rabbit.tensorwriter import SparseHist, TensorWriter


@pytest.mark.parametrize("flow", [True, False])
def test_wums_sparse(flow, monkeypatch):
    axes = [hist.axis.Integer(0, 3, name="x"), hist.axis.Regular(2, -1., 1., name="y")]
    h = np.arange(20.).reshape(5, 4)
    h[2, 1] = 0.
    wanted = h if flow else h[1:-1, 1:-1]
    idx = np.flatnonzero(wanted)
    def wrap(vals):
        return SparseHist(sparse.coo_array(vals), axes)

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected densification")
    monkeypatch.setattr(SparseHist, "toarray", forbidden)
    w = TensorWriter(sparse=True)
    w.add_channel(axes, masked=flow, flow=flow)
    w.add_process(wrap(h), "p", variances=wrap(h + 1.))
    w.add_systematic(wrap(h * 1.2), "s", "p", "ch0")
    for c, values in ((w.dict_norm["ch0"]["p"], wanted.ravel()[idx]),
                      (w.dict_logkavg["ch0"]["p"]["s"], np.full(len(idx), np.log(1.2)))):
        np.testing.assert_array_equal(c.indices, idx)
        np.testing.assert_allclose(c.data, values)
    np.testing.assert_array_equal(w.dict_sumw2["ch0"]["p"].data, wanted.ravel() + 1.)
    if not flow:
        w.add_data(wrap(h), "ch0")
        np.testing.assert_array_equal(w.dict_data_obs["ch0"], wanted.ravel())
    bad = SparseHist(sparse.coo_array(h.T), axes[::-1])
    with pytest.raises(ValueError, match="axis"):
        w.add_process(bad, "invalid")
