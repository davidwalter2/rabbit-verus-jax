"""Dense systematics and WUMS stack integration, including sparse nominal support."""
import hist
import numpy as np
import pytest
from scipy import sparse

from rabbit.tensorwriter import SparseHist, TensorWriter


def columns(x):
    ax = hist.axis.StrCategory(["minus", "plus"], name="charge")
    bx = hist.axis.Integer(6, 9, name="order")
    h = hist.Hist(ax, x, bx, storage=hist.storage.Double())
    h.values(flow=True)[...] = 999.   # dropped variation and observed flow
    h.values()[...] = 0.
    h.values()[0, 0, 0] = 2.
    h.values()[0, 2, 1] = 4.
    h.values()[0, 3, 0] = -5.
    h.values()[1, 0, 1] = -1.
    return h


def wrapped(h):
    return SparseHist(sparse.coo_array(h.values(flow=True).reshape(1, -1)), h.axes)


@pytest.mark.parametrize("kind", ["log_normal", "normal"])
@pytest.mark.parametrize("pair", [True, False])
@pytest.mark.parametrize("csr", [True, False])
def test_sparse_stacks(kind, pair, csr, monkeypatch):
    x = hist.axis.Integer(0, 4, name="x")
    h = columns(x)
    reference = TensorWriter(systematic_type=kind, clip_syst_variations=1.2)
    w = TensorWriter(sparse=True, systematic_type=kind, clip_syst_variations=1.2)
    y = np.array([5., 10., 0., 3.])
    for writer in (reference, w):
        writer.add_channel([x])
        writer.add_process(sparse.csr_array([y]) if csr and writer.sparse else y, "A")
    def forbidden(*args, **kwargs):
        raise AssertionError("densified the sparse variation stack")
    monkeypatch.setattr(SparseHist, "toarray", forbidden)
    opts = dict(process="A", channel="ch0", as_difference=True, symmetrize="quadratic",
                groups=["abc"], kfactor=.7, noi=True)
    w.add_systematic([wrapped(h), wrapped(h * -.25)] if pair else wrapped(h),
                     "shape", syst_axes=["order", "charge"], **opts)
    for i in range(3):
        for j, q in enumerate(["minus", "plus"]):
            one = h[{"order": i, "charge": j}]
            reference.add_systematic([one, one * -.25] if pair else one, f"shape_{i}_{q}", **opts)
    assert len(w.get_systs()) == (12 if pair else 6)
    assert reference.get_systs() == w.get_systs()
    assert reference.systsnoi == w.systsnoi
    assert reference.dict_systgroups == w.dict_systgroups
    for k, values in reference.dict_logkavg["ch0"]["A"].items():
        col = w.dict_logkavg["ch0"]["A"][k]
        assert sparse.issparse(col)
        expected = np.where(y != 0., values, 0.)
        np.testing.assert_allclose(col.toarray()[0], expected, atol=1.e-14)


def test_dense_stack_and_validation():
    w = TensorWriter()
    x = hist.axis.Integer(0, 4, name="x")
    w.add_channel([x])
    w.add_process(np.ones(4), "A")
    h = columns(x)
    for names in ([], ["charge"], ["order", "order"], ["bad"], ["x"]):
        with pytest.raises(ValueError):
            w.add_systematic(h, "bad", "A", "ch0", syst_axes=names)
    with pytest.raises(ValueError, match="differ"):
        w.add_systematic([h, columns(hist.axis.Integer(1, 5, name="x"))], "bad", "A", "ch0")
    with pytest.raises(TypeError, match="Mixed"):
        w.add_systematic([wrapped(h), h], "bad", "A", "ch0")
    assert not w.get_systs()
    w.add_systematic(h, "shape", "A", "ch0", as_difference=True)
    assert set(w.get_systs()) == {f"shape_{q}_{j}" for q in ("minus", "plus") for j in range(3)}
