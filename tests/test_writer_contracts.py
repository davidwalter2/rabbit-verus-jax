"""Fail before booking invalid card axes or systematic conventions."""
import hist
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.tensorwriter import TensorWriter


def make_axes():
    return [hist.axis.Variable([0., 1., 2.], name=x) for x in ("x", "y")]


def test_histogram_axes_and_order():
    w = TensorWriter()
    w.add_channel(make_axes())
    w.add_process(hist.Hist(*make_axes()), "p")
    for axes in (make_axes()[::-1],
                 [hist.axis.Variable([0., 1.5, 2.], name="x"), make_axes()[1]],
                 [hist.axis.Integer(0, 4, name="x")]):
        wrong = hist.Hist(*axes)
        with pytest.raises(ValueError, match="axis|axes"):
            w.add_data(wrong, "ch0")
        with pytest.raises(ValueError, match="axis|axes"):
            w.add_systematic(wrong, "s", "p", "ch0")
        with pytest.raises(ValueError, match="axis|axes"):
            w.add_process(hist.Hist(*make_axes()), "other", variances=wrong)
    with pytest.raises(ValueError, match="shape"):
        w.add_data(np.zeros((1, 4)), "ch0")
    assert w.get_systs() == [] and list(w.dict_norm["ch0"]) == ["p"]


def test_category_order_and_flow():
    w = TensorWriter()
    with pytest.raises(NotImplementedError, match="masked"):
        w.add_channel(make_axes(), "ch0", flow=True)
    w.add_channel([hist.axis.StrCategory(["a", "b"], name="cat")])
    with pytest.raises(ValueError, match="axis"):
        w.add_data(hist.Hist(hist.axis.StrCategory(["b", "a"], name="cat")), "ch0")
    w.add_channel([hist.axis.Integer(0, 2, name="p", underflow=False)], "gen", masked=True, flow=True)
    with pytest.raises(ValueError, match="axis"):
        w.add_process(hist.Hist(hist.axis.Integer(0, 2, name="p", overflow=False)), "s", "gen")


@pytest.mark.parametrize("sparse", [False, True])
def test_unfolded_impact_groups_and_mirroring(tmp_path, sparse):
    w = TensorWriter(sparse=sparse)
    w.add_channel(make_axes())
    x = np.array([1., 2., 3., 4.])
    w.add_process(x, "p")
    w.add_data(x, "ch0")
    with pytest.raises(RuntimeError, match="mirror=False"):
        w.add_systematic(x, "bad", "p", "ch0", mirror=False)
    for pair in ([x], [x, x, x]):
        with pytest.raises(ValueError, match="pair"):
            w.add_systematic(pair, "bad", "p", "ch0")
    for name, groups in (("plain", None), ("hidden", []), ("extra", ["combined"])):
        w.add_systematic(1.1*x, name, "p", "ch0", groups=groups)
    c = FitInputData(w.write(tmp_path))
    groups = {group: set(c.systs[np.array(idx, dtype=int)]) for group, idx in zip(c.systgroups, c.systgroupidxs)}
    assert groups == {b"plain": {b"plain"}, b"combined": {b"extra"}}
    assert set(c.systs) == {b"plain", b"hidden", b"extra"}
