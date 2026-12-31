"""Exercise the WRemnants writer call pattern on small dense and sparse cards."""
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.tensorwriter import TensorWriter
from rabbit_jax.io_and_aux import SimpleAxis


def _book(w, channel="ch0", masked=False):
    w.add_channel([SimpleAxis(name="pt", size=2)], channel, masked=masked)
    w.add_process(np.array([2., 4.]), "sig", channel, signal=True)
    w.add_systematic(
        [np.array([2.2, 4.4]), np.array([1.8, 3.6])],
        "scale", "sig", channel, mirror=False, add_to_data_covariance=False,
    )


@pytest.mark.parametrize("sparse", [False, True])
def test_explicit_defaults_and_shifted_templates(tmp_path, sparse):
    w = TensorWriter(
        sparse=sparse, allow_negative_expectation=False,
        systematic_type="log_normal", add_bin_by_bin_stat_to_data_cov=False,
    )
    _book(w, "masked", masked=True)
    _book(w, "first")
    _book(w, "second")
    for ch, values in [("first", [2., 4.]), ("second", [3., 5.])]:
        w.add_data(np.array(values), ch)
        shifts = (-1, 1) if ch == "first" else (1, -1)
        for sign in shifts:
            w.add_pseudodata(np.array(values) + sign, str(sign), ch)
    path = w.write(tmp_path)
    card = FitInputData(path, pseudodata=[])
    np.testing.assert_array_equal(card.pseudodatanames, ["-1", "1"])
    np.testing.assert_array_equal(card.pseudodata_obs, [[1., 3.], [3., 5.], [2., 4.], [4., 6.]])
    selected = FitInputData(path, pseudodata=["1"])
    np.testing.assert_array_equal(selected.pseudodata_obs, [[3.], [5.], [4.], [6.]])


def test_refuse_incomplete_or_duplicate_templates(tmp_path):
    w = TensorWriter()
    _book(w)
    _book(w, "second")
    w.add_pseudodata(np.ones(2), "shift")
    with pytest.raises(ValueError, match="Duplicate pseudodata"):
        w.add_pseudodata(np.ones(2), "shift")
    with pytest.raises(ValueError, match="Missing pseudodata"):
        w.write(tmp_path)


def test_covariance_requests_fail_before_booking():
    with pytest.raises(NotImplementedError, match="add_bin_by_bin_stat_to_data_cov"):
        TensorWriter(add_bin_by_bin_stat_to_data_cov=True)
    w = TensorWriter()
    _book(w)
    with pytest.raises(NotImplementedError, match="add_to_data_covariance"):
        w.add_systematic(np.ones(2), "s", "sig", "ch0", add_to_data_covariance=True)
    assert w.get_systs() == ["scale"]


@pytest.mark.parametrize("signed", [False, True])
def test_signed_expectation(signed):
    w = TensorWriter(allow_negative_expectation=signed)
    w.add_channel([SimpleAxis(name="pt", size=2)], "ch0")
    w.add_process(np.array([-2., 3.]), "bkg", "ch0")
    np.testing.assert_array_equal(w.dict_norm["ch0"]["bkg"], [-2. if signed else 0., 3.])
