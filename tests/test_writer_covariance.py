import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.tensorwriter import TensorWriter
from rabbit_jax.io_and_aux import SimpleAxis
from tests.test_loo_writer import Sample


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_absorbed_shifts_across_processes_and_channels(tmp_path, sparse, explicit):
    writer = TensorWriter(sparse=sparse, add_bin_by_bin_stat_to_data_cov=True)
    x = SimpleAxis(name="x", size=2)
    for i, channel in enumerate(("hidden", "a", "b")):
        writer.add_channel([x], channel, masked=i == 0)
        nominal = np.array([10., 20.])
        writer.add_process(nominal, "A", channel, variances=np.array([1., 2.]))
        writer.add_process(nominal, "B", channel, variances=np.array([3., 4.]))
        writer.add_systematic(nominal + 1., "explicit", "A", channel)
        writer.add_systematic(nominal + i + 1., "global", "A", channel, add_to_data_covariance=True)
        writer.add_systematic(nominal - 1., "global", "B", channel, add_to_data_covariance=True)
        writer.add_norm_systematic("rate", ["A", "B"], channel, 1.1, add_to_data_covariance=True)
        if i:
            writer.add_data(np.array([18., 20.]), channel)
    cov = np.diag([18., 20.] * 2)
    if explicit:
        cov += 0.7
        writer.add_data_covariance(cov)
    expected = cov + np.diag([4., 6.] * 2)
    for shift in ([1., 1., 2., 2.], [2., 4., 2., 4.]):
        expected += np.outer(shift, shift)
    before = cov.copy()
    for tag in ("first", "again"):
        data = FitInputData(writer.write(tmp_path, tag))
        np.testing.assert_allclose(data.data_cov_inv, np.linalg.inv(expected), atol=1.e-14)
        assert list(data.systs.astype(str)) == ["explicit"]
    np.testing.assert_array_equal(cov, before)


def test_absorb_projected_folded_pair(tmp_path):
    w = TensorWriter()
    x, f = SimpleAxis(name="x", size=2), SimpleAxis(name="fold", size=3)
    w.add_channel([x], "ch0")
    def sample(values):
        return Sample([x, f], np.asarray(values, float))
    y = np.array([[25., 33., 28.], [45., 10., 20.]])
    w.add_process(sample(y), "A", fold_axis="fold")
    w.add_data(np.array([78., 71.]), "ch0")
    w.add_systematic([sample(y + 2), sample(y - 1)], "source", "A", "ch0",
                     fold_axis="fold", add_to_data_covariance=True, symmetrize="quadratic")
    w.add_norm_systematic("explicit", "A", "ch0", 1.01)
    data = FitInputData(w.write(tmp_path))
    target = np.diag([78., 71.]) + (4.5**2 + 3.*1.5**2)
    np.testing.assert_allclose(data.data_cov_inv, np.linalg.inv(target), atol=1.e-14)
    assert list(data.systs.astype(str)) == ["explicit"]
    assert data.logk_folds is None


@pytest.mark.parametrize("bad", [np.eye(3), [[1., 2.], [3., 4.]], [[1., 1.], [1., 1.]], np.full((2,2), np.nan)])
def test_invalid_covariance_fails_before_output(tmp_path, bad):
    w = TensorWriter()
    w.add_channel([SimpleAxis(name="x", size=2)], "ch0")
    w.add_process(np.array([1., 2.]), "A")
    w.add_data_covariance(bad)
    with pytest.raises(ValueError, match="covariance"):
        w.write(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("sparse,csr", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("signed", [True, False])
def test_absorption_uses_each_nominal_support(tmp_path, sparse, csr, signed):
    from scipy.sparse import csr_array
    w = TensorWriter(sparse=sparse, allow_negative_expectation=signed)
    w.add_channel([SimpleAxis(name="x", size=4)])
    w.add_data(np.ones(4), "ch0")

    def col(x):
        return csr_array([x]) if csr else np.asarray(x)

    y = np.array([-6., 0., 3., 0.])
    w.add_process(col(y), "A", variances=np.ones(4))
    w.add_process(col([0., 1., 4., 2.]), "B")
    for i in range(20):
        w.add_systematic(col(y), f"same{i}", "A", "ch0", add_to_data_covariance=True)
    w.add_systematic(col([1., 1., 2., 3.]), "shape", "A", "ch0",
                     as_difference=True, add_to_data_covariance=True)
    w.add_systematic(col([1., 1., -.5, 0.]), "shape", "B", "ch0",
                     as_difference=True, add_to_data_covariance=True)
    w.add_norm_systematic("explicit", "B", "ch0", 1.02)
    data = FitInputData(w.write(tmp_path))
    shift = [float(signed), 1., 1.5, 0.]
    expected = np.eye(4) + np.outer(shift, shift)
    np.testing.assert_allclose(data.data_cov_inv, np.linalg.inv(expected), atol=2.e-14)


@pytest.mark.parametrize("symmetrize", ["linear", "quadratic"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("absorbed", [False, True])
def test_mixed_normalizations(tmp_path, symmetrize, reverse, absorbed):
    w = TensorWriter(systematic_type="normal")
    w.add_channel([SimpleAxis(name="x", size=2)])
    w.add_data(np.array([10., 20.]), "ch0")
    w.add_process(np.array([4., 8.]), "A")
    w.add_process(np.array([8., 4.]), "B")
    names, factors = ["A", "B"], [[1.5, .75], 1.25]
    if reverse:
        names.reverse()
        factors.reverse()
    w.add_norm_systematic("rate", names, "ch0", factors, symmetrize=symmetrize,
                          add_to_data_covariance=absorbed)
    terms = w.systscovariance if absorbed else w.get_systs()
    assert set(terms) == {"rateSymAvg", "rateSymDiff"}
    assert set(w.dict_logkavg["ch0"]["B"]) == {"rateSymAvg"}
    np.testing.assert_array_equal(w.dict_logkavg["ch0"]["B"]["rateSymAvg"], [2., 1.])
    if absorbed:
        w.add_norm_systematic("other", "B", "ch0", 1.02)
        data = FitInputData(w.write(tmp_path))
        avg = np.array([3.5, 4.])
        diff = np.array([.5, 1.])
        k = 3 if symmetrize == "quadratic" else 1
        expected = np.diag([10., 20.]) + np.outer(avg, avg) + k * np.outer(diff, diff)
        np.testing.assert_allclose(data.data_cov_inv, np.linalg.inv(expected), atol=2.e-14)


def test_covariance_symmetry_on_correlation_scale(tmp_path):
    w = TensorWriter()
    w.add_channel([SimpleAxis(name="x", size=2)])
    w.add_process(np.array([1., 2.]), "A")
    w.add_norm_systematic("other", "A", "ch0", 1.02)
    matrix = np.array([[1.e6, 5.e-8], [0., 400.]])
    w.add_data_covariance(matrix)
    data = FitInputData(w.write(tmp_path))
    np.testing.assert_allclose(data.data_cov_inv, np.linalg.inv((matrix + matrix.T) / 2),
                               atol=1.e-22, rtol=1.e-13)
    w.add_data_covariance([[1.e-15, 5.e-14], [0., 1.e-10]])
    with pytest.raises(ValueError, match="symmetric"):
        w.write(tmp_path, "bad")
