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
