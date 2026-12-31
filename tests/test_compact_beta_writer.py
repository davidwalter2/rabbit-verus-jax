"""Compact masked-channel responses, without requiring a histogram package."""
import h5py
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.tensorwriter import TensorWriter
from rabbit_jax.io_and_aux import SimpleAxis


class _Axes(tuple):
    @property
    def name(self):
        return tuple(a.name for a in self)


class _Response:
    """Two named axes, including any underflow/overflow bins."""

    def __init__(self, axes, values):
        self.axes = _Axes(axes)
        self._values = np.array(values, dtype=float)

    def project(self, *names):
        order = [self.axes.name.index(n) for n in names]
        return _Response([self.axes[i] for i in order], self._values.transpose(order))

    def values(self, *, flow):
        assert flow
        return self._values


class _Weighted:
    def __init__(self, values):
        self._values = np.asarray(values, dtype=float)

    def values(self, flow=False):
        return self._values

    def variances(self, flow=False):
        return self._values.copy()


def test_writer_multiple_masked_channels_and_sources(tmp_path):
    w = TensorWriter()
    reco = SimpleAxis(name="reco", size=2)
    fail = SimpleAxis(name="fail", size=1)
    gen = SimpleAxis(name="gen", size=1)
    other = SimpleAxis(name="other", size=2)
    for ax, masked in [(reco, False), (other, True), (gen, True), (fail, False)]:
        w.add_channel([ax], ax.name, masked=masked)
        for p in ("zz", "aa", "signal"):
            w.add_process(_Weighted([10.] * ax.size), p, ax.name, signal=p == "signal")
        if not masked:
            w.add_data(np.full(ax.size, 30.), ax.name)
    w.add_beta_variations(_Response([reco, other], [[1, 2], [0, 1]]), "zz", "reco", "other")
    w.add_beta_variations(_Response([reco, gen], [[1], [2]]), "signal", "reco", "gen", True)
    w.add_beta_variations(_Response([gen, fail], [[2]]), "signal", "fail", "gen", True)
    path = w.write(tmp_path, "test", meta_data_dict={"analysis": "beta"})
    card = FitInputData(path)
    assert card.metadata["analysis"] == "beta"
    assert list(card.channel_info) == ["reco", "fail", "other", "gen"]
    np.testing.assert_array_equal(card.procs, [b"signal", b"aa", b"zz"])
    np.testing.assert_array_equal(card.betavar_procs, [0, 2])
    expected = np.zeros((3, 3, 2))
    expected[2, :, 0] = [1, 2, 2]
    expected[:2, :2, 1] = [[1, 0], [2, 1]]
    np.testing.assert_array_equal(card.betavar, expected)
    np.testing.assert_array_equal(card.sumw2[3:], [[10, 10, 10], [10, 10, 10], [1, 10, 10]])
    with h5py.File(path) as f:
        assert f["hbetavariations"].shape == (18,)
        np.testing.assert_array_equal(f["hbetavariations"].attrs["original_shape"], [3, 3, 2])


def test_flow_trimming_and_rejected_updates(tmp_path):
    reco = SimpleAxis(name="reco", size=2, underflow=True, overflow=True)
    gen = SimpleAxis(name="gen", size=1, underflow=True, overflow=True)
    w = TensorWriter()
    w.add_channel([gen], "gen", masked=True, flow=True)
    w.add_channel([reco], "reco")
    w.add_process(_Weighted([10., 10., 10.]), "sig", "gen", signal=True)
    rows = np.array([[0., 2.], [1., 3.], [3., 5.]])
    values = np.pad(rows.T, ((1, 1), (0, 0)), constant_values=1.e9)
    h = _Response([reco, gen], values)
    with pytest.raises(RuntimeError, match="NaN or Inf"):
        w.add_beta_variations(_Response([reco, gen], values * np.nan), "sig", "reco", "gen", True)
    np.testing.assert_array_equal(w.dict_sumw2["gen"]["sig"], [10, 10, 10])
    w.add_beta_variations(h, "sig", "reco", "gen", subtract_variance=True)
    with pytest.raises(RuntimeError, match="already added"):
        w.add_beta_variations(h, "sig", "reco", "gen", subtract_variance=True)
    with pytest.raises(RuntimeError, match="source channel reco"):
        w.write(tmp_path, "missing_source")
    assert not (tmp_path / "missing_source.hdf5").exists()
    w.add_process(_Weighted([3., 4.]), "sig", "reco", signal=True)
    w.add_data(np.array([3., 4.]), "reco")
    card = FitInputData(w.write(tmp_path))
    np.testing.assert_array_equal(card.betavar[:, :, 0], rows)
    np.testing.assert_array_equal(card.sumw2[2:, 0], [6., 0., 0.])


def test_writer_rejects_incompatible_layouts():
    reco, gen = [SimpleAxis(name=name, size=2) for name in ("reco", "gen")]
    h = _Response([reco, gen], np.eye(2))
    with pytest.raises(NotImplementedError, match="dense"):
        TensorWriter(sparse=True).add_beta_variations(h, "sig", "reco", "gen")
    w = TensorWriter()
    w.add_channel([gen], "gen", masked=True)
    w.add_channel([reco], "reco")
    w.add_process(_Weighted([1., 2.]), "sig", "gen")
    with pytest.raises(RuntimeError, match="unmasked source"):
        w.add_beta_variations(h, "sig", "gen", "reco")
    with pytest.raises(RuntimeError, match="masked destination"):
        w.add_beta_variations(h, "sig", "reco", "reco")
    with pytest.raises(RuntimeError, match="destination bins"):
        w.add_beta_variations(_Response([reco, gen], [[1., 1., 1., 1.]]), "sig", "reco", "gen")
    with pytest.raises(RuntimeError, match="NaN or Inf"):
        w.add_beta_variations(_Response([reco, gen], [[1., 0.], [0., np.inf]]), "sig", "reco", "gen")
