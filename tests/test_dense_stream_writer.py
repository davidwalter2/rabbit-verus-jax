"""Exercise the dense card writer with tiles smaller than a channel."""
import h5py
import numpy as np
import pytest

from rabbit.tensorwriter import TensorWriter
from rabbit_jax import loo_writer
from rabbit_jax.io_and_aux import SimpleAxis, read_h5_array
from tests.test_loo_writer import Sample


def example(kind, dtype, asymmetric):
    w = TensorWriter(dtype=dtype, systematic_type=kind, chunkSize=151)
    f = SimpleAxis(name="split", size=3)
    for i, name in enumerate(("mask", "second", "first")):
        n = [5, 7, 9][i]
        x = SimpleAxis(name="bin", size=n)
        w.add_channel([x], name, masked=i == 0)
        y = np.arange(1., n + 1.)
        if i:
            w.add_data(y + 2, name)
        if i != 2:
            w.add_process(y, "b", name, variances=2*y)
            w.add_norm_systematic("size", "b", name, 1.05)
        raw = y[:, None] * np.array([1., 3., 2.])
        raw[2] = 0.
        w.add_process(Sample([x, f], raw), "z", name, fold_axis=-1, signal=True)
        amplitude = np.array([1.02, .95, 1.1])
        pair = [Sample([x, f], v) for v in (raw*amplitude, raw/amplitude)]
        w.add_systematic(pair, "response", "z", name, fold_axis=-1,
                         symmetrize=None if asymmetric else "average")
        w.add_systematic(y * 6.1, "shared", "z", name)
    return w


def reference(w):
    """Build the arrays independently, including the fold overrides."""
    names, processes = ("second", "first", "mask"), ("z", "b")
    systs = w.get_systs()
    nc = 1 if w.symmetric_tensor else 2
    norm = np.zeros((21, 2), w.dtype)
    avg = np.zeros((21, 2, nc, len(systs)), w.dtype)
    split = {}
    start = 0
    for channel in names:
        span = slice(start, start + w.nbinschan[channel])
        for proc in w.dict_norm[channel]:
            j = processes.index(proc)
            norm[span, j] = w.dict_norm[channel][proc]
            for i, sym in enumerate(systs):
                avg[span, j, 0, i] = w.dict_logkavg[channel][proc].get(sym, 0.)
                if nc == 2:
                    avg[span, j, 1, i] = w.dict_logkhalfdiff[channel][proc].get(sym, 0.)
            if (channel, proc) in w._folded:
                split[start, span.stop, j] = w._folded[channel, proc].variations
        start = span.stop
    avg[norm == 0.] = 0.
    expected = np.stack([avg]*3)
    if w.systematic_type == "normal":
        expected *= 2./3.
    for (a, b, col), values in split.items():
        for (s, component), data in values.items():
            expected[:, a:b, col, component, systs.index(s)] = data
    if nc == 1:
        avg, expected = avg[:, :, 0], expected[:, :, :, 0]
    return norm, avg, expected


@pytest.mark.parametrize("kind", ["log_normal", "normal"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("asymmetric", [False, True])
def test_tiles(tmp_path, monkeypatch, kind, dtype, asymmetric):
    w = example(kind, dtype, asymmetric)
    norm, avg, folds = reference(w)
    width = avg[0].nbytes
    monkeypatch.setattr(loo_writer, "_DENSE_TILE_BYTES", 3 * width + 1)
    # The writer must not assemble a second, full response before tiling it.
    for name in ("zeros", "empty", "full", "ones"):
        def checked(shape, *args, original=getattr(np, name), **kw):
            if isinstance(shape, (tuple, list)) and len(shape) > 2:
                assert tuple(shape[:2]) not in ((21, 2), (3, 21))
            return original(shape, *args, **kw)
        monkeypatch.setattr(np, name, checked)
    visits = []
    store = loo_writer._store_tile
    def verify(ds, offset, tile):
        assert tile.nbytes <= 3*width
        visits.append((ds.name, offset, tile.nbytes))
        store(ds, offset, tile)
    monkeypatch.setattr(loo_writer, "_store_tile", verify)
    for iteration in range(2):
        path = w.write(tmp_path, f"test_{iteration}")
        with h5py.File(path) as f:
            for key, ref in (("hnorm", norm), ("hsumw", norm),
                             ("hlogk", avg), ("hlogk_folds", folds)):
                np.testing.assert_array_equal(read_h5_array(f[key]), ref)
                assert f[key].chunks == (min(ref.size, w.chunkSize // w.dtype.itemsize),)
                assert f[key].dtype == w.dtype
    assert len(visits) == 2 * (2 + 3 + 3) * 4


def test_zero_systematics(tmp_path):
    w = TensorWriter()
    w.add_dummy_channel()
    with h5py.File(w.write(tmp_path)) as f:
        assert read_h5_array(f["hlogk"]).shape == (1, 1, 0)
        assert "hlogk_folds" not in f
