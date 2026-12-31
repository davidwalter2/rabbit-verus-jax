"""Masked rows must not be packed, counted or copied into a contiguous card."""
import numpy as np
import pytest
from rabbit_jax import _verus_native as native


@pytest.mark.parametrize("kind", ["mixed", "empty", "dense", "sparse"])
@pytest.mark.parametrize("k", [1, 2, 8])
def test_masked_fold_blocks(monkeypatch, kind, k):
    rng = np.random.default_rng(702)
    full = rng.normal(size=(k, 25, 3, 32))
    if kind == "empty":
        full[:] = 0.
    if kind == "mixed":
        full[..., :12] = 0.
    if kind in ("mixed", "sparse"):
        view = full[..., 12:25] if kind == "mixed" else full
        view[rng.random(view.shape) > 0.1] = 0.
    full[:, 22:] = np.nan
    obs = full[:, :22]
    obs.setflags(write=False)
    # Unequal final block, interleaved empty rows and differing column
    # densities across folds must preserve global process-major CSR order.
    with monkeypatch.context() as m:
        m.setattr(native, "_LIB", None)
        expected = native.hybrid_count_and_pack(obs, chunk_rows=22, force=True)
    orig = np.ascontiguousarray

    def limited(x, *args, **kwargs):
        assert x.size <= 7 * 3 * 32
        return orig(x, *args, **kwargs)

    monkeypatch.setattr(np, "ascontiguousarray", limited)
    result = native.hybrid_count_and_pack(obs, chunk_rows=7, force=True)
    assert result[0] == expected[0]
    for a, b in zip(result[1] + result[2] + list(result[3:]), expected[1] + expected[2] + list(expected[3:])):
        np.testing.assert_array_equal(a, b)


def test_parallel_identical_to_serial(monkeypatch):
    rng = np.random.default_rng(22)
    full = rng.normal(size=(4, 270, 4, 1024))
    full[..., 32:] *= rng.random(full[..., 32:].shape) < 0.002
    obs = full[:, :265]
    monkeypatch.setenv("RABBIT_PREPROCESS_THREADS", "1")
    a = native.hybrid_count_and_pack(obs, chunk_rows=75, force=True)
    monkeypatch.setenv("RABBIT_PREPROCESS_THREADS", "3")
    b = native.hybrid_count_and_pack(obs, chunk_rows=87, force=True)
    assert a[0] == b[0]
    for x, y in zip(a[1] + a[2] + list(a[3:]), b[1] + b[2] + list(b[3:])):
        np.testing.assert_array_equal(x, y)
