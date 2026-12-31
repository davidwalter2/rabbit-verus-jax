"""Leave-one-out protection tests against direct, per-replica calculations."""

import numpy as np
import pytest

from rabbit_jax.loo_protection import protection_masks


@pytest.mark.parametrize("k", [2, 3, 8, 11])
@pytest.mark.parametrize("mode", ["normal", "log_normal"])
@pytest.mark.parametrize("asymmetric", [False, True])
def test_protections_match_explicit_replicas(k, mode, asymmetric):
    rng = np.random.default_rng(45)
    nf = rng.uniform(1, 10, (k, 7, 3))
    nf[1:, 0, 0] = 0  # Only the replica omitting the first fold is empty.
    norm = nf.sum(axis=0)
    sumw = norm.copy()
    sumw2 = norm**2 / 100.0
    sumw2[-2:, 1] = norm[-2:, 1] ** 2  # low total kstat
    sumw2[3, 0] = 0.0
    vf = np.broadcast_to(sumw2 / k, nf.shape).copy()
    vf[:, -1, 1] = 0  # template without fold variance stays in the fit
    additive = mode == "normal"
    frac = (k - 1) / k
    lk = rng.normal(size=(*norm.shape, *((2, 4) if asymmetric else (4,))))
    ref = lk * frac if additive else lk
    scale = np.abs(norm) * frac if additive else np.ones_like(norm)
    delta = rng.normal(size=(k, *lk.shape)) * (0.04 / np.sqrt(k - 1))
    lf = ref + delta * scale.reshape((*norm.shape, *((1,) * (lk.ndim - 2))))
    lf[:, 0, 0] = ref[0, 0]
    lf[-1, 0, 0] += 1000
    lf[:, -2, 1] += 1000  # opt-out takes precedence over noisy logk
    orig_nf, orig_vf = nf.copy(), vf.copy()
    orig_lk, orig_lf = lk.copy(), lf.copy()
    lk.setflags(write=False)
    lf.setflags(write=False)

    low, noisy = protection_masks(
        norm, sumw, sumw2, nf, vf, lk, lf, min_kstat=3, max_dev=0.11,
        systematic_type=mode, chunk_bins=2,
    )
    expected_low = np.zeros_like(norm, dtype=bool)
    expected_low[-2, 1] = True
    expected_dev = np.zeros_like(norm)
    for r in range(k):
        other = np.delete(orig_nf, k - 1 - r, axis=0).sum(axis=0)
        d = lf[r] - ref
        if asymmetric:
            d = np.abs(d[:, :, 0]) + np.abs(d[:, :, 1])
        dev = np.linalg.norm(d, axis=-1) / scale
        if not additive:
            dev[other == 0] = 0
        expected_dev = np.maximum(expected_dev, dev)
    np.testing.assert_array_equal(low, expected_low)
    np.testing.assert_array_equal(noisy, (np.sqrt(k - 1) * expected_dev > 0.11) & ~expected_low)
    assert noisy[0, 0] == additive
    np.testing.assert_allclose(nf, np.where(expected_low, norm / k, orig_nf), rtol=1e-15)
    np.testing.assert_array_equal(vf, np.where(expected_low, 0, orig_vf))
    np.testing.assert_array_equal(lk, orig_lk)
    np.testing.assert_array_equal(lf, orig_lf)


@pytest.mark.parametrize("k", [3, 9])
def test_dominant_fold_does_not_hide_small_replicas(k):
    nf = np.zeros((k, 1, 2))
    nf[0] = 1e20
    nf[-1, 0, 0] = 1.0
    norm = nf.sum(axis=0)
    lk = np.zeros((1, 2, 1))
    lf = np.zeros((k, 1, 2, 1))
    lf[-1] = 2.0
    _, shared = protection_masks(
        norm, norm, norm, nf, nf.copy(), lk, lf, min_kstat=0, max_dev=0.1,
        systematic_type="log_normal", chunk_bins=1,
    )
    np.testing.assert_array_equal(shared, [[True, False]])
    np.testing.assert_array_equal(lf[-1], 2.0)


def test_no_split_logk_and_disabled_protections():
    nf = np.array([[[1.0]], [[7.0]]])
    vf = np.ones_like(nf)
    norm = nf.sum(axis=0)
    for minimum in (0, 2):
        low, shared = protection_masks(
            norm, norm, norm**2, nf, vf, None, None,
            min_kstat=minimum, max_dev=1, systematic_type="normal", chunk_bins=1,
        )
        assert not shared.any()
        assert low[0, 0] == (minimum > 0)
        np.testing.assert_array_equal(nf[:, 0, 0], [4, 4] if minimum else [1, 7])
        np.testing.assert_array_equal(vf, float(not minimum))


def test_bad_layout_precedes_mutation():
    nf = np.array([[[1.0]], [[7.0]]])
    vf = np.ones_like(nf)
    norm = nf.sum(axis=0)
    with pytest.raises(ValueError, match="logk"):
        protection_masks(
            norm, norm, norm**2, nf, vf, np.ones((1, 1, 2)), np.ones((2, 1, 1, 1)),
            min_kstat=2, max_dev=1, systematic_type="normal", chunk_bins=1,
        )
    np.testing.assert_array_equal(nf[:, 0, 0], [1, 7])


def test_parallel_protection_reduces_only_retained_peaks(monkeypatch):
    k, n = 4, 2051
    norm = np.full((n, 2), 80.)
    sumw2 = np.full_like(norm, 80.)
    sumw2[19, 0] = 80.**2
    lk = np.zeros((n, 2, 256))
    lf = np.zeros((k, *lk.shape))
    lf[0, 19, 0, 0] = 777.
    lf[1, -1, 1, 2] = 0.5
    lf.setflags(write=False)
    outputs = []
    for threads in (1, 3):
        monkeypatch.setenv("RABBIT_PREPROCESS_THREADS", str(threads))
        nf = np.broadcast_to(norm / k, (k, *norm.shape)).copy()
        vf = np.broadcast_to(sumw2 / k, nf.shape).copy()
        diagnostics = {}
        low, shared = protection_masks(
            norm, norm, sumw2, nf, vf, lk, lf, min_kstat=3., max_dev=0.1,
            systematic_type="log_normal", chunk_bins=128, diagnostics=diagnostics,
        )
        assert low[19, 0] and shared[-1, 1] and not shared[19, 0]
        np.testing.assert_allclose(diagnostics["maximum"], 0.5 * np.sqrt(k - 1))
        outputs.append((nf, vf, low, shared))
    for a, b in zip(*outputs):
        np.testing.assert_array_equal(a, b)
