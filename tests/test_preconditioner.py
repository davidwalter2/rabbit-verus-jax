"""Host factorization and block-selection tests adapted from Rabbit."""

import numpy as np
import pytest

from rabbit.preconditioner import (
    Preconditioner,
    auto_blocks,
    select_index_blocks,
)


def _spd(n, seed=0, cond=1e6):
    """A symmetric positive definite matrix with a controlled condition number."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eig = np.geomspace(1.0, cond, n)
    return q @ np.diag(eig) @ q.T


# -- unit tests: the algebra ---------------------------------------------


def test_identity_is_exact_noop():
    theta = np.arange(5, dtype=float)
    pc = Preconditioner.identity(theta)
    assert not pc.enabled
    y = pc.from_physical(theta)
    np.testing.assert_allclose(y, np.zeros(5))
    np.testing.assert_allclose(pc.to_physical(y), theta)
    g = np.array([1.0, -2.0, 3.0, 0.5, 0.0])
    np.testing.assert_allclose(pc.grad_to_internal(g), g)
    h = _spd(5)
    np.testing.assert_allclose(pc.hess_to_internal(h), h)


def test_round_trip():
    n = 8
    theta_ref = np.linspace(-1, 1, n)
    h = _spd(n, seed=1)
    idx = np.arange(2, 7)
    pc = Preconditioner.from_hessian(h, theta_ref, idx)
    assert pc.enabled and pc.nblock == idx.size

    rng = np.random.default_rng(3)
    y = rng.normal(size=n)
    np.testing.assert_allclose(pc.from_physical(pc.to_physical(y)), y, atol=1e-10)

    theta = theta_ref + rng.normal(size=n)
    np.testing.assert_allclose(
        pc.to_physical(pc.from_physical(theta)), theta, atol=1e-10
    )


def test_whitens_the_reference_hessian_on_the_block():
    """T^T H T must be the identity on the block -- that is the whole point."""
    n = 10
    h = _spd(n, seed=2, cond=1e8)
    idx = np.arange(n)
    pc = Preconditioner.from_hessian(h, np.zeros(n), idx, ridge=0.0)
    hy = pc.hess_to_internal(h)
    np.testing.assert_allclose(hy, np.eye(n), atol=1e-6)
    # and the conditioning is genuinely improved
    assert np.linalg.cond(hy) < 1e3 < np.linalg.cond(h)


def test_partial_block_leaves_the_rest_untouched():
    """Parameters outside the block pass through, including their Hessian block."""
    n = 6
    h = _spd(n, seed=4)
    idx = np.array([0, 1, 2])
    pc = Preconditioner.from_hessian(h, np.zeros(n), idx, ridge=0.0)
    hy = pc.hess_to_internal(h)
    # block-block whitened
    np.testing.assert_allclose(hy[np.ix_(idx, idx)], np.eye(idx.size), atol=1e-8)
    # outside-outside untouched
    rest = np.array([3, 4, 5])
    np.testing.assert_allclose(
        hy[np.ix_(rest, rest)], h[np.ix_(rest, rest)], atol=1e-12
    )
    # off-diagonal coupling is transformed one-sided, and stays symmetric
    np.testing.assert_allclose(hy, hy.T, atol=1e-8)


def test_gradient_follows_the_chain_rule():
    """grad_y == T^T grad_theta, checked against finite differences."""
    n = 6
    a = _spd(n, seed=5)
    b = np.linspace(-0.5, 0.5, n)
    theta_ref = np.zeros(n)
    pc = Preconditioner.from_hessian(a, theta_ref, np.arange(n), ridge=0.0)

    def loss_theta(theta):
        return 0.5 * theta @ a @ theta + b @ theta

    def loss_y(y):
        return loss_theta(pc.to_physical(y))

    rng = np.random.default_rng(6)
    y0 = rng.normal(size=n) * 0.1
    grad_theta = a @ pc.to_physical(y0) + b
    analytic = pc.grad_to_internal(grad_theta)

    numeric = np.empty(n)
    eps = 1e-6
    for i in range(n):
        yp, ym = y0.copy(), y0.copy()
        yp[i] += eps
        ym[i] -= eps
        numeric[i] = (loss_y(yp) - loss_y(ym)) / (2 * eps)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)


def test_hessp_matches_the_dense_transform():
    """hessp_to_internal must agree with hess_to_internal @ p."""
    n = 7
    a = _spd(n, seed=7)
    pc = Preconditioner.from_hessian(a, np.zeros(n), np.arange(1, 6), ridge=0.0)
    hy = pc.hess_to_internal(a)
    rng = np.random.default_rng(8)
    p = rng.normal(size=n)
    got = pc.hessp_to_internal(p, lambda v: a @ v)
    np.testing.assert_allclose(got, hy @ p, atol=1e-8)


def test_explicit_inverse_and_triangular_fallback_agree():
    """The cached-inverse fast path must match the triangular-solve fallback.

    Both branches are live (the fallback triggers if the inverse cannot be
    formed), so they have to give the same answer.
    """
    n = 9
    h = _spd(n, seed=11, cond=1e8)
    idx = np.arange(1, 8)
    fast = Preconditioner.from_hessian(h, np.zeros(n), idx, ridge=0.0)
    slow = Preconditioner.from_hessian(h, np.zeros(n), idx, ridge=0.0)
    assert fast.blocks[0].linv is not None
    slow.blocks[0].linv = None  # force the triangular-solve path

    rng = np.random.default_rng(12)
    v = rng.normal(size=n)
    np.testing.assert_allclose(fast.to_physical(v), slow.to_physical(v), atol=1e-10)
    np.testing.assert_allclose(
        fast.grad_to_internal(v), slow.grad_to_internal(v), atol=1e-10
    )
    np.testing.assert_allclose(
        fast.hess_to_internal(h), slow.hess_to_internal(h), atol=1e-8
    )
    np.testing.assert_allclose(
        fast.hessp_to_internal(v, lambda x: h @ x),
        slow.hessp_to_internal(v, lambda x: h @ x),
        atol=1e-8,
    )
    # the constraint Jacobian (trust-constr + --constraints): J T on both
    # paths, against the dense T built column by column from _apply_T
    jac = rng.normal(size=(3, n))
    T = np.stack([fast._apply_T(e) for e in np.eye(n)], axis=1)
    ref = jac @ T
    tol = 1e-10 * np.abs(ref).max()
    np.testing.assert_allclose(fast.jac_to_internal(jac), ref, rtol=0, atol=tol)
    np.testing.assert_allclose(slow.jac_to_internal(jac), ref, rtol=0, atol=tol)


def test_singular_block_falls_back_to_identity():
    """A preconditioner must never break a fit."""
    n = 5
    h = np.zeros((n, n))  # completely degenerate
    pc = Preconditioner.from_hessian(h, np.zeros(n), np.arange(n))
    assert not pc.enabled


def test_mildly_indefinite_block_is_ridged_from_its_spectrum():
    """A block needing a ridge between the old ladder's rungs must still work.

    The escalation used to go 1e-8 -> 1e-6 -> 1e-4 -> 1e-2, so a block whose
    smallest eigenvalue sat at a few percent of max|diag| was skipped: 1e-4 was
    too small and 1e-2 was tried only after. Two such blocks were dropped from a
    real fit that way. The ridge is now computed from lam_min instead.
    """
    n = 40
    h = _spd(n, seed=41, cond=1e3)
    w, V = np.linalg.eigh(h)
    # push a few eigenvalues to ~-3% of the largest diagonal entry
    target = -0.03 * np.max(np.diag(h))
    w[:5] = target
    h = V @ np.diag(w) @ V.T
    h = 0.5 * (h + h.T)
    assert np.linalg.eigvalsh(h).min() < 0, "test matrix must be indefinite"

    pc = Preconditioner.from_hessian(h, np.zeros(n), [("mild", np.arange(n))])
    assert pc.enabled, "a mildly indefinite block must not be skipped"
    assert pc.nblock == n


def test_rank_deficient_block_is_ridged_into_shape():
    n = 5
    h = _spd(n, seed=9)
    h[:, -1] = h[:, 0]  # exact linear dependence
    h[-1, :] = h[0, :]
    pc = Preconditioner.from_hessian(h, np.zeros(n), np.arange(n), ridge=1e-8)
    assert pc.enabled


def test_empty_block_falls_back_to_identity():
    pc = Preconditioner.from_hessian(_spd(4), np.zeros(4), np.array([], dtype=int))
    assert not pc.enabled


# -- unit tests: scope selection ----------------------------------------


def test_default_scope_is_one_block_of_unconstrained_parameters():
    parms = np.array(["poi", "a", "b", "c"])
    cw = np.array([0.0, 1.0, 0.0, 1.0])
    frozen = np.zeros(4, dtype=bool)
    blocks = select_index_blocks(parms, cw, frozen)
    assert len(blocks) == 1
    np.testing.assert_array_equal(blocks[0][1], [0, 2])


def test_frozen_parameters_are_always_excluded():
    parms = np.array(["poi", "a", "b", "c"])
    cw = np.zeros(4)
    frozen = np.array([False, True, False, False])
    blocks = select_index_blocks(parms, cw, frozen)
    np.testing.assert_array_equal(blocks[0][1], [0, 2, 3])


def test_selection_by_regex_and_by_group():
    parms = np.array(["poi", "eff_a", "eff_b", "other"])
    cw = np.ones(4)
    frozen = np.zeros(4, dtype=bool)

    def match_fn(exprs, names):
        import re

        return [n for n in names if any(re.fullmatch(e, n) for e in exprs)]

    blocks = select_index_blocks(
        parms, cw, frozen, expressions=["eff_.*"], match_fn=match_fn
    )
    np.testing.assert_array_equal(blocks[0][1], [1, 2])

    blocks = select_index_blocks(
        parms,
        cw,
        frozen,
        expressions=["mygroup"],
        match_fn=match_fn,
        groups=["mygroup"],
        group_idxs=[[3]],
    )
    np.testing.assert_array_equal(blocks[0][1], [3])

    # one block per expression -> block-diagonal transform
    blocks = select_index_blocks(
        parms, cw, frozen, expressions=["eff_.*", "other"], match_fn=match_fn
    )
    assert [b[0] for b in blocks] == ["eff_.*", "other"]
    np.testing.assert_array_equal(blocks[0][1], [1, 2])
    np.testing.assert_array_equal(blocks[1][1], [3])

# -- several blocks ------------------------------------------------------


def test_two_blocks_are_factorised_independently():
    """Block-diagonal transform: each block whitened, no cross-block mixing."""
    n = 12
    h = np.zeros((n, n))
    h[:6, :6] = _spd(6, seed=21, cond=1e6)
    h[6:, 6:] = _spd(6, seed=22, cond=1e4)
    a, b = np.arange(0, 6), np.arange(6, 12)
    pc = Preconditioner.from_hessian(h, np.zeros(n), [("a", a), ("b", b)], ridge=0.0)
    assert pc.enabled and pc.n_blocks == 2 and pc.nblock == 12
    hy = pc.hess_to_internal(h)
    np.testing.assert_allclose(hy[np.ix_(a, a)], np.eye(6), atol=1e-8)
    np.testing.assert_allclose(hy[np.ix_(b, b)], np.eye(6), atol=1e-8)


def test_a_singular_block_does_not_disable_the_others():
    """The reason for blocks: a union can be unusable while its parts are fine."""
    n = 10
    h = np.zeros((n, n))
    h[:5, :5] = _spd(5, seed=23)
    # second block is entirely degenerate
    good, bad = np.arange(0, 5), np.arange(5, 10)
    pc = Preconditioner.from_hessian(h, np.zeros(n), [("good", good), ("bad", bad)])
    assert pc.enabled, "the usable block must survive"
    assert pc.n_blocks == 1 and pc.nblock == 5
    np.testing.assert_array_equal(pc.blocks[0].idx, good)


def test_all_blocks_unusable_falls_back_to_identity():
    n = 6
    pc = Preconditioner.from_hessian(
        np.zeros((n, n)), np.zeros(n), [("x", np.arange(3)), ("y", np.arange(3, 6))]
    )
    assert not pc.enabled


def test_block_diagonal_transform_is_still_a_reparameterisation():
    """Round trip must hold with several blocks."""
    n = 14
    h = np.zeros((n, n))
    h[:7, :7] = _spd(7, seed=24)
    h[7:, 7:] = _spd(7, seed=25)
    pc = Preconditioner.from_hessian(
        h, np.linspace(-1, 1, n), [("a", np.arange(7)), ("b", np.arange(7, 14))]
    )
    rng = np.random.default_rng(26)
    y = rng.normal(size=n)
    np.testing.assert_allclose(pc.from_physical(pc.to_physical(y)), y, atol=1e-9)


# -- automatic block discovery -------------------------------------------


def _block_diag_hessian(sizes, seed=0, cond=1e5, coupling=0.0):
    """Block-diagonal SPD matrix, optionally with weak inter-block coupling."""
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    H = np.zeros((n, n))
    at = 0
    for i, m in enumerate(sizes):
        H[at : at + m, at : at + m] = _spd(m, seed=seed + i, cond=cond)
        at += m
    if coupling:
        # small symmetric off-block perturbation, kept well below the diagonal
        P = rng.normal(size=(n, n)) * coupling * np.mean(np.diag(H))
        P = 0.5 * (P + P.T)
        mask = np.ones((n, n), dtype=bool)
        at = 0
        for m in sizes:
            mask[at : at + m, at : at + m] = False
            at += m
        H = H + P * mask
    return H


def test_auto_blocks_recovers_a_known_block_structure():
    """The point of the feature: find the clusters without being told them."""
    sizes = [6, 6, 6, 6, 6]
    H = _block_diag_hessian(sizes, seed=31, coupling=0.0)
    blocks = auto_blocks(H, np.arange(sum(sizes)), threshold=0.1)
    assert len(blocks) == len(sizes)
    found = sorted(sorted(idx.tolist()) for _, idx in blocks)
    expect = []
    at = 0
    for m in sizes:
        expect.append(list(range(at, at + m)))
        at += m
    assert found == sorted(expect)


def test_auto_blocks_ignores_weak_coupling_but_merges_strong():
    sizes = [5, 5]
    H = _block_diag_hessian(sizes, seed=32, coupling=1e-4)
    assert len(auto_blocks(H, np.arange(10), threshold=0.1)) == 2
    # a strong link between the two groups must merge them
    H2 = H.copy()
    scale = np.sqrt(H2[0, 0] * H2[5, 5])
    H2[0, 5] = H2[5, 0] = 0.8 * scale
    assert len(auto_blocks(H2, np.arange(10), threshold=0.1)) == 1


def test_auto_blocks_percolates_at_a_low_threshold():
    """Documented failure mode: below the percolation point it is one block."""
    H = _block_diag_hessian([5, 5, 5], seed=33, coupling=1e-3)
    assert len(auto_blocks(H, np.arange(15), threshold=1e-9)) == 1


def test_auto_blocks_isolates_parameters_with_no_curvature():
    """A zero-diagonal parameter cannot be normalised; it must not poison a block."""
    H = _block_diag_hessian([4, 4], seed=34)
    H[3, :] = 0.0
    H[:, 3] = 0.0
    blocks = auto_blocks(H, np.arange(8), threshold=0.1)
    singleton = [idx for _, idx in blocks if idx.tolist() == [3]]
    assert singleton, f"expected index 3 alone, got {[i.tolist() for _, i in blocks]}"


def test_auto_blocks_on_empty_scope():
    assert auto_blocks(_spd(4), np.array([], dtype=int)) == []
