"""Sparse scan parity, adjoints, higher derivatives and bounded scratch."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit_jax import hybrid_logk as hl


@pytest.mark.parametrize("k", [1, 3, 8])
def test_sparse_windows(k, monkeypatch):
    rng = np.random.default_rng(273)
    n, p, m = 17, 5, 13
    y = rng.normal(size=(k, n, p, m))
    y[rng.random(y.shape) > 0.08] = 0
    y[:, :, 1, :] = 0
    y[:, :, 2, 0] = 1.
    y[:, :, -1, :] = 0
    y[-1, -1, -1, -1] = -3.
    monkeypatch.setattr(hl, "_STREAM_NNZ", 1)
    monkeypatch.setattr(hl, "_WINDOW_NNZ", 11)
    arrays, spec, _ = hl.build_hybrid_logk_from_host(
        y, n_folds=k, nbins=n, nproc=p, k_dim=m, force=True)
    assert spec.sparse_windows and spec.dense_proc_ids
    assert all(i != 1 for i, _, _ in spec.sparse_windows)
    assert sum(b-a for _,a,b in spec.sparse_windows) == spec.s_nnz
    assert spec.hybrid_bytes == sum(a.nbytes for a in jax.tree.leaves(arrays))
    X = y.reshape(-1, m)
    x, d = (jnp.asarray(rng.normal(size=m)) for _ in range(2))
    v = jnp.asarray(rng.normal(size=X.shape[0]))
    def f(arg):
        return hl.hybrid_logk_matvec(arrays, spec, arg).ravel()
    def loss(arg):
        return jnp.sum(jnp.sin(f(arg)))
    def hvp(arg, tangent):
        return jax.jvp(jax.grad(loss), (arg,), (tangent,))[1]
    def fail(*args, **kwargs):
        raise AssertionError("allocated explicit COO via BCSR")
    monkeypatch.setattr(hl.jsparse, "BCSR", fail)
    np.testing.assert_allclose(jax.jit(f)(x), X @ x, atol=1e-12)
    np.testing.assert_allclose(jax.vjp(f, x)[1](v)[0], X.T @ v, atol=1e-12)
    np.testing.assert_allclose(hl.hybrid_logk_rmatvec(arrays, spec, v), X.T @ v, atol=1e-12)
    got = jax.jit(jax.vmap(hvp, in_axes=(None, 0)))(x, jnp.stack((x, d)))
    want = (-X.T @ (np.sin(X @ x)[:, None] * (X @ np.stack((x,d), axis=1)))).T
    np.testing.assert_allclose(got, want, atol=2e-12, rtol=2e-12)


def test_large_residual_temporary_storage(monkeypatch):
    # Two million sparse values and 64 windows, no dense card allocation.
    n, m = 1 << 15, 512
    nnz = n * 64
    monkeypatch.setattr(hl, "_STREAM_NNZ", 1)
    monkeypatch.setattr(hl, "_WINDOW_NNZ", 1 << 15)
    ptr = np.arange(n + 1, dtype=np.int32) * 64
    spec = hl.HybridLogkSpec(n, 1, n, 1, m, (), True, nnz, 0, 0, hl._sparse_windows(ptr, 1, n))
    arrays = ((), (), jnp.ones(nnz), jnp.arange(nnz, dtype=jnp.int32) % m,
              jnp.asarray(ptr), jnp.arange(nnz, dtype=jnp.int32) // 64)
    def loss(x, a):
        return jnp.sum(jnp.sin(hl.hybrid_logk_matvec(a, spec, x)))
    x = jnp.zeros(m)
    executable = jax.jit(jax.grad(loss)).lower(x, arrays).compile()
    np.testing.assert_allclose(executable(x, arrays), np.full(m, nnz // m))
    stats = executable.memory_analysis()
    if stats is not None:
        print("sparse temporary bytes", stats.temp_size_in_bytes)
        assert stats.temp_size_in_bytes < nnz * 8
