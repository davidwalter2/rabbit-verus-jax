"""Observed-bin covariance and fully correlated, absorbed nuisance shifts."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import _verified_kernels as vk
from .writer_sparse import support, take


def precision(writer, channels, data_var):
    """Return the precision for observed bins in serialized channel order.

    Accumulate shifts across processes *before* forming outer products.
    Work on a copy, so repeated writes never reapply a systematic. Bound
    transient device buffers independently of the number of observed bins.
    """
    mc = writer.add_bin_by_bin_stat_to_data_cov
    names = sorted(writer.systscovariance)
    if writer.data_covariance is None and not (names or mc):
        return None
    n = len(data_var)
    if not n:
        raise ValueError("Data covariance requires observed bins")
    if writer.data_covariance is None:
        cov = np.diag(data_var).astype(np.float64, copy=False)
    else:
        cov = np.array(writer.data_covariance, dtype=np.float64, copy=True)
    if cov.shape != (n, n) or not np.isfinite(cov).all():
        raise ValueError(f"Expected a finite data covariance of shape {(n, n)}")
    # Test symmetry on the correlation scale. A nearly independent pair
    # can accumulate roundoff larger than its tiny off-diagonal entry.
    if np.any(cov.diagonal() < 0):
        raise ValueError("Data covariance has a negative diagonal")
    sigma = np.sqrt(cov.diagonal())
    for i in range(0, n, 1024):
        a = slice(i, i + 1024)
        for j in range(0, i + 1, 1024):
            b = slice(j, j + 1024)
            delta = cov[a, b] - cov[b, a].T
            if np.any(np.abs(delta) > 1.e-10 * sigma[a, None] * sigma[None, b]):
                raise ValueError("Data covariance must be symmetric")
            cov[a, b] -= 0.5 * delta
            if i != j:
                cov[b, a] = cov[a, b].T

    spans = []
    i = 0
    for key, info in channels:
        if not info["masked"]:
            j = i + writer.nbinschan[key]
            spans.append((key, slice(i, j)))
            if mc:
                diag = np.arange(i, j)
                for variance in writer.dict_sumw2[key].values():
                    layout, values = support(variance)
                    idx = diag if layout is None else diag[layout[0]]
                    cov[idx, idx] += values
            i = j

    width = max(1, min(128, (32 << 20) // (n * 8)))
    for start in range(0, len(names), width):
        chunk = names[start:start + width]
        shifts = np.zeros((n, len(chunk)), dtype=np.float64)
        for key, rows in spans:
            for proc, process in writer.dict_logkavg[key].items():
                nominal = writer.dict_norm[key][proc]
                for col, name in enumerate(chunk):
                    if name not in process:
                        continue
                    # Match book_logk on each process before summing. This
                    # also drops a negative yield clipped to zero at booking.
                    layout, values = support(process[name])
                    if layout is None:
                        shifts[rows, col] += np.where(nominal != 0., values, 0.)
                    else:
                        bins = layout[0]
                        idx = bins.astype(np.int64) + rows.start
                        shifts[idx, col] += np.where(take(nominal, bins) != 0., values, 0.)
        for i in range(0, n, 1024):
            left = slice(i, i + 1024)
            for j in range(0, i + 1, 1024):
                right = slice(j, j + 1024)
                cov[left, right] = vk.writer_covariance_update(
                    jnp.asarray(cov[left, right]), jnp.asarray(shifts[left]),
                    jnp.asarray(shifts[right]),
                )
                if i != j:
                    cov[right, left] = cov[left, right].T

    try:
        factor = cho_factor(cov, lower=True)
        inv = cho_solve(factor, np.eye(n, dtype=np.float64))
    except np.linalg.LinAlgError as exc:
        raise ValueError("Data covariance must be positive definite") from exc
    result = inv.astype(writer.dtype, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite inverse data covariance")
    return result
