"""Book external quadratic likelihoods and continuous-M moments.

Use the same ordered parameter axes and optional scalar conventions as
rabbit.external_likelihood. A sparse Hessian never passes through a dense
histogram or a solve. A declared mean needs only one matrix-vector product.
"""
from __future__ import annotations

import h5py
import numpy as np
from scipy import sparse

from . import _verified_kernels as vk


def is_sparse_hist(h):
    """Keep WUMS optional for cards constructed with arrays or hist.Hist."""
    if not hasattr(h, "_flat_indices"):
        return False
    from wums.sparse_hist import SparseHist
    return isinstance(h, SparseHist)


def _check_names(values):
    names = [v.decode() if isinstance(v, bytes) else str(v) for v in values]
    if not names or any(not n or "\0" in n for n in names) or len(set(names)) != len(names):
        raise ValueError("External parameter names must be unique and nonempty")
    return np.asarray(names)


def _finite(values, field):
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite {field} in external likelihood term")
    return values


def _histogram(h, key, dtype, expected=None):
    import hist

    dim = 2 if key == "hess" else 1
    if not hasattr(h, "axes") or len(h.axes) != dim:
        raise ValueError(f"{key} must be a {dim}D histogram with parameter axes")
    names = expected
    for axis in h.axes:
        if not isinstance(axis, hist.axis.StrCategory):
            raise TypeError("External term axes must be hist.axis.StrCategory")
        labels = _check_names(axis)
        if names is not None and not np.array_equal(labels, names):
            raise ValueError(f"{key} must use the same parameter list in the same order")
        names = labels

    n = len(names)
    if is_sparse_hist(h):
        if dim != 2:
            raise TypeError(f"{key} must be dense. Only hess may be a SparseHist")
        # StrCategory has no underflow. The flat index includes overflow
        # when enabled. Discard stored zeros there, never a nonzero value.
        rows, cols = np.divmod(np.asarray(h._flat_indices, np.int64), h.axes[1].extent)
        values = _finite(np.asarray(h._values, dtype=dtype), key)
        valid = (rows >= 0) & (rows < n) & (cols < n)
        if np.any(values[~valid]):
            raise ValueError(f"{key} has nonzero values in flow bins")
        matrix = sparse.coo_array(
            (values[valid], (rows[valid], cols[valid])), shape=(n, n)
        ).tocsr()
        matrix.sort_indices()
        return names, matrix

    full = np.asarray(h.values(flow=True))
    regular = full[(slice(n),) * dim]
    if np.count_nonzero(full) != np.count_nonzero(regular):
        raise ValueError(f"{key} has nonzero values in flow bins")
    if regular.shape != (n,) * dim:
        raise ValueError(f"{key} shape does not match parameter axes")
    return names, _finite(np.array(regular, dtype=dtype, copy=True), key)


def _name(writer, name):
    name = f"ext{len(writer.external_terms)}" if name is None else name
    if (not isinstance(name, str) or name in ("", ".", "..")
            or "/" in name or "\0" in name):
        raise ValueError("External term name must be a single nonempty HDF5 key")
    if any(t["name"] == name for t in writer.external_terms):
        raise RuntimeError(f"External likelihood term '{name}' already added")
    return name


def book(writer, grad, hess, name, mean, const, lognorm):
    name = _name(writer, name)
    if grad is None and hess is None:
        raise ValueError("add_external_likelihood_term requires at least one of grad or hess")
    if mean is not None and (grad is not None or hess is None):
        raise ValueError("mean= requires hess= and cannot be supplied with grad=")
    params = g = matrix = coo = None
    if grad is not None:
        params, g = _histogram(grad, "grad", writer.dtype)
    if hess is not None:
        params, matrix = _histogram(hess, "hess", writer.dtype, params)
    if mean is not None:
        if hasattr(mean, "axes"):
            _, mu = _histogram(mean, "mean", writer.dtype, params)
        else:
            mu = _finite(np.asarray(mean, dtype=writer.dtype).ravel(), "mean")
        if len(mu) != len(params):
            raise ValueError("mean length does not match parameters")
        hmu = _finite(matrix @ mu, "H times mean")
        g = -hmu
        if const is None:
            const = float(vk.edm_dot_half(mu, hmu))
    if sparse.issparse(matrix):
        parts = matrix.tocoo(copy=False)
        coo = (parts.row, parts.col, _finite(parts.data, "sparse Hessian"))
        matrix = None
    writer.external_terms.append(dict(
        name=name, params=params, grad_values=g, hess_dense=matrix, hess_sparse=coo,
        const=None if const is None else _finite(float(const), "const"),
        lognorm=None if lognorm is None else _finite(float(lognorm), "lognorm"),
    ))


def moment(writer, M, param_names, variance, name):
    if variance not in writer.MCSTAT_MOMENT_VARIANCES:
        raise ValueError(f"add_mc_stat_moment: variance must be one of {writer.MCSTAT_MOMENT_VARIANCES}")
    name = _name(writer, name)
    if not name.startswith("mcstat"):
        raise ValueError("add_mc_stat_moment: name must start with 'mcstat'")
    params = _check_names(param_names)
    M = _finite(np.asarray(M, dtype=writer.dtype), "M")
    if M.shape != (len(params), len(params)):
        raise ValueError(f"add_mc_stat_moment: M shape {M.shape} incompatible with param_names")
    # The continuous-M correction subtracts the moment quadratic.
    writer.external_terms.append(dict(
        name=name, params=params, grad_values=None, hess_dense=-M,
        hess_sparse=None, const=None, lognorm=None,
    ))
    writer.mcstat_moment_variance[name] = variance


def write(writer, f):
    from .io_and_aux import write_flat_in_chunks, write_sparse

    if not writer.external_terms:
        return
    group = f.create_group("external_terms")
    for term in writer.external_terms:
        name = term["name"]
        tg = group.create_group(name)
        if name in writer.mcstat_moment_variance:
            tg.attrs["mcstat_variance"] = writer.mcstat_moment_variance[name]
        params = term["params"]
        tg.create_dataset("params", data=np.asarray(params, dtype=object),
                          dtype=h5py.string_dtype(), compression="gzip")
        for key in ("const", "lognorm"):
            if term[key] is not None:
                tg.create_dataset(key, data=term[key])
        for key in ("grad_values", "hess_dense"):
            if term[key] is not None:
                write_flat_in_chunks(term[key], tg, key, maxChunkBytes=writer.chunkSize)
        if term["hess_sparse"] is not None:
            rows, cols, vals = term["hess_sparse"]
            indices = np.column_stack((rows, cols)).astype(writer.idxdtype, copy=False)
            write_sparse(indices, vals, (len(params), len(params)), tg,
                         "hess_sparse", maxChunkBytes=writer.chunkSize)
