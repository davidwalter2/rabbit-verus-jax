"""Exact binwise curvature for delete-one, additive and efficiency-bound fits.

Each bin depends on one shift per process in the full sample and, when
split, in each replica. Differentiate this small, coupled system once.
The original likelihood handles profiles, shared cells and the radial
bound. Stream the design matrices into J^T W J without ever unpacking a
card-sized Jacobian. The general HVP handles any remaining model rows.
"""
from __future__ import annotations

import logging

import jax
import jax.numpy as jnp
import numpy as np

from . import _verified_dispatch as vd
from . import _verified_kernels as vk
from . import bin_dgemm as bd
from . import loo
from . import packed_hessian as packing
from . import response_shards as shards
from .direct_hessian import gauss_newton_surrogate

logger = logging.getLogger(__name__)
_MAX_LOCAL_BYTES = 3 << 30
_CHUNK_BYTES = 512 << 20


def _split_action(loss, point, folds, variance):
    """Linearize both mixed derivatives before applying the split covariance."""
    mean = jnp.broadcast_to(jnp.mean(folds, axis=0, keepdims=True), folds.shape)
    total = jnp.sum(variance, axis=0, keepdims=True)

    def cov(u):
        vu = jnp.sum(variance * u, axis=0, keepdims=True)
        return vk.mcstat_split_meat_cov_apply(variance, u, vu, total)

    # Mixed map A: shift perturbations -> fold-score perturbations. Its
    # transpose propagates the covariance back without a second trace.
    _, actual = jax.linearize(lambda p: jax.grad(loss, 1)(p, folds), point)
    _, average = jax.linearize(lambda p: jax.grad(loss, 1)(p, mean), point)
    back = jax.linear_transpose(actual, point)
    back_mean = jax.linear_transpose(average, point)

    def apply(direction):
        a = average(direction)
        delta = 0.5 * cov(actual(direction) - a)
        return back_mean(cov(a) - delta)[0] + back(delta)[0]

    return apply


def _local(fit, mode, split, pm_procs):
    replicas = fit._use_loo and mode in ("observed", "fisher", "split")
    k = fit._n_folds
    p = fit.nproc
    nz = p * (1 + k if split else 1)
    nq = 0 if pm_procs is None else int(pm_procs.size)
    dim = nz + nq

    def build(x, nobs, lognobs, varnobs, x0, beta0, mt):
        _, rate, theta = fit._rnorm_and_theta(x)
        if fit.symmetric_tensor:
            mta = theta
            d1 = d2 = None
        else:
            tangent = jnp.ones_like(theta)
            def hinge(t):
                return vk.rabbit_half_mthetaalpha(t)[fit.nsyst:]
            def first(t):
                return jax.jvp(hinge, (t,), (tangent,))[1]
            d1, d2 = jax.jvp(first, (theta,), (tangent,))
            mta = vk.rabbit_half_mthetaalpha(theta)
        fields = [fit._logk_matvec(mt[1], mta)]
        if split:
            shifts = fit._logk_folds_matvec(mt[3], mta)
            fields.append(shifts.transpose(1, 0, 2).reshape(fit.nbins, -1))
        if nq:
            fields.append(jnp.zeros((fit.nbins, nq), dtype=x.dtype))
        point = jnp.concatenate(fields, axis=1)
        mult = fit.systematic_type == "log_normal"

        def norms(z, raw):
            full = z[:, :p]
            r = rate
            if nq:
                # Local log-rate coordinates are centred at zero. Their
                # sparse design is exact by the parameter model contract.
                mapped = vk.direct_hessian_log_normal_q(r[:, pm_procs], z[:, nz:])
                r = r.at[:, pm_procs].set(mapped)
            norm = mt[0][:fit.nbins]
            if mult:
                y = vk.direct_hessian_log_normal_q(norm, full) * r
            else:
                y = vk.mcstat_fold_yield_normal(norm, r, full, fit._additive_scale[:fit.nbins])
            if not replicas:
                return y, None
            variation = full
            if split:
                variation = z[:, p:nz].reshape(fit.nbins, k, p).transpose(1, 0, 2)
                if not mult:
                    variation = vk.mcstat_loo_rescale(variation, k)
            yf = loo.shifted_replicas(fit, loo.replica_nominals(raw), r, full, variation, split)
            return y, yf

        def local_loss(z):
            values = norms(z, mt[2])
            args = (x, nobs, lognobs, varnobs, x0, beta0, mt)
            if mode == "gn":
                return gauss_newton_surrogate(fit, *args, norm=values[0])
            if mode in ("fisher", "fisher_full"):
                return fit._fisher_surrogate_jax(
                    *args, debiased=replicas, local_norms=values
                )
            return fit._compute_nll_jax(
                *args, use_kfold=replicas, meat=mode == "meat", local_norms=values
            )

        def split_loss(z, raw):
            total = fit._replica_loss_sum(
                x, mt, nobs, lognobs, varnobs, beta0, norms=norms(z, raw)[1]
            )
            return vk.mcstat_loo_combine(0., total, k)

        if mode == "split":
            action = _split_action(split_loss, point, mt[2], mt[4])
            grad = None
        else:
            grad, action = jax.linearize(jax.grad(local_loss), point)
        # Independent bins permit a simultaneous unit tangent in every bin.
        # A loop bounds transient profile storage independently of dim.
        def column(direction):
            return action(jnp.broadcast_to(direction, point.shape))
        weights = jax.lax.map(column, jnp.eye(dim, dtype=x.dtype))

        correction = jnp.zeros_like(theta)
        if d2 is not None and mode in ("ordinary", "observed", "meat"):
            pull = fit._logk_rmatvec(mt[1], grad[:, :p])
            if split:
                gf = grad[:, p:nz].reshape(fit.nbins, k, p).transpose(1, 0, 2)
                pull = pull + fit._logk_folds_rmatvec(mt[3], gf)
            correction = d2 * pull[fit.nsyst:]
        return weights, d1, correction

    return build


def _pointers(indptr, spec, cb, nbins, nproc, nf):
    """Precompute CSR windows on the host in the materializer's row order."""
    start = np.arange(0, nbins, cb, dtype=np.int64)
    if indptr is None or spec is None or not spec.has_sparse:
        return jnp.zeros((len(start), nf, 2, nproc), dtype=jnp.int32)
    base = (np.arange(nproc) * spec.n_rows)[None, :] + (np.arange(nf) * nbins)[:, None]
    lo = indptr[base + start[:, None, None]]
    hi = indptr[base + np.minimum(start + cb, nbins)[:, None, None]]
    return jnp.asarray(np.stack([lo, hi - lo], axis=2), dtype=jnp.int32)

def _factory(fit, mode, split, table, cb):
    n, p = fit.nbins, fit.nproc
    k = fit._n_folds
    ns = fit.nsyst
    nlin = 0 if table is None else len(table[1])
    mesh = fit._response_mesh
    if mesh is not None:
        n = fit._logk_hybrid_spec.local.nbins
        obs, ptr = shards.materializer(fit._logk_hybrid_spec, cb)
        ptr_f = None
        if split:
            fold, ptr_f = shards.materializer(fit._logk_folds_hybrid_spec, cb)
    else:
        obs, ip, spec = bd.make_bin_chunk_materializer(fit, is_folds=False, cb=cb)
        ptr = _pointers(ip, spec, cb, n, p, 1)
        ptr_f = None
        if split:
            fold, ifold, fspec = bd.make_bin_chunk_materializer(fit, is_folds=True, cb=cb)
            ptr_f = _pointers(ifold, fspec, cb, n, p, k)

    def project(weights, d1, correction, l0, lf, pidx, coeff, pointers, pointers_f, prior, plan):
        if mesh is not None:
            l0, lf, pointers, pointers_f = shards.squeeze((l0, lf, pointers, pointers_f))
            weights, pidx, coeff = shards.local_factors(mesh, n, weights, pidx, coeff)

        def materialize(i):
            start = jnp.int32(i * cb)
            count = jnp.minimum(n - start, jnp.int32(cb))
            obs_ptr = pointers[i, 0]
            design = obs(l0, start, count, obs_ptr[0], obs_ptr[1])
            if split:
                def one(j, ps):
                    return fold(lf, start + j * n, count, ps[0], ps[1])
                f = jax.vmap(one)(jnp.arange(k, dtype=jnp.int32), pointers_f[i])
                design = jnp.concatenate([design, f.transpose(1, 0, 2, 3).reshape(
                    cb, k * p, fit._logk_k_dim
                )], axis=1)
            if d1 is not None:
                design = vk.direct_hessian_asym_combine(design[:, :, :ns], design[:, :, ns:], d1)
            if nlin:
                nz = design.shape[1]
                ids = bd.slice_pad_bins(pidx, start, count, cb)
                values = bd.slice_pad_bins(coeff, start, count, cb)
                q = ids.shape[1]
                design = jnp.pad(design, ((0, 0), (0, q), (nlin, 0)))
                design = design.at[
                    jnp.arange(cb)[:, None, None], nz + jnp.arange(q)[None, :, None], ids
                ].add(values)
            bins = jnp.minimum(start + jnp.arange(cb), n - 1)
            w = weights[:, bins, :].transpose(1, 0, 2)
            return design, w

        def step(i, acc):
            design, w = materialize(i)
            # All padded design rows are zero, including the model rows.
            lhs = design.reshape(-1, nlin + ns)
            rhs = (w @ design).reshape(-1, nlin + ns)
            return acc + lhs.T @ rhs

        if plan is not None:
            h = packing.project(plan, materialize, ns + nlin, weights.dtype)
            h = jnp.where(jnp.all(jnp.isfinite(weights)), h, jnp.nan)
        else:
            h = jax.lax.fori_loop(
                0, (n + cb - 1) // cb, step,
                jnp.zeros((ns + nlin, ns + nlin), dtype=weights.dtype)
            )
        if mesh is not None:
            h = jax.lax.psum(h, shards.BINS)
        if mode != "split":
            h = vk.direct_hessian_add_diag_prior(h, prior.at[nlin:].add(correction))
        return h

    wrap = jax.jit if getattr(fit.options, "jitCompile", True) else (lambda fn: fn)
    if mesh is not None:
        project = shards.project_on_mesh(mesh, project)
    return wrap(project), ptr, ptr_f


def _packable(fit, mode):
    # Replica-specific response support can extend beyond the full sample.
    return fit._packing_support is not None and (
        fit.mcStatDebias == "none" or mode in ("gn", "meat", "ordinary", "fisher_full")
    )


def _packing_plan(fit, mode, table, cb):
    if not _packable(fit, mode):
        return None
    if cb not in fit._packing_plans:
        support = packing.with_model(fit._packing_support, table)
        plan = packing.plan(support, cb)
        fit._packing_plans[cb] = plan
        if plan is not None:
            logger.info("Packed %s Hessian, %d blocks, widths %s", fit.hessian_packing,
                        len(plan), [len(b[1]) for b in plan])
        else:
            logger.info("Keeping the original Hessian products (insufficient packing savings).")
    return fit._packing_plans[cb]


def _evaluate(fit, mode, split, table, factors, cb, mt):
    key = (mode, cb)
    if key not in fit._direct_loo_kernels:
        fit._direct_loo_kernels[key] = _factory(fit, mode, split, table, cb)
    project, ptr, ptr_f = fit._direct_loo_kernels[key]
    pidx = coeff = None
    prior = fit.cw[fit.nparams:]
    if table is not None:
        _, _, lin, _, pidx, coeff = table
        prior = jnp.concatenate([fit.cw[lin], prior])
    plan = _packing_plan(fit, mode, table, cb)
    h = project(*factors, mt[1], mt[3] if split else None, pidx, coeff, ptr, ptr_f, prior, plan)
    return h.block_until_ready()


def _add_penalty(fit, x, tau, indices, h):
    """Add only the covered principal block, before inserting the other rows.

    The streamed local loss is differentiated with respect to shift variables,
    so a parameter-only penalty has zero local derivatives. Uncovered model
    rows, including all squared POIs, come from the full HVP and already contain
    the chain rule. The remaining coordinates have only additive offsets.
    """
    if fit._direct_penalty is None:
        selected = np.arange(fit.nparams, fit.npar, dtype=np.int32)
        if indices is not None:
            selected = np.concatenate((indices, selected))
        take = jnp.asarray(selected, dtype=jnp.int32)

        def add(point, log_scale, matrix):
            params = fit._to_physical_x(point)
            scale = jnp.exp(2.0 * log_scale)
            for reg in fit._regularizers:
                block = reg.compute_nll_penalty_hessian(params)
                matrix = matrix + scale * block[jnp.ix_(take, take)]
            return matrix

        fit._direct_penalty = jax.jit(add) if getattr(fit.options, "jitCompile", True) else add
    return fit._direct_penalty(x, tau, h).block_until_ready()


def _finish(fit, x, mode, table, args, h, return_jax):
    mt = args[-1]
    covered = indices = None
    nlin = 0
    if table is not None:
        covered, indices = table[:2]
        nlin = len(indices)
    if mode != "split" and fit._regularizers:
        h = _add_penalty(fit, x, mt[9], indices, h)
    chunk = {
        "gn": fit._jit_hessp_gn_chunk,
        "ordinary": fit._jit_hessp_ordinary_chunk,
        "observed": fit._jit_hessp_chunk,
        "fisher": fit._jit_hessp_fisher_deb_chunk,
        "fisher_full": fit._jit_hessp_fisher_full_chunk,
        "meat": fit._jit_hessp_meat_chunk,
    }.get(mode)
    if mode == "split":
        chunk = fit._build_split_meat_chunk_kernel()

    def model_rows(directions, current, tensors):
        return chunk(current[0], directions, *current[1:], tensors)

    return bd.finalize_bin_dgemm_matrix(
        fit, h[nlin:, nlin:], model_rows, (x, *args[:-1]), mt, extra_factor=4.,
        H_pt=h[:nlin, nlin:], H_pp=h[:nlin, :nlin],
        lin_param_idxs=indices, covered_pm_mask=covered, return_jax=return_jax,
    )


def assemble(fit, x, mode, *, return_jax=False):
    """Return None for cards requiring the general chunked HVP path."""
    # Preserve the existing linearized path for ordinary multiplicative
    # fits and two-replica cards without a parameter-only regularizer.
    if not fit.use_direct_hessian:
        return None
    usual = (fit._response_mesh is not None or mode == "gn" or fit.systematic_type == "normal" or fit._regularizers
             or (fit._use_loo and fit._n_folds > 2))
    if not usual and not _packable(fit, mode):
        return None
    if fit.mcStatDebias == "kfold":
        if not fit._use_loo or fit._norm_folds_j is None:
            return None
        if mode not in ("ordinary", "gn") and not fit._fold_debias_active():
            return None
    elif fit.mcStatDebias != "none" or mode == "split":
        return None
    if (fit.covarianceFit or fit._logk_is_sparse or not fit._has_logk or fit.nbins == 0
            or fit.external_terms or fit.external_terms_non_mcstat
            or fit.regularizer is not None or getattr(fit, "unbinned_terms", ())
            or (not fit._force_bin_dgemm and fit.nsyst < 256)):
        return None
    if fit._regularizers and (
        not fit._regularizers_armed or fit._regularizers_need_observables()
        or not all(callable(getattr(reg, "compute_nll_penalty_hessian", None))
                   for reg in fit._regularizers)
    ):
        return None
    table = fit._get_log_linear_pm_table()
    split = mode in ("observed", "fisher", "split") and fit._logk_folds_j is not None
    dim = fit.nproc * (1 + fit._n_folds if split else 1)
    columns = fit._logk_k_dim
    if table is not None:
        dim += int(table[3].size)
        columns += len(table[1])
    memory = fit.nbins * dim * dim * 8
    if memory > _MAX_LOCAL_BYTES:
        if mode not in fit._direct_loo_over_budget:
            logger.info("Delete-one %s local weights need %d bytes (budget %d), using chunked HVP",
                        mode, memory, _MAX_LOCAL_BYTES)
            fit._direct_loo_over_budget.add(mode)
        return None
    cb = vd.choose_fold_chunk_size_safe(fit.nbins, max(8, dim * columns * 8 * 4),
                                        _CHUNK_BYTES, 2048)
    if fit._response_mesh is not None:
        cb = min(cb, fit._logk_hybrid_spec.local.nbins)
    cb = min(cb, fit._direct_loo_windows.get(mode, cb))
    if not cb:
        return None

    # Build the local curvature once per point. A smaller projection window
    # cannot shrink this allocation. Synchronize to identify its failures.
    args = fit._current_args()
    try:
        if not usual and _packing_plan(fit, mode, table, cb) is None:
            return None
        if mode not in fit._direct_loo_builders:
            build = _local(fit, mode, split, None if table is None else table[3])
            if getattr(fit.options, "jitCompile", True):
                build = jax.jit(build)
            fit._direct_loo_builders[mode] = build
        factors = jax.block_until_ready(fit._direct_loo_builders[mode](x, *args))
    except Exception as exc:
        if not bd._is_oom_error(exc):
            raise
        fit._direct_loo_windows[mode] = 0
        logger.warning("Delete-one %s weight construction ran out of memory, using chunked HVP", mode)
        return None

    while True:
        try:
            h = _evaluate(fit, mode, split, table, factors, cb, args[-1])
            break
        except Exception as exc:
            if not bd._is_oom_error(exc):
                raise
            if cb <= 1:
                fit._direct_loo_windows[mode] = 0
                logger.warning("Delete-one %s exceeded available memory, using chunked HVP", mode)
                return None
            cb = max(1, cb // 2)
            fit._direct_loo_windows[mode] = cb
            logger.info("Retrying delete-one %s with %d bins per chunk", mode, cb)
    del factors
    try:
        return _finish(fit, x, mode, table, args, h, return_jax)
    except Exception as exc:
        if not bd._is_oom_error(exc):
            raise
        fit._direct_loo_windows[mode] = 0
        logger.warning("Delete-one %s model rows exhausted memory, using chunked HVP", mode)
        return None
