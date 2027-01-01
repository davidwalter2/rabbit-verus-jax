"""Trust-region optimization, recovery, snapshots and fit records."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize

from . import preconditioning
from .direct_hessian import can_use_gauss_newton
from .gpu_trust_exact import minimize_trust_exact_jax

logger = logging.getLogger(__name__)

RESTART_MIN_IMPROVEMENT = 1e-9


def _write_snapshot_h5(
    path: str | Path,
    x: np.ndarray,
    parms: Sequence[Any],
    *,
    reason: str = "periodic",
    frozen_mask: Optional[np.ndarray] = None,
    mcstat: Optional[tuple[str, Optional[str]]] = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    names = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in parms]
    with h5py.File(str(tmp), "w") as hf:
        hf.attrs["reason"] = str(reason)
        if mcstat is not None:
            mode, estimator = mcstat
            hf.attrs["mcStatDebias"] = mode
            if estimator is not None:
                hf.attrs["mcstat_fold_estimator"] = estimator
        hf.create_dataset("x", data=np.asarray(x, dtype=np.float64))
        dt = h5py.special_dtype(vlen=str)
        ds = hf.create_dataset("parms", (len(names),), dtype=dt)
        ds[...] = names
        if frozen_mask is not None:
            hf.create_dataset("frozen_mask", data=np.asarray(frozen_mask, dtype=bool))
    os.replace(str(tmp), str(p))


class _FitterCallback:
    """Upstream-compatible minimizer callback with stall detection & snapshots."""

    def __init__(
        self,
        x_init: np.ndarray,
        early_stopping: int = 20,
        stall_rel_tol: float = 0.0,
        expand: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        snapshot_file: Optional[str] = None,
        snapshot_interval_hours: float = 0.0,
        parms: Optional[Sequence[Any]] = None,
        frozen_mask: Optional[np.ndarray] = None,
        mcstat: Optional[tuple[str, Optional[str]]] = None,
    ) -> None:
        self.iiter = 0
        self.xval = np.asarray(x_init, dtype=np.float64).copy()
        self.expand = expand
        self.early_stopping = int(early_stopping)
        self.stall_rel_tol = float(stall_rel_tol)
        self.snapshot_file = snapshot_file
        self.snapshot_interval_s = max(0.0, float(snapshot_interval_hours) * 3600.0)
        self.parms = parms
        self.frozen_mask = frozen_mask
        self.mcstat = mcstat
        self.loss_history: list[float] = []
        self.time_history: list[float] = []
        self.t0 = time.perf_counter()
        self._last_snap_t = self.t0
        self.stopped_early = False

    def __call__(self, intermediate_result: Any) -> None:
        if hasattr(intermediate_result, "fun"):
            loss = float(intermediate_result.fun)
            xk = np.asarray(intermediate_result.x, dtype=np.float64)
        else:
            xk = np.asarray(intermediate_result, dtype=np.float64)
            loss = float("nan")

        elapsed = time.perf_counter() - self.t0
        if np.isnan(loss):
            raise ValueError(f"Loss value is NaN at iteration {self.iiter}")

        if self.early_stopping > 0 and len(self.loss_history) > self.early_stopping:
            ref = self.loss_history[-self.early_stopping]
            budget = self.stall_rel_tol * abs(ref) if self.stall_rel_tol else 0.0
            if loss >= ref - budget:
                self.stopped_early = True
                raise ValueError(
                    f"No reduction in loss after {self.early_stopping} iterations, early stopping."
                )

        self.loss_history.append(loss)
        self.time_history.append(elapsed)
        self.xval = xk.copy() if self.expand is None else self.expand(xk)
        self.iiter += 1
        self.maybe_snapshot(self.xval)

    def maybe_snapshot(self, x: np.ndarray) -> None:
        """Write an intermediate fit point when the checkpoint interval expires."""
        if (
            self.snapshot_file
            and self.snapshot_interval_s > 0.0
            and self.parms is not None
            and (time.perf_counter() - self._last_snap_t) >= self.snapshot_interval_s
        ):
            try:
                _write_snapshot_h5(self.snapshot_file, x, self.parms, reason="periodic",
                                   frozen_mask=self.frozen_mask, mcstat=self.mcstat)
                self._last_snap_t = time.perf_counter()
            except Exception as exc:
                logger.warning(f"Failed to write periodic snapshot: {exc}")


class UnconstrainedMinimizerMixin:
    """The optimizer operates on the fitter's active physical coordinates."""

    def _snapshot_mcstat(self) -> tuple[str, Optional[str]]:
        """The warm start minimizes the ordinary likelihood."""
        if self._mcstat_debias_suspended:
            return "none", None
        return self.mcStatDebias, self._fold_estimator()

    def _minimize_unconstrained_leg(
        self,
        scipy_method: str,
        active: np.ndarray,
        *,
        gtol: Optional[float],
        maxiter: Optional[int],
    ) -> Any:
        x_base = self.x.copy()

        pc = self._build_preconditioner(x_base)
        groups = None

        def _expand(z: np.ndarray) -> np.ndarray:
            full = x_base.copy() if pc is None else np.zeros_like(x_base)
            full[active] = z
            return full if pc is None else pc.to_physical(full)

        def _reduce(point):
            return (point if pc is None else pc.from_physical(point))[active].copy()

        def _restart(point):
            nonlocal pc, groups
            if self.precondition:
                pc = self._build_preconditioner(point)
                groups = None
            return _reduce(point)

        def _fun_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            val, g = self.loss_val_grad(_expand(z))
            g_act = (g if pc is None else pc.grad_to_internal(g))[active]
            if (not np.isfinite(val)) or (not np.all(np.isfinite(g_act))):
                # Guard non-finite trial steps so SciPy's trust-region sees rho=-inf
                # and cleanly shrinks the trust radius instead of stalling on NaN rho.
                return float(np.inf), np.zeros_like(z)
            return val, g_act

        def _hess(z: np.ndarray, *, gn=False) -> np.ndarray:
            curvature = self.gauss_newton_hess if gn else self.loss_hess
            h = np.asarray(curvature(_expand(z), return_jax=False), dtype=np.float64)
            if pc is not None:
                if not all_active:
                    # Frozen directions can be singular at a boundary. They
                    # must never change the coordinates of the active block.
                    h = h.copy()
                    h[self.frozen_mask, :] = 0.
                    h[:, self.frozen_mask] = 0.
                if np.all(np.isfinite(h)):
                    h = pc.hess_to_internal(h)
            ha = h[np.ix_(active, active)]
            if not np.all(np.isfinite(ha)):
                # Trial step landed outside the domain (where _fun_and_grad returned inf);
                # return finite identity so SciPy's trust-exact cleanly rejects the step
                # instead of crashing inside scipy.linalg.norm(hess, inf).
                return np.eye(active.size, dtype=np.float64)
            return 0.5 * (ha + ha.T)

        on_gpu = any(d.platform == "gpu" for d in jax.devices())
        use_jax_trust_exact = bool(
            scipy_method == "jax-trust-exact"
            or (
                scipy_method == "trust-exact"
                and on_gpu
                and os.environ.get("RABBIT_SCIPY_TRUST_EXACT", "0") != "1"
            )
        )
        active_j = jnp.asarray(active, dtype=jnp.int32) if use_jax_trust_exact else None
        all_active = bool(active.size == self.npar)

        def _hess_jax(z: np.ndarray, *, gn=False) -> jax.Array:
            curvature = self.gauss_newton_hess if gn else self.loss_hess
            h_j = curvature(_expand(z), return_jax=True)
            if not isinstance(h_j, jax.Array):
                h_j = jnp.asarray(h_j, dtype=self.dtype)
            nonlocal groups
            if pc is not None:
                if groups is None:
                    groups = preconditioning.device_groups(pc)
                h_j = preconditioning.transform_hessian(h_j, groups)
            if not all_active:
                assert active_j is not None
                h_j = h_j[active_j[:, None], active_j[None, :]]
            return h_j

        def _hessp(z: np.ndarray, p: np.ndarray) -> np.ndarray:
            p_full = np.zeros(self.npar, dtype=np.float64)
            p_full[active] = p
            if pc is not None:
                p_full = pc._apply_T(p_full)
            hv = self.loss_hessp(p_full, _expand(z))
            hv_act = (hv if pc is None else pc.grad_to_internal(hv))[active]
            if not np.all(np.isfinite(hv_act)):
                return np.zeros_like(p)
            return hv_act

        z_cur = _reduce(x_base)
        # The optional GN stage changes only the trial curvature. Both
        # acceptance and convergence use the same exact objective as the fit.
        if self.gn_warm_start:
            if scipy_method not in ("jax-trust-exact", "trust-exact", "dogleg"):
                logger.warning("Ignoring --gnWarmStart for %s (requires a dense Hessian)", scipy_method)
            elif not can_use_gauss_newton(self):
                logger.warning("No direct Gauss-Newton curvature for this model. Using the exact minimizer.")
            else:
                start_loss, start_grad = _fun_and_grad(z_cur)
                tol = self.gn_warm_start_gtol
                steps = self.gn_warm_start_maxiter
                if maxiter is not None:
                    steps = min(steps, maxiter)
                if (steps > 0 and np.isfinite(start_loss)
                        and float(np.linalg.norm(start_grad)) > 0.
                        and float(np.linalg.norm(start_grad)) >= tol):
                    cb_gn = _FitterCallback(
                        _expand(z_cur), early_stopping=self.earlyStopping,
                        stall_rel_tol=self.stallRelTol, expand=_expand,
                        snapshot_file=self.snapshot_file, snapshot_interval_hours=self.snapshot_interval,
                        parms=self.parms, frozen_mask=self.frozen_mask, mcstat=self._snapshot_mcstat(),
                    )
                    logger.info("Starting Gauss-Newton warm start (maxiter=%d, gtol=%g)", steps, tol)
                    try:
                        if use_jax_trust_exact:
                            first = minimize_trust_exact_jax(
                                _fun_and_grad, z_cur.copy(), lambda z: _hess_jax(z, gn=True),
                                gtol=tol, maxiter=steps, callback=cb_gn,
                            )
                        else:
                            first = scipy.optimize.minimize(
                                _fun_and_grad, z_cur.copy(), method=scipy_method, jac=True,
                                hess=lambda z: _hess(z, gn=True), tol=0., callback=cb_gn,
                                options={"gtol": tol or np.finfo(np.float64).tiny, "maxiter": steps},
                            )
                        candidate = np.asarray(first.x, dtype=np.float64)
                    except (ValueError, RuntimeError, MemoryError, np.linalg.LinAlgError) as exc:
                        logger.warning("Gauss-Newton warm start interrupted (%s). Trying the exact Hessian.", exc)
                        candidate = _reduce(cb_gn.xval)
                    if candidate.shape == z_cur.shape and np.all(np.isfinite(candidate)):
                        final_loss, _ = _fun_and_grad(candidate)
                        if np.isfinite(final_loss) and final_loss <= start_loss:
                            z_cur = candidate.copy()
                    logger.info("Gauss-Newton warm start complete. Switching to exact Hessian.")

        prev_loss: Optional[float] = None
        attempt = 0
        status2_retries = 0
        res: Any = None
        use_exact_krylov = False

        while True:
            sci_opts: dict[str, Any] = {}
            if maxiter is not None:
                sci_opts["maxiter"] = int(maxiter)
            if gtol is not None:
                sci_opts["gtol"] = float(gtol)
            # SciPy's trust methods test ||g|| < gtol strictly. With
            # tol=0 a zero gradient at a completely flat profile point can
            # otherwise enter a singular trust-region subproblem.
            if scipy_method in ("trust-exact", "trust-krylov", "trust-ncg", "dogleg") and not gtol:
                sci_opts["gtol"] = np.finfo(np.float64).tiny
            if scipy_method == "trust-krylov" and use_exact_krylov:
                sci_opts["inexact"] = False

            cb = _FitterCallback(
                _expand(z_cur),
                early_stopping=self.earlyStopping,
                stall_rel_tol=self.stallRelTol,
                expand=_expand,
                snapshot_file=self.snapshot_file,
                snapshot_interval_hours=self.snapshot_interval,
                parms=self.parms, frozen_mask=self.frozen_mask, mcstat=self._snapshot_mcstat(),
            )

            try:
                if use_jax_trust_exact:
                    logger.info(
                        f"[minimize] using GPU-native JAX trust-exact (n_active={active.size}, on_gpu={on_gpu})"
                    )
                    res = minimize_trust_exact_jax(
                        _fun_and_grad,
                        z_cur,
                        _hess_jax,
                        gtol=1e-8 if gtol is None else float(gtol),
                        maxiter=maxiter,
                        callback=cb,
                    )
                elif scipy_method in ("trust-exact", "dogleg"):
                    res = scipy.optimize.minimize(
                        _fun_and_grad,
                        z_cur,
                        method=scipy_method,
                        jac=True,
                        hess=_hess,
                        tol=0.0,
                        callback=cb,
                        options=sci_opts,
                    )
                elif scipy_method in ("trust-krylov", "trust-ncg"):
                    res = scipy.optimize.minimize(
                        _fun_and_grad,
                        z_cur,
                        method=scipy_method,
                        jac=True,
                        hessp=_hessp,
                        tol=0.0,
                        callback=cb,
                        options=sci_opts,
                    )
                else:
                    res = scipy.optimize.minimize(
                        _fun_and_grad,
                        z_cur,
                        method=scipy_method if scipy_method in ("BFGS", "L-BFGS-B", "CG") else "BFGS",
                        jac=True,
                        tol=0.0,
                        callback=cb,
                        options=sci_opts,
                    )
            except Exception as exc:
                z_cur = _reduce(cb.xval)
                last_loss = cb.loss_history[-1] if cb.loss_history else None
                if cb.stopped_early:
                    if (
                        prev_loss is not None
                        and last_loss is not None
                        and not (
                            np.isfinite(last_loss)
                            and (
                                not np.isfinite(prev_loss)
                                or last_loss < prev_loss - RESTART_MIN_IMPROVEMENT * max(1.0, abs(prev_loss))
                            )
                        )
                    ):
                        logger.info(
                            f"Restart did not reduce loss further ({prev_loss} -> {last_loss}); stopping."
                        )
                        res = SimpleNamespace(
                            x=z_cur.copy(),
                            fun=float(last_loss),
                            jac=_fun_and_grad(z_cur)[1],
                            success=False,
                            status=-2,
                            nit=cb.iiter,
                            message=str(exc),
                        )
                        break
                    if 0 <= self.max_restarts <= attempt:
                        res = SimpleNamespace(
                            x=z_cur.copy(),
                            fun=float(last_loss) if last_loss is not None else float("nan"),
                            jac=_fun_and_grad(z_cur)[1],
                            success=False,
                            status=-2,
                            nit=cb.iiter,
                            message=str(exc),
                        )
                        break
                    attempt += 1
                    z_cur = _restart(cb.xval)
                    prev_loss = last_loss
                    logger.info(
                        f"Minimizer stalled at loss {last_loss}; restarting (#{attempt}) to reset trust radius."
                    )
                    continue
                raise

            z_next = np.asarray(res.x, dtype=np.float64).copy()
            f_next = float(res.fun)
            g_next = np.asarray(res.jac, dtype=np.float64)
            g_norm = float(np.linalg.norm(g_next)) if np.all(np.isfinite(g_next)) else float("inf")

            # Recover from premature trust-krylov status=2 ("bad approximation") when gradient
            # is still non-negligible (ill-conditioned Lanczos recurrence loss of orthogonality).
            retry_gtol = 1e-6 if (gtol is None or float(gtol) <= 1e-6) else float(gtol)
            if (
                scipy_method == "trust-krylov"
                and int(getattr(res, "status", 0)) == 2
                and g_norm > retry_gtol
                and status2_retries < 4
            ):
                improved = (
                    prev_loss is None
                    or (
                        np.isfinite(f_next)
                        and f_next < prev_loss - RESTART_MIN_IMPROVEMENT * max(1.0, abs(prev_loss))
                    )
                )
                if improved or not use_exact_krylov:
                    status2_retries += 1
                    prev_loss = f_next
                    z_cur = _restart(_expand(z_next))
                    use_exact_krylov = True
                    logger.info(
                        f"trust-krylov exited with status=2 at ||g||={g_norm:.3e}, loss={f_next:.6f}; "
                        f"retrying (#{status2_retries}, inexact=False) with fresh trust radius."
                    )
                    continue

            z_cur = z_next
            break

        # Final Steihaug trust-ncg polish if trust-krylov still stopped above target gradient norm
        polish_gtol = 1e-6 if (gtol is None or float(gtol) <= 1e-6) else max(float(gtol), 1e-3)
        if (
            scipy_method == "trust-krylov"
            and res is not None
            and not bool(getattr(res, "success", False))
            and np.all(np.isfinite(res.jac))
            and float(np.linalg.norm(res.jac)) > polish_gtol
        ):
            f_before = float(res.fun)
            g_before = float(np.linalg.norm(res.jac))
            logger.info(
                f"Polishing trust-krylov point (loss={f_before:.6f}, ||g||={g_before:.3e}) with trust-ncg."
            )
            ncg_opts: dict[str, Any] = {"gtol": 0.0 if gtol is None else float(gtol)}
            if maxiter is not None:
                ncg_opts["maxiter"] = int(maxiter)
            res_ncg = scipy.optimize.minimize(
                _fun_and_grad,
                z_cur,
                method="trust-ncg",
                jac=True,
                hessp=_hessp,
                tol=0.0,
                options=ncg_opts,
            )
            if np.isfinite(float(res_ncg.fun)) and float(res_ncg.fun) <= f_before:
                z_cur = np.asarray(res_ncg.x, dtype=np.float64).copy()
                res = res_ncg

        self.x = _expand(z_cur)
        if pc is not None:
            # Keep public results and snapshots in the original coordinates.
            res.x = self.x[active].copy()
            res.jac = self.loss_val_grad(self.x)[1][active]
            if hasattr(res, "optimality"):
                res.optimality = float(np.max(np.abs(res.jac), initial=0.))
            if hasattr(res, "hess"):
                del res.hess
            if hasattr(res, "hess_inv"):
                del res.hess_inv
        # Keep a restart point even if computing postfit curvature fails.
        # Only minimize() can certify convergence, after the last leg and EDM.
        self._save_optimizer_snapshot("warm_start" if self._mcstat_debias_suspended else "unchecked")
        return res

    def _save_optimizer_snapshot(self, reason: str, point: np.ndarray | None = None) -> None:
        if self.snapshot_file:
            try:
                x = self.x if point is None else point
                _write_snapshot_h5(self.snapshot_file, x, self.parms, reason=reason,
                                   frozen_mask=self.frozen_mask, mcstat=self._snapshot_mcstat())
            except Exception as exc:
                logger.warning(f"Failed to write {reason} snapshot: {exc}")

    def get_minimizer_record(self) -> Optional[dict[str, Any]]:
        """Return a normalized, HDF5-serializable summary of `self.minimizer_result`."""
        res = self.minimizer_result
        if res is None:
            return None

        def _get(obj: Any, key: str, default: Any = None) -> Any:
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        raw_status = _get(res, "status", None)
        raw_success = _get(res, "success", None)
        raw_nit = _get(res, "nit", 0)
        raw_nfev = _get(res, "nfev", 0)
        raw_message = _get(res, "message", "")
        raw_opt = _get(res, "optimality", None)
        if raw_opt is None:
            g = _get(res, "grad", _get(res, "jac", None))
            if g is not None:
                g_arr = np.asarray(g, dtype=np.float64).reshape(-1)
                raw_opt = float(np.max(np.abs(g_arr))) if g_arr.size else 0.0
            else:
                raw_opt = float("nan")
        raw_bp = _get(res, "barrier_parameter", float("nan"))
        raw_bt = _get(res, "barrier_tolerance", float("nan"))
        raw_tr = _get(res, "tr_radius", float("nan"))
        raw_cv = _get(res, "constr_violation", 0.0)

        raw_mult = _get(res, "multipliers", None)
        if raw_mult is None:
            raw_v = _get(res, "v", None)
            if raw_v is not None:
                if isinstance(raw_v, (list, tuple)):
                    raw_mult = (
                        np.concatenate(
                            [np.asarray(vi, dtype=np.float64).reshape(-1) for vi in raw_v]
                        )
                        if len(raw_v) > 0
                        else np.zeros(0, dtype=np.float64)
                    )
                else:
                    raw_mult = np.asarray(raw_v, dtype=np.float64).reshape(-1)
            else:
                raw_mult = np.zeros(0, dtype=np.float64)
        else:
            raw_mult = np.asarray(raw_mult, dtype=np.float64).reshape(-1)

        mult_arr = np.asarray(raw_mult, dtype=np.float64).reshape(-1)
        record: dict[str, Any] = {
            "method": str(_get(res, "method", self._last_minimizer_method) or ""),
            "status": int(raw_status) if raw_status is not None else int(self.status),
            "success": bool(raw_success) if raw_success is not None else (int(self.status) == 0),
            "nit": int(raw_nit) if raw_nit is not None else 0,
            "nfev": int(raw_nfev) if raw_nfev is not None else 0,
            "message": str(raw_message) if raw_message is not None else "",
            "optimality": float(raw_opt) if raw_opt is not None else float("nan"),
            "barrier_parameter": float(raw_bp) if raw_bp is not None else float("nan"),
            "barrier_tolerance": float(raw_bt) if raw_bt is not None else float("nan"),
            "tr_radius": float(raw_tr) if raw_tr is not None else float("nan"),
            "constr_violation": float(raw_cv) if raw_cv is not None else 0.0,
            "multipliers": mult_arr,
            "v": mult_arr.copy(),
        }
        c_labels = _get(res, "constraint_labels", None)
        if c_labels is not None:
            record["constraint_labels"] = [str(l) for l in c_labels]
        c_vals = _get(res, "constraint_values", None)
        if c_vals is not None:
            record["constraint_values"] = np.asarray(c_vals, dtype=np.float64).reshape(-1)
        return record
