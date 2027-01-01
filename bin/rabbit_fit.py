#!/usr/bin/env python3
"""Drop-in replacement for upstream `WMass/rabbit/bin/rabbit_fit.py` (ZERO TensorFlow).

Accepts upstream `rabbit_fit.py` CLI flags verbatim, executes on FP64 JAX
using core likelihood/morphing/Barlow-Beeston/constraint/impact kernels
generated from a Verus-verified IR (`verus/` -> `rabbit_jax/_verified_kernels.py`),
and writes upstream-compatible `fitresults*.hdf5` files.
"""

from __future__ import annotations

import argparse
import atexit
import functools
import logging
import logging.handlers
import os
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional, Sequence

# Configure JAX/XLA memory defaults BEFORE any transitive `import jax`.
os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "xla_gpu_autotune_level" not in os.environ.get("XLA_FLAGS", ""):
    _cur_xla = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (f"{_cur_xla} --xla_gpu_autotune_level=0").strip()

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rabbit import fitter as rfitter  # noqa: E402
from rabbit import inputdata as rinputdata  # noqa: E402
from rabbit import io_tools as riotools  # noqa: E402
from rabbit import parsing as rparsing  # noqa: E402
from rabbit.constraints import helpers as rcons_helpers  # noqa: E402
from rabbit.mappings import helpers as rm_helpers  # noqa: E402
from rabbit.mappings import mapping as rm_mapping  # noqa: E402
from rabbit.param_models import helpers as rpm_helpers  # noqa: E402
from rabbit.regularization import helpers as rreg_helpers  # noqa: E402
from rabbit.regularization.lcurve import l_curve_optimize_tau, l_curve_scan_tau  # noqa: E402
from rabbit_jax import _verified_dispatch as _vd  # noqa: E402
from rabbit_jax.diagnostics import POSTFIT_DISTANCE_TOL  # noqa: E402
from rabbit_jax.fitter import ProfileFitError  # noqa: E402

logger = logging.getLogger("rabbit_fit")


def make_parser():
    parser = rparsing.common_parser()
    parser.add_argument("--outname", default="fitresults.hdf5")
    parser.add_argument("--fullNll", action="store_true")
    parser.add_argument("--contourScan", default=None, type=str, nargs="*")
    parser.add_argument("--contourLevels", default=[1.0, 2.0], type=float, nargs="+")
    parser.add_argument("--contourScan2D", default=None, type=str, nargs="+", action="append")
    parser.add_argument("--significance", default=None, type=str, nargs="*")
    parser.add_argument("--scan", default=None, type=str, nargs="*")
    parser.add_argument("--scan2D", default=None, type=str, nargs="+", action="append")
    parser.add_argument("--scanPoints", default=15, type=int)
    parser.add_argument("--scanRange", default=3.0, type=float)
    parser.add_argument("--scanRangeUsePrefit", default=False, action="store_true")
    parser.add_argument("--scanSaveDetail", default=False, action="store_true")
    parser.add_argument("--prefitOnly", default=False, action="store_true")
    parser.add_argument("--saveHists", default=False, action="store_true")
    parser.add_argument("--saveHistsPerProcess", default=False, action="store_true")
    parser.add_argument("--computeHistErrors", default=False, action="store_true")
    parser.add_argument("--computeHistErrorsPerProcess", default=False, action="store_true")
    parser.add_argument("--computeHistCov", default=False, action="store_true")
    parser.add_argument("--computeHistImpacts", default=False, action="store_true")
    parser.add_argument("--computeHistGaussianImpacts", default=False, action="store_true")
    parser.add_argument("--computeVariations", default=False, action="store_true")
    parser.add_argument("--computeSaturatedProjectionTests", default=False, action="store_true")
    parser.add_argument("--noChi2", default=False, action="store_true")
    parser.add_argument("--externalPostfit", "--snapshot", dest="externalPostfit", default=None, type=str)
    parser.add_argument("--externalPostfitResult", default=None, type=str)
    parser.add_argument("--noFit", default=False, action="store_true")
    parser.add_argument("--noPostfitProfileBB", default=False, action="store_true")
    parser.add_argument("--doImpacts", default=False, action="store_true")
    parser.add_argument("--globalImpacts", default=False, action="store_true")
    parser.add_argument("--gaussianGlobalImpacts", default=False, action="store_true")
    parser.add_argument("--globalImpactsDisableJVP", default=False, action="store_true")
    parser.add_argument("--globalImpactsEager", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--nonProfiledImpacts", default=False, action="store_true")
    parser.add_argument("--asymImpacts", default=False, action="store_true")
    parser.add_argument("--asymImpactsInclude", default=None, nargs="+")
    parser.add_argument("--asymImpactsExclude", default=None, nargs="+")
    parser.add_argument("--asymImpactsHess", default="exact", choices=rfitter.CONTOUR_HESS_MODES)
    parser.add_argument("--asymImpactsTol", default=1e-6, type=float)
    parser.add_argument("--globalAsymImpacts", default=False, action="store_true")
    parser.add_argument("--globalAsymImpactsInclude", default=None, nargs="+")
    parser.add_argument("--globalAsymImpactsExclude", default=None, nargs="+")
    parser.add_argument("--globalAsymImpactsSigma", default=1.0, type=float)
    parser.add_argument("--globalAsymImpactsLinearWarmstart", default=False, action="store_true")
    parser.add_argument("--lCurveScan", default=False, action="store_true")
    parser.add_argument("--lCurveOptimize", default=False, action="store_true")
    parser.add_argument("--regularizationStrength", default=0.0, type=float)
    return parser


# Fail-closed registry of parsed upstream CLI options not yet implemented in
# rabbit-verus-jax. Kept as a plain module-level dict assignment so static
# audits (`verikon port-audit cli-flags`) verify zero silently ignored flags.
UNIMPLEMENTED_OPTIONS = {
    "asymImpacts": "asymmetric traditional impacts (--asymImpacts) are not yet implemented in rabbit_fit.py",
    "asymImpactsExclude": "asymmetric traditional impacts (--asymImpactsExclude) are not yet implemented in rabbit_fit.py",
    "asymImpactsHess": "asymmetric traditional impacts (--asymImpactsHess) are not yet implemented in rabbit_fit.py",
    "asymImpactsInclude": "asymmetric traditional impacts (--asymImpactsInclude) are not yet implemented in rabbit_fit.py",
    "asymImpactsTol": "asymmetric traditional impacts (--asymImpactsTol) are not yet implemented in rabbit_fit.py",
    "contourLevels": "likelihood contour scans (--contourLevels) are not yet implemented in rabbit_fit.py",
    "contourScan": "1D likelihood contour scans (--contourScan) are not yet implemented in rabbit_fit.py",
    "contourScan2D": "2D likelihood contour scans (--contourScan2D) are not yet implemented in rabbit_fit.py",
    "diagnostics": "minimizer/beta diagnostics (--diagnostics) are not yet implemented in rabbit_fit.py",
    "globalImpactsDisableJVP": "disabling JVP global impacts (--globalImpactsDisableJVP) is not yet implemented in rabbit_fit.py",
    "globalImpactsEager": "eager global impacts mode (--globalImpactsEager) is not yet implemented in rabbit_fit.py",
    "hvpMethod": "selecting HVP differentiation mode (--hvpMethod) is not yet implemented in rabbit_fit.py",
    "minimizerFtol": "minimizer ftol override (--minimizerFtol) is not yet implemented in rabbit_fit.py",
    "minimizerInitialBarrier": "trust-constr initial barrier (--minimizerInitialBarrier) is not yet implemented in rabbit_fit.py",
    "minimizerInitialBarrierTol": "trust-constr initial barrier tol (--minimizerInitialBarrierTol) is not yet implemented in rabbit_fit.py",
    "minimizerInitialTrRadius": "trust-region initial radius (--minimizerInitialTrRadius) is not yet implemented in rabbit_fit.py",
    "minimizerWarmStart": "minimizer warm-start mode (--minimizerWarmStart) is not yet implemented in rabbit_fit.py",
    "nonProfiledImpacts": "non-profiled impacts (--nonProfiledImpacts) are not yet implemented in rabbit_fit.py",
    "scan2D": "2D likelihood scans (--scan2D) are not yet implemented in rabbit_fit.py",
    "scanRangeUsePrefit": "prefit scan range (--scanRangeUsePrefit) is not yet implemented in rabbit_fit.py",
    "scanSaveDetail": "detailed scan output (--scanSaveDetail) is not yet implemented in rabbit_fit.py",
    "toysDataMode": "toy data mode override (--toysDataMode) is not yet implemented in rabbit_fit.py",
    "toysDataRandomize": "toy data randomization mode (--toysDataRandomize) is not yet implemented in rabbit_fit.py",
}


def _validate_supported_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Fail closed with exit code 2 if any unimplemented CLI option is passed."""
    option_flags: dict[str, str] = {}
    for action in parser._actions:
        if action.dest:
            flags = [opt for opt in action.option_strings if opt.startswith("--")] or list(action.option_strings)
            if flags:
                option_flags[action.dest] = "/".join(flags)

    errors: list[str] = []
    for dest, reason in UNIMPLEMENTED_OPTIONS.items():
        default = parser.get_default(dest)
        val = getattr(args, dest, default)
        if val != default:
            flag_str = option_flags.get(dest, f"--{dest}")
            errors.append(f"  - {flag_str} (got {val!r}, default {default!r}): {reason}")

    if errors:
        msg = (
            "ERROR [rabbit_fit] Unsupported/unimplemented CLI option(s) for rabbit-verus-jax:\n"
            + "\n".join(errors)
            + "\nRefusing to silently ignore unsupported options. Remove these flags or use upstream WMass/rabbit."
        )
        print(msg, file=sys.stderr)
        raise SystemExit(2)


def _check_hessian_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Reject unavailable uncertainties before opening the card or minimizing."""
    if not args.noHessian:
        return
    needs = ["computeVariations"]
    if not args.prefitOnly:
        needs.extend(("globalImpacts", "gaussianGlobalImpacts"))
    if args.globalAsymImpacts:
        needs.append("globalAsymImpactsLinearWarmstart")
    reuse = args.noFit and args.externalPostfit
    debias = args.mcStatDebias != "none"
    sandwich = args.covMode == "sandwich" or (debias and args.mcStatDebiasCov == "sandwich")
    if not args.prefitOnly:
        if not reuse:
            needs.extend(("doImpacts", "computeHistErrors", "computeHistErrorsPerProcess",
                          "computeHistCov", "computeHistImpacts", "computeHistGaussianImpacts"))
        else:
            # A loaded covariance can supply errors, but a sandwich matrix
            # alone does not give the derivative of the fitted point.
            if debias or (not sandwich and not args.noBinByBinStat and not args.constraints):
                # The saved covariance alone cannot separate the statistical
                # groups when the fixed-beta curvature is needed.
                needs.append("doImpacts")
            if sandwich:
                needs.extend(("computeHistGaussianImpacts", "computeHistImpacts"))
    incompatible = ["--" + key for key in needs if getattr(args, key)]
    # A fresh ordinary fit can project residuals outside the fitted score
    # space without a postfit covariance. Check card-specific terms below.
    ordinary = not (args.noFit or debias or args.noPostfitProfileBB
                    or args.constraints or args.regularization)
    if not args.prefitOnly and args.saveHists and not args.noChi2:
        if (not reuse and not ordinary) or (reuse and debias and sandwich):
            incompatible.append("--saveHists without --noChi2")
    if debias and args.computeSaturatedProjectionTests:
        incompatible.append("--computeSaturatedProjectionTests with MC-stat de-biasing")
    if debias and args.mcStatDebiasCov == "dataPropagated":
        incompatible.append("--mcStatDebiasCov dataPropagated")
    if incompatible:
        parser.error("Remove --noHessian to request " + ", ".join(incompatible) + ".")


def _resolve_outpath(outpath: str, outname: str, postfix: Optional[str]) -> Path:
    out_dir = Path(outpath)
    p = Path(outname)
    stem = p.stem if p.suffix else p.name
    suffix = p.suffix if p.suffix else ".hdf5"
    if postfix:
        fname = f"{stem}_{postfix}{suffix}"
    else:
        fname = f"{stem}{suffix}"
    return out_dir / fname


def _reported_params_and_cov(
    x: np.ndarray,
    cov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return fit coordinates and covariance directly (1:1 with upstream `bin/rabbit_fit.py` `parms`)."""
    return np.asarray(x, dtype=np.float64).copy(), np.asarray(cov, dtype=np.float64).copy()


def _invert_sym_block(h_sub: np.ndarray) -> np.ndarray:
    """Invert a symmetric positive-definite (or fallback LU/pinv) sub-Hessian block."""
    n = int(h_sub.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    h_sym = 0.5 * (h_sub + h_sub.T)
    try:
        import scipy.linalg as _sl

        c_fac = _sl.cho_factor(h_sym, lower=True, check_finite=False)
        inv_m = _sl.cho_solve(c_fac, np.eye(n, dtype=np.float64), check_finite=False)
        if np.all(np.isfinite(inv_m)):
            return 0.5 * (inv_m + inv_m.T)
    except Exception:
        pass
    try:
        inv_m = np.linalg.inv(h_sym)
        if np.all(np.isfinite(inv_m)):
            return 0.5 * (inv_m + inv_m.T)
    except np.linalg.LinAlgError:
        pass
    inv_m = np.linalg.pinv(h_sym)
    return 0.5 * (inv_m + inv_m.T)


def _compute_traditional_impacts(
    cov: np.ndarray,
    *,
    target_indices: Sequence[int],
    npoi: int,
    npou: int,
    nsyst: int,
    systgroups: Sequence[str],
    systgroupidxs: Sequence[Sequence[int]],
    constrained_mask: Optional[np.ndarray] = None,
    bread: Optional[np.ndarray] = None,
    frozen_mask: Optional[np.ndarray] = None,
    cov_stat: Optional[np.ndarray] = None,
    cov_stat_no_bbb: Optional[np.ndarray] = None,
    bin_by_bin_stat: bool = False,
    mcstat_extra_var: Optional[np.ndarray] = None,
) -> tuple[Optional[np.ndarray], list[str], Optional[np.ndarray], list[str]]:
    """Compute traditional per-parameter and grouped impacts 1:1 with upstream `WMass/rabbit`.

    Column order in `impacts_grouped` matches `rabbit/workspace.py:getGroupedImpactsAxes`
    and `rabbit/impacts/traditional_impacts.py:impacts_parms`:
      - `[...systgroups, "stat", "binByBinStat"]` when `bin_by_bin_stat=True`
      - `[...systgroups, "stat"]` when `bin_by_bin_stat=False`
      - optional trailing `["mcStatDebias", "mcStat"]` when `mcstat_extra_var` is provided
    Does NOT append an extra `"Total"` column (`io_tools.read_impacts_poi(..., add_total=True)`
    adds `"Total"` on read when requested).
    """
    t_idx = [int(i) for i in target_indices]
    nt = len(t_idx)
    if nt <= 0:
        return None, [], None, []
    npar = cov.shape[0]
    syst_off = npoi + npou
    imp_mat: Optional[np.ndarray] = None
    if npar > 0:
        p_var = np.diag(cov)
        p_err = np.sqrt(np.maximum(p_var, 0.0))
        valid = np.isfinite(p_err) & (p_err > 0.0)
        imp_mat = np.zeros((nt, npar), dtype=np.float64)
        for row_i, p in enumerate(t_idx):
            imp_mat[row_i, valid] = cov[p, valid] / p_err[valid]

    grp_names = [str(g) for g in systgroups]
    grp_idxs = [[syst_off + int(i) for i in idxs] for idxs in systgroupidxs]

    all_grp_names = list(grp_names) + ["stat"]
    if bin_by_bin_stat:
        all_grp_names.append("binByBinStat")
    if mcstat_extra_var is not None:
        all_grp_names.extend(["mcStatDebias", "mcStat"])

    grp_mat = np.zeros((nt, len(all_grp_names)), dtype=np.float64)
    import jax
    import jax.numpy as jnp
    import scipy.linalg as _sl

    use_gpu_solve = any(d.platform == "gpu" for d in jax.devices())
    frozen_arr = (
        np.asarray(frozen_mask, dtype=bool)
        if frozen_mask is not None
        else np.zeros(npar, dtype=bool)
    )

    @jax.jit
    def _gpu_cho_quad(sub_j: jax.Array, v_j: jax.Array) -> jax.Array:
        c_j, lo = jax.scipy.linalg.cho_factor(sub_j, lower=True)
        sol_j = jax.scipy.linalg.cho_solve((c_j, lo), v_j.T)
        return jnp.einsum("ij,ji->i", v_j, sol_j)

    @jax.jit
    def _gpu_lu_quad(sub_j: jax.Array, v_j: jax.Array) -> jax.Array:
        sol_j = jnp.linalg.solve(sub_j, v_j.T)
        return jnp.einsum("ij,ji->i", v_j, sol_j)

    def _fast_quad_solve(mem_idx: Sequence[int]) -> np.ndarray:
        sub_m = cov[np.ix_(mem_idx, mem_idx)]
        v_mat = cov[np.ix_(t_idx, mem_idx)]
        if use_gpu_solve and len(mem_idx) >= 1024:
            sub_j = jnp.asarray(sub_m, dtype=jnp.float64)
            v_j = jnp.asarray(v_mat, dtype=jnp.float64)
            try:
                val_np = np.asarray(_gpu_cho_quad(sub_j, v_j), dtype=np.float64)
                if np.all(np.isfinite(val_np)):
                    return val_np
            except Exception:
                pass
            val_np = np.asarray(_gpu_lu_quad(sub_j, v_j), dtype=np.float64)
            if np.all(np.isfinite(val_np)):
                return val_np

        try:
            c_fac = _sl.cho_factor(sub_m, lower=True, check_finite=False)
            sol_np = _sl.cho_solve(c_fac, v_mat.T, check_finite=False)
            if np.all(np.isfinite(sol_np)):
                return np.einsum("ij,ji->i", v_mat, sol_np)
        except Exception:
            pass
        sol_np = np.linalg.solve(sub_m, v_mat.T)
        return np.einsum("ij,ji->i", v_mat, sol_np)

    for gi, mem in enumerate(grp_idxs):
        mem_act = [m for m in mem if 0 <= m < npar and (not bool(frozen_arr[m]))]
        if not mem_act:
            continue
        try:
            val_sq = _fast_quad_solve(mem_act)
            grp_mat[:, gi] = np.sqrt(np.maximum(val_sq, 0.0))
        except Exception:
            if imp_mat is not None:
                grp_mat[:, gi] = np.linalg.norm(imp_mat[:, mem_act], axis=1)

    stat_col = len(grp_names)
    bbb_sq: Optional[np.ndarray] = None

    if cov_stat is not None:
        if bin_by_bin_stat and cov_stat_no_bbb is not None:
            data_stat_v = np.maximum(np.diag(cov_stat_no_bbb)[t_idx], 0.0)
            bbb_sq = np.diag(cov_stat - cov_stat_no_bbb)[t_idx]
            grp_mat[:, stat_col] = np.sqrt(data_stat_v)
            grp_mat[:, stat_col + 1] = np.sqrt(np.maximum(bbb_sq, 0.0))
        else:
            stat_v = np.maximum(np.diag(cov_stat)[t_idx], 0.0)
            grp_mat[:, stat_col] = np.sqrt(stat_v)
            if bin_by_bin_stat:
                bbb_sq = np.zeros(nt, dtype=np.float64)
                grp_mat[:, stat_col + 1] = 0.0
    else:
        # Fallback when full Hessian `bread` is unavailable (e.g. external cov without Hessian)
        if constrained_mask is not None:
            all_s = [
                i for i in range(syst_off, syst_off + nsyst)
                if bool(constrained_mask[i]) and (not bool(frozen_arr[i]))
            ]
        else:
            all_s = [
                i for i in range(syst_off, syst_off + nsyst)
                if (i not in set(t_idx)) and (not bool(frozen_arr[i]))
            ]
        tot_v = np.maximum(np.diag(cov)[t_idx], 0.0)
        stat_v = None
        all_s_set = set(all_s)
        if bread is not None and all_s and all(t not in all_s_set for t in t_idx):
            active_mask = ~frozen_arr if frozen_mask is not None else (np.diag(cov) > 0.0)
            u_idx = [i for i in range(npar) if bool(active_mask[i]) and (i not in all_s_set)]
            if u_idx and all(t in u_idx for t in t_idx):
                u_pos = {idx: pos for pos, idx in enumerate(u_idx)}
                t_in_u = [u_pos[t] for t in t_idx]
                c_u = _invert_sym_block(bread[np.ix_(u_idx, u_idx)])
                cand = np.array([c_u[pos, pos] for pos in t_in_u], dtype=np.float64)
                if np.all(np.isfinite(cand)):
                    stat_v = np.maximum(cand, 0.0)

        if stat_v is None:
            syst_v = np.zeros(nt, dtype=np.float64)
            if all_s:
                try:
                    syst_v = _fast_quad_solve(all_s)
                except Exception:
                    if imp_mat is not None:
                        syst_v = np.sum(imp_mat[:, all_s] ** 2, axis=1)
            stat_v = np.maximum(tot_v - syst_v, 0.0)
        grp_mat[:, stat_col] = np.sqrt(stat_v)
        if bin_by_bin_stat:
            bbb_sq = np.zeros(nt, dtype=np.float64)
            grp_mat[:, stat_col + 1] = 0.0

    if mcstat_extra_var is not None:
        extra_col = stat_col + (2 if bin_by_bin_stat else 1)
        var_debias = np.maximum(np.asarray(mcstat_extra_var, dtype=np.float64)[t_idx], 0.0)
        var_mcstat = var_debias + (np.maximum(bbb_sq, 0.0) if bbb_sq is not None else 0.0)
        grp_mat[:, extra_col] = np.sqrt(var_debias)
        grp_mat[:, extra_col + 1] = np.sqrt(var_mcstat)

    return imp_mat, [], grp_mat, all_grp_names


def _get_name_label_expected_hists(
    name: Optional[str] = None,
    label: Optional[str] = None,
    prefit: bool = False,
    variations: bool = False,
    process_axis: bool = False,
) -> tuple[str, str]:
    if name is None:
        name = "hist"
        name += "_prefit" if prefit else "_postfit"
        if not process_axis:
            name += "_inclusive"
        if variations:
            name += "_variations"
    if label is None:
        label = "expected number of events, "
        label = f"prefit {label}" if prefit else f"postfit {label}"
        if not process_axis:
            label += "for all processes combined, "
        if variations:
            label += "with variations, "
    return name, label


def _axis_extent_len(ax: Any, flow: bool) -> int:
    if isinstance(ax, dict):
        kind = ax.get("kind", "str")
        if kind == "str":
            return len(ax["labels"])
        if kind == "int":
            return int(ax["stop"]) - int(ax["start"])
        if kind == "regular":
            return int(ax["bins"])
        return max(0, len(ax["edges"]) - 1)
    if flow and hasattr(ax, "extent") and getattr(ax, "categories", None) is None:
        return int(ax.extent)
    return int(ax.size)


def _make_hist_spec(
    name: str,
    axes: Sequence[Any],
    values: Any,
    *,
    variances: Any = None,
    start: Optional[int] = None,
    stop: Optional[int] = None,
    label: Optional[str] = None,
    is_matrix: bool = False,
    flow: bool = False,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    var = None if variances is None else np.asarray(variances, dtype=np.float64)
    if start is not None or stop is not None:
        if is_matrix:
            arr = arr[start:stop, start:stop]
            if var is not None:
                var = var[start:stop, start:stop]
        else:
            arr = arr[start:stop]
            if var is not None:
                var = var[start:stop]

    shape = tuple(_axis_extent_len(a, flow) for a in axes)
    arr = arr.reshape(shape)
    if var is not None:
        var = var.reshape(shape)

    return {
        "__hist_spec__": True,
        "name": str(name),
        "axes": list(axes),
        "values": arr,
        "variances": var,
        "label": label,
        "flow": bool(flow),
    }


def _make_1d_integer_hist_spec(
    values: Sequence[float] | np.ndarray,
    name_x: str,
    name_y: str,
) -> tuple[str, dict[str, Any]]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    ax = {"kind": "int", "start": 0, "stop": int(arr.size), "name": str(name_x)}
    hname = f"{name_x}_{name_y}"
    return hname, _make_hist_spec(hname, [ax], arr, label=f"{name_x} {name_y}")


def _ensure_mapping_bucket(mappings_out: dict[str, Any], mapping_key: str) -> dict[str, Any]:
    return mappings_out.setdefault(str(mapping_key), {"channels": {}})


def _save_observed_hists(
    mappings: Sequence[Any],
    fitter: Any,
    mappings_out: dict[str, Any],
) -> None:
    data_cov_inv = (
        np.asarray(fitter.data_cov_inv_j, dtype=np.float64)
        if getattr(fitter, "data_cov_inv_j", None) is not None
        else None
    )
    for mapping in mappings:
        if not getattr(mapping, "has_data", True):
            continue
        vals_data, vars_data, cov_data = mapping.get_data(
            fitter.indata.data_obs,
            data_var=fitter.indata.data_var,
            data_cov_inv=getattr(fitter.indata, "data_cov_inv", None),
        )
        vals_nobs, vars_nobs, cov_nobs = mapping.get_data(
            fitter.nobs_np,
            data_var=fitter.varnobs_np,
            data_cov_inv=data_cov_inv,
        )
        bucket = _ensure_mapping_bucket(mappings_out, mapping.key)
        start = 0
        for channel, info in mapping.channel_info.items():
            axes = list(info["axes"])
            stop = start + (int(np.prod([a.size for a in axes])) if axes else 1)
            if info.get("masked", False):
                continue
            hist_axes = axes if len(axes) > 0 else [
                {"kind": "int", "start": 0, "stop": 1, "name": "yield"}
            ]
            ch_dict = bucket["channels"].setdefault(str(channel), {})
            ch_dict["hist_data_obs"] = _make_hist_spec(
                "hist_data_obs",
                hist_axes,
                vals_data,
                variances=vars_data,
                start=start,
                stop=stop,
                label="observed number of events in data",
            )
            ch_dict["hist_nobs"] = _make_hist_spec(
                "hist_nobs",
                hist_axes,
                vals_nobs,
                variances=vars_nobs,
                start=start,
                stop=stop,
                label="observed number of events for fit",
            )
            if getattr(fitter.indata, "data_cov_inv", None) is not None:
                axes_x = [rm_helpers.clone_axis_with_name(a, f"{getattr(a, 'name', 'x')}_x") if not isinstance(a, dict) else {**a, "name": f"{a['name']}_x"} for a in hist_axes]
                axes_y = [rm_helpers.clone_axis_with_name(a, f"{getattr(a, 'name', 'y')}_y") if not isinstance(a, dict) else {**a, "name": f"{a['name']}_y"} for a in hist_axes]
                ch_dict["cov_data_obs"] = _make_hist_spec(
                    "cov_data_obs",
                    [*axes_x, *axes_y],
                    cov_data,
                    start=start,
                    stop=stop,
                    is_matrix=True,
                    label="covariance of observed number of events in data",
                )
            if data_cov_inv is not None:
                axes_x = [rm_helpers.clone_axis_with_name(a, f"{getattr(a, 'name', 'x')}_x") if not isinstance(a, dict) else {**a, "name": f"{a['name']}_x"} for a in hist_axes]
                axes_y = [rm_helpers.clone_axis_with_name(a, f"{getattr(a, 'name', 'y')}_y") if not isinstance(a, dict) else {**a, "name": f"{a['name']}_y"} for a in hist_axes]
                ch_dict["cov_nobs_obs"] = _make_hist_spec(
                    "cov_nobs_obs",
                    [*axes_x, *axes_y],
                    cov_nobs,
                    start=start,
                    stop=stop,
                    is_matrix=True,
                    label="covariance of observed number of events for fit",
                )
            start = stop


def _add_expected_hists_to_bucket(
    mappings_out: dict[str, Any],
    mapping: Any,
    fitter: Any,
    exp: np.ndarray,
    *,
    var: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    impacts: Optional[np.ndarray] = None,
    impacts_grouped: Optional[np.ndarray] = None,
    gaussian_impacts: Optional[np.ndarray] = None,
    gaussian_impacts_grouped: Optional[np.ndarray] = None,
    process_axis: bool = False,
    variations: bool = False,
    prefit: bool = False,
    has_mcstat_extra: bool = False,
) -> None:
    name, label = _get_name_label_expected_hists(
        prefit=prefit, variations=variations, process_axis=process_axis
    )
    all_parms = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in fitter.parms]
    gi_axis = {"kind": "str", "labels": all_parms, "name": "impacts"}
    gi_grp_labels = fitter.global_impact_group_labels(has_mcstat_extra=has_mcstat_extra)
    gi_grp_axis = {"kind": "str", "labels": gi_grp_labels, "name": "impacts"}
    ggi_grp_labels = fitter.gaussian_global_impact_group_labels()
    ggi_grp_axis = {"kind": "str", "labels": ggi_grp_labels, "name": "impacts"}

    var_axes: list[Any] = []
    if variations:
        var_axes = [
            {"kind": "str", "labels": all_parms, "name": "vars"},
            {"kind": "regular", "bins": 2, "start": -2.0, "stop": 2.0, "name": "downUpVar"},
        ]

    bucket = _ensure_mapping_bucket(mappings_out, mapping.key)
    start = 0
    for channel, info in mapping.channel_info.items():
        axes = list(info["axes"])
        flow = bool(info.get("flow", False))
        stop = start + (
            int(np.prod([a.extent if flow else a.size for a in axes])) if axes else 1
        )
        hist_axes: list[Any] = list(axes)
        if len(hist_axes) == 0:
            hist_axes = [{"kind": "int", "start": 0, "stop": 1, "name": "yield"}]
        if process_axis:
            procs = [
                p.decode("utf-8") if isinstance(p, bytes) else str(p)
                for p in info["processes"]
            ]
            hist_axes.append({"kind": "str", "labels": procs, "name": "processes"})

        ch_dict = bucket["channels"].setdefault(str(channel), {})
        ch_dict[name] = _make_hist_spec(
            name,
            [*hist_axes, *var_axes],
            exp,
            variances=var,
            start=start,
            stop=stop,
            label=label,
            flow=flow,
        )
        if impacts is not None:
            ch_dict[f"{name}_global_impacts"] = _make_hist_spec(
                f"{name}_global_impacts",
                [*hist_axes, gi_axis],
                impacts,
                start=start,
                stop=stop,
                label=label,
                flow=flow,
            )
        if impacts_grouped is not None:
            ch_dict[f"{name}_global_impacts_grouped"] = _make_hist_spec(
                f"{name}_global_impacts_grouped",
                [*hist_axes, gi_grp_axis],
                impacts_grouped,
                start=start,
                stop=stop,
                label=label,
                flow=flow,
            )
        if gaussian_impacts is not None:
            ch_dict[f"{name}_gaussian_global_impacts"] = _make_hist_spec(
                f"{name}_gaussian_global_impacts",
                [*hist_axes, gi_axis],
                gaussian_impacts,
                start=start,
                stop=stop,
                label=label,
                flow=flow,
            )
        if gaussian_impacts_grouped is not None:
            ch_dict[f"{name}_gaussian_global_impacts_grouped"] = _make_hist_spec(
                f"{name}_gaussian_global_impacts_grouped",
                [*hist_axes, ggi_grp_axis],
                gaussian_impacts_grouped,
                start=start,
                stop=stop,
                label=label,
                flow=flow,
            )
        start = stop

    if cov is not None:
        cov_arr = np.asarray(cov, dtype=np.float64)
        flat_x = {"kind": "int", "start": 0, "stop": int(cov_arr.shape[0]), "name": "x"}
        flat_y = {"kind": "int", "start": 0, "stop": int(cov_arr.shape[1]), "name": "y"}
        bucket[f"{name}_cov"] = _make_hist_spec(
            f"{name}_cov",
            [flat_x, flat_y],
            cov_arr,
            label=f"{label} covariance",
            is_matrix=True,
        )


def _prepare_external_impacts(fitter: Any, args: Any, plan: Any) -> None:
    """Restore the curvature and MC-stat split used by a fresh fit."""
    if fitter.constraints or fitter.cov_curv is not None:
        # Constrained fits use the held covariance. A scan or significance
        # calculation may also have recovered the curvature already.
        return
    if not plan.use_sandwich_cov:
        # The saved matrix is the response. Traditional impacts use the
        # Hessian to separate data and bin-by-bin statistics.
        if args.doImpacts and (plan.debias_active or fitter.bbstat.enabled):
            if args.noHessian:
                raise ValueError("Splitting statistical impacts requires curvature. Remove --noHessian.")
            fitter.bread = fitter._postfit_bread(plan)[2]
        if plan.debias_active:
            fitter.cov_curv = fitter.cov
            fitter.mcstat_extra_var = np.zeros(fitter.npar)
        return
    if not (plan.debias_active or args.globalImpacts or args.computeHistImpacts):
        return
    if args.noHessian:
        raise ValueError("Impacts for a saved sandwich covariance need curvature. Remove --noHessian.")
    # Keep the loaded covariance, parameters and fit diagnostics unchanged.
    with fitter._profile_state():
        _, bread, response, _ = fitter.compute_postfit_covariances(
            cov_mode=plan.effective_cov_mode.value, keep_external_cov=True
        )
        extra = fitter.mcstat_extra_var
    fitter.bread, fitter.cov_curv, fitter.mcstat_extra_var = bread, response, extra


def _save_hists(
    args: Any,
    mappings: Sequence[Any],
    fitter: Any,
    mappings_out: dict[str, Any],
    *,
    prefit: bool,
    profile: bool,
    gaussian_response: Optional[np.ndarray] = None,
    chi2_available: bool = True,
) -> None:
    # All mappings here refer to this one fit. Never cache across fits or toys.
    @functools.cache
    def residual_modes():
        if gaussian_response is not None:
            return fitter._residual_response_modes(None, response=gaussian_response)
        return fitter._residual_response_modes(None)

    has_mcstat_extra = (not prefit) and fitter._has_mcstat_impact_groups()
    if not args.noChi2 and not chi2_available:
        logger.warning("Failed to compute chi2 for postfit histograms without a complete covariance or a valid fit point")
    for mapping in mappings:
        if prefit and getattr(mapping, "skip_prefit", False):
            continue

        if not getattr(mapping, "skip_incusive", False):
            exp, aux = fitter.expected_events(
                mapping,
                inclusive=True,
                compute_variance=bool(args.computeHistErrors),
                compute_cov=bool(args.computeHistCov),
                compute_chi2=chi2_available and not args.noChi2 and bool(getattr(mapping, "has_data", True)),
                _residual_modes=residual_modes,
                compute_global_impacts=bool(args.computeHistImpacts),
                compute_gaussian_global_impacts=bool(args.computeHistGaussianImpacts),
                _gaussian_response=fitter.cov if prefit else gaussian_response,
                profile=profile,
            )
            _add_expected_hists_to_bucket(
                mappings_out,
                mapping,
                fitter,
                exp,
                var=aux[0],
                cov=aux[1],
                impacts=aux[2],
                impacts_grouped=aux[3],
                gaussian_impacts=aux[4],
                gaussian_impacts_grouped=aux[5],
                prefit=prefit,
                has_mcstat_extra=has_mcstat_extra,
            )
            if aux[-2] is not None:
                bucket = _ensure_mapping_bucket(mappings_out, mapping.key)
                postfix = "_prefit" if prefit else ""
                bucket[f"chi2{postfix}"] = float(aux[-2])
                bucket[f"ndf{postfix}"] = int(aux[-1])

        if args.saveHistsPerProcess and not getattr(mapping, "skip_per_process", False):
            exp_p, aux_p = fitter.expected_events(
                mapping,
                inclusive=False,
                compute_variance=bool(args.computeHistErrorsPerProcess),
                profile=profile,
            )
            _add_expected_hists_to_bucket(
                mappings_out,
                mapping,
                fitter,
                exp_p,
                var=aux_p[0],
                process_axis=True,
                prefit=prefit,
                has_mcstat_extra=has_mcstat_extra,
            )

        if args.computeVariations:
            if args.noHessian:
                raise RuntimeError(
                    "--computeVariations requires the parameter covariance matrix and is incompatible with --noHessian."
                )
            var_cov = fitter.prefit_covariance(unconstrained_err=1.0) if prefit else None
            exp_v, _ = fitter.expected_events(
                mapping,
                inclusive=True,
                compute_variance=False,
                compute_variations=True,
                profile=profile,
                cov=var_cov,
            )
            _add_expected_hists_to_bucket(
                mappings_out,
                mapping,
                fitter,
                exp_v,
                variations=True,
                prefit=prefit,
            )


def _save_saturated_projection(args, mapping, fitter, mappings_out):
    if not mapping.has_data:
        return False
    import gc
    bucket = _ensure_mapping_bucket(mappings_out, mapping.key)
    try:
        indices = mapping.output_indices()
        if indices is None:
            return False
        data = _saturated_projection_result(args, mapping, fitter, indices)
    except Exception as exc:
        # Keep other mappings and the completed nominal fit. Do not log
        # exception arguments that could contain blinded coordinates.
        logger.warning("Saturated projection %s failed (%s). Saving the nominal fit.",
                       mapping.key, type(exc).__name__)
        data = {"chi2_saturated": np.nan, "ndf_saturated": np.nan}
        if fitter.mcstat_debias_active:
            data["mcstat_pvalue_saturated"] = np.nan
    finally:
        # Child fitters own JIT closures that close over the fitter. Collect
        # them before constructing the next child on the same device.
        gc.collect()
    bucket.update(data)
    logger.info("Saturated projection %s, q=%g, ndf=%g%s", mapping.key,
                data["chi2_saturated"], data["ndf_saturated"],
                f', MC-stat p={data["mcstat_pvalue_saturated"]:.8g}'
                if "mcstat_pvalue_saturated" in data else "")
    return True


def _saturated_projection_result(args, mapping, fitter, indices):
    test = fitter.run_projected_saturated_fit(
        indices, mapping_tag=f"saturated_{mapping.key}",
        parent_snapshot_path=fitter.snapshot_file, channel_info=mapping.channel_info,
        no_hessian=args.noHessian,
    )
    bucket = dict(chi2_saturated=test["deviance"], ndf_saturated=test["ndf"])
    if "mcstat_pvalue" in test:
        bucket["mcstat_pvalue_saturated"] = test["mcstat_pvalue"]
    child = test["fitter"]
    snap = {}
    status = child.get_minimizer_record()
    if status is not None:
        snap["minimizer_status"] = status
    if np.isfinite(test["nll_sat"]):
        snap["nllvalreduced"] = float(test["nll_sat"])
        if test["edm"] is not None:
            bucket["edmval_saturated"] = snap["edmval"] = float(test["edm"])
        names = list(child.parms.astype(str))
        def axis(name):
            return dict(name=name, labels=names)
        cov = test["covariance"]
        snap["parms"] = _make_hist_spec(
            "parms", [axis("parms")], child.x,
            variances=None if cov is None else np.diag(cov),
        )
        if cov is not None:
            snap["cov"] = _make_hist_spec("cov", [axis("parms_x"), axis("parms_y")], cov)
    if snap:
        bucket["saturated_fit"] = snap
    return bucket


def _observation_columns(args, indata):
    """Select named columns without falling back to the real observations."""
    if args.pseudoData is None:
        yield None, np.asarray(indata.data_obs, dtype=np.float64), (
            None if indata.data_var is None else np.asarray(indata.data_var, dtype=np.float64)
        )
        return

    names = list(indata.pseudodatanames)
    if not names or len(set(names)) != len(names) or not all(names):
        raise ValueError("--pseudoData requires nonempty, distinct dataset names")
    shape = (np.size(indata.data_obs), len(names))
    obs = np.asarray(indata.pseudodata_obs, dtype=np.float64)
    if obs.ndim == 1:
        obs = obs[:, None]
    if obs.shape != shape:
        raise ValueError(f"Expected pseudodata shape {shape}, got {obs.shape}")
    var = indata.pseudodata_var
    if var is not None:
        var = np.asarray(var, dtype=np.float64)
        if var.shape == shape[:1]:
            var = np.broadcast_to(var[:, None], shape)
        if var.shape != shape:
            raise ValueError(f"Expected pseudodata variance shape {shape}, got {var.shape}")
    for i, name in enumerate(names):
        yield name, obs[:, i], None if var is None else var[:, i]


def _fit_datasets(args, indata):
    """Apply the same requested fit sequence to every selected column."""
    columns = list(_observation_columns(args, indata))
    if args.pseudoData is not None and 0 in args.toys:
        # An observed column may be named like a generated result for
        # another column. Check the names once, even for large toy sets.
        names = {name for name, _, _ in columns}
        for name in names:
            prefix, _, source = name.partition("_")
            if source not in names:
                continue
            toy = re.fullmatch(r"toy([1-9][0-9]*)", prefix)
            if ((prefix == "asimov" and -1 in args.toys)
                    or (toy and int(toy[1]) <= max(args.toys))):
                raise ValueError(f"Duplicate fit result 'results_{name}' requested")
    rng = np.random.default_rng(int(args.seed)) if any(t > 0 for t in args.toys) else None
    for request in args.toys:
        if request < -1:
            raise ValueError("Use -t -1 for Asimov, 0 for observations or a positive toy count")
        for t in (range(1, request + 1) if request > 0 else (request,)):
            for name, obs, var in columns:
                suffix = "" if name is None else f"_{name}"
                if t == -1:
                    yield "results_asimov" + suffix, "asimov", obs, None, None
                elif t == 0:
                    yield "results" + suffix, "data", obs, var, None
                else:
                    # Preserve the existing zero-based JAX keys for unnamed toys.
                    key = f"results_toy_{t - 1}" if name is None else f"results_toy{t}{suffix}"
                    yield key, "toy", obs, var, rng


def _replay_saturated(fitter, args, key, nll):
    """Restore a saved plot label only for the same sample and likelihood."""
    if not fitter._external_point_complete or fitter._external_test is None:
        return {}
    saved_estimator = fitter._external_fold_estimator
    if saved_estimator is not None and saved_estimator != fitter._fold_estimator():
        return {}
    saved_key, settings, stamp, previous_nll, fields = fitter._external_test
    if (stamp != riotools.input_stamp(args.filename)
            or saved_key != key or fields["ndfsat"] != fitter.ndfsat or not np.isfinite(nll)
            or not np.isclose(nll, previous_nll, rtol=1.e-12, atol=1.e-9)):
        return {}
    # Compare model, data, blinding and fit settings by default. Only
    # changes to output selection and replay controls are harmless here.
    presentation = {
        "outpath", "outname", "postfix", "verbose", "noColorLogger",
        "noFit", "externalPostfit", "externalPostfitResult", "noPostfitProfileBB",
        "mapping", "compositeMapping", "saveHists", "saveHistsPerProcess",
        "computeHistErrors", "computeHistCov",
        "computeHistErrorsPerProcess", "computeHistImpacts", "computeHistGaussianImpacts",
        "computeVariations", "doImpacts", "globalImpacts", "gaussianGlobalImpacts",
    }
    current = {k: str(v) for k, v in vars(args).items() if k not in presentation}
    if current != {k: v for k, v in settings.items() if k not in presentation}:
        return {}
    if fitter._fold_debias_active() and (
        "mcstat_gof_pvalue" not in fields or fields.get("mcstat_gof_q") != fields["chi2"]
    ):
        return {}
    if fitter.mcstat_debias_active and "mcstat_gof_pvalue" not in fields:
        return {}
    return fields


def _run_single_jax_dataset(
    fitter: Any,
    indata: Any,
    args: Any,
    *,
    dataset_kind: str,
    nobs: np.ndarray,
    varnobs: Optional[np.ndarray],
    do_blinding: bool,
    mappings: Sequence[Any] = (),
    toy_rng: Optional[np.random.Generator] = None,
    result_key: Optional[str] = None,
) -> dict[str, Any]:
    fitter.defaultassign()
    # Apply --expectSignal if requested (sets initial POI values before Asimov/fit)
    if args.expectSignal:
        for pname, val_s in args.expectSignal:
            if pname not in fitter._parm_to_idx:
                raise ValueError(
                    f"Unknown parameter {pname!r} passed to --expectSignal "
                    f"(available parameters: {list(fitter.parms)})"
                )
            # Model constructors own any internal coordinate transforms.
            if pname in getattr(fitter.param_model, "_expect_signal_names", ()):
                continue
            val = float(val_s)
            idx = fitter._parm_to_idx[pname]
            if idx < fitter.npoi and not fitter.allowNegativeParam:
                if val < 0.0:
                    raise ValueError(
                        f"--expectSignal {pname} {val} requires --allowNegativeParam when value < 0"
                    )
                x_val = float(np.sqrt(val))
            else:
                x_val = val
            # Model priors take precedence over a signal default. Only
            # --setConstraintMinimum below explicitly moves a prior.
            if (idx < fitter.nparams and fitter.cw_np[idx] > 0.
                    and getattr(fitter.param_model, "prior_means", None) is not None):
                continue
            fitter.x[idx] = x_val
            fitter.x0[idx] = x_val
    # Apply --setConstraintMinimum (sets BOTH x0 and x BEFORE Asimov generation!)
    if args.setConstraintMinimum:
        for pname, val_s in args.setConstraintMinimum:
            if pname not in fitter._parm_to_idx:
                raise RuntimeError(
                    f"Unknown parameter {pname!r} passed to --setConstraintMinimum "
                    f"(available parameters: {list(fitter.parms)})"
                )
            val = float(val_s)
            idx = fitter._parm_to_idx[pname]
            fitter.x0[idx] = val
            fitter.x[idx] = val

    # Disarm blinding before Asimov generation (1:1 with upstream defaultassign()),
    # The frame selects offsets for blinded fits only. Keep Asimov fits disarmed.
    if do_blinding:
        fitter.blinding.arm(False)

    if dataset_kind == "asimov":
        asimov_obs = np.asarray(fitter.expected_yield(profile=False, full=False), dtype=np.float64)
        # The generated data carry no observed sum of squared weights.
        # set_nobs uses the expectation, or MC variances when requested.
        fitter.set_nobs(asimov_obs, None)
    else:
        fitter.set_nobs(nobs, varnobs)
        if dataset_kind == "toy":
            # Draw after all defaults and CLI overrides. Resetting here would
            # discard both the nuisance centres and the sampled beta0.
            fitter.toyassign(
                toy_rng,
                randomize_parameters=bool(args.toysRandomizeParameters),
                syst_randomize=args.toysSystRandomize,
            )

    # Save observed & prefit mapping histograms BEFORE arming blinding or fitting (1:1 upstream)
    mappings_out: dict[str, Any] = {}
    if args.saveHists and mappings:
        _save_observed_hists(mappings, fitter, mappings_out)
        _save_hists(args, mappings, fitter, mappings_out, prefit=True, profile=False)

    if do_blinding and dataset_kind == "data":
        fitter.blinding.arm(True)

    # Save the actual starting values before loading an external seed.
    # In frequentist toys x0 contains fluctuated auxiliary observations.
    prefit_x = np.asarray(fitter.x, dtype=np.float64).copy()

    # Restore external postfit / snapshot parameters (and optional covariance) before fitting or --noFit
    if args.externalPostfit is not None:
        fitter.load_fitresult(
            args.externalPostfit,
            args.externalPostfitResult,
            profile=not bool(args.noPostfitProfileBB),
        )

        if args.noFit and not args.prefitOnly and fitter.constraints:
            fitter._check_saved_constraint_point()

    if args.covMode is None:
        # A saved Fisher matrix already gives the inverse curvature needed
        # for an ordinary response. Sandwich fits still need explicit options.
        saved = fitter._external_cov_options
        if (fitter.external_cov_loaded and saved.get("covMode") == "fisher"
                and saved.get("mcStatDebias", "none") == "none"):
            logger.info("Using the saved Fisher covariance for --noFit")
            fitter.covMode = fitter._covMode_requested = "fisher"
        args.covMode = fitter._covMode_requested

    # Build Verus-verified fit dispatch plan (enforces zero silent fallbacks across
    # --covMode, --mcStatDebias, --externalPostfit/--snapshot + --noFit, --globalImpacts).
    dispatch_req = _vd.FitDispatchRequest(
        cov_mode=_vd.CovMode(str(args.covMode)),
        debias_mode=_vd.DebiasMode(str(args.mcStatDebias)),
        debias_cov_mode=_vd.DebiasCovMode(str(args.mcStatDebiasCov)),
        has_folds=bool(getattr(fitter, "_fold_debias_active", lambda: False)()),
        has_mcstat_m=bool(getattr(fitter, "mcstat_M", None) is not None),
        want_global_impacts=bool(args.globalImpacts and not args.prefitOnly),
        global_impacts_ok=True,
        has_external_postfit=(args.externalPostfit is not None),
        external_has_cov=bool(getattr(fitter, "external_cov_loaded", False)),
        no_fit=bool(args.noFit),
        prefit_only=bool(args.prefitOnly),
        no_hessian=bool(args.noHessian),
        no_edm=bool(args.noEDM),
        is_asimov=(dataset_kind == "asimov"),
    )
    plan = _vd.build_fit_dispatch_plan(dispatch_req)

    npar = fitter.npar
    npoi = fitter.npoi
    npou = fitter.npou
    nsyst = fitter.nsyst
    all_names = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in fitter.parms]
    poi_names = all_names[:npoi]

    def profile_targets(request):
        if request is None:
            return []
        targets = []
        for name in request or poi_names:
            index = fitter._parm_to_idx.get(name)
            if index is None:
                logger.warning("Skipping unknown profile parameter %s", name)
            elif fitter.frozen_mask[index]:
                logger.warning("Skipping frozen profile parameter %s", name)
            else:
                targets.append(name)
        return targets

    scan_targets = profile_targets(args.scan)
    if scan_targets and not (plan.run_minimize or plan.recompute_cov):
        # A missing external row can still have a positive prefit variance.
        # It cannot set the range of a postfit likelihood scan.
        if not fitter.external_cov_loaded:
            raise ValueError("--scan needs a fitted covariance. Supply it or enable its computation.")
        missing = [name for name in scan_targets
                   if not fitter.external_cov_mask[fitter._parm_to_idx[name]]]
        if missing:
            raise ValueError(f"External covariance missing for scan parameters {missing}")
    sig_targets = profile_targets(args.significance)
    # A covariance recovered at a saved minimum assumes the same free set,
    # even when no likelihood scan or projection was requested.
    if args.noFit and (plan.recompute_cov or scan_targets or sig_targets
                       or args.computeSaturatedProjectionTests or args.globalAsymImpacts):
        if ((fitter._external_frozen_mask is not None
             and not np.array_equal(fitter._external_frozen_mask, fitter.frozen_mask))
                or (fitter.external_cov_loaded
                    and np.any(fitter.external_cov_mask & fitter._external_covariance_conflicts()))):
            raise ValueError("A saved profile or covariance calculation requires compatible variances "
                             "and the same frozen parameters. Refit after changing the selection.")
        fitter._check_external_response()
    syst_names = all_names[npoi + npou :]

    prefit_var = np.where(fitter.cw_np > 0.0, 1.0 / np.where(fitter.cw_np > 0.0, fitter.cw_np, 1.0), 0.0)
    if args.prefitUnconstrainedNuisanceUncertainty > 0.0:
        uncon = fitter.cw_np == 0.0
        prefit_var = np.where(uncon, float(args.prefitUnconstrainedNuisanceUncertainty) ** 2, prefit_var)

    # For Asimov datasets with MC-stat de-biasing, recentre the objective and switch covMode to fisher
    is_asimov_debiased = (dataset_kind == "asimov") and plan.debias_active
    if is_asimov_debiased:
        fitter.set_mcstat_asimov(True)

    lcurve_out: dict[str, Any] = {}
    try:
        if not args.prefitOnly:
            if args.lCurveScan:
                tau_values, l_curve_values = l_curve_scan_tau(fitter)
                k_t, s_t = _make_1d_integer_hist_spec(tau_values, "step", "tau")
                k_l, s_l = _make_1d_integer_hist_spec(l_curve_values, "step", "lcurve")
                lcurve_out[k_t] = s_t
                lcurve_out[k_l] = s_l
            if args.lCurveOptimize:
                best_tau, max_curvature = l_curve_optimize_tau(fitter)
                k_t, s_t = _make_1d_integer_hist_spec([best_tau], "best", "tau")
                k_l, s_l = _make_1d_integer_hist_spec([max_curvature], "best", "lcurve")
                lcurve_out[k_t] = s_t
                lcurve_out[k_l] = s_l

        # An in-memory zero may be the default or the disabled-EDM sentinel.
        # Report a distance only when this dataset actually evaluated it.
        edm_disabled = args.noEDM or args.noHessian
        edm_evaluated = plan.run_minimize or plan.recompute_cov
        if plan.run_minimize:
            method = args.minimizerMethod
            if method in ("tf-trust-exact", "tf-trust-ncg", "tf-trust-krylov"):
                method = method[3:]
            if not fitter.constraints and method == "trust-krylov" and npar <= 128:
                method = "trust-exact"
            maxiter = int(args.minimizerMaxiter) if args.minimizerMaxiter is not None else None
            fitter.minimize(
                method=method,
                maxiter=maxiter,
                mcstat_warm_start=(plan.restore_snapshot == _vd.SnapshotRestoreMode.NONE),
                no_hessian=bool(args.noHessian),
                no_edm=bool(args.noEDM),
            )
        elif plan.recompute_cov:
            # --noFit with snapshot (or no external cov): Verus plan mandates recomputing cov/EDM
            fitter.compute_postfit_covariances(cov_mode=plan.effective_cov_mode.value)
            fitter.status = 0
        elif (args.noFit and fitter.external_cov_loaded and plan.debias_active
              and plan.use_sandwich_cov and (scan_targets or sig_targets)):
            missing = [name for name in scan_targets + sig_targets
                       if not fitter.external_cov_mask[fitter._parm_to_idx[name]]]
            if missing:
                raise ValueError(f"External covariance missing for profile parameters {missing}")
            fitter.compute_postfit_covariances(
                cov_mode=plan.effective_cov_mode.value, keep_external_cov=True
            )
            edm_evaluated = True

        nll_red = float(fitter.reduced_nll())
        edm = float(fitter.edmval) if edm_evaluated and not edm_disabled else np.nan
        # A Hessian at a saved point can be positive even after an interrupted
        # fit. In a local quadratic model the squared distance in standard
        # deviations is 2 EDM.
        # An inverse residual covariance can magnify a small shift along a
        # fitted direction. The score projection removes those directions.
        check_distance = args.noFit and edm_evaluated and not edm_disabled
        distance_tol = POSTFIT_DISTANCE_TOL
        if check_distance and not fitter._uses_score_chi2():
            distance_tol = 1.e-4
        displaced = check_distance and not 0. <= edm <= .5 * distance_tol**2
        if displaced:
            logger.warning("Recalculated EDM does not establish a minimum within %.2g sigma. "
                           "Refit this dataset before using postfit results.", distance_tol)
        # A copy without an EDM check cannot promote an unfinished fit.
        unfinished = args.noFit and fitter._external_point_failed and (not edm_evaluated or edm_disabled)
        status = 1 if displaced or unfinished else int(getattr(fitter, "status", 0))
        cov_raw = np.asarray(
            getattr(fitter, "cov", np.zeros((npar, npar), dtype=np.float64)),
            dtype=np.float64,
        )
        covstatus = 3 if (status == 0 and np.all(np.isfinite(cov_raw)) and np.any(np.diag(cov_raw) > 0.0)) else 0

        params_rep, cov_rep = _reported_params_and_cov(
            fitter.x,
            cov_raw,
        )
        variances_rep = np.maximum(np.diag(cov_rep), 0.0)

        systgroups = [g.decode("utf-8") if isinstance(g, bytes) else str(g) for g in indata.systgroups]
        systgroupidxs = [list(map(int, idxs)) for idxs in indata.systgroupidxs]

        write_cov = (not bool(args.noHessian)) or bool(getattr(fitter, "external_cov_loaded", False))
        if plan.run_minimize and not write_cov:
            # A missing uncertainty must not look like an exact measurement.
            variances_rep.fill(np.nan)
            covstatus = 0
        if args.noFit and not args.prefitOnly and not plan.recompute_cov:
            # Never turn prefit entries left over from a partial or parameter-only
            # snapshot into a complete covariance on a subsequent reload.
            partial_for_hists = False
            if not fitter.external_cov_loaded:
                write_cov = False
                variances_rep.fill(np.nan)
            else:
                missing = ~fitter.external_cov_mask
                changed = fitter._external_covariance_conflicts()
                # A transfer between different observables can introduce
                # new nuisance parameters. defaultassign() supplied their
                # independent prefit variances before load_fitresult().
                partial_for_hists = bool(
                    missing.any() and not missing.all()
                    and not np.any(changed & ~missing)
                )
                if np.any(changed & ~missing):
                    logger.warning("Saved variances are invalid or incompatible with the current frozen parameters")
                if np.any(missing | changed):
                    write_cov = False
                    variances_rep[missing | changed] = np.nan
            if not write_cov:
                covstatus = 0
                logger.warning("No complete postfit covariance available for this result")
            histograms = bool(args.saveHists and mappings)
            split_impacts = args.doImpacts or args.globalImpacts or (histograms and args.computeHistImpacts)
            need_complete = (split_impacts or args.gaussianGlobalImpacts
                             or (args.globalAsymImpacts and args.globalAsymImpactsLinearWarmstart)
                             or (histograms and args.computeHistGaussianImpacts))
            propagate = histograms and (
                args.computeHistErrors or args.computeHistCov or args.computeVariations
                or (args.saveHistsPerProcess and args.computeHistErrorsPerProcess)
            )
            if not write_cov and (need_complete or (propagate and not partial_for_hists)):
                raise ValueError("Requested impacts or histogram uncertainties require a complete postfit covariance")
            if propagate and partial_for_hists:
                fixed = missing & fitter.frozen_mask
                if np.any(fixed):
                    # Missing rows come from the independent diagonal prefit
                    # matrix. New fixed parameters have no fitted variation.
                    fitter.cov[fixed, fixed] = 0.
                    logger.warning("Holding %d missing frozen parameters fixed in histogram transfer",
                                   int(fixed.sum()))
                floating = missing & ~fitter.frozen_mask
                if np.any(floating):
                    logger.warning("Using independent prefit variances for %d parameters missing from the "
                                   "saved fit in histogram uncertainties and variations", int(floating.sum()))
                    zero = np.flatnonzero(floating & (np.diag(fitter.cov) == 0.))
                    if zero.size:
                        names = ", ".join(all_names[i] for i in zero[:8])
                        logger.warning("%d missing floating parameters have zero prefit variance "
                                       "and contribute no uncertainty (%s%s). Check their priors.",
                                       zero.size, names, ", ..." if zero.size > 8 else "")
            profile_chi2 = (histograms and not args.noChi2 and not args.noPostfitProfileBB
                            and not fitter._uses_score_chi2())
            if write_cov and (need_complete or profile_chi2):
                fitter._check_external_response()
            if split_impacts:
                _prepare_external_impacts(fitter, args, plan)
        out: dict[str, Any] = {
            "param_names": all_names,
            "poi_names": poi_names,
            "syst_names": syst_names,
            "params": params_rep,
            "variances": variances_rep,
            "prefit_params": prefit_x,
            "prefit_variances": prefit_var,
            "cov": cov_rep if write_cov else None,
            "nllvalreduced": nll_red,
            "edmval": edm,
            "status": status,
            "covstatus": covstatus,
            "postfit_profile": False,
        }
        if args.fullNll:
            out["nllvalfull"] = nll_red + fitter.full_nll_offset()
        min_rec = fitter.get_minimizer_record() if hasattr(fitter, "get_minimizer_record") else None
        if min_rec is not None:
            out["minimizer_result"] = min_rec
            out["minimizer_status"] = {
                k: min_rec[k]
                for k in (
                    "method",
                    "status",
                    "success",
                    "nit",
                    "nfev",
                    "message",
                    "optimality",
                    "barrier_parameter",
                    "constr_violation",
                    "multipliers",
                )
                if k in min_rec
            }

        # A saved sandwich covariance contains no inverse curvature. If
        # needed, recover it once for the parameter and histogram outputs.
        gaussian_response = None
        if ((plan.debias_active or plan.use_sandwich_cov)
                and not args.prefitOnly and fitter.external_cov_loaded
                and fitter.cov_curv is None and (args.gaussianGlobalImpacts or
                (args.saveHists and mappings and args.computeHistGaussianImpacts))):
            gaussian_response = fitter._global_impact_response()

        if not args.prefitOnly and (args.doImpacts or args.globalImpacts or args.gaussianGlobalImpacts):
            noi_indices = [npoi + npou + int(i) for i in indata.noiidxs if 0 <= int(i) < nsyst]
            target_indices = list(range(npoi)) + noi_indices
            target_names = [all_names[i] for i in target_indices]
            out["impact_target_names"] = target_names
            grp_labels = (
                list(fitter.traditional_impact_group_labels(has_mcstat_extra=bool(plan.debias_active and getattr(fitter, "mcstat_extra_var", None) is not None)))
                if hasattr(fitter, "traditional_impact_group_labels")
                else list(systgroups) + ["stat"] + (["binByBinStat"] if bool(fitter.bbstat.enabled) else [])
            )
            if args.doImpacts:
                trad_cov = (
                    getattr(fitter, "cov_curv", None)
                    if (plan.debias_active and getattr(fitter, "cov_curv", None) is not None)
                    else cov_rep
                )
                trad_bread = (
                    getattr(fitter, "bread", None)
                    if ((not plan.use_sandwich_cov) or plan.debias_active)
                    else None
                )
                trad_mcstat_extra = getattr(fitter, "mcstat_extra_var", None) if plan.debias_active else None
                frozen_arr = np.asarray(
                    getattr(fitter, "frozen_mask", np.zeros(npar, dtype=bool)),
                    dtype=bool,
                )
                stat_idx = [
                    i
                    for i in range(npar)
                    if (not bool(frozen_arr[i]))
                    and (i < npoi + npou or float(fitter.cw_np[i]) == 0.0)
                ]
                cov_stat: Optional[np.ndarray] = None
                cov_stat_no_bbb: Optional[np.ndarray] = None
                bb_enabled = bool(getattr(getattr(fitter, "bbstat", None), "enabled", False))
                if trad_bread is not None:
                    cov_stat = np.zeros((npar, npar), dtype=np.float64)
                    if stat_idx:
                        cov_stat[np.ix_(stat_idx, stat_idx)] = _invert_sym_block(
                            trad_bread[np.ix_(stat_idx, stat_idx)]
                        )
                    if bb_enabled and hasattr(fitter, "hess_stat_no_bbb"):
                        h_no_bbb = fitter.hess_stat_no_bbb(
                            stat_idx, at_centres=bool(args.noPostfitProfileBB)
                        )
                        cov_stat_no_bbb = np.zeros((npar, npar), dtype=np.float64)
                        if stat_idx and h_no_bbb is not None:
                            cov_stat_no_bbb[np.ix_(stat_idx, stat_idx)] = _invert_sym_block(h_no_bbb)
                imp_mat, _, grp_mat, grp_labels = _compute_traditional_impacts(
                    trad_cov,
                    target_indices=target_indices,
                    npoi=npoi,
                    npou=npou,
                    nsyst=nsyst,
                    systgroups=systgroups,
                    systgroupidxs=systgroupidxs,
                    constrained_mask=(fitter.cw_np > 0.0),
                    bread=trad_bread,
                    frozen_mask=frozen_arr,
                    cov_stat=cov_stat,
                    cov_stat_no_bbb=cov_stat_no_bbb,
                    bin_by_bin_stat=bb_enabled,
                    mcstat_extra_var=trad_mcstat_extra,
                )
                out["impacts"] = imp_mat
                out["impact_labels"] = all_names
                out["impacts_grouped"] = grp_mat
                out["impact_group_labels"] = grp_labels
            if args.globalImpacts:
                gi_err: Optional[Exception] = None
                gmat = None
                ggrp = None
                g_labels = list(grp_labels)
                try:
                    if not hasattr(fitter, "global_impacts_parms"):
                        raise RuntimeError("Fitter does not expose global_impacts_parms()")
                    gi_cov = getattr(fitter, "cov_curv", None) if (plan.debias_active or plan.use_sandwich_cov) else None
                    gi_extra = getattr(fitter, "mcstat_extra_var", None) if (plan.debias_active or plan.use_sandwich_cov) else None
                    gi = fitter.global_impacts_parms(cov=gi_cov, mcstat_extra_var=gi_extra)
                    if isinstance(gi, tuple) and len(gi) == 2:
                        gmat = np.asarray(gi[0], dtype=np.float64)
                        ggrp = np.asarray(gi[1], dtype=np.float64)
                        g_labels = (
                            list(fitter.global_impact_group_labels(has_mcstat_extra=(gi_extra is not None)))
                            if hasattr(fitter, "global_impact_group_labels")
                            else list(grp_labels)
                        )
                    elif isinstance(gi, dict) and gi.get("impacts") is not None:
                        gmat = np.asarray(gi["impacts"], dtype=np.float64)
                        ggrp = np.asarray(gi["grouped"], dtype=np.float64) if gi.get("grouped") is not None else None
                        g_labels = list(gi.get("group_names", grp_labels))
                    else:
                        raise RuntimeError(f"Unexpected return value from global_impacts_parms(): {type(gi)!r}")
                    if not np.all(np.isfinite(gmat)) or (ggrp is not None and not np.all(np.isfinite(ggrp))):
                        raise RuntimeError("Non-finite values produced by global_impacts_parms()")
                    gi_ok = True
                except Exception as exc:
                    gi_ok = False
                    gi_err = exc

                # Verus-verified zero-silent-fallback enforcement: NEVER fall back to traditional impacts!
                gi_plan = _vd.build_fit_dispatch_plan(
                    _vd.FitDispatchRequest(
                        cov_mode=dispatch_req.cov_mode,
                        debias_mode=dispatch_req.debias_mode,
                        debias_cov_mode=dispatch_req.debias_cov_mode,
                        has_folds=dispatch_req.has_folds,
                        has_mcstat_m=dispatch_req.has_mcstat_m,
                        want_global_impacts=True,
                        global_impacts_ok=gi_ok,
                        has_external_postfit=dispatch_req.has_external_postfit,
                        external_has_cov=dispatch_req.external_has_cov,
                        no_fit=dispatch_req.no_fit,
                        prefit_only=dispatch_req.prefit_only,
                        no_hessian=dispatch_req.no_hessian,
                        no_edm=dispatch_req.no_edm,
                        is_asimov=dispatch_req.is_asimov,
                    )
                )
                if gi_plan.abort_on_global_impacts_failure or gi_plan.global_impacts_outcome == _vd.GlobalImpactsOutcome.HARD_ERROR:
                    raise RuntimeError(
                        f"--globalImpacts failed (Verus dispatch forbids silent fallback to traditional impacts): {gi_err}"
                    ) from gi_err

                assert gmat is not None
                out["global_impacts"] = gmat
                out["global_impact_labels"] = all_names if gmat.shape[1] == len(all_names) else syst_names
                if ggrp is not None:
                    out["global_impacts_grouped"] = ggrp
                    out["global_impact_group_labels"] = g_labels
            if args.gaussianGlobalImpacts:
                gg_mat, gg_grp = fitter.gaussian_global_impacts_parms(cov=gaussian_response)
                out["gaussian_global_impacts"] = np.asarray(gg_mat, dtype=np.float64)
                out["gaussian_global_impact_labels"] = all_names
                out["gaussian_global_impacts_grouped"] = np.asarray(gg_grp, dtype=np.float64)
                out["gaussian_global_impact_group_labels"] = fitter.gaussian_global_impact_group_labels()

        if args.globalAsymImpacts:
            labels, values, groups, grouped = fitter.global_asym_impacts_parms(
                include=args.globalAsymImpactsInclude, exclude=args.globalAsymImpactsExclude,
                sigma=args.globalAsymImpactsSigma,
                linear_warmstart=args.globalAsymImpactsLinearWarmstart,
            )
            for key, names, shifts in (("global_impacts_asym", labels, values),
                                      ("global_impacts_asym_grouped", groups, grouped)):
                axes = [
                    {"kind": "str", "labels": [s.decode() for s in names], "name": "impacts"},
                    {"kind": "regular", "bins": 2, "start": -2., "stop": 2., "name": "downUpVar"},
                    {"kind": "str", "labels": all_names, "name": "parms"},
                ]
                out[key] = _make_hist_spec(key, axes, shifts)

        if (not args.prefitOnly) and args.saveHists and mappings:
            # A fresh fit leaves beta at the conditional optimum. Use the same
            # auxiliary centres as a reload with profiling disabled, for all
            # histogram outputs, without changing the fitted state.
            fixed_bb = bool(args.noPostfitProfileBB and fitter.bbstat.enabled)
            chi2_available = status == 0 and write_cov
            if not args.noPostfitProfileBB:
                score_only = fitter._uses_score_chi2() and (
                    plan.run_minimize or (args.noFit and not fitter.external_cov_loaded
                                          and fitter._external_point_complete)
                )
                chi2_available = status == 0 and (write_cov or score_only)
            with (fitter._profile_state() if fixed_bb else nullcontext()):
                if fixed_bb:
                    fitter.bbstat.beta_default_assign()
                _save_hists(
                    args, mappings, fitter, mappings_out,
                    prefit=False, profile=not bool(args.noPostfitProfileBB),
                    gaussian_response=gaussian_response,
                    chi2_available=chi2_available,
                )

        if args.computeSaturatedProjectionTests and status != 0:
            logger.warning("Skipping saturated projection tests because the nominal fit failed. "
                           "Refit this dataset before interpreting likelihood ratios.")
        elif args.computeSaturatedProjectionTests:
            eligible = False
            for mapping in mappings:
                eligible |= _save_saturated_projection(args, mapping, fitter, mappings_out)
            if not eligible:
                logger.warning("No projected data mappings support saturated tests.")
        if mappings_out:
            out["mappings"] = mappings_out
        if lcurve_out:
            out.update(lcurve_out)

        if not (args.noChi2 or args.prefitOnly or fitter.constraints):
            if status != 0:
                logger.warning("Omitting the saturated goodness of fit because the fit did not converge.")
            elif not args.noFit:
                out.update(fitter.saturated_test(nll_red, no_hessian=args.noHessian))
            elif write_cov and fitter.external_cov_loaded:
                out.update(_replay_saturated(fitter, args, result_key, nll_red))
        if "ndfsat" in out:
            # The stock plotter selects the calibrated q and p-value only
            # on a saturated path. Without q it doubles nllvalreduced,
            # which would include the unbinned density in a joint fit.
            out["postfit_profile"] = not args.noPostfitProfileBB and (
                not fitter.unbinned_terms or "mcstat_gof_q" in out
            )
            if not out["postfit_profile"]:
                out["chi2_saturated"] = out["chi2"]
                out["ndf_saturated"] = out["ndfsat"]
                if "mcstat_gof_pvalue" in out:
                    out["mcstat_pvalue_saturated"] = out["mcstat_gof_pvalue"]

        if args.significance is not None:
            if status != 0:
                logger.warning("Omitting significance because the nominal fit did not converge.")
            else:
                estimates = {}
                for target in sig_targets:
                    try:
                        estimates[target] = fitter.significance(target)
                    except ProfileFitError as exc:
                        logger.warning("Omitting significance for %s. %s", target, exc)
                if estimates or not sig_targets:
                    out["significance"] = estimates

        if args.scan is not None:
            scans_out = {}
            for t in scan_targets:
                scans_out[t] = fitter.nll_scan_result(
                    t, n_points=int(args.scanPoints), scan_range=float(args.scanRange)
                )
                edms = scans_out[t]["edms"]
                if edm_disabled:
                    edms.fill(np.nan)
                else:
                    # A reload can skip the central fit but run all off-centre fits.
                    edms[edms.size // 2] = edm
            out["scans"] = scans_out

        return out
    finally:
        if is_asimov_debiased:
            fitter.set_mcstat_asimov(False)


def _configure_logging(verbose: int) -> None:
    """Configure buffered logging for rabbit loggers while silencing JAX internal DEBUG spam."""
    level = {0: logging.CRITICAL, 1: logging.ERROR, 2: logging.WARNING, 3: logging.INFO, 4: logging.DEBUG}[
        int(verbose)
    ]
    fmt = logging.Formatter("%(levelname)s [rabbit_fit] %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    # Buffer DEBUG/INFO log records in memory (flushed on WARNING+ or capacity or at exit)
    # so writing verbose logs to networked filesystems (e.g. Ceph) never stalls execution.
    mem_handler = logging.handlers.MemoryHandler(
        capacity=256,
        flushLevel=logging.WARNING,
        target=stream_handler,
        flushOnClose=True,
    )

    def _safe_flush() -> None:
        try:
            st = getattr(stream_handler, "stream", None)
            if st is not None and not getattr(st, "closed", False):
                mem_handler.flush()
            else:
                mem_handler.buffer.clear()
        except Exception:
            pass

    atexit.register(_safe_flush)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    root.addHandler(mem_handler)

    for noisy in ("jax", "jax._src", "jaxlib", "absl", "h5py", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    for name in ("rabbit", "rabbit_fit", "rabbit_jax"):
        lg = logging.getLogger(name)
        lg.setLevel(level)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = make_parser()
    # Keep an omitted mode distinct from explicit --covMode observed until
    # an ordinary saved covariance has been read. Fresh fits keep the default.
    args = parser.parse_args(argv, namespace=argparse.Namespace(covMode=None))
    if args.covMode is None and not (args.noFit and args.externalPostfit
                                     and not args.prefitOnly and args.mcStatDebias == "none"):
        args.covMode = parser.get_default("covMode")
    _validate_supported_options(args, parser)
    if args.constraintActiveTol is not None:
        if not (np.isfinite(args.constraintActiveTol) and args.constraintActiveTol >= 0.):
            parser.error("--constraintActiveTol must be finite and nonnegative.")
    elif not args.constraints:
        # Keep the metadata of ordinary fits compatible with saved plot labels.
        args.constraintActiveTol = 1.e-5
    if any(t < -1 for t in args.toys):
        parser.error("-t expects -1 for Asimov, 0 for observations or a positive toy count.")
    # Every positive count starts at toy 1, so two counts overlap.
    if len({min(t, 1) for t in args.toys}) != len(args.toys):
        parser.error("-t accepts each dataset kind and a positive toy count at most once.")
    if args.computeSaturatedProjectionTests:
        if args.mcStatDebias == "continuousM":
            parser.error("Saturated projection tests are unbounded with --mcStatDebias continuousM.")
        if args.noFit and not args.externalPostfit:
            parser.error("Saturated projection tests need a fitted point. Supply --externalPostfit with --noFit.")
    if (args.noHessian and args.mcStatDebias != "none"
            and args.mcStatDebiasCov != "curvature"
            and (args.scan is not None or args.significance is not None)):
        parser.error("Adjusted MC-stat profiles require curvature. Remove --noHessian "
                     "when requesting --scan or --significance.")
    if args.prefitOnly and args.significance is not None:
        parser.error("--significance requires a postfit point. Remove --prefitOnly.")
    if args.scan is not None:
        if args.prefitOnly:
            parser.error("--scan requires a postfit point. Remove --prefitOnly.")
        if args.noHessian and not (args.noFit and args.externalPostfit):
            parser.error("--scan requires a postfit covariance. Remove --noHessian or use "
                         "--noFit with --externalPostfit and a saved covariance.")
        if args.scanPoints < 1:
            parser.error("--scanPoints must be positive.")
        if not np.isfinite(args.scanRange) or args.scanRange <= 0.:
            parser.error("--scanRange must be finite and positive.")
    _check_hessian_options(args, parser)
    _configure_logging(int(args.verbose))
    from rabbit_jax.response_shards import placement
    try:
        context = placement(args)
    except ValueError as exc:
        parser.error(str(exc))
    with context:
        return _run(args, parser, argv)


def _run(args, parser, argv):
    t0 = time.perf_counter()
    out_file = _resolve_outpath(args.outpath, args.outname, args.postfix)
    if args.snapshotFile is None and float(getattr(args, "snapshotInterval", 0.0) or 0.0) > 0.0:
        args.snapshotFile = str(out_file.with_name(f"{out_file.stem}_snapshot.hdf5"))

    read_mode = args.foldReadMode if args.mcStatDebias == "kfold" else "dense"
    indata = rinputdata.FitInputData(
        args.filename, pseudodata=args.pseudoData, fold_read_mode=read_mode,
        cache_fold_norms=args.mcStatFoldMaxDeviation > 0.,
    )

    if args.expectSignal and not args.allowNegativeParam:
        for pname, val_s in args.expectSignal:
            if float(val_s) < 0.0:
                raise ValueError(
                    f"--expectSignal {pname} {val_s} requires --allowNegativeParam when value < 0"
                )

    pm = rpm_helpers.load_models(
        args.paramModel or [["Mu"]], indata, expectSignal=args.expectSignal,
        allowNegativeParam=args.allowNegativeParam,
    )

    if args.computeSaturatedProjectionTests:
        if args.constraints or args.prefitOnly:
            parser.error("Saturated projection tests require unconstrained postfit results.")
        if not args.mapping:
            parser.error("Saturated projection tests need a projected data mapping (-m Project ...).")
    cons = rcons_helpers.load_constraints(args.constraints, indata) if args.constraints else None

    # Validate & instantiate mappings (default to BaseMapping if --saveHists with no -m)
    mapping_specs = list(args.mapping)
    if len(mapping_specs) == 0 and args.saveHists:
        mapping_specs = [["BaseMapping"]]
    mappings = rm_helpers.load_mappings(mapping_specs, indata)
    if args.compositeMapping and len(mappings) > 0:
        mappings = [rm_mapping.CompositeMapping(mappings)]

    # Validate & instantiate regularizers (-r/--regularization)
    regularizers = (
        rreg_helpers.load_regularizers(args.regularization, indata)
        if args.regularization
        else []
    )
    if (args.lCurveScan or args.lCurveOptimize) and len(regularizers) == 0:
        raise ValueError(
            "--lCurveScan and --lCurveOptimize require at least one regularizer (-r/--regularization)."
        )
    if args.globalAsymImpacts:
        if args.prefitOnly or (args.noFit and not args.externalPostfit):
            parser.error("--globalAsymImpacts requires a nominal fit or an external postfit.")
        if not np.isfinite(args.globalAsymImpactsSigma) or args.globalAsymImpactsSigma <= 0.:
            parser.error("--globalAsymImpactsSigma must be positive and finite.")

    # Match upstream jitCompile semantics: "auto"/"on" => True, "off" => False
    args.jitCompile = args.jitCompile != "off" and not bool(args.eager)
    if args.minimizerMethod == "trust-constr":
        if args.minimizerGtol is None:
            args.minimizerGtol = 1e-12
        if args.minimizerXtol is None:
            args.minimizerXtol = 1e-12
        if args.minimizerBarrierTol is None:
            args.minimizerBarrierTol = 1e-12

    # Generate offsets only when a data fit is requested.
    do_blinding = 0 in args.toys and not (len(args.unblind) == 1 and args.unblind[0] == ".*")

    fitter = rfitter.make_fitter(
        indata,
        pm,
        args,
        do_blinding=do_blinding,
        constraints=cons,
        regularizers=regularizers,
    )
    fitter.tau = float(args.regularizationStrength)
    if (args.noHessian and not args.noFit and not args.prefitOnly
            and args.saveHists and not args.noChi2 and not fitter._uses_score_chi2()):
        parser.error("This model needs a postfit covariance for histogram chi2. "
                     "Remove --noHessian or use --noChi2.")

    results_by_key: dict[str, dict[str, Any]] = {}
    for key, kind, obs, var, rng in _fit_datasets(args, indata):
        if key in results_by_key:
            raise ValueError(f"Duplicate fit result {key!r} requested")
        results_by_key[key] = _run_single_jax_dataset(
            fitter, indata, args,
            dataset_kind=kind, nobs=obs, varnobs=var, toy_rng=rng, result_key=key,
            do_blinding=do_blinding and kind == "data", mappings=mappings,
        )

    all_names = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in fitter.parms]
    poi_names = all_names[: fitter.npoi]
    syst_names = all_names[fitter.npoi + fitter.npou :]
    noi_names = [
        indata.systs[int(i)].decode("utf-8") if isinstance(indata.systs[int(i)], bytes) else str(indata.systs[int(i)])
        for i in indata.noiidxs
    ]
    meta = {
        "engine": "rabbit_verus_jax",
        "meta_info": riotools.make_meta_info_dict(args=args, argv=argv, repo_root=_REPO_ROOT),
        "meta_info_input": dict(getattr(indata, "metadata", {}) or {}),
        "pois": poi_names,
        "signals": poi_names,
        "frozen_parameters": list(fitter.frozen_params),
        "nois": noi_names,
        "procs": [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in indata.procs],
        "systs": syst_names,
        "systgroups": [g.decode("utf-8") if isinstance(g, bytes) else str(g) for g in indata.systgroups],
        "input_file": str(args.filename),
        "input_stamp": riotools.input_stamp(args.filename),
        "args": {k: str(v) for k, v in vars(args).items()},
    }

    copying = args.noFit and args.externalPostfit and (fitter.external_cov_loaded or args.noHessian or args.noEDM)
    meta["mcstat_fold_estimator"] = fitter._external_fold_estimator if copying else fitter._fold_estimator()
    if args.noFit and fitter._external_frozen_mask is not None:
        # Copying central values cannot establish a new minimum. Preserve
        # the source selection on overlapping parameters for the next load.
        meta["frozen_parameters"] = [
            name for name, fixed in zip(all_names, fitter._external_frozen_mask) if fixed
        ]
    if copying:
        # A transfer cannot change the likelihood that gave the saved point.
        meta["covariance_options"] = fitter._external_cov_options

    if args.nDevices > 1 or args.devices is not None:
        meta["response_devices"] = fitter.execution_config["response_devices"]
    info = riotools.write_fitresults_hdf5(out_file, results_by_key, meta)
    dt = time.perf_counter() - t0
    logger.info(
        f"Wrote {out_file} ({info['format']}, keys={list(results_by_key.keys())}) "
        f"in {dt:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
