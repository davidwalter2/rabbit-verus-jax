"""Verus-Verified FP64 JAX Profile-Likelihood Fitter (`JaxFitter`) — 1:1 replacement for `WMass/rabbit`.

ZERO TensorFlow dependency (`jax_enable_x64=True`).
Core statistical, morphing, Barlow-Beeston, constraint, and impact formulas are
generated directly from the Verus-verified SSA IR (`verus/` -> `_verified_kernels.py`).
"""

from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence

# Configure JAX/XLA memory defaults BEFORE importing jax so multi-GB tensors
# are never baked into compiled XLA executables, upfront BFC preallocation
# does not starve CUDA driver memory during CUBIN loading, and GPU GEMM
# autotuning does not allocate multi-GB redzone copies of logk/logk_folds.
os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "xla_gpu_autotune_level" not in os.environ.get("XLA_FLAGS", ""):
    _cur_xla = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (f"{_cur_xla} --xla_gpu_autotune_level=0").strip()

import h5py
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.optimize  # Preserve fitter.scipy.optimize for optimizer hooks.
from scipy.stats import norm as scipy_norm

from . import _verified_dispatch as _vd
from . import _verified_kernels as _vk
from . import loo as _loo
from . import sparse_loo as _sparse_loo
from . import direct_loo as _direct_loo
from . import unbinned_cf as _cf
from . import packed_hessian as _packed_hessian
from . import response_shards as _shards
from . import fold_input as _fold_input
from .direct_hessian import can_use_gauss_newton, gauss_newton_surrogate
from . import bin_dgemm as _bd
from .bbstat import JaxBinByBinStat, saturated_offset
from .bin_dgemm import _is_oom_error
# Preserve the callback and snapshot imports used by external optimizers.
from .minimization import (
    UnconstrainedMinimizerMixin,
    _FitterCallback as _FitterCallback,
    _write_snapshot_h5 as _write_snapshot_h5,
)
from .hybrid_logk import (
    HybridLogkSpec,
    build_hybrid_logk_from_host,
    hybrid_logk_matvec,
    hybrid_logk_rmatvec,
)
from .constraints import (
    CompositeConstraint,
    Constraint,
    _constraint_term_sizes,
    _constraint_violation,
    face_held_covariance,
    face_held_impacts,
    solve_trust_constr,
    validate_minimizer_method,
)
from .observables import ObservableUncertaintyMixin
from .diagnostics import (
    JaxBlinding,
    match_regexp_params,
    check_limit_covariance,
    check_profile_unblinded,
    compute_gaussian_limit,
    compute_likelihood_limit,
    saturated_snapshot_path,
)
from .io_and_aux import (
    JaxFitInputData,
    SparseTensorData,
    build_jax_external_terms,
    compute_external_nll,
)
from .mcstat import (
    _bound_fold_deviation,
    build_mcstat_M,
    check_mcstat_moment_variance,
    compute_mcstat_bb_compensator,
    continuous_m_penalty,
    jackknife_weights,
    kfold_jackknife_nll,
    mcstat_bb_noise_scales,
    mcstat_gof,
    mcstat_scan_adjustment,
    mcstat_split_meat,
    minimize_with_mcstat_warmstart,
    opt_out_low_kstat_fold_templates,
    sandwich_covariance,
    share_noisy_fold_templates,
    split_halves,
)
from . import preconditioning
from .param_models import (
    BASELINE_MODELS,
    CompositeParamModel,
    JaxParamModel,
    SaturatedProjectModel,
    load_model,
    load_models,
)

logger = logging.getLogger(__name__)

# Restrict the optional vmap to the built-in graph. Dotted plugins,
# including subclasses and children of a composite, may implement
# second derivatives with callbacks supporting one direction only.
_BATCHED_MODELS = frozenset((*BASELINE_MODELS.values(), SaturatedProjectModel))


def _can_batch_stationarity(model: JaxParamModel) -> bool:
    if type(model) is CompositeParamModel:
        return all(_can_batch_stationarity(child) for child in model.param_models)
    return type(model) in _BATCHED_MODELS


_CARD_VARIANCE = object()


class ProfileFitError(ValueError):
    """A likelihood-ratio test requires a converged fit at both points."""


class CurvatureError(ValueError):
    """The floating-parameter curvature cannot define a postfit covariance."""

    failed_block: Optional[np.ndarray] = None


@jax.jit
def _scan_cholesky(matrix, gradient):
    factor = jax.scipy.linalg.cho_factor(matrix, lower=True)
    return _vk.edm_dot_half(gradient, jax.scipy.linalg.cho_solve(factor, gradient))


def _default_options(**overrides: Any) -> SimpleNamespace:
    defaults = dict(
        earlyStopping=20,
        stallRelTol=0.0,
        maxRestarts=-1,
        noBinByBinStat=False,
        binByBinStatMode="lite",
        binByBinStatType="automatic",
        binByBinStatDynamic=False,
        minBBKstat=0.0,
        covarianceFit=False,
        chisqFit=False,
        chisqVariance=None,
        noHessian=False,
        noEDM=False,
        diagnostics=False,
        minimizerMethod="trust-exact",
        minimizerMaxiter=None,
        minimizerGtol=None,
        minimizerFtol=None,
        minimizerXtol=None,
        minimizerBarrierTol=None,
        prefitUnconstrainedNuisanceUncertainty=0.0,
        freezeParameters=[],
        setConstraintMinimum=[],
        unblind=[],
        blindingGroup=[],
        allowNegativeParam=True,
        precondition=False,
        preconditionBlocks="auto",
        jitCompile=True,
        nDevices=1,
        hvpBatch=None,
        covMode="observed",
        mcStatDebias="none",
        mcStatDebiasCov="sandwich",
        mcStatFoldBound=0.0,
        mcStatFoldBoundForm="taper",
        mcStatFoldBoundMode="taper",
        mcStatFoldMinKstat=0.0,
        mcStatFoldMaxDeviation=0.0,
        snapshotFile=None,
        snapshotInterval=0.0,
        constraints=[],
        expectSignal=None,
        globalImpactsFromJVP=True,
        activeTol=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _rabbit_half_mthetaalpha(theta: jax.Array, symmetric: bool) -> jax.Array:
    """Exact 1:1 `WMass/rabbit` C^2 `RabbitHalf` hinge (Verus-verified kernel)."""
    if symmetric:
        return theta
    return _vk.rabbit_half_mthetaalpha(theta)


def _saved_freeze_masks(meta, names, result, cov):
    """Return known frozen rows and any isolated stock prior entries to clear."""
    prior_rows = np.zeros(len(names), dtype=bool)
    if "frozen_parameters" in meta:
        return np.isin(names, meta["frozen_parameters"]), prior_rows
    # Older JAX fits already zeroed their frozen rows. Do not reinterpret
    # their literal parameter names as stock Rabbit regular expressions.
    if meta.get("engine") == "rabbit_verus_jax":
        return None, prior_rows
    info = meta.get("meta_info")
    args = info.get("args") if isinstance(info, dict) else None
    patterns = args.get("freezeParameters") if isinstance(args, dict) else None
    if not isinstance(patterns, (list, tuple, np.ndarray)):
        return None, prior_rows
    mask = np.isin(names, match_regexp_params(patterns, names))
    if cov is not None and np.any(mask) and "parms_prefit" in result:
        entry = result["parms_prefit"]
        pre = entry.get() if hasattr(entry, "get") else entry
        variances = pre.variances()
        # Stock Rabbit only overwrites the floating block of its prefit
        # matrix. Accept just that isolated, unchanged diagonal convention.
        if variances is not None and np.array_equal(pre.axes["parms"], names):
            for i in np.flatnonzero(mask):
                if (cov[i, i] > 0. and cov[i, i] == variances[i]
                        and np.count_nonzero(cov[i, :]) == np.count_nonzero(cov[:, i]) == 1):
                    prior_rows[i] = True
    return mask, prior_rows


class JaxFitter(ObservableUncertaintyMixin, UnconstrainedMinimizerMixin):
    """Pure-JAX FP64 1:1 equivalent of `rabbit.fitter.Fitter` (zero TensorFlow)."""

    def __init__(
        self,
        indata: JaxFitInputData,
        param_model: JaxParamModel,
        options: Optional[Any] = None,
        *,
        do_blinding: bool = False,
        constraints: Optional[Sequence[Constraint]] = None,
        regularizer: Optional[Callable[[jax.Array], jax.Array]] = None,
        regularizers: Optional[Sequence[Any]] = None,
    ) -> None:
        self.indata = indata
        self.param_model = param_model
        self.options = _default_options() if options is None else options
        _shards.check_placement(self.options)
        self.dtype = jnp.float64
        self.regularizer = regularizer
        self._regularizers: list[Any] = list(regularizers or [])
        self._regularizers_armed: bool = False
        self._tau: float = float(getattr(self.options, "regularizationStrength", 0.0) or 0.0)
        self.prefit_unconstrained_nuisance_uncertainty: float = float(
            getattr(self.options, "prefitUnconstrainedNuisanceUncertainty", 0.0) or 0.0
        )
        self._jit_kernels_built: bool = False
        self.constraints: list[Constraint] = list(constraints or [])

        # Validate likelihood flags matching upstream WMass/rabbit
        self.chisqFit = bool(getattr(self.options, "chisqFit", False))
        self.covarianceFit = bool(getattr(self.options, "covarianceFit", False))
        self.chisqVariance = getattr(self.options, "chisqVariance", None)
        if self.chisqVariance is not None and not self.chisqFit:
            raise ValueError(
                f"--chisqVariance {self.chisqVariance} only applies to --chisqFit: "
                "--covarianceFit takes the data covariance of the input, and the "
                "Poisson likelihood has no variance to choose."
            )
        if self.chisqFit and self.covarianceFit:
            raise ValueError("Cannot specify both --chisqFit and --covarianceFit.")
        if self.covarianceFit and getattr(indata, "data_cov_inv", None) is None:
            raise RuntimeError(
                "--covarianceFit needs a data covariance in the input tensor; "
                "use --chisqFit for uncorrelated data variances."
            )

        # Covariance, HVP batching, early-stopping, snapshot, and debiasing options
        self.covMode = str(getattr(self.options, "covMode", "observed") or "observed")
        if self.covMode not in ("observed", "fisher", "sandwich"):
            raise ValueError(
                f"Invalid --covMode {self.covMode!r}; expected 'observed', 'fisher', or 'sandwich'."
            )
        self._covMode_requested = self.covMode
        self.hvp_batch: Optional[int] = (
            int(getattr(self.options, "hvpBatch"))
            if getattr(self.options, "hvpBatch", None) is not None
            else None
        )
        self.earlyStopping = int(getattr(self.options, "earlyStopping", 20))
        self.stallRelTol = float(getattr(self.options, "stallRelTol", 0.0) or 0.0)
        self.max_restarts = int(getattr(self.options, "maxRestarts", -1))
        self.snapshot_file: Optional[str] = getattr(self.options, "snapshotFile", None)
        self.snapshot_interval = float(getattr(self.options, "snapshotInterval", 0.0) or 0.0)
        self.precondition = bool(getattr(self.options, "precondition", False))
        self.use_direct_hessian = not bool(getattr(self.options, "noDirectHessian", False))
        self.hessian_packing = getattr(self.options, "hessianPacking", "off")
        if self.hessian_packing not in ("off", "compact", "channel"):
            raise ValueError("--hessianPacking must be off, compact or channel")
        self._packing_support = None
        self.gn_warm_start = bool(getattr(self.options, "gnWarmStart", False))
        self.gn_warm_start_gtol = float(getattr(self.options, "gnWarmStartGtol", 1.e-1))
        self.gn_warm_start_maxiter = int(getattr(self.options, "gnWarmStartMaxiter", 150))
        if not np.isfinite(self.gn_warm_start_gtol) or self.gn_warm_start_gtol < 0.:
            raise ValueError("--gnWarmStartGtol must be finite and nonnegative")
        if self.gn_warm_start_maxiter < 1:
            raise ValueError("--gnWarmStartMaxiter must be at least 1")

        # Parameter layout: [param_model.params (npoi + npou) | indata.systs (nsyst)]
        self.npoi = int(param_model.npoi)
        self.npou = int(param_model.npou)
        self.nparams = int(param_model.nparams)
        self.nsyst = int(indata.nsyst)
        self.npar = self.nparams + self.nsyst

        pm_names = [
            p.decode("utf-8") if isinstance(p, bytes) else str(p)
            for p in getattr(param_model, "params", [])
        ]
        syst_names = [
            s.decode("utf-8") if isinstance(s, bytes) else str(s)
            for s in getattr(indata, "systs", [])
        ]
        self.parms = np.array(pm_names + syst_names, dtype=object)
        self.unbinned_terms = _cf.bind(
            getattr(indata, "unbinned_terms", None), self.parms,
            chunk=getattr(self.options, "unbinnedChunk", 0),
            mode=getattr(self.options, "unbinnedChunkMode", "graph"),
            delta_form=getattr(self.options, "unbinnedDeltaKernelForm", "auto"),
            corr_a_max=getattr(self.options, "unbinnedCorrAMax", None),
            corr_coeff_max=getattr(self.options, "unbinnedCorrCoeffMax", None),
        )
        if self.unbinned_terms:
            if getattr(self.options, "forceLinear", False):
                raise ValueError("--forceLinear is incompatible with unbinned terms")
            # The binned kernels do not contain the event likelihood. Keep
            # one tangent per pass to bound the memory used by candidate AD.
            self.use_direct_hessian = False
            self.hvp_batch = 1
            self._unbinned_buffers = tuple(t.operands() for t, _ in self.unbinned_terms)
        self._parm_to_idx = {nm: i for i, nm in enumerate(self.parms)}

        # Constraint weights cw over [ParamModel params | systs]
        cw_pm = np.zeros(self.nparams, dtype=np.float64)
        prior_sigmas = getattr(param_model, "prior_sigmas", None)
        if prior_sigmas is not None:
            ps = np.asarray(prior_sigmas, dtype=np.float64)
            if ps.shape != (self.nparams,):
                raise ValueError(f"param_model.prior_sigmas must have shape ({self.nparams},)")
            active = np.isfinite(ps) & (ps > 0.0)
            if active[:self.npoi].any() and not getattr(param_model, "allowNegativeParam", True):
                raise ValueError("Gaussian priors on POIs require allowNegativeParam=True")
            ps_fin = np.where(active, ps, 0.0)
            cw_pm[: ps.size] = np.asarray(
                _vk.prior_precision_from_sigma(jnp.asarray(ps_fin, dtype=self.dtype)),
                dtype=np.float64,
            )
        cw_syst = np.asarray(indata.constraintweights, dtype=np.float64).ravel()
        if cw_syst.size != self.nsyst:
            cw_syst = np.ones(self.nsyst, dtype=np.float64)
        self.cw_np = np.concatenate([cw_pm, cw_syst])
        self.cw = jnp.asarray(self.cw_np, dtype=self.dtype)

        # Defaults x0default, x, x0, frozen mask
        xparam_def = np.asarray(param_model.xparamdefault, dtype=np.float64).ravel()
        if xparam_def.size != self.nparams:
            xparam_def = np.ones(self.nparams, dtype=np.float64)
        prior_means = getattr(param_model, "prior_means", None)
        if prior_sigmas is not None and prior_means is not None:
            means = np.asarray(prior_means, dtype=np.float64)
            if means.shape != (self.nparams,) or not np.isfinite(means[cw_pm > 0]).all():
                raise ValueError(
                    f"param_model.prior_means must have shape ({self.nparams},) "
                    "with finite values for constrained parameters"
                )
            xparam_def = np.where(cw_pm > 0, means, xparam_def)
        self.x0default_np = np.concatenate([xparam_def, np.zeros(self.nsyst, dtype=np.float64)])
        for pname, val_s in getattr(self.options, "setConstraintMinimum", []) or []:
            pname_s = pname.decode("utf-8") if isinstance(pname, bytes) else str(pname)
            if pname_s not in self._parm_to_idx:
                raise RuntimeError(
                    f"Expect to find exactly one match for {pname_s!r} to set constraint minimum, "
                    f"but found 0 (available parameters: {list(self.parms)})"
                )
            self.x0default_np[self._parm_to_idx[pname_s]] = float(val_s)
        self.x = self.x0default_np.copy()
        self.x0 = self.x0default_np.copy()
        self.frozen_params: list[str] = []
        self.frozen_mask = np.zeros(self.npar, dtype=bool)
        self.cov = self.prefit_covariance()
        self.cov_curv: Optional[np.ndarray] = None
        self.bread: Optional[np.ndarray] = None
        self.mcstat_extra_var: Optional[np.ndarray] = None
        self.external_cov_loaded: bool = False
        self.external_cov_mask: Optional[np.ndarray] = None
        self._external_frozen_mask: Optional[np.ndarray] = None
        self._external_fold_estimator: Optional[str] = None
        self._external_point_failed = False
        self._external_point_complete = False
        self._external_test = None
        self._external_cov_options = {}
        self.minimizer_result: Any = None
        self._last_minimizer_method: str = ""
        self.status: int = 0
        self.edmval: float = 0.0

        # Allow negative POI transform (positivity squaring when False)
        self.allowNegativeParam = bool(getattr(param_model, "allowNegativeParam", True))

        # Blinding collaborator
        self.blinding = JaxBlinding(
            indata,
            param_model,
            enabled=bool(do_blinding),
            unblind=getattr(self.options, "unblind", ()),
            blinding_group=getattr(self.options, "blindingGroup", ()),
            frame=getattr(self.options, "blindingFrame", "auto"),
        )

        # Observations & variances
        self.nbins = int(indata.nbins)
        self.nbinsfull = int(getattr(indata, "nbinsfull", self.nbins))
        self.nobs_np = np.asarray(indata.data_obs, dtype=np.float64).ravel()[: self.nbins]
        self.varnobs_np: Optional[np.ndarray] = None
        # The card may carry a sum of squared event weights for plotting.
        # Only a diagonal Gaussian likelihood consumes those as variances.
        if self.chisqFit and getattr(indata, "data_var", None) is not None:
            self.varnobs_np = np.asarray(indata.data_var, dtype=np.float64).ravel()[: self.nbins]
        self.data_cov_inv_j: Optional[jax.Array] = (
            jnp.asarray(indata.data_cov_inv, dtype=self.dtype)
            if getattr(indata, "data_cov_inv", None) is not None
            else None
        )

        # MC nominal variance per bin (for --chisqVariance mc and BB compensator)
        sumw_np = np.asarray(indata.sumw, dtype=np.float64)
        sumw2_np = np.asarray(indata.sumw2, dtype=np.float64)
        self._sumw_np = sumw_np
        self._sumw2_np = sumw2_np
        self.mc_variance_np = (
            np.sum(sumw2_np[: self.nbins], axis=-1) if sumw2_np.ndim > 1 else sumw2_np[: self.nbins]
        )

        # Bin-by-bin statistical treatment
        self.bbstat = JaxBinByBinStat(
            indata,
            self.options,
            chisq_fit=self.chisqFit,
            covariance_fit=self.covarianceFit,
            data_cov_inv=self.data_cov_inv_j,
        )

        # Prepare dense or sparse norm arrays
        self.sparse = isinstance(indata.norm, SparseTensorData)
        if self.sparse:
            self._norm_sp: SparseTensorData = indata.norm
            _sparse_loo.init_support(self, self._norm_sp)
            self._norm_dense_np = self._norm_dense_j = None
        else:
            self._norm_dense_np = np.asarray(indata.norm, dtype=np.float64)
            self._norm_dense_j = jnp.asarray(self._norm_dense_np, dtype=self.dtype)

        self.symmetric_tensor = bool(getattr(indata, "symmetric_tensor", False))
        self.systematic_type = str(getattr(indata, "systematic_type", "log_normal"))
        self.nproc = int(indata.norm.shape[1])

        # MC-stat debiasing options & external terms
        self.mcStatDebias = str(getattr(self.options, "mcStatDebias", "none") or "none")
        self.mcStatDebiasCov = str(getattr(self.options, "mcStatDebiasCov", "sandwich") or "sandwich")
        self.mcstat_fold_bound = float(getattr(self.options, "mcStatFoldBound", 0.0) or 0.0)
        self.mcstat_fold_bound_form = str(
            getattr(
                self.options,
                "mcStatFoldBoundForm",
                getattr(self.options, "mcStatFoldBoundMode", "taper"),
            )
            or "taper"
        )
        if self.constraints and self.mcStatDebias != "none":
            raise ValueError("--constraints with MC-stat debiasing has no supported covariance")
        if self.chisqVariance == "mc":
            if self.bbstat.enabled or self.mcStatDebias != "none":
                raise ValueError(
                    "--chisqVariance mc would count MC statistics twice with bin-by-bin "
                    "statistics or MC-stat debiasing"
                )
            if not np.all(np.isfinite(self.mc_variance_np) & (self.mc_variance_np > 0)):
                raise ValueError("--chisqVariance mc requires positive finite MC variances")
        if self.mcStatDebias == "kfold" and self.mcStatDebiasCov == "dataPropagated":
            raise ValueError("dataPropagated covariance is only supported for continuousM")
        raw_ext = list(getattr(indata, "external_terms", []) or [])
        filtered_ext = []
        non_mcstat_ext = []
        self._mcstat_terms_raw = []
        for t in raw_ext:
            is_mc = bool(t.get("mcstat_variance") is not None) or str(t.get("name", "")).startswith("mcstat")
            if is_mc:
                self._mcstat_terms_raw.append(t)
                if self.mcStatDebias == "continuousM":
                    filtered_ext.append(t)
            else:
                filtered_ext.append(t)
                non_mcstat_ext.append(t)
        if self.mcStatDebias == "continuousM":
            if not self._mcstat_terms_raw:
                raise ValueError("continuousM requires an MC-stat moment term")
            conventions = getattr(indata, "mcstat_moment_variance", {})
            checked = []
            for term in self._mcstat_terms_raw:
                variance = conventions.get(str(term["name"]), term.get("mcstat_variance"))
                if term.get("mcstat_variance") not in (None, variance):
                    raise ValueError(f"Conflicting MC-stat variance metadata for {term['name']}")
                checked.append(dict(term, variance=variance))
            check_mcstat_moment_variance(checked, self.bbstat.enabled)
        self.external_terms = build_jax_external_terms(filtered_ext, self.parms, dtype=self.dtype)
        self.external_terms_non_mcstat = build_jax_external_terms(
            non_mcstat_ext, self.parms, dtype=self.dtype
        )
        self.mcstat_M: Optional[np.ndarray] = None
        if self.mcStatDebias == "continuousM" and self._mcstat_terms_raw:
            mapped_mc = []
            for t in self._mcstat_terms_raw:
                pnames = [
                    p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in t.get("params", [])
                ]
                idx = np.asarray([self._parm_to_idx[p] for p in pnames if p in self._parm_to_idx], dtype=np.int64)
                if idx.size == len(pnames) and idx.size > 0:
                    entry = dict(t)
                    entry["indices"] = idx
                    mapped_mc.append(entry)
            if len(mapped_mc) != len(self._mcstat_terms_raw):
                raise ValueError("Each MC-stat moment must name at least one fitted parameter")
            self.mcstat_M = build_mcstat_M(mapped_mc, self.npar)

        # Prepare logk on host CPU first (ZERO duplicate GPU allocation!),
        # run any k-fold host preprocessing in bounded chunks BEFORE uploading
        # a single compact (hybrid dense+BCSR or dense 2D) copy to GPU.
        self._has_logk = self.nsyst > 0 and getattr(indata, "logk", None) is not None
        lk_host_raw: Optional[np.ndarray] = None
        self._logk_is_sparse = False
        self._logk_dense_j: Optional[jax.Array] = None
        self._logk_obs_2d_j: Optional[jax.Array] = None
        self._logk_full_2d_j: Optional[jax.Array] = None
        self._logk_obs_hybrid_j: Optional[tuple[Any, ...]] = None
        self._logk_hybrid_spec: Optional[HybridLogkSpec] = None
        self._logk_obs_indptr_h: Optional[np.ndarray] = None
        self._logk_full_hybrid_j: Optional[tuple[Any, ...]] = None
        self._logk_full_hybrid_spec: Optional[HybridLogkSpec] = None
        self._logk_k_dim: int = 0
        self._force_hybrid_logk = bool(getattr(self.options, "forceHybridLogk", False))
        self._disable_hybrid_logk = bool(getattr(self.options, "disableHybridLogk", False))
        self._force_bin_dgemm = bool(getattr(self.options, "forceBinDgemm", False))

        if self._has_logk:
            if isinstance(indata.logk, SparseTensorData):
                lk_sp: SparseTensorData = indata.logk
                _sparse_loo.validate_response(self, lk_sp)
                self._logk_is_sparse = True
                # Keep large COO arrays in dynamic model inputs. Closing
                # over them embeds multi-gigabyte constants in each trace.
                self._sparse_logk = (
                    jnp.asarray(lk_sp.values, dtype=self.dtype),
                    jnp.asarray(lk_sp.indices[:, 1], dtype=jnp.int32),
                    jnp.asarray(lk_sp.indices[:, 0], dtype=jnp.int32),
                )
            else:
                lk_host_raw = np.asarray(indata.logk, dtype=np.float64)
                if not lk_host_raw.flags["C_CONTIGUOUS"]:
                    lk_host_raw = np.ascontiguousarray(lk_host_raw)
                k_dim = (
                    int(lk_host_raw.shape[-2] * lk_host_raw.shape[-1])
                    if (not self.symmetric_tensor and lk_host_raw.ndim == 4)
                    else int(lk_host_raw.shape[-1])
                )
                self._logk_k_dim = k_dim

        self._response_mesh = _shards.make_mesh(
            self.options, sparse=self.sparse or self._logk_is_sparse,
            nbins=self.nbins, response=self._has_logk)
        if self._response_mesh is not None and self.hessian_packing != "off":
            logger.warning("Multi-device fits use sharded Hessian products without support packing")
        self._tail_plan = self._tail_buffers = None

        def pack_response(array, nf, n, width, *, force=False):
            if self._response_mesh is not None:
                return _shards.distribute(
                    self._response_mesh, array, n_folds=nf, nbins=n,
                    nproc=self.nproc, k_dim=width, dense=self._disable_hybrid_logk)
            if self._disable_hybrid_logk:
                return None
            return build_hybrid_logk_from_host(
                array, n_folds=nf, nbins=n, nproc=self.nproc, k_dim=width,
                force=self._force_hybrid_logk or force)

        # K-fold debiasing tensors, packed before upload
        self._norm_folds_j: Optional[jax.Array] = None
        self._sumw2_folds_j: Optional[jax.Array] = None
        self._logk_folds_obs_2d_j: Optional[jax.Array] = None
        self._logk_folds_hybrid_j: Optional[tuple[Any, ...]] = None
        self._logk_folds_hybrid_spec: Optional[HybridLogkSpec] = None
        self._logk_folds_indptr_h: Optional[np.ndarray] = None
        self._logk_folds_j: Optional[Any] = None
        self._n_folds: Optional[int] = None
        self._jackknife_weights: Optional[tuple[float, float, float]] = None

        self._loo_empty = None
        self._use_loo = False
        self._has_shared_loo = False
        if self.mcStatDebias == "kfold" and getattr(indata, "norm_folds", None) is None:
            logger.warning("kfold requested without MC-stat folds. Debiasing is inactive.")
        if self.mcStatDebias == "kfold" and getattr(indata, "norm_folds", None) is not None:
            # With two folds the samples omitting the opposite fold *are*
            # the individual folds. This also holds for untagged old cards.
            convention = getattr(indata, "mcstat_fold_logk", None)
            self._use_loo = convention == "leave_one_out"
            if convention is None and len(indata.norm_folds) == 2:
                self._use_loo = True
                logger.warning(
                    "Untagged two-fold MC-stat card: applying delete-one debiasing "
                    "and counting only split variance in the BB correction."
                )
            elif (convention is None and len(indata.norm_folds) > 2
                  and getattr(indata, "logk_folds", None) is None
                  and getattr(indata, "logk_folds_delta", None) is None):
                # The tag disambiguates split responses. Shared variations
                # can always be combined with the retained nominal yields.
                self._use_loo = True
                logger.warning(
                    "Untagged MC-stat card with %d folds and shared variations. "
                    "Applying delete-one debiasing.", len(indata.norm_folds),
                )
            if self.sparse and not self._use_loo:
                raise NotImplementedError("Sparse MC-stat folds require a leave_one_out card")
            nf_np = np.array(indata.norm_folds, dtype=np.float64, copy=True)
            sw2f_np = (
                np.array(indata.sumw2_folds, dtype=np.float64, copy=True)
                if getattr(indata, "sumw2_folds", None) is not None
                else np.zeros_like(nf_np)
            )
            self._n_folds = int(nf_np.shape[0])
            if self._use_loo:
                if self._n_folds < 2 or getattr(indata, "sumw2_folds", None) is None:
                    raise ValueError("Delete-one fitting requires at least two folds and their variances")
            else:
                if self._n_folds > 2:
                    logger.warning(
                        "Using legacy two-group MC-stat debiasing for %d untagged folds. "
                        "Rewrite the card with the current TensorWriter for delete-one debiasing.",
                        self._n_folds,
                    )
                self._jackknife_weights = jackknife_weights(self._n_folds)
            nbf = int(nf_np.shape[1])

            min_ks = float(getattr(self.options, "mcStatFoldMinKstat", 0.0) or 0.0)
            max_dev = float(getattr(self.options, "mcStatFoldMaxDeviation", 0.0) or 0.0)

            lk_f_np: Optional[np.ndarray] = None
            if getattr(indata, "logk_folds", None) is not None:
                lk_f_raw = indata.logk_folds
                if isinstance(lk_f_raw, _fold_input.FoldBlocks):
                    if not self._use_loo or self._disable_hybrid_logk:
                        raise ValueError("Compact fold input requires hybrid leave-one-out responses")
                    lk_f_np = lk_f_raw
                elif isinstance(lk_f_raw, np.ndarray) and lk_f_raw.dtype == np.float64 and (self._use_loo or lk_f_raw.flags.writeable):
                    lk_f_np = lk_f_raw
                else:
                    lk_f_np = np.array(lk_f_raw, dtype=np.float64, copy=True)

            # Fix #2 & Verus VRAM budget proof: pass real nominal logk and compute
            # chunk size via Verus-verified `choose_fold_chunk_size_safe` so host/GPU
            # fold preprocessing stays strictly within a 512 MiB working-set budget.
            k_dim_est = max(1, int(self._logk_k_dim) if self._logk_k_dim > 0 else 1)
            fold_bytes_per_bin = max(8, int(self._n_folds * self.nproc * k_dim_est * 8 * 2))
            fold_chunk_bins = _vd.choose_fold_chunk_size_safe(
                max(1, nbf),
                fold_bytes_per_bin,
                512 * 1024 * 1024,
                1024,
            )
            if self._use_loo:
                _loo.prepare(self, indata, nf_np, sw2f_np, lk_host_raw, lk_f_np, min_ks, max_dev, fold_chunk_bins)
                self._has_shared_loo = bool(self.mcstat_fold_optout_templates.any()
                                            or self.mcstat_fold_shared_templates.any())
                if self._n_folds == 2:
                    self._jackknife_weights = jackknife_weights(2)
            elif min_ks > 0.0 and getattr(indata, "sumw2_folds", None) is not None:
                opt_out = opt_out_low_kstat_fold_templates(
                    self._norm_dense_np[:nbf],
                    sumw_np[:nbf],
                    sumw2_np[:nbf],
                    nf_np,
                    sw2f_np,
                    logk=lk_host_raw[:nbf] if (lk_host_raw is not None and lk_f_np is not None) else None,
                    logk_folds=lk_f_np,
                    min_kstat=min_ks,
                    systematic_type=self.systematic_type,
                    in_place=True,
                    chunk_bins=fold_chunk_bins,
                )
                nf_np = opt_out["norm_folds"]
                sw2f_np = opt_out["sumw2_folds"]
                lk_f_np = opt_out.get("logk_folds", lk_f_np)

            if not self._use_loo and max_dev > 0.0 and lk_f_np is not None and lk_host_raw is not None:
                shared = share_noisy_fold_templates(
                    self._norm_dense_np[:nbf],
                    nf_np,
                    lk_host_raw[:nbf],
                    lk_f_np,
                    max_dev=max_dev,
                    systematic_type=self.systematic_type,
                    in_place=True,
                    chunk_bins=fold_chunk_bins,
                )
                lk_f_np = shared["logk_folds"]

            observed = self._obs_support if self.sparse else slice(0, self.nbins)
            self._norm_folds_j = jnp.asarray(nf_np[:, observed], dtype=self.dtype)
            self._sumw2_folds_j = jnp.asarray(sw2f_np[:, observed], dtype=self.dtype)
            if lk_f_np is not None:
                lk_f_obs = _fold_input.view(lk_f_np, slice(0, self.nbins))
                k_dim_f = int(self._logk_k_dim) if self._logk_k_dim > 0 else int(
                    lk_f_obs.size // max(1, self._n_folds * self.nbins * self.nproc)
                )
                hyb_f = pack_response(
                    lk_f_obs, self._n_folds, self.nbins, k_dim_f,
                    force=isinstance(lk_f_obs, _fold_input.FoldBlocks),
                )
                if hyb_f is not None:
                    self._logk_folds_hybrid_j, self._logk_folds_hybrid_spec, self._logk_folds_indptr_h = hyb_f
                    self._logk_folds_j = self._logk_folds_hybrid_j
                else:
                    self._logk_folds_obs_2d_j = jax.device_put(lk_f_obs).reshape(
                        (self._n_folds * self.nbins * self.nproc, k_dim_f)
                    )
                    self._logk_folds_j = self._logk_folds_obs_2d_j
                del lk_f_obs
            del lk_f_np

        # Upload dense logk ONCE (Verus-verified hybrid dense+BCSR when compressible, else compact 2D)
        if self._has_logk and not self._logk_is_sparse and lk_host_raw is not None:
            k_dim = self._logk_k_dim
            lk_obs_view = lk_host_raw[: self.nbins]
            if (self.hessian_packing != "off" and self._response_mesh is None
                    and self.use_direct_hessian
                    and self.symmetric_tensor and self.systematic_type == "log_normal"
                    and _packed_hessian.large_enough(self.nbins, self.nsyst)):
                self._packing_support = _packed_hessian.scan(
                    lk_obs_view.reshape(self.nbins, self.nproc, self.nsyst),
                    self.hessian_packing, getattr(indata, "channel_info", {}) or {},
                )
            hyb_obs = pack_response(lk_obs_view, 1, self.nbins, k_dim)
            if hyb_obs is not None:
                self._logk_obs_hybrid_j, self._logk_hybrid_spec, self._logk_obs_indptr_h = hyb_obs
                if self._response_mesh is not None and self.nbins < self.nbinsfull:
                    self._tail_buffers, self._tail_plan, _ = pack_response(
                        lk_host_raw[self.nbins:], 1, self.nbinsfull - self.nbins, k_dim)
                if self.nbins == self.nbinsfull or self._response_mesh is not None:
                    self._logk_full_hybrid_j = self._logk_obs_hybrid_j
                    self._logk_full_hybrid_spec = self._logk_hybrid_spec
                else:
                    hyb_full = pack_response(lk_host_raw, 1, self.nbinsfull, k_dim, force=True)
                    assert hyb_full is not None
                    self._logk_full_hybrid_j, self._logk_full_hybrid_spec, _ = hyb_full
            else:
                if self.nbins == self.nbinsfull:
                    self._logk_obs_2d_j = jax.device_put(
                        lk_host_raw.reshape((self.nbins * self.nproc, k_dim))
                    )
                    self._logk_full_2d_j = self._logk_obs_2d_j
                else:
                    self._logk_full_2d_j = jax.device_put(
                        lk_host_raw.reshape((self.nbinsfull * self.nproc, k_dim))
                    )
                    self._logk_obs_2d_j = self._logk_full_2d_j[: self.nbins * self.nproc]
                self._logk_dense_j = self._logk_full_2d_j.reshape((self.nbinsfull, self.nproc, k_dim))
            del lk_host_raw

        # Cached linearization state for exact O(1)-primal HVP reuse inside minimize & Hessian assembly
        self._state_version: int = 0
        self._lin_hvp_cache: Optional[tuple[Any, ...]] = None
        self._lin_hvp_cache_key: Optional[tuple[Any, ...]] = None
        self._lin_hvp_last_x: Optional[np.ndarray] = None
        self._cached_mt: Optional[tuple[Any, ...]] = None
        self._has_frozen: bool = False

        # Debiasing active state & Asimov recentring state
        self._mcstat_debias_suspended = False
        self._mcstat_asimov_on = False
        self._mcstat_asimov_x0_j: Optional[jax.Array] = None
        self._mcstat_asimov_g0_j: Optional[jax.Array] = None
        self.mcstat_debias_active = (
            (self.mcStatDebias == "continuousM" and self.mcstat_M is not None)
            or self._fold_debias_active()
        )

        # Additive templates are linearized at the physical model default.
        # A change of signal strength must not rescale the contracted shift.
        self._additive_scale = None
        if self.systematic_type == "normal":
            self._additive_scale = jnp.ones((1, self.nproc), dtype=self.dtype)
            if self.nparams:
                default = jnp.asarray(xparam_def, dtype=self.dtype)
                if not self.allowNegativeParam and self.npoi:
                    default = default.at[:self.npoi].set(_vk.positivity_square_map(default[:self.npoi]))
                self._additive_scale = self.param_model.compute(default, full=True)

        # Initialize observation state
        self._nobs_j = jnp.asarray(self.nobs_np, dtype=self.dtype)
        self._lognobs_j = jnp.log(jnp.where(self._nobs_j > 0.0, self._nobs_j, 1.0))
        self._varnobs_j: Optional[jax.Array] = None
        self._init_varnobs()

        # Prefit nominal expected yield at x0default (for BB compensator dref/vref, 1:1 with upstream)
        self._mcstat_bb_dref_j: Optional[jax.Array] = None
        self._mcstat_bb_vref_j: Optional[jax.Array] = None
        self.nexpnom_j = self._expected_yield_at(
            jnp.asarray(self.x0default_np, dtype=self.dtype), profile=False, full=False
        )
        self._mcstat_bb_comp_active = bool(
            self.mcstat_debias_active and self._bbstat_variance_moves()
        )
        if self._mcstat_bb_comp_active:
            self._update_mcstat_bb_vref()

        # Apply initial freezeParameters from options
        for fp in getattr(self.options, "freezeParameters", []) or []:
            # Keep literal names (including regex metacharacters) unambiguous.
            # An unmatched pattern must not silently leave a parameter free.
            if fp in self._parm_to_idx:
                self.freeze_params(fp)
            else:
                self.freeze_params(match_regexp_params(fp, self.parms) or [fp])

        # Linearity flag (matches upstream: quadratic objective without nonlinearities)
        self.is_linear = bool(
            getattr(self.options, "forceLinear", False)
            or (
                getattr(param_model, "is_linear", False)
                and self.allowNegativeParam
                and (not self._has_logk or (self.symmetric_tensor and self.systematic_type == "normal"))
                and (self.chisqFit or self.covarianceFit)
                and self.bbstat.is_linear
                and not self.unbinned_terms
                and not self._fold_debias_active()
            )
        )

        # Nominal expectations and BB reference variances are evaluated
        # without prediction offsets, even for a blinded data job.
        if do_blinding:
            self.blinding.arm()
        self.blinding._on_arm_change = self._refresh_blinding
        self._build_jit_kernels()

    def _refresh_blinding(self):
        """Retire all per-fitter traces on a blinding transition.

        Includes linearized HVPs, split meat, projected Hessians, batched
        objectives and postfit impact kernels. Other fitters are unaffected.
        """
        self._invalidate_lin_cache()
        self._build_jit_kernels()

    def _fold_debias_active(self) -> bool:
        return (
            self.mcStatDebias == "kfold"
            and self._norm_folds_j is not None
            and not self._mcstat_debias_suspended
        )

    def _bbstat_variance_moves(self) -> bool:
        return bool(
            self.bbstat.enabled
            and (self.bbstat.dynamic or self.bbstat.binByBinStatType != "normal-additive")
        )

    def _update_mcstat_bb_vref(self) -> None:
        """Set reference per-bin data variance D_b and total variance V_b = D_b + sum_p sumw2_b."""
        if not self._mcstat_bb_comp_active:
            return
        if self.chisqFit:
            assert self._varnobs_j is not None
            var_data = self._varnobs_j[: self.nbins]
        elif self.covarianceFit:
            assert self.data_cov_inv_j is not None
            var_data = jnp.diag(jnp.linalg.inv(self.data_cov_inv_j))[: self.nbins]
        else:
            var_data = self.nexpnom_j[: self.nbins]
        var_mc = jnp.asarray(self.mc_variance_np[: self.nbins], dtype=self.dtype)
        self._mcstat_bb_dref_j = var_data
        self._mcstat_bb_vref_j = var_data + var_mc
        # Evaluating nexpnom at construction has already cached a tuple
        # without the BB reference variances, even before the first set_nobs.
        self._cached_mt = None

    def _init_varnobs(self) -> None:
        if not self.chisqFit:
            self._varnobs_j = None
            return
        if self.chisqVariance == "mc":
            v = self.mc_variance_np
        elif self.varnobs_np is not None:
            v = self.varnobs_np
        else:
            v = self.nobs_np
        if not np.all(np.isfinite(v) & (v > 0.0)):
            raise ValueError("--chisqFit requires strictly positive finite per-bin variances.")
        self.varnobs_np = np.asarray(v, dtype=np.float64)
        self._varnobs_j = jnp.asarray(v, dtype=self.dtype)

    # --- State & Parameter Helpers -----------------------------------------

    def _invalidate_lin_cache(self) -> None:
        self._state_version += 1
        self._lin_hvp_cache = None
        self._lin_hvp_cache_key = None
        self._lin_hvp_last_x = None
        self._cached_mt = None

    @property
    def tau(self) -> float:
        return self._tau

    @tau.setter
    def tau(self, val: float) -> None:
        self._tau = float(val)
        self._invalidate_lin_cache()

    @property
    def regularizers(self) -> list[Any]:
        return self._regularizers

    @regularizers.setter
    def regularizers(self, regs: Optional[Sequence[Any]]) -> None:
        self._regularizers = list(regs or [])
        self._regularizers_armed = False
        self._invalidate_lin_cache()
        if self._jit_kernels_built:
            self._build_jit_kernels()

    def _regularizers_need_observables(self) -> bool:
        return any(getattr(reg, "needs_observables", True) for reg in self._regularizers)

    def arm_regularizers(self) -> None:
        """Initialize each regularizer's expectations against the current parameter layout."""
        if not self._regularizers:
            self._regularizers_armed = True
            return
        xinit = self._to_physical_x(jnp.asarray(self.x, dtype=self.dtype))
        nexp0 = (
            self.expected_yield(profile=False, full=True)
            if self._regularizers_need_observables()
            else None
        )
        for reg in self._regularizers:
            reg.set_expectations(
                xinit,
                nexp0 if getattr(reg, "needs_observables", True) else None,
                parms=self.parms,
            )
        self._regularizers_armed = True

    def prefit_variance(self, unconstrained_err: Optional[float] = None) -> np.ndarray:
        """Per-parameter prefit variance vector matching upstream `Fitter.prefit_variance`."""
        uerr = (
            self.prefit_unconstrained_nuisance_uncertainty
            if unconstrained_err is None
            else float(unconstrained_err)
        )
        return np.where(
            self.cw_np > 0.0,
            1.0 / np.where(self.cw_np > 0.0, self.cw_np, 1.0),
            uerr ** 2,
        )

    def prefit_covariance(self, unconstrained_err: Optional[float] = None) -> np.ndarray:
        """Diagonal prefit covariance matrix."""
        return np.diag(self.prefit_variance(unconstrained_err=unconstrained_err))

    def _fold_estimator(self) -> Optional[str]:
        if self._n_folds is None:
            return None
        kind = "leave_one_out" if self._use_loo else "two_group"
        return f"{kind}/{self._n_folds}"

    def _check_external_response(self) -> None:
        """Never use a saved spread as the response to a data or prior shift."""
        estimator = self._external_fold_estimator
        if estimator is not None and self._n_folds is not None and estimator != self._fold_estimator():
            raise ValueError(f"Saved fold estimator {estimator} differs from {self._fold_estimator()}. "
                             "Refit before computing a response.")
        # Even without a saved covariance the MC correction changes the
        # objective. Curvature and error reporting can be chosen afresh.
        saved_mode = self._external_cov_options.get("mcStatDebias")
        if not self.external_cov_loaded:
            if saved_mode is not None and saved_mode != self.mcStatDebias:
                raise ValueError(f"Saved point requires --mcStatDebias {saved_mode}. "
                                 "Refit before changing the MC correction.")
            return
        requested = {"covMode": self._covMode_requested, "mcStatDebias": self.mcStatDebias}
        if self.mcstat_debias_active:
            requested["mcStatDebiasCov"] = self.mcStatDebiasCov
        for flag, setting in requested.items():
            saved = self._external_cov_options.get(flag)
            if saved is not None and saved != setting:
                raise ValueError(f"Saved covariance requires --{flag} {saved} for the fit response. "
                                 "Use the original options or refit.")

    def _external_covariance_conflicts(self) -> np.ndarray:
        """Flag saved variances inconsistent with the current free parameters."""
        variance = np.diag(self.cov)
        changed = self.frozen_mask & (variance != 0.)
        if self._external_frozen_mask is not None:
            changed |= self._external_frozen_mask != self.frozen_mask
        if not self.constraints:
            # A hard constraint can pin a floating parameter exactly.
            # Otherwise a zero saved row cannot describe a free direction.
            changed |= ~self.frozen_mask & (variance == 0.)
        return changed | ~np.isfinite(variance) | (variance < 0.)

    def _clear_external_covariance(self) -> None:
        self.external_cov_loaded = False
        self.external_cov_mask = None
        self._external_frozen_mask = None
        self._external_fold_estimator = None
        self._external_point_failed = False
        self._external_point_complete = False
        self._external_test = None
        self._external_cov_options = {}

    def defaultassign(self) -> None:
        self.xdefaultassign()
        self.bbstat.beta0_default_assign()
        self.bbstat.beta_default_assign()
        if self.blinding.enabled:
            self.blinding.arm(False)
        self._clear_external_covariance()
        self.cov = self.prefit_covariance()
        self.cov_curv = self.bread = self.mcstat_extra_var = None
        self._invalidate_lin_cache()
        if self._regularizers:
            self.arm_regularizers()

    def xdefaultassign(self) -> None:
        self.x = self.x0default_np.copy()
        self.x0 = self.x0default_np.copy()
        self._invalidate_lin_cache()

    def set_nobs(
        self, nobs: Any, varnobs: Any = _CARD_VARIANCE
    ) -> None:
        """Set observations and the optional diagonal Gaussian variance.

        With the variance omitted, retain the card's data variances as in
        direct Python use. An explicit None selects the new observations
        themselves, e.g. for a new dataset without stored variances.
        """
        if varnobs is _CARD_VARIANCE:
            varnobs = getattr(self.indata, "data_var", None)
        n_arr = np.asarray(nobs, dtype=np.float64).ravel()[: self.nbins]
        _loo.check_observations(self, n_arr)
        self.nobs_np = n_arr
        self._nobs_j = jnp.asarray(n_arr, dtype=self.dtype)
        self._lognobs_j = jnp.log(jnp.where(self._nobs_j > 0.0, self._nobs_j, 1.0))
        if self.chisqFit:
            self.varnobs_np = (None if varnobs is None else
                               np.asarray(varnobs, dtype=np.float64).ravel()[:self.nbins])
            self._init_varnobs()
        if self._mcstat_bb_comp_active and self.chisqFit:
            self._update_mcstat_bb_vref()
        self._invalidate_lin_cache()

    def set_mcstat_asimov(self, asimov: bool) -> None:
        """Recentred Asimov objective and Fisher covariance for MC-stat debiased fits (1:1 upstream)."""
        if not self.mcstat_debias_active:
            return
        self._mcstat_asimov_x0_j = None
        self._mcstat_asimov_g0_j = None
        self.covMode = self._covMode_requested
        self._mcstat_asimov_on = False
        self._invalidate_lin_cache()
        if not asimov:
            return
        _, g = self.loss_val_grad()
        self._mcstat_asimov_x0_j = jnp.asarray(self.x.copy(), dtype=self.dtype)
        self._mcstat_asimov_g0_j = jnp.asarray(g.copy(), dtype=self.dtype)
        self.covMode = "fisher"
        self._mcstat_asimov_on = True
        self._invalidate_lin_cache()
        logger.info(
            "Asimov dataset with MC-stat de-biasing: objective recentred at generating point "
            "and covariance uses --covMode fisher."
        )

    def load_fitresult(
        self,
        fitresult_file: str | Path,
        fitresult_key: Optional[str] = None,
        profile: bool = True,
    ) -> None:
        """Restore parameter values (and optional covariance) from an external snapshot or fitresults HDF5.

        1:1 with upstream `Fitter.load_fitresult`. Supports both snapshot files
        (`x`, `parms` datasets) and full fitresult files (`results[_<key>]`).
        """
        self._clear_external_covariance()
        cov_ext: Optional[np.ndarray] = None
        metadata = None
        saved_frozen = None
        prior_rows = None
        point_ok = True

        with h5py.File(str(fitresult_file), "r") as fext:
            if "x" in fext.keys() and "parms" in fext.keys():
                reason = fext.attrs.get("reason")
                if isinstance(reason, bytes):
                    reason = reason.decode("utf-8", errors="replace")
                point_ok = reason is None or reason == "converged"
                if "mcStatDebias" in fext.attrs:
                    self._external_cov_options["mcStatDebias"] = fext.attrs["mcStatDebias"]
                self._external_fold_estimator = fext.attrs.get("mcstat_fold_estimator")
                x_ext = np.asarray(fext["x"][...], dtype=np.float64).ravel()
                raw_p = fext["parms"][...]
                parms_ext = np.array(
                    [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in raw_p],
                    dtype=str,
                )
                if "frozen_mask" in fext:
                    saved_frozen = np.asarray(fext["frozen_mask"][...])
                    if saved_frozen.dtype != np.bool_ or saved_frozen.shape != parms_ext.shape:
                        raise ValueError("Snapshot frozen mask must have one boolean per parameter")
                if "cov" in fext.keys():
                    cov_ext = np.asarray(fext["cov"][...], dtype=np.float64)
            else:
                try:
                    from rabbit import io_tools

                    res_ext, metadata = io_tools.get_fitresult(fext, fitresult_key, meta=True)
                except ImportError as exc:
                    from .io_and_aux import _load_meta_from_h5

                    res_key = f"results_{fitresult_key}" if fitresult_key else "results"
                    if res_key not in fext:
                        raise ImportError(
                            f"load_fitresult({fitresult_file}) requires 'rabbit'/'wums' to read "
                            f"full fitresult HDF5 files (group '{res_key}' not found directly; "
                            f"snapshot files with 'x'/'parms' datasets work without wums): {exc}"
                        ) from exc
                    res_ext = _load_meta_from_h5(fext[res_key])
                    if not isinstance(res_ext, dict) or "parms" not in res_ext:
                        raise ImportError(
                            f"load_fitresult({fitresult_file}) could not unpack '{res_key}' without "
                            f"'rabbit'/'wums' installed: {exc}"
                        ) from exc

                parms_entry = res_ext["parms"]
                h_parms_ext = parms_entry.get() if hasattr(parms_entry, "get") else parms_entry
                if not hasattr(h_parms_ext, "values") or not hasattr(h_parms_ext, "axes"):
                    raise ImportError(
                        f"load_fitresult({fitresult_file}) unpacked 'parms' without a histogram "
                        "interface; install 'wums'/'hist' or pass a snapshot HDF5 with 'x'/'parms'."
                    )
                x_ext = np.asarray(h_parms_ext.values(), dtype=np.float64).ravel()
                parms_ext = np.array([str(p) for p in h_parms_ext.axes["parms"]], dtype=str)
                if "cov" in res_ext.keys():
                    cov_entry = res_ext["cov"]
                    h_cov_ext = cov_entry.get() if hasattr(cov_entry, "get") else cov_entry
                    cov_cand = np.asarray(h_cov_ext.values(), dtype=np.float64)
                    cov_st = res_ext.get("covstatus", None)
                    if (
                        (cov_st is None or int(cov_st) != 0)
                        and np.all(np.isfinite(cov_cand))
                        and np.any(cov_cand != 0.0)
                    ):
                        cov_ext = cov_cand
                point_ok = res_ext.get("status", 0) == 0
                if point_ok and cov_ext is not None and isinstance(metadata, dict):
                    result_key = ("results_" + fitresult_key if fitresult_key is not None
                                  else "results" if "results" in fext else "results_asimov")
                    self._external_test = io_tools.saved_plot_test(res_ext, metadata, result_key)
                if isinstance(metadata, dict):
                    saved_frozen, prior_rows = _saved_freeze_masks(
                        metadata, parms_ext, res_ext, cov_ext
                    )

        if (parms_ext.ndim != 1 or x_ext.size != parms_ext.size
                or np.unique(parms_ext).size != parms_ext.size):
            raise ValueError("A saved point requires one value per distinct parameter name")
        if cov_ext is not None and cov_ext.shape != (x_ext.size, x_ext.size):
            raise ValueError("Saved covariance shape does not match the parameter list")
        parms_cur = np.array([str(p) for p in self.parms], dtype=str)
        _, idxs, idxs_ext = np.intersect1d(
            parms_cur, parms_ext, assume_unique=True, return_indices=True
        )
        if idxs.size == 0:
            logger.warning(
                f"load_fitresult({fitresult_file}): no common parameters found "
                f"(current={parms_cur.size}, external={parms_ext.size})."
            )
        else:
            self.x[idxs] = x_ext[idxs_ext]
            logger.info(
                f"Loaded {int(idxs.size)}/{int(parms_cur.size)} parameter values from {fitresult_file}"
            )

        # A parameter-only checkpoint can also invalidate the profile if
        # the fixed set changed. Compare only parameters present in the file.
        if saved_frozen is not None:
            self._external_frozen_mask = self.frozen_mask.copy()
            self._external_frozen_mask[idxs] = saved_frozen[idxs_ext]

        if isinstance(metadata, dict):
            self._external_cov_options = io_tools.saved_covariance_options(
                metadata, parameter_only=cov_ext is None
            )

        # A parameter-only snapshot can support a profiled score test.
        # An incomplete transfer cannot substitute defaults for fitted values.
        self._external_point_failed = not point_ok
        self._external_point_complete = bool(
            point_ok and idxs.size == parms_cur.size == parms_ext.size
            and self._external_cov_options.get("mcStatDebias", self.mcStatDebias) == self.mcStatDebias
            and np.all(np.isfinite(x_ext))
            and (saved_frozen is None
                 or np.array_equal(saved_frozen[idxs_ext], self.frozen_mask[idxs]))
        )

        # A saved fit only provides the reported covariance. Never reuse
        # curvature from a previous minimum after restoring parameters.
        self.cov_curv = self.bread = self.mcstat_extra_var = None
        if cov_ext is not None:
            cov_new = self.cov.copy()
            cov_new[np.ix_(idxs, idxs)] = cov_ext[np.ix_(idxs_ext, idxs_ext)]
            self.cov = cov_new
            self.external_cov_loaded = True
            mask = np.zeros(parms_cur.size, dtype=bool)
            mask[idxs] = True
            self.external_cov_mask = mask
            if prior_rows is not None:
                fixed = idxs[prior_rows[idxs_ext]]
                self.cov[fixed, fixed] = 0.

        if isinstance(metadata, dict):
            estimator = metadata.get("mcstat_fold_estimator")
            args = metadata.get("args")
            # Earlier JAX fits pooled untagged folds. Infer this only for a
            # fresh k-fold fit on the same, identifiable input. A transfer
            # could have originated from another card or another fitter.
            if ("mcstat_fold_estimator" not in metadata
                    and metadata.get("engine") == "rabbit_verus_jax"
                    and isinstance(args, dict) and args.get("mcStatDebias") == "kfold"
                    and args.get("noFit") in (False, "False")
                    and self._n_folds is not None and self._n_folds > 2
                    and getattr(self.indata, "mcstat_fold_logk", None) is None
                    and metadata.get("input_stamp") and getattr(self.indata, "filename", None)
                    and metadata["input_stamp"] == io_tools.input_stamp(self.indata.filename)):
                estimator = f"two_group/{self._n_folds}"
            self._external_fold_estimator = estimator

        if (self._external_fold_estimator is None and self._n_folds is not None
                and self._external_cov_options.get("mcStatDebias", "kfold") == "kfold"
                and self._n_folds > 2 and getattr(self.indata, "mcstat_fold_logk", None) is None):
            logger.warning(
                "The saved point records no fold estimator. This untagged card has %d folds "
                "and uses %s. Older fits may have pooled two groups. Check the original "
                "estimator or refit before using postfit statistics.",
                self._n_folds, "delete-one" if self._use_loo else "two groups",
            )

        if profile and self.bbstat.enabled:
            self._profile_beta()

    def _profile_beta(self) -> None:
        if not self.bbstat.enabled:
            return
        xv = jnp.asarray(self.x, dtype=self.dtype)
        mt = self._model_tensors()
        norm = self._expected_norm_jax(xv, mt, full=False)
        nexp = jnp.sum(norm, axis=-1)
        _, _, beta = self.bbstat.profile_and_apply(
            nexp,
            norm,
            self._nobs_j,
            self._varnobs_j,
            self._lognobs_j,
            profile=True,
            full=False,
            beta0=self.bbstat.beta0,
        )
        if beta is not None:
            self.bbstat.beta = beta

    def freeze_params(self, name_or_names: str | Sequence[str]) -> None:
        names = [name_or_names] if isinstance(name_or_names, (str, bytes)) else list(name_or_names)
        for nm in names:
            s = nm.decode("utf-8") if isinstance(nm, bytes) else str(nm)
            if s not in self._parm_to_idx:
                raise KeyError(f"Unknown parameter to freeze: {s!r}")
            idx = self._parm_to_idx[s]
            self.frozen_mask[idx] = True
            if s not in self.frozen_params:
                self.frozen_params.append(s)
        self._has_frozen = bool(np.any(self.frozen_mask))

    def unfreeze_params(self, name_or_names: str | Sequence[str]) -> None:
        names = [name_or_names] if isinstance(name_or_names, (str, bytes)) else list(name_or_names)
        for nm in names:
            s = nm.decode("utf-8") if isinstance(nm, bytes) else str(nm)
            if s in self._parm_to_idx:
                self.frozen_mask[self._parm_to_idx[s]] = False
            if s in self.frozen_params:
                self.frozen_params.remove(s)
        self._has_frozen = bool(np.any(self.frozen_mask))

    @property
    def nfreeparms(self) -> int:
        return int(np.count_nonzero((self.cw_np == 0.0) & (~self.frozen_mask)))

    @property
    def ndfsat(self) -> int:
        return int(self.nbins - self.nfreeparms)

    # --- Explicit Model Tensor Pack (Zero Closed-Over Multi-GB Constants) --

    def _model_tensors(self) -> tuple[Any, ...]:
        """Explicit pytree of large model arrays passed to `@jax.jit` kernels."""
        if self._cached_mt is not None:
            return self._cached_mt
        logk_obs = (
            self._logk_obs_hybrid_j
            if self._logk_hybrid_spec is not None
            else self._logk_obs_2d_j
        )
        if self._logk_is_sparse:
            logk_obs = self._sparse_logk
        logk_folds = (
            self._logk_folds_hybrid_j
            if self._logk_folds_hybrid_spec is not None
            else self._logk_folds_obs_2d_j
        )
        mt = (
            self._norm_dense_j,
            logk_obs,
            self._norm_folds_j,
            logk_folds,
            self._sumw2_folds_j,
            self._mcstat_bb_dref_j,
            self._mcstat_bb_vref_j,
            self._mcstat_asimov_x0_j,
            self._mcstat_asimov_g0_j,
            jnp.asarray(self._tau, dtype=self.dtype),
        )
        if self._tail_plan is not None:
            mt = (*mt, self._tail_buffers)
        if self.unbinned_terms:
            mt = (*mt, self._unbinned_buffers)
        self._cached_mt = mt
        return mt

    def _logk_matvec(
        self, logk_buf: Any, mta: jax.Array, *, full: bool = False
    ) -> jax.Array:
        """Exact contraction `L @ mta` returning shape `(nb, nproc)` (hybrid or dense)."""
        spec = self._logk_full_hybrid_spec if full else self._logk_hybrid_spec
        if spec is not None:
            return hybrid_logk_matvec(logk_buf, spec, mta)
        nb = self.nbinsfull if full else self.nbins
        return jnp.matmul(logk_buf, mta).reshape((nb, self.nproc))

    def _logk_rmatvec(self, logk_buf: Any, u_z: jax.Array) -> jax.Array:
        """Exact adjoint contraction `L^T @ u_z` returning shape `(k_dim,)` (obs bins)."""
        if self._logk_hybrid_spec is not None:
            return hybrid_logk_rmatvec(logk_buf, self._logk_hybrid_spec, u_z)
        return jnp.matmul(u_z.reshape((-1,)), logk_buf)

    def _logk_folds_matvec(self, lk_f_buf: Any, mta: jax.Array) -> jax.Array:
        """Exact contraction `L_folds @ mta` returning shape `(k_folds, nbins, nproc)`."""
        if self._logk_folds_hybrid_spec is not None:
            return hybrid_logk_matvec(lk_f_buf, self._logk_folds_hybrid_spec, mta)
        assert self._n_folds is not None
        return jnp.matmul(lk_f_buf, mta).reshape((self._n_folds, self.nbins, self.nproc))

    def _logk_folds_rmatvec(self, lk_f_buf: Any, u_z_f: jax.Array) -> jax.Array:
        """Exact adjoint contraction `L_folds^T @ u_z_f` returning shape `(k_dim,)`."""
        if self._logk_folds_hybrid_spec is not None:
            return hybrid_logk_rmatvec(lk_f_buf, self._logk_folds_hybrid_spec, u_z_f)
        return jnp.matmul(u_z_f.reshape((-1,)), lk_f_buf)

    # --- Core Pure-JAX Physics Model & Likelihood --------------------------

    def _to_physical_x(self, x: jax.Array) -> jax.Array:
        """Apply additive blinding offsets (POIs + NOIs) and positivity squaring."""
        if self.blinding.enabled:
            x_poi = self.blinding.apply_poi(x[: self.npoi])
            x_mid = x[self.npoi : self.nparams]
            x_th = self.blinding.apply_theta(x[self.nparams :])
            x_phys = jnp.concatenate([x_poi, x_mid, x_th], axis=0)
        else:
            x_phys = x
        if (not self.allowNegativeParam) and self.npoi > 0:
            poi_sq = _vk.positivity_square_map(x_phys[: self.npoi])
            x_phys = jnp.concatenate([poi_sq, x_phys[self.npoi :]], axis=0)
        return x_phys

    def _rnorm_and_theta(self, x: jax.Array, full: bool = False) -> tuple[jax.Array, jax.Array, jax.Array]:
        x_phys = self._to_physical_x(x)
        x_pm = x_phys[: self.nparams]
        theta = x_phys[self.nparams :]
        nb = self.nbinsfull if full else self.nbins
        rnorm = self.param_model.compute(x_pm, full=full)
        if rnorm.shape[0] == 1 and nb > 1:
            rnorm = jnp.broadcast_to(rnorm, (nb, self.nproc))
        else:
            rnorm = rnorm[:nb]
        return x_phys, rnorm, theta

    def _expected_norm_jax(
        self,
        x: jax.Array,
        model_tensors: Optional[tuple[Any, ...]] = None,
        *,
        full: bool = False,
    ) -> jax.Array:
        """Per-(bin, process) expected yields before Barlow-Beeston profiling."""
        mt = self._model_tensors() if model_tensors is None else model_tensors
        norm_dense_j = mt[0]
        logk_obs_2d_j = mt[1]

        _, rnorm, theta = self._rnorm_and_theta(x, full=full)
        nb = self.nbinsfull if full else self.nbins

        if self.sparse:
            mta = _rabbit_half_mthetaalpha(theta, self.symmetric_tensor) if self._has_logk else None
            return _sparse_loo.expected(self, rnorm, mta, logk_obs_2d_j, full=full)
        if not self._has_logk:
            return norm_dense_j[:nb] * rnorm

        mta = _rabbit_half_mthetaalpha(theta, self.symmetric_tensor)

        spec = self._logk_full_hybrid_spec if full else self._logk_hybrid_spec
        if spec is not None:
            lk_buf = self._logk_full_hybrid_j if full and self._response_mesh is None else logk_obs_2d_j
            assert lk_buf is not None
            delta = hybrid_logk_matvec(lk_buf, spec, mta)
            if full and self._tail_plan is not None:
                delta = jnp.concatenate([delta, self._tail_plan.forward(mt[10], mta)])
            if self.systematic_type == "normal":
                return _vk.mcstat_fold_yield_normal(norm_dense_j[:nb], rnorm, delta, self._additive_scale[:nb])
            return norm_dense_j[:nb] * jnp.exp(jnp.clip(delta, -500.0, 500.0)) * rnorm

        lk_2d = self._logk_full_2d_j if full else logk_obs_2d_j
        assert lk_2d is not None
        if self.systematic_type == "normal":
            delta = jnp.matmul(lk_2d, mta).reshape((nb, self.nproc))
            return _vk.mcstat_fold_yield_normal(norm_dense_j[:nb], rnorm, delta, self._additive_scale[:nb])
        return _vk.expected_norm_dense_log_normal(norm_dense_j, lk_2d, mta, rnorm, nb, self.nproc)

    def _compute_fold_yields_jax(
        self,
        x: jax.Array,
        model_tensors: tuple[Any, ...],
        *,
        halves: bool = False,
        return_norm: bool = False,
        norm_folds_override: Optional[jax.Array] = None,
        compact: bool = False,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        """Pure-JAX fold or rescaled-half predictions matching upstream `_compute_fold_yields` 1:1."""
        logk_obs_2d_j = model_tensors[1]
        nf = model_tensors[2] if norm_folds_override is None else norm_folds_override
        lk_f_2d = model_tensors[3]
        assert nf is not None
        k = int(self._n_folds) if self._n_folds is not None else int(nf.shape[0])
        split = lk_f_2d is not None

        if self._use_loo:
            if halves:
                raise ValueError("Cannot pool leave-one-out replicas into halves")
            _, rnorm, theta = self._rnorm_and_theta(x, full=False)
            mta = _rabbit_half_mthetaalpha(theta, self.symmetric_tensor)
            norms = _loo.replica_norms(self, nf, logk_obs_2d_j, lk_f_2d, rnorm, theta, mta)
            if self.sparse:
                if compact:
                    return norms
                if not return_norm:
                    return _sparse_loo.yields(self, norms)
                norms = jax.vmap(lambda v: _sparse_loo.scatter(self, v))(norms)
            yields = jnp.sum(norms, axis=-1)
            return (yields, norms) if return_norm else yields

        if halves and split:
            out = self._compute_fold_yields_jax(
                x,
                model_tensors,
                halves=False,
                return_norm=return_norm,
                norm_folds_override=norm_folds_override,
            )
            if return_norm:
                n_f, norm_f = out  # type: ignore[misc]
                return split_halves(n_f), split_halves(norm_f)
            return split_halves(out)  # type: ignore[arg-type]

        norm_t = split_halves(nf) if halves else nf
        add_scale = 1.0 if halves else (1.0 / k)
        _, rnorm, theta = self._rnorm_and_theta(x, full=False)
        mta = _rabbit_half_mthetaalpha(theta, self.symmetric_tensor)
        log_normal = self.systematic_type == "log_normal"

        if not self._has_logk or int(mta.shape[0]) == 0:
            logsnorm = jnp.zeros((1, self.nbins, self.nproc), dtype=self.dtype)
        elif split and not halves:
            assert lk_f_2d is not None
            logsnorm = self._logk_folds_matvec(lk_f_2d, mta)
            if log_normal and self.mcstat_fold_bound > 0.0 and logk_obs_2d_j is not None:
                logsnorm_full = self._logk_matvec(logk_obs_2d_j, mta, full=False)[None, :, :]
                logsnorm = logsnorm_full + _bound_fold_deviation(
                    logsnorm - logsnorm_full,
                    self.mcstat_fold_bound,
                    mode=self.mcstat_fold_bound_form,
                )
            add_scale = 1.0
        else:
            assert logk_obs_2d_j is not None
            logsnorm = self._logk_matvec(logk_obs_2d_j, mta, full=False)[None, :, :]

        if log_normal:
            normcentral = rnorm[None, :, :] * jnp.exp(jnp.clip(logsnorm, -500.0, 500.0)) * norm_t
        else:
            normcentral = _vk.mcstat_fold_yield_normal(
                norm_t, rnorm, logsnorm, add_scale * self._additive_scale[:self.nbins]
            )

        nexp = jnp.sum(normcentral, axis=-1)
        if return_norm:
            return nexp, normcentral
        return nexp

    def _expected_yield_at(
        self, xv: jax.Array, *, profile: bool = True, full: bool = False,
        fixed_beta: Optional[jax.Array] = None,
    ) -> jax.Array:
        mt = self._model_tensors()
        norm = self._expected_norm_jax(xv, mt, full=full)
        nexp = jnp.sum(norm, axis=-1)
        if self.bbstat.enabled:
            nexp, _, _ = self.bbstat.profile_and_apply(
                nexp,
                norm,
                self._nobs_j,
                self._varnobs_j,
                self._lognobs_j,
                profile=profile,
                full=full,
                fixed_beta=fixed_beta,
            )
        return nexp

    def expected_yield(
        self, x: Optional[Any] = None, *, profile: bool = True, full: bool = False
    ) -> jax.Array:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        return self._expected_yield_at(xv, profile=profile, full=full)

    def _data_nll_scalar(
        self,
        nexp: jax.Array,
        nobs: jax.Array,
        varnobs: Optional[jax.Array],
    ) -> jax.Array:
        if self.covarianceFit:
            assert self.data_cov_inv_j is not None
            return _vk.covariance_nll(nexp, nobs, self.data_cov_inv_j)
        if self.chisqFit:
            assert varnobs is not None
            return _vk.chisq_nll(nexp, nobs, varnobs)
        # Verus-verified Baker-Cousins saturated Poisson NLL / 2; flag non-positive
        # predictions on bins with nobs > 0 as NaN so trust-region rejects invalid trial steps.
        invalid = jnp.any((nobs > 0.0) & (nexp <= 0.0))
        val = _vk.poisson_saturated_nll(nexp, nobs)
        return jnp.where(invalid, jnp.asarray(jnp.nan, dtype=self.dtype), val)

    def _mcstat_bb_u(self, norm_full: jax.Array) -> Optional[jax.Array]:
        if not self._bbstat_variance_moves():
            return None
        return mcstat_bb_noise_scales(
            norm_full,
            self.bbstat._indata_sumw,
            self.bbstat._indata_sumw2,
            mode=self.bbstat.binByBinStatMode,
            stat_type=self.bbstat.binByBinStatType,
            dynamic=self.bbstat.dynamic,
            betamask=self.bbstat.betamask,
            proc_zero_var_mask=self.bbstat.proc_zero_var_mask,
        )

    def _profile_correction(self, u, mt, *, kfold, meat):
        dref, vref = mt[5], mt[6]
        if kfold and self._use_loo:
            static_lite = self.bbstat.binByBinStatMode == "lite" and not self.bbstat.dynamic
            total = self.bbstat.varbeta if static_lite else self.bbstat._indata_sumw2
            split = jnp.sum(mt[4], axis=0)
            if self.sparse:
                split = _sparse_loo.scatter(self, split)
            return _loo.profile_correction(
                u, dref, vref, split, total[:self.nbins], static_lite
            )
        return compute_mcstat_bb_compensator(u, dref, vref, fold_debias=kfold, meat=meat)

    def _bb_model_variance_jax(self, norm_full: jax.Array) -> Optional[jax.Array]:
        if not self.bbstat.enabled:
            return None
        if not self._bbstat_variance_moves():
            var = self.bbstat.varbeta[: self.nbins]
            return jnp.sum(var, axis=-1) if var.ndim > 1 else var
        u = self._mcstat_bb_u(norm_full)
        assert u is not None
        return jnp.sum(jnp.square(u), axis=-1)

    def _profile_single_term(
        self,
        nexp: jax.Array,
        norm: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        beta0: Optional[jax.Array],
        *,
        profile: bool = True,
        full_nll: bool = False,
        add_ubeta: bool = True,
        fixed_beta: Optional[jax.Array] = None,
    ) -> jax.Array:
        lbeta_val = jnp.asarray(0.0, dtype=self.dtype)
        nexp_p = nexp
        if self.bbstat.enabled:
            nexp_p, _, beta = self.bbstat.profile_and_apply(
                nexp,
                norm,
                nobs,
                varnobs,
                lognobs,
                profile=profile,
                full=False,
                fixed_beta=fixed_beta,
                add_ubeta=add_ubeta,
                beta0=beta0,
            )
            if beta is not None:
                lb = self.bbstat.lbeta(beta, full_nll=full_nll, beta0=beta0)
                if lb is not None:
                    lbeta_val = lb
        return self._data_nll_scalar(nexp_p, nobs, varnobs) + lbeta_val

    def _replica_term(self, n, norm, nobs, lognobs, varnobs, beta0, *,
                      profile, full_nll, fixed_beta):
        """Profile a replica or hold its own optimum or the common centres fixed."""
        if fixed_beta is None and not profile and self.bbstat.enabled:
            _, _, beta = self.bbstat.profile_and_apply(
                n, norm, nobs, varnobs, lognobs, profile=True, full=False,
                add_ubeta=False, beta0=beta0,
            )
            if beta is not None:
                fixed_beta = jax.lax.stop_gradient(beta)
        return self._profile_single_term(
            n, norm, nobs, lognobs, varnobs, beta0, profile=profile,
            full_nll=full_nll, add_ubeta=False, fixed_beta=fixed_beta,
        )

    def _replica_loss_sum(self, x, mt, nobs, lognobs, varnobs, beta0, *,
                          profile=True, full_nll=False, raw=None, norms=None, fixed_beta=None):
        """Evaluate each replica independently, keeping the full-sample kstat."""
        def one(n, norm):
            return self._replica_term(
                n, norm, nobs, lognobs, varnobs, beta0, profile=profile,
                full_nll=full_nll, fixed_beta=fixed_beta,
            )
        if norms is None:
            if self.sparse:
                compact = self._compute_fold_yields_jax(x, mt, compact=True, norm_folds_override=raw)
                return _sparse_loo.profile_sum(self, compact, one)
            yields, norms = self._compute_fold_yields_jax(
                x, mt, return_norm=True, norm_folds_override=raw
            )
        else:
            yields = jnp.sum(norms, axis=-1)
        return jnp.sum(jax.vmap(one)(yields, norms))

    def _compute_nll_jax(
        self,
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        model_tensors: Optional[tuple[Any, ...]] = None,
        *,
        profile: bool = True,
        full_nll: bool = False,
        use_kfold: bool = True,
        meat: bool = False,
        fixed_beta: Optional[jax.Array] = None,
        fixed_replica_beta: Optional[jax.Array] = None,
        local_norms: Optional[tuple] = None,
        include_unbinned: bool = True,
    ) -> jax.Array:
        mt = self._model_tensors() if model_tensors is None else model_tensors
        dref_j = mt[5]
        vref_j = mt[6]
        asimov_x0_j = mt[7]
        asimov_g0_j = mt[8]
        tau_j = mt[9] if len(mt) > 9 else jnp.asarray(self._tau, dtype=self.dtype)

        x_phys = self._to_physical_x(x)
        reg_need_obs = bool(self._regularizers) and self._regularizers_need_observables()
        norm_eval = (self._expected_norm_jax(x, mt, full=reg_need_obs)
                     if local_norms is None else local_norms[0])
        norm_full = norm_eval[: self.nbins]
        nexp_full = jnp.sum(norm_full, axis=-1)

        kfold_active = (
            use_kfold
            and (not meat)
            and self.mcStatDebias == "kfold"
            and mt[2] is not None
        )

        full_term = self._profile_single_term(
            nexp_full,
            norm_full,
            nobs,
            lognobs,
            varnobs,
            beta0,
            profile=profile,
            full_nll=full_nll,
            add_ubeta=True,
            fixed_beta=fixed_beta,
        )

        if kfold_active and self._use_loo:
            replica_sum = self._replica_loss_sum(
                x, mt, nobs, lognobs, varnobs, beta0, profile=profile, full_nll=full_nll,
                norms=None if local_norms is None else local_norms[1],
                fixed_beta=fixed_replica_beta,
            )
            data_and_bb = _vk.mcstat_loo_combine(full_term, replica_sum, self._n_folds)
        elif kfold_active:
            assert self._jackknife_weights is not None
            w_full, w_A, w_B = self._jackknife_weights
            n_halves, norm_halves = self._compute_fold_yields_jax(
                x, mt, halves=True, return_norm=True
            )
            def half_term(i):
                return self._replica_term(
                    n_halves[i], norm_halves[i], nobs, lognobs, varnobs, beta0,
                    profile=profile, full_nll=full_nll, fixed_beta=fixed_replica_beta,
                )

            term_A, term_B = half_term(0), half_term(1)
            data_and_bb = w_full * full_term - w_A * term_A - w_B * term_B
        else:
            data_and_bb = full_term

        # Exact BB-stat compensator matching upstream Fitter._compute_mcstat_bb_compensator
        if dref_j is not None and vref_j is not None and (kfold_active or meat or (use_kfold and self.mcStatDebias == "continuousM")):
            u = self._mcstat_bb_u(norm_full)
            if u is not None:
                data_and_bb = data_and_bb + self._profile_correction(u, mt, kfold=kfold_active, meat=meat)

        # Gaussian constraint term on [ParamModel priors | systs]
        lc = _vk.gaussian_constraint_nll(x_phys, x0, self.cw)
        if full_nll:
            lc = lc + _vk.gaussian_constraint_full_offset(self.cw)
            if not (self.chisqFit or self.covarianceFit):
                lc = lc + saturated_offset(nobs, poisson=True)

        ext_terms = (
            self.external_terms
            if (use_kfold and not meat)
            else self.external_terms_non_mcstat
        )
        # External quadratics are expanded in the stored fit coordinates.
        # Prediction-only transforms (blinding, positivity) change the
        # expansion point. Frozen components are projected by the public
        # gradient, HVP and curvature methods.
        ext = compute_external_nll(ext_terms, x, dtype=self.dtype, full_nll=full_nll)
        total = data_and_bb + lc + (ext if ext is not None else 0.0)
        if include_unbinned and self.unbinned_terms:
            total = total + _cf.compute_unbinned_nll(self.unbinned_terms, x_phys, mt[-1])
        if self.regularizer is not None:
            total = total + self.regularizer(x_phys)
        if self._regularizers:
            if not self._regularizers_armed:
                raise RuntimeError(
                    "Regularizers not armed against the current parameter layout; "
                    "call arm_regularizers() (or defaultassign()) first."
                )
            nexp_reg: Optional[jax.Array] = None
            if reg_need_obs:
                nexp_all = jnp.sum(norm_eval, axis=-1)
                if self.bbstat.enabled:
                    nexp_reg, _, _ = self.bbstat.profile_and_apply(
                        nexp_all,
                        norm_eval,
                        nobs,
                        varnobs,
                        lognobs,
                        profile=profile,
                        full=True,
                        fixed_beta=fixed_beta,
                        add_ubeta=True,
                        beta0=beta0,
                    )
                else:
                    nexp_reg = nexp_all
            scale_reg = jnp.exp(2.0 * tau_j)
            for reg in self._regularizers:
                obs_arg = nexp_reg if getattr(reg, "needs_observables", True) else None
                total = total + scale_reg * reg.compute_nll_penalty(x_phys, obs_arg)
        if asimov_g0_j is not None and asimov_x0_j is not None and use_kfold and not meat:
            total = total - jnp.dot(asimov_g0_j, x - asimov_x0_j)
        return total

    def _fisher_surrogate_jax(
        self,
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        model_tensors: tuple[Any, ...],
        *,
        debiased: bool = True,
        projection: bool = False,
        local_norms: Optional[tuple] = None,
    ) -> jax.Array:
        """Scalar whose Hessian is exact Gauss-Newton Fisher curvature (1:1 upstream `_fisher_core`)."""
        del nobs, lognobs, beta0
        x_phys = self._to_physical_x(x)
        norm_full = (self._expected_norm_jax(x, model_tensors, full=False)
                     if local_norms is None else local_norms[0])
        nexp_full = jnp.sum(norm_full, axis=-1)
        var_bb = self._bb_model_variance_jax(norm_full)
        if var_bb is not None:
            var_bb = jax.lax.stop_gradient(var_bb)

        fold_active = self.mcStatDebias == "kfold" and model_tensors[2] is not None

        if fold_active and self._use_loo:
            # The full sample can differ from the replica mean after a
            # nonlinear variation. Use its actual yield for both curvatures.
            per_fold = None
            if debiased:
                per_fold = (self._compute_fold_yields_jax(x, model_tensors)
                            if local_norms is None else jnp.sum(local_norms[1], axis=-1))
            n_sumfold = nexp_full
            nref = jax.lax.stop_gradient(nexp_full)
        elif fold_active:
            per_fold = self._compute_fold_yields_jax(x, model_tensors, halves=False, return_norm=False)
            assert isinstance(per_fold, jax.Array)
            n_sumfold = jnp.sum(per_fold, axis=0)
            nref = jax.lax.stop_gradient(n_sumfold)
        else:
            per_fold = None
            n_sumfold = nexp_full
            nref = jax.lax.stop_gradient(nexp_full)

        if self.covarianceFit:
            assert self.data_cov_inv_j is not None
            Cinv = self.data_cov_inv_j
            if var_bb is not None:
                Cinv = jnp.linalg.inv(jnp.linalg.inv(Cinv) + jnp.diag(var_bb))

            def _quad(r: jax.Array) -> jax.Array:
                if r.ndim == 1:
                    return jnp.dot(r, Cinv @ r)
                return jnp.sum(r * (r @ Cinv.T))
        else:
            var = varnobs if self.chisqFit else nref
            assert var is not None
            if var_bb is not None:
                var = var + var_bb
            D = jnp.where(var > 0.0, 1.0 / jnp.where(var > 0.0, var, 1.0), 0.0)

            def _quad(r: jax.Array) -> jax.Array:
                if r.ndim == 1:
                    return jnp.sum(D * jnp.square(r))
                return jnp.sum(D[None, :] * jnp.square(r))

        r_sum = n_sumfold - jax.lax.stop_gradient(n_sumfold)
        if fold_active and debiased:
            assert per_fold is not None and self._n_folds is not None
            r_f = per_fold - jax.lax.stop_gradient(per_fold)
            if self._use_loo:
                s_gn = 0.5 * _vk.mcstat_loo_combine(_quad(r_sum), _quad(r_f), self._n_folds)
            else:
                coeff = self._n_folds / (self._n_folds - 1.0)
                s_gn = 0.5 * coeff * (_quad(r_sum) - _quad(r_f))
        else:
            s_gn = 0.5 * _quad(r_sum)

        # Marginal variance term for moving BB-stat variance (meat or continuous-M)
        if not projection and self._mcstat_bb_comp_active and not (debiased and fold_active):
            u = self._mcstat_bb_u(norm_full)
            if u is not None:
                W = 0.5 * jnp.sum(jnp.square(u), axis=-1)
                if self.chisqFit:
                    assert varnobs is not None
                    var_data = varnobs[: self.nbins]
                elif self.covarianceFit:
                    assert self.data_cov_inv_j is not None
                    var_data = jnp.diag(jnp.linalg.inv(self.data_cov_inv_j))[: self.nbins]
                else:
                    var_data = nexp_full[: self.nbins]
                V = jax.lax.stop_gradient(var_data + 2.0 * W)
                rW = W - jax.lax.stop_gradient(W)
                s_marg = jnp.sum(
                    jnp.where(V > 0.0, jnp.square(rW) / jnp.where(V > 0.0, jnp.square(V), 1.0), 0.0)
                )
                s_gn = s_gn - s_marg

        lc = _vk.gaussian_constraint_nll(x_phys, x0, self.cw)
        ext_terms = () if projection else (
            self.external_terms if debiased else self.external_terms_non_mcstat)
        ext = compute_external_nll(ext_terms, x, dtype=self.dtype, full_nll=False)
        total = s_gn + lc + (ext if ext is not None else 0.0)
        if self.unbinned_terms:
            total = total + _cf.compute_unbinned_nll(self.unbinned_terms, x_phys, model_tensors[-1])
        if self.regularizer is not None:
            total = total + self.regularizer(x_phys)
        if self._regularizers:
            tau_j = (
                model_tensors[9]
                if len(model_tensors) > 9
                else jnp.asarray(self._tau, dtype=self.dtype)
            )
            nexp_reg_f: Optional[jax.Array] = None
            if self._regularizers_need_observables():
                norm_all_f = self._expected_norm_jax(x, model_tensors, full=True)
                nexp_reg_f = jnp.sum(norm_all_f, axis=-1)
            scale_reg = jnp.exp(2.0 * tau_j)
            for reg in self._regularizers:
                obs_arg = nexp_reg_f if getattr(reg, "needs_observables", True) else None
                total = total + scale_reg * reg.compute_nll_penalty(x_phys, obs_arg)
        return total

    def _build_jit_kernels(self) -> None:
        """Build `jax.jit`-compiled loss, grad, exact forward-over-reverse HVP, Fisher, meat, and `vmap` APIs.

        ALL large model tensors are passed as explicit arguments (`model_tensors`)
        so ZERO multi-GB constants are ever closed over into XLA executables.
        """
        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)

        def _obj(x, nobs, lognobs, varnobs, x0, beta0, mt):
            return self._compute_nll_jax(
                x, nobs, lognobs, varnobs, x0, beta0, mt, profile=True, full_nll=False, use_kfold=True, meat=False
            )

        def _obj_ordinary(x, nobs, lognobs, varnobs, x0, beta0, mt):
            return self._compute_nll_jax(
                x, nobs, lognobs, varnobs, x0, beta0, mt, profile=True, full_nll=False, use_kfold=False, meat=False
            )

        def _obj_meat(x, nobs, lognobs, varnobs, x0, beta0, mt):
            return self._compute_nll_jax(
                x, nobs, lognobs, varnobs, x0, beta0, mt, profile=True, full_nll=False, use_kfold=False, meat=True
            )

        def _val_grad(x, nobs, lognobs, varnobs, x0, beta0, mt):
            return jax.value_and_grad(_obj, argnums=0)(x, nobs, lognobs, varnobs, x0, beta0, mt)

        def _val_grad_ordinary(x, nobs, lognobs, varnobs, x0, beta0, mt):
            return jax.value_and_grad(_obj_ordinary, argnums=0)(x, nobs, lognobs, varnobs, x0, beta0, mt)

        def _hessp_only(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            _, hv = jax.jvp(lambda z: jax.grad(_obj, argnums=0)(z, nobs, lognobs, varnobs, x0, beta0, mt), (x,), (p,))
            return hv

        def _hessp_only_ordinary(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            _, hv = jax.jvp(
                lambda z: jax.grad(_obj_ordinary, argnums=0)(z, nobs, lognobs, varnobs, x0, beta0, mt), (x,), (p,)
            )
            return hv

        def _val_grad_hessp(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            (val, grad), (_, hv) = jax.jvp(
                lambda z: _val_grad(z, nobs, lognobs, varnobs, x0, beta0, mt), (x,), (p,)
            )
            return val, grad, hv

        def _val_grad_hess(x, nobs, lognobs, varnobs, x0, beta0, mt):
            val, grad = _val_grad(x, nobs, lognobs, varnobs, x0, beta0, mt)
            hess = jax.jacfwd(jax.grad(_obj, argnums=0), argnums=0)(x, nobs, lognobs, varnobs, x0, beta0, mt)
            return val, grad, hess

        def _hessp_meat(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            _, hv = jax.jvp(
                lambda z: jax.grad(_obj_meat, argnums=0)(z, nobs, lognobs, varnobs, x0, beta0, mt), (x,), (p,)
            )
            return hv

        def _hessp_fisher_deb(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            _, hv = jax.jvp(
                lambda z: jax.grad(self._fisher_surrogate_jax, argnums=0)(
                    z, nobs, lognobs, varnobs, x0, beta0, mt, debiased=True
                ),
                (x,),
                (p,),
            )
            return hv

        def _hessp_fisher_full(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            _, hv = jax.jvp(
                lambda z: jax.grad(self._fisher_surrogate_jax, argnums=0)(
                    z, nobs, lognobs, varnobs, x0, beta0, mt, debiased=False
                ),
                (x,),
                (p,),
            )
            return hv

        if self.unbinned_terms:
            self._jit_binned = wrap(lambda x, *args: self._compute_nll_jax(
                x, *args, include_unbinned=False,
            ))
            self._jit_binned_ordinary = wrap(lambda x, *args: self._compute_nll_jax(
                x, *args, include_unbinned=False, use_kfold=False,
            ))
        self._jit_val = wrap(_obj)
        self._jit_val_ordinary = wrap(_obj_ordinary)
        self._jit_val_grad = wrap(_val_grad)
        self._jit_val_grad_ordinary = wrap(_val_grad_ordinary)
        self._jit_hessp_only = wrap(_hessp_only)
        self._jit_hessp_only_ordinary = wrap(_hessp_only_ordinary)
        self._jit_val_grad_hessp = wrap(_val_grad_hessp)
        self._jit_hessp_chunk = wrap(
            jax.vmap(_hessp_only, in_axes=(None, 0, None, None, None, None, None, None))
        )
        self._direct_loo_kernels = {}
        self._direct_loo_builders = {}
        self._direct_penalty = None
        self._direct_loo_windows = {}
        self._packing_plans = {}
        self._direct_loo_over_budget = set()
        def _hessp_gn(x, p, *args):
            def objective(z):
                return gauss_newton_surrogate(self, z, *args)
            return jax.jvp(jax.grad(objective), (x,), (p,))[1]

        self._jit_hessp_gn_chunk = wrap(
            jax.vmap(_hessp_gn, in_axes=(None, 0, None, None, None, None, None, None))
        )
        self._jit_hessp_ordinary_chunk = wrap(
            jax.vmap(_hessp_only_ordinary, in_axes=(None, 0, None, None, None, None, None, None))
        )
        self._jit_hessp_meat_chunk = wrap(
            jax.vmap(_hessp_meat, in_axes=(None, 0, None, None, None, None, None, None))
        )
        self._jit_hessp_fisher_deb_chunk = wrap(
            jax.vmap(_hessp_fisher_deb, in_axes=(None, 0, None, None, None, None, None, None))
        )
        self._jit_hessp_fisher_full_chunk = wrap(
            jax.vmap(_hessp_fisher_full, in_axes=(None, 0, None, None, None, None, None, None))
        )
        self._jit_val_grad_hess = wrap(_val_grad_hess)

        # Batched API via jax.vmap over leading batch axis
        self._jit_val_batched = wrap(jax.vmap(_obj, in_axes=(0, None, None, None, None, None, None)))
        self._jit_val_grad_batched = wrap(jax.vmap(_val_grad, in_axes=(0, None, None, None, None, None, None)))
        self._jit_val_grad_hessp_batched = wrap(
            jax.vmap(_val_grad_hessp, in_axes=(0, 0, None, None, None, None, None, None))
        )
        self._jit_val_grad_hess_batched = wrap(
            jax.vmap(_val_grad_hess, in_axes=(0, None, None, None, None, None, None))
        )

        # Lazy-compiled split-meat, linearized HVP/Fisher/split-meat, GPU Cholesky, no-bbb Hessian, and global-impact kernels
        self._jit_split_meat_chunk: Optional[Callable[..., Any]] = None
        # A fresh callable keeps a retained JIT trace from supplying old
        # blinding offsets after the fitter is re-armed.
        self._jit_residual_scores = wrap(lambda *args: self._residual_score_rows(*args))
        self._jit_hessp_no_bbb_chunk: Optional[Callable[..., Any]] = None
        self._jit_beta_jvp_single: Optional[Callable[..., Any]] = None
        self._jit_beta_jvp_batch: Optional[Callable[..., Any]] = None
        self._jit_lbeta_d2: Optional[Callable[..., Any]] = None
        self._jit_lin_build_cache: dict[tuple[bool, bool], Callable[..., Any]] = {}
        self._jit_lin_hvp_single: dict[tuple[bool, bool], Callable[..., Any]] = {}
        self._jit_lin_hvp_chunk: dict[tuple[bool, bool], Callable[..., Any]] = {}
        self._jit_lin_fisher_build: dict[bool, Callable[..., Any]] = {}
        self._jit_lin_fisher_chunk: dict[bool, Callable[..., Any]] = {}
        self._jit_lin_split_meat_build: Optional[Callable[..., Any]] = None
        self._jit_lin_split_meat_chunk: Optional[Callable[..., Any]] = None
        self._jit_cho_inv: Optional[Callable[..., Any]] = None
        self._lin_pm_table_cached: Optional[tuple[Any, ...]] = None
        self._lin_pm_table_built: bool = False
        self._jit_bin_dgemm_hess_kernels: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._jit_bin_dgemm_fisher_kernels: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._jit_bin_dgemm_split_meat_kernels: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._bin_dgemm_k_partition_cache: dict[tuple[Any, ...], Any] = {}
        self._jit_kernels_built = True

    def _can_use_linearized_hvp(self) -> bool:
        """True when exact per-bin cached linearization applies (zero approximation)."""
        return bool(
            self.use_direct_hessian and (not self.covarianceFit)
            # With two folds the two rescaled halves are the delete-one replicas.
            and (not self._use_loo or self._n_folds == 2)
            and self.systematic_type != "normal"
            and (self.allowNegativeParam or self.npoi == 0)
            and (not self._logk_is_sparse)
            and self._has_logk
            and (not self._regularizers)
        )

    def _transform_fold_deviation(self, delta):
        """Two-group or two-replica mask and bound, including their derivatives."""
        if self._has_shared_loo:
            delta = jnp.where(self._loo_shared, 0., delta)
        return _bound_fold_deviation(delta, self.mcstat_fold_bound, mode=self.mcstat_fold_bound_form)

    def _eval_rnorm_pm(self, x_pm: jax.Array) -> jax.Array:
        rnorm = self.param_model.compute(x_pm, full=False)
        if rnorm.shape[0] == 1 and self.nbins > 1:
            return jnp.broadcast_to(rnorm, (self.nbins, self.nproc))
        return rnorm[: self.nbins]

    def _split_halves_transpose(self, u_a: jax.Array, u_b: jax.Array, k: int) -> jax.Array:
        a_n = k // 2
        b_n = k - a_n
        sa = (k / float(a_n)) * u_a[None, :, :]
        sb = (k / float(b_n)) * u_b[None, :, :]
        return jnp.concatenate(
            [
                jnp.broadcast_to(sa, (a_n, self.nbins, self.nproc)),
                jnp.broadcast_to(sb, (b_n, self.nbins, self.nproc)),
            ],
            axis=0,
        )

    def _bin_grad_and_hess_y(
        self,
        phi_fn: Callable[[jax.Array], jax.Array],
        y: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Exact per-bin gradient `(nbins, nproc)` & Hessian `(nbins, nproc, nproc)` in `nproc` JVPs."""
        grad_fn = jax.grad(phi_fn)
        g_y = grad_fn(y)
        eye_p = jnp.eye(self.nproc, dtype=self.dtype)
        E = jnp.broadcast_to(eye_p[:, None, :], (self.nproc, self.nbins, self.nproc))
        W_cols = jax.vmap(lambda e_q: jax.jvp(grad_fn, (y,), (e_q,))[1], in_axes=0)(E)
        W_y = jnp.transpose(W_cols, (1, 2, 0))
        return g_y, W_y

    def _get_linearized_hvp_kernels(
        self, *, use_kfold: bool, meat: bool
    ) -> tuple[Callable[..., Any], Callable[..., jax.Array], Callable[..., jax.Array]]:
        key = (bool(use_kfold), bool(meat))
        if key in self._jit_lin_hvp_single:
            return (
                self._jit_lin_build_cache[key],
                self._jit_lin_hvp_single[key],
                self._jit_lin_hvp_chunk[key],
            )

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)
        log_normal = self.systematic_type == "log_normal"
        sym = self.symmetric_tensor
        nparams = self.nparams
        nsyst = self.nsyst
        pm_linear = bool(getattr(self.param_model, "is_linear", False))
        ext_terms = self.external_terms if (use_kfold and not meat) else self.external_terms_non_mcstat
        has_ext_or_reg = bool(ext_terms) or (self.regularizer is not None)
        kfold_on = bool(use_kfold and (not meat) and self.mcStatDebias == "kfold" and self._norm_folds_j is not None)
        k_folds = int(self._n_folds) if (kfold_on and self._n_folds is not None) else 0
        split_lk = bool(kfold_on and (self._logk_folds_j is not None))
        use_fold_bound = bool(split_lk and log_normal and (self.mcstat_fold_bound > 0.0 or self._has_shared_loo))
        if kfold_on:
            assert self._jackknife_weights is not None
            w_full, w_A, w_B = self._jackknife_weights
        else:
            w_full, w_A, w_B = 1.0, 0.0, 0.0

        def _mta_tail(th: jax.Array) -> jax.Array:
            return _vk.rabbit_half_mthetaalpha(th)[nsyst:]

        def _build_cache(x, nobs, lognobs, varnobs, x0, beta0, mt):
            del x0
            norm_dense_j = mt[0][: self.nbins]
            lk_obs = mt[1]
            nf = mt[2]
            lk_f = mt[3]
            dref_j = mt[5]
            vref_j = mt[6]

            x_phys = self._to_physical_x(x)
            x_pm = x_phys[:nparams]
            theta = x_phys[nparams:]
            rnorm = self._eval_rnorm_pm(x_pm) if nparams > 0 else jnp.ones((self.nbins, self.nproc), dtype=self.dtype)

            if sym:
                mta = theta
                d1_tail = jnp.zeros((0,), dtype=self.dtype)
                d2_tail = jnp.zeros((0,), dtype=self.dtype)
            else:
                mta = _vk.rabbit_half_mthetaalpha(theta)
                ones_th = jnp.ones_like(theta)
                d1_tail = jax.jvp(_mta_tail, (theta,), (ones_th,))[1]
                d2_tail = jax.jvp(lambda z: jax.jvp(_mta_tail, (z,), (ones_th,))[1], (theta,), (ones_th,))[1]

            z_full = self._logk_matvec(lk_obs, mta, full=False)
            if log_normal:
                clip_full = jnp.where((z_full > -500.0) & (z_full < 500.0), 1.0, 0.0)
                n0_expz = norm_dense_j * jnp.exp(jnp.clip(z_full, -500.0, 500.0))
                y_full = n0_expz * rnorm
            else:
                clip_full = jnp.ones_like(z_full)
                n0_expz = norm_dense_j + z_full
                y_full = n0_expz * rnorm

            comp_on = bool(
                dref_j is not None
                and vref_j is not None
                and (kfold_on or meat or (use_kfold and self.mcStatDebias == "continuousM"))
            )

            def _phi_full(y_in: jax.Array) -> jax.Array:
                ne = jnp.sum(y_in, axis=-1)
                val = w_full * self._profile_single_term(
                    ne, y_in, nobs, lognobs, varnobs, beta0, profile=True, full_nll=False, add_ubeta=True
                )
                if comp_on:
                    u = self._mcstat_bb_u(y_in)
                    if u is not None:
                        val = val + self._profile_correction(u, mt, kfold=kfold_on, meat=meat)
                return val

            g_full, W_full = self._bin_grad_and_hess_y(_phi_full, y_full)

            if kfold_on:
                assert nf is not None
                if split_lk:
                    z_f_raw = self._logk_folds_matvec(lk_f, mta)
                    if use_fold_bound:
                        u_fb = z_f_raw - z_full[None, :, :]
                        fb_val = self._transform_fold_deviation(u_fb)
                        z_f_eff = z_full[None, :, :] + fb_val
                        _fb_sum = lambda s: jnp.sum(
                            self._transform_fold_deviation(s)
                        )
                        d1_fb = jax.grad(_fb_sum)(u_fb)
                        d2_fb = jax.grad(lambda s: jnp.sum(jax.grad(_fb_sum)(s)))(u_fb)
                    else:
                        z_f_eff = z_f_raw
                        d1_fb = jnp.ones((1,), dtype=self.dtype)
                        d2_fb = jnp.zeros((1,), dtype=self.dtype)
                else:
                    z_f_eff = jnp.broadcast_to(z_full[None, :, :], (k_folds, self.nbins, self.nproc))
                    d1_fb = jnp.ones((1,), dtype=self.dtype)
                    d2_fb = jnp.zeros((1,), dtype=self.dtype)

                if log_normal:
                    clip_f = jnp.where((z_f_eff > -500.0) & (z_f_eff < 500.0), 1.0, 0.0)
                    n0f_expz = nf * jnp.exp(jnp.clip(z_f_eff, -500.0, 500.0))
                    y_f = n0f_expz * rnorm[None, :, :]
                else:
                    clip_f = jnp.ones_like(z_f_eff)
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    n0f_expz = nf
                    y_f = nf * rnorm[None, :, :] + add_sc * z_f_eff

                y_halves = split_halves(y_f)

                def _phi_A(y_in: jax.Array) -> jax.Array:
                    return -w_A * self._profile_single_term(
                        jnp.sum(y_in, axis=-1), y_in, nobs, lognobs, varnobs, beta0,
                        profile=True, full_nll=False, add_ubeta=False,
                    )

                def _phi_B(y_in: jax.Array) -> jax.Array:
                    return -w_B * self._profile_single_term(
                        jnp.sum(y_in, axis=-1), y_in, nobs, lognobs, varnobs, beta0,
                        profile=True, full_nll=False, add_ubeta=False,
                    )

                g_A, W_A = self._bin_grad_and_hess_y(_phi_A, y_halves[0])
                g_B, W_B = self._bin_grad_and_hess_y(_phi_B, y_halves[1])
                g_yf = self._split_halves_transpose(g_A, g_B, k_folds)
            else:
                n0f_expz = jnp.zeros((1,), dtype=self.dtype)
                y_f = jnp.zeros((1,), dtype=self.dtype)
                clip_f = jnp.zeros((1,), dtype=self.dtype)
                d1_fb = jnp.zeros((1,), dtype=self.dtype)
                d2_fb = jnp.zeros((1,), dtype=self.dtype)
                g_yf = jnp.zeros((1,), dtype=self.dtype)
                W_A = jnp.zeros((1,), dtype=self.dtype)
                W_B = jnp.zeros((1,), dtype=self.dtype)

            # Precompute g_mta_tail ONLY when asymmetric (needed for diagonal m''(theta) term)
            if not sym:
                g_zfull_primal = (g_full * y_full * clip_full) if log_normal else (g_full * rnorm)
                if kfold_on:
                    g_zeff_primal = (
                        (g_yf * y_f * clip_f)
                        if log_normal
                        else (g_yf * (1.0 if split_lk else (1.0 / k_folds)))
                    )
                    if split_lk:
                        if use_fold_bound:
                            g_mta_f = self._logk_folds_rmatvec(lk_f, g_zeff_primal * d1_fb)
                            g_zfull_primal = g_zfull_primal + jnp.sum(g_zeff_primal * (1.0 - d1_fb), axis=0)
                        else:
                            g_mta_f = self._logk_folds_rmatvec(lk_f, g_zeff_primal)
                        g_mta_tot = self._logk_rmatvec(lk_obs, g_zfull_primal) + g_mta_f
                    else:
                        g_zfull_primal = g_zfull_primal + jnp.sum(g_zeff_primal, axis=0)
                        g_mta_tot = self._logk_rmatvec(lk_obs, g_zfull_primal)
                else:
                    g_mta_tot = self._logk_rmatvec(lk_obs, g_zfull_primal)
                g_mta_tail = g_mta_tot[nsyst:]
            else:
                g_mta_tail = jnp.zeros((0,), dtype=self.dtype)

            return (
                x_phys,
                rnorm,
                n0_expz,
                y_full,
                clip_full,
                g_full,
                W_full,
                d1_tail,
                d2_tail,
                g_mta_tail,
                n0f_expz,
                y_f,
                clip_f,
                d1_fb,
                d2_fb,
                g_yf,
                W_A,
                W_B,
            )

        def _hvp_lin(p, cache, mt):
            (
                x_phys,
                rnorm,
                n0_expz,
                y_full,
                clip_full,
                g_full,
                W_full,
                d1_tail,
                d2_tail,
                g_mta_tail,
                n0f_expz,
                y_f,
                clip_f,
                d1_fb,
                d2_fb,
                g_yf,
                W_A,
                W_B,
            ) = cache
            lk_obs = mt[1]
            lk_f = mt[3]

            dp_pm = p[:nparams]
            dp_th = p[nparams:]

            if nparams > 0:
                x_pm = x_phys[:nparams]
                _, dr = jax.jvp(self._eval_rnorm_pm, (x_pm,), (dp_pm,))
            else:
                dr = jnp.zeros((self.nbins, self.nproc), dtype=self.dtype)

            dmta = dp_th if sym else jnp.concatenate([dp_th, d1_tail * dp_th], axis=0)

            dz_full = self._logk_matvec(lk_obs, dmta, full=False)
            dz_full_c = dz_full * clip_full
            if log_normal:
                dy_full = y_full * dz_full_c + n0_expz * dr
                d2y_full = jnp.einsum("bpq,bq->bp", W_full, dy_full)
                u_zfull = (y_full * d2y_full + g_full * dy_full) * clip_full
                u_r_tot = n0_expz * (d2y_full + g_full * dz_full_c)
                w_r_tot = g_full * n0_expz
            else:
                dy_full = rnorm * dz_full + n0_expz * dr
                d2y_full = jnp.einsum("bpq,bq->bp", W_full, dy_full)
                u_zfull = rnorm * d2y_full + g_full * dr
                u_r_tot = n0_expz * d2y_full + g_full * dz_full
                w_r_tot = g_full * n0_expz

            u_zf_raw = None
            if kfold_on:
                if split_lk:
                    dz_f_raw = self._logk_folds_matvec(lk_f, dmta)
                    if use_fold_bound:
                        du_fb = dz_f_raw - dz_full[None, :, :]
                        dz_f_eff = dz_full[None, :, :] + d1_fb * du_fb
                    else:
                        du_fb = None
                        dz_f_eff = dz_f_raw
                else:
                    du_fb = None
                    dz_f_eff = jnp.broadcast_to(dz_full[None, :, :], (k_folds, self.nbins, self.nproc))

                dz_f_c = dz_f_eff * clip_f
                if log_normal:
                    dy_f = y_f * dz_f_c + n0f_expz * dr[None, :, :]
                else:
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    dy_f = n0f_expz * dr[None, :, :] + add_sc * dz_f_eff

                dy_halves = split_halves(dy_f)
                d2_A = jnp.einsum("bpq,bq->bp", W_A, dy_halves[0])
                d2_B = jnp.einsum("bpq,bq->bp", W_B, dy_halves[1])
                d2_yf = self._split_halves_transpose(d2_A, d2_B, k_folds)

                if log_normal:
                    u_zeff = (y_f * d2_yf + g_yf * dy_f) * clip_f
                    u_r_tot = u_r_tot + jnp.sum(n0f_expz * (d2_yf + g_yf * dz_f_c), axis=0)
                    w_r_tot = w_r_tot + jnp.sum(g_yf * n0f_expz, axis=0)
                else:
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    u_zeff = add_sc * d2_yf
                    u_r_tot = u_r_tot + jnp.sum(n0f_expz * d2_yf, axis=0)
                    w_r_tot = w_r_tot + jnp.sum(g_yf * n0f_expz, axis=0)

                if split_lk:
                    if use_fold_bound:
                        assert du_fb is not None
                        u_d2 = (g_yf * y_f * clip_f) * d2_fb * du_fb
                        u_zf_raw = u_zeff * d1_fb + u_d2
                        u_zfull = u_zfull + jnp.sum(u_zeff * (1.0 - d1_fb) - u_d2, axis=0)
                    else:
                        u_zf_raw = u_zeff
                else:
                    u_zfull = u_zfull + jnp.sum(u_zeff, axis=0)

            hv_mta = self._logk_rmatvec(lk_obs, u_zfull)
            if u_zf_raw is not None:
                hv_mta = hv_mta + self._logk_folds_rmatvec(lk_f, u_zf_raw)

            if sym:
                hv_th = hv_mta
            else:
                hv_th = hv_mta[:nsyst] + d1_tail * hv_mta[nsyst:] + g_mta_tail * d2_tail * dp_th

            if nparams > 0:
                x_pm = x_phys[:nparams]
                _, vjp_r = jax.vjp(self._eval_rnorm_pm, x_pm)
                hv_pm = vjp_r(u_r_tot)[0]
                if not pm_linear:
                    _, inner_pm = jax.jvp(
                        lambda z: jax.grad(lambda zz: jnp.sum(w_r_tot * self._eval_rnorm_pm(zz)))(z),
                        (x_pm,),
                        (dp_pm,),
                    )
                    hv_pm = hv_pm + inner_pm
                hv = jnp.concatenate([hv_pm, hv_th], axis=0)
            else:
                hv = hv_th

            # Gaussian constraint quadratic term: cw * dp
            hv = hv + self.cw * p

            # External terms & regularizer (zero logk — tiny!)
            if has_ext_or_reg:
                def _ext_reg(z_phys: jax.Array) -> jax.Array:
                    tot = jnp.asarray(0.0, dtype=self.dtype)
                    if ext_terms:
                        ev = compute_external_nll(ext_terms, z_phys, dtype=self.dtype, full_nll=False)
                        if ev is not None:
                            tot = tot + ev
                    if self.regularizer is not None:
                        tot = tot + self.regularizer(z_phys)
                    return tot

                _, hv_er = jax.jvp(jax.grad(_ext_reg), (x_phys,), (p,))
                hv = hv + hv_er

            return hv

        build_j = wrap(_build_cache)
        single_j = wrap(_hvp_lin)
        chunk_j = wrap(jax.vmap(_hvp_lin, in_axes=(0, None, None)))
        self._jit_lin_build_cache[key] = build_j
        self._jit_lin_hvp_single[key] = single_j
        self._jit_lin_hvp_chunk[key] = chunk_j
        return build_j, single_j, chunk_j

    def _get_linearized_cache(
        self, x_np: np.ndarray, *, use_kfold: bool, meat: bool
    ) -> tuple[Any, ...]:
        """Return cached GPU linearization at `x_np`, rebuilding only when `x` or state changes."""
        mode_key = (bool(use_kfold), bool(meat), self._state_version)
        if (
            self._lin_hvp_cache is not None
            and self._lin_hvp_cache_key == mode_key
            and self._lin_hvp_last_x is not None
            and np.array_equal(x_np, self._lin_hvp_last_x)
        ):
            return self._lin_hvp_cache
        build_j, _, _ = self._get_linearized_hvp_kernels(use_kfold=use_kfold, meat=meat)
        xv = jnp.asarray(x_np, dtype=self.dtype)
        cache = build_j(xv, *self._current_args())
        self._lin_hvp_cache = cache
        self._lin_hvp_cache_key = mode_key
        self._lin_hvp_last_x = x_np.copy()
        return cache

    def _get_linearized_fisher_kernels(
        self, *, debiased: bool
    ) -> tuple[Callable[..., Any], Callable[..., jax.Array]]:
        key = bool(debiased)
        if key in self._jit_lin_fisher_chunk:
            return self._jit_lin_fisher_build[key], self._jit_lin_fisher_chunk[key]

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)
        log_normal = self.systematic_type == "log_normal"
        sym = self.symmetric_tensor
        nparams = self.nparams
        nsyst = self.nsyst
        fold_active = bool(self.mcStatDebias == "kfold" and self._norm_folds_j is not None)
        k_folds = int(self._n_folds) if (fold_active and self._n_folds is not None) else 0
        split_lk = bool(fold_active and (self._logk_folds_j is not None))
        use_fold_bound = bool(split_lk and log_normal and (self.mcstat_fold_bound > 0.0 or self._has_shared_loo))
        marg_on = bool(self._mcstat_bb_comp_active and not (debiased and fold_active))
        ext_terms = self.external_terms if debiased else self.external_terms_non_mcstat
        has_ext_or_reg = bool(ext_terms) or (self.regularizer is not None)

        def _mta_tail(th: jax.Array) -> jax.Array:
            return _vk.rabbit_half_mthetaalpha(th)[nsyst:]

        def _build(x, nobs, lognobs, varnobs, x0, beta0, mt):
            del nobs, lognobs, x0, beta0
            norm_dense_j = mt[0][: self.nbins]
            lk_obs = mt[1]
            nf = mt[2]
            lk_f = mt[3]

            x_phys = self._to_physical_x(x)
            x_pm = x_phys[:nparams]
            theta = x_phys[nparams:]
            rnorm = self._eval_rnorm_pm(x_pm) if nparams > 0 else jnp.ones((self.nbins, self.nproc), dtype=self.dtype)
            if sym:
                mta = theta
                d1_tail = jnp.zeros((0,), dtype=self.dtype)
            else:
                mta = _vk.rabbit_half_mthetaalpha(theta)
                d1_tail = jax.jvp(_mta_tail, (theta,), (jnp.ones_like(theta),))[1]

            z_full = self._logk_matvec(lk_obs, mta, full=False)
            if log_normal:
                clip_full = jnp.where((z_full > -500.0) & (z_full < 500.0), 1.0, 0.0)
                n0_expz = norm_dense_j * jnp.exp(jnp.clip(z_full, -500.0, 500.0))
                y_full = n0_expz * rnorm
            else:
                clip_full = jnp.ones_like(z_full)
                n0_expz = norm_dense_j + z_full
                y_full = n0_expz * rnorm

            nexp_full = jnp.sum(y_full, axis=-1)
            var_bb = self._bb_model_variance_jax(y_full)

            if fold_active:
                assert nf is not None
                if split_lk:
                    z_f_raw = self._logk_folds_matvec(lk_f, mta)
                    if use_fold_bound:
                        u_fb = z_f_raw - z_full[None, :, :]
                        z_f_eff = z_full[None, :, :] + self._transform_fold_deviation(u_fb)
                        _fb_sum = lambda s: jnp.sum(
                            self._transform_fold_deviation(s)
                        )
                        d1_fb = jax.grad(_fb_sum)(u_fb)
                    else:
                        z_f_eff = z_f_raw
                        d1_fb = jnp.ones((1,), dtype=self.dtype)
                else:
                    z_f_eff = jnp.broadcast_to(z_full[None, :, :], (k_folds, self.nbins, self.nproc))
                    d1_fb = jnp.ones((1,), dtype=self.dtype)

                if log_normal:
                    clip_f = jnp.where((z_f_eff > -500.0) & (z_f_eff < 500.0), 1.0, 0.0)
                    n0f_expz = nf * jnp.exp(jnp.clip(z_f_eff, -500.0, 500.0))
                    y_f = n0f_expz * rnorm[None, :, :]
                else:
                    clip_f = jnp.ones_like(z_f_eff)
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    n0f_expz = nf
                    y_f = nf * rnorm[None, :, :] + add_sc * z_f_eff
                nref = nexp_full if self._use_loo else jnp.sum(jnp.sum(y_f, axis=-1), axis=0)
            else:
                n0f_expz = jnp.zeros((1,), dtype=self.dtype)
                y_f = jnp.zeros((1,), dtype=self.dtype)
                clip_f = jnp.zeros((1,), dtype=self.dtype)
                d1_fb = jnp.zeros((1,), dtype=self.dtype)
                nref = nexp_full

            var = varnobs if self.chisqFit else nref
            assert var is not None
            if var_bb is not None:
                var = var + var_bb
            D = jnp.where(var > 0.0, 1.0 / jnp.where(var > 0.0, var, 1.0), 0.0)

            # Optional marginal-variance quadratic Hessian W_marg(y_full) (when marg_on)
            if marg_on:
                u0 = self._mcstat_bb_u(y_full)
                if u0 is not None:
                    W0 = 0.5 * jnp.sum(jnp.square(u0), axis=-1)
                    var_data = varnobs[: self.nbins] if self.chisqFit else nexp_full[: self.nbins]
                    assert var_data is not None
                    V_ref = var_data + 2.0 * W0

                    def _phi_marg(y_in: jax.Array) -> jax.Array:
                        u_in = self._mcstat_bb_u(y_in)
                        assert u_in is not None
                        W_in = 0.5 * jnp.sum(jnp.square(u_in), axis=-1)
                        rW = W_in - W0
                        return -jnp.sum(
                            jnp.where(V_ref > 0.0, jnp.square(rW) / jnp.where(V_ref > 0.0, jnp.square(V_ref), 1.0), 0.0)
                        )

                    _, W_marg = self._bin_grad_and_hess_y(_phi_marg, y_full)
                else:
                    W_marg = jnp.zeros((1,), dtype=self.dtype)
            else:
                W_marg = jnp.zeros((1,), dtype=self.dtype)

            return (
                x_phys,
                rnorm,
                n0_expz,
                y_full,
                clip_full,
                d1_tail,
                n0f_expz,
                y_f,
                clip_f,
                d1_fb,
                D,
                W_marg,
            )

        def _fisher_hvp(p, cache, mt):
            (
                x_phys,
                rnorm,
                n0_expz,
                y_full,
                clip_full,
                d1_tail,
                n0f_expz,
                y_f,
                clip_f,
                d1_fb,
                D,
                W_marg,
            ) = cache
            lk_obs = mt[1]
            lk_f = mt[3]

            dp_pm = p[:nparams]
            dp_th = p[nparams:]
            if nparams > 0:
                _, dr = jax.jvp(self._eval_rnorm_pm, (x_phys[:nparams],), (dp_pm,))
            else:
                dr = jnp.zeros((self.nbins, self.nproc), dtype=self.dtype)

            dmta = dp_th if sym else jnp.concatenate([dp_th, d1_tail * dp_th], axis=0)
            has_marg = marg_on and (W_marg.ndim == 3)
            need_zfull = self._use_loo or (not fold_active) or (not split_lk) or use_fold_bound or has_marg
            dz_full = self._logk_matvec(lk_obs, dmta, full=False) if need_zfull else None

            u_zfull = jnp.zeros((self.nbins, self.nproc), dtype=self.dtype)
            u_zf_raw = None
            u_r_tot = jnp.zeros((self.nbins, self.nproc), dtype=self.dtype)

            if fold_active:
                if split_lk:
                    dz_f_raw = self._logk_folds_matvec(lk_f, dmta)
                    if use_fold_bound:
                        assert dz_full is not None
                        dz_f_eff = dz_full[None, :, :] + d1_fb * (dz_f_raw - dz_full[None, :, :])
                    else:
                        dz_f_eff = dz_f_raw
                else:
                    assert dz_full is not None
                    dz_f_eff = jnp.broadcast_to(dz_full[None, :, :], (k_folds, self.nbins, self.nproc))

                if log_normal:
                    dy_f = y_f * (dz_f_eff * clip_f) + n0f_expz * dr[None, :, :]
                else:
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    dy_f = n0f_expz * dr[None, :, :] + add_sc * dz_f_eff

                dn_f = jnp.sum(dy_f, axis=-1)  # (k, nbins)
                dn_sum = jnp.sum(dn_f, axis=0)  # (nbins,)
                if self._use_loo:
                    # The cached y_f are unscaled. At k=2 the replica
                    # Jacobian is 2 J_f and the replica coefficient is -1/2.
                    u_n_f = -2.0 * D[None, :] * dn_f if debiased else jnp.zeros_like(dn_f)
                elif debiased:
                    coeff = k_folds / (k_folds - 1.0)
                    u_n_f = coeff * D[None, :] * (dn_sum[None, :] - dn_f)
                else:
                    u_n_f = jnp.broadcast_to((D * dn_sum)[None, :], (k_folds, self.nbins))

                if log_normal:
                    u_zeff = y_f * u_n_f[:, :, None] * clip_f
                    u_r_tot = u_r_tot + jnp.sum(n0f_expz * u_n_f[:, :, None], axis=0)
                else:
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    u_zeff = add_sc * jnp.broadcast_to(u_n_f[:, :, None], (k_folds, self.nbins, self.nproc))
                    u_r_tot = u_r_tot + jnp.sum(n0f_expz * u_n_f[:, :, None], axis=0)

                if split_lk:
                    if use_fold_bound:
                        u_zf_raw = u_zeff * d1_fb
                        u_zfull = u_zfull + jnp.sum(u_zeff * (1.0 - d1_fb), axis=0)
                    else:
                        u_zf_raw = u_zeff
                else:
                    u_zfull = u_zfull + jnp.sum(u_zeff, axis=0)
            if not fold_active or self._use_loo:
                assert dz_full is not None
                if log_normal:
                    dy_full = y_full * (dz_full * clip_full) + n0_expz * dr
                    full_weight = 2.0 if self._use_loo and debiased else 1.0
                    u_n = full_weight * D * jnp.sum(dy_full, axis=-1)
                    u_zfull = u_zfull + y_full * u_n[:, None] * clip_full
                    u_r_tot = u_r_tot + n0_expz * u_n[:, None]
                else:
                    dy_full = rnorm * dz_full + n0_expz * dr
                    u_n = D * jnp.sum(dy_full, axis=-1)
                    u_zfull = u_zfull + rnorm * u_n[:, None]
                    u_r_tot = u_r_tot + n0_expz * u_n[:, None]

            if has_marg:
                assert dz_full is not None
                if log_normal:
                    dy_full_m = y_full * (dz_full * clip_full) + n0_expz * dr
                    d2_m = jnp.einsum("bpq,bq->bp", W_marg, dy_full_m)
                    u_zfull = u_zfull + y_full * d2_m * clip_full
                    u_r_tot = u_r_tot + n0_expz * d2_m
                else:
                    dy_full_m = rnorm * dz_full + n0_expz * dr
                    d2_m = jnp.einsum("bpq,bq->bp", W_marg, dy_full_m)
                    u_zfull = u_zfull + rnorm * d2_m
                    u_r_tot = u_r_tot + n0_expz * d2_m

            hv_mta = jnp.zeros((self._logk_k_dim,), dtype=self.dtype)
            if need_zfull:
                hv_mta = hv_mta + self._logk_rmatvec(lk_obs, u_zfull)
            if u_zf_raw is not None:
                hv_mta = hv_mta + self._logk_folds_rmatvec(lk_f, u_zf_raw)

            hv_th = hv_mta if sym else (hv_mta[:nsyst] + d1_tail * hv_mta[nsyst:])
            if nparams > 0:
                _, vjp_r = jax.vjp(self._eval_rnorm_pm, x_phys[:nparams])
                hv_pm = vjp_r(u_r_tot)[0]
                hv = jnp.concatenate([hv_pm, hv_th], axis=0)
            else:
                hv = hv_th

            hv = hv + self.cw * p
            if has_ext_or_reg:
                def _ext_reg(z_phys: jax.Array) -> jax.Array:
                    tot = jnp.asarray(0.0, dtype=self.dtype)
                    if ext_terms:
                        ev = compute_external_nll(ext_terms, z_phys, dtype=self.dtype, full_nll=False)
                        if ev is not None:
                            tot = tot + ev
                    if self.regularizer is not None:
                        tot = tot + self.regularizer(z_phys)
                    return tot

                _, hv_er = jax.jvp(jax.grad(_ext_reg), (x_phys,), (p,))
                hv = hv + hv_er
            return hv

        build_j = wrap(_build)
        chunk_j = wrap(jax.vmap(_fisher_hvp, in_axes=(0, None, None)))
        self._jit_lin_fisher_build[key] = build_j
        self._jit_lin_fisher_chunk[key] = chunk_j
        return build_j, chunk_j

    def _get_linearized_split_meat_kernels(
        self,
    ) -> tuple[Callable[..., Any], Callable[..., jax.Array]]:
        if self._jit_lin_split_meat_build is not None and self._jit_lin_split_meat_chunk is not None:
            return self._jit_lin_split_meat_build, self._jit_lin_split_meat_chunk

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)
        assert self._jackknife_weights is not None and self._n_folds is not None
        _, w_A, w_B = self._jackknife_weights
        k_folds = int(self._n_folds)
        sym = self.symmetric_tensor
        nparams = self.nparams
        nsyst = self.nsyst
        split_lk = self._logk_folds_j is not None
        use_fold_bound = bool(split_lk and (self.mcstat_fold_bound > 0.0 or self._has_shared_loo))

        def _mta_tail(th: jax.Array) -> jax.Array:
            return _vk.rabbit_half_mthetaalpha(th)[nsyst:]

        def _build(x, nobs, lognobs, varnobs, x0, beta0, mt):
            del x0
            lk_obs = mt[1]
            F0 = mt[2]
            lk_f = mt[3]
            v = mt[4]
            assert F0 is not None and v is not None

            x_phys = self._to_physical_x(x)
            x_pm = x_phys[:nparams]
            theta = x_phys[nparams:]
            rnorm = self._eval_rnorm_pm(x_pm) if nparams > 0 else jnp.ones((self.nbins, self.nproc), dtype=self.dtype)
            if sym:
                mta = theta
                d1_tail = jnp.zeros((0,), dtype=self.dtype)
            else:
                mta = _vk.rabbit_half_mthetaalpha(theta)
                d1_tail = jax.jvp(_mta_tail, (theta,), (jnp.ones_like(theta),))[1]

            if split_lk:
                z_f_raw = self._logk_folds_matvec(lk_f, mta)
                if use_fold_bound:
                    z_full = self._logk_matvec(lk_obs, mta, full=False)
                    u_fb = z_f_raw - z_full[None, :, :]
                    z_f_eff = z_full[None, :, :] + self._transform_fold_deviation(u_fb)
                    _fb_sum = lambda s: jnp.sum(
                        self._transform_fold_deviation(s)
                    )
                    d1_fb = jax.grad(_fb_sum)(u_fb)
                else:
                    z_f_eff = z_f_raw
                    d1_fb = jnp.ones((1,), dtype=self.dtype)
            else:
                z_full = self._logk_matvec(lk_obs, mta, full=False)
                z_f_eff = jnp.broadcast_to(z_full[None, :, :], (k_folds, self.nbins, self.nproc))
                d1_fb = jnp.ones((1,), dtype=self.dtype)

            clip_f = jnp.where((z_f_eff > -500.0) & (z_f_eff < 500.0), 1.0, 0.0)
            S_expz = jnp.exp(jnp.clip(z_f_eff, -500.0, 500.0))
            S = rnorm[None, :, :] * S_expz
            Fmean = jnp.broadcast_to(jnp.mean(F0, axis=0, keepdims=True), F0.shape)
            vsum = jnp.sum(v, axis=0, keepdims=True)
            inv_vsum = jnp.where(vsum > 0.0, 1.0 / jnp.where(vsum > 0.0, vsum, 1.0), 0.0)

            def _phi_A(y_in: jax.Array) -> jax.Array:
                return -w_A * self._profile_single_term(
                    jnp.sum(y_in, axis=-1), y_in, nobs, lognobs, varnobs, beta0,
                    profile=True, full_nll=False, add_ubeta=False,
                )

            def _phi_B(y_in: jax.Array) -> jax.Array:
                return -w_B * self._profile_single_term(
                    jnp.sum(y_in, axis=-1), y_in, nobs, lognobs, varnobs, beta0,
                    profile=True, full_nll=False, add_ubeta=False,
                )

            y0_h = split_halves(F0 * S)
            g_A0, W_A0 = self._bin_grad_and_hess_y(_phi_A, y0_h[0])
            g_B0, W_B0 = self._bin_grad_and_hess_y(_phi_B, y0_h[1])
            g_f0 = self._split_halves_transpose(g_A0, g_B0, k_folds)

            ym_h = split_halves(Fmean * S)
            g_Am, W_Am = self._bin_grad_and_hess_y(_phi_A, ym_h[0])
            g_Bm, W_Bm = self._bin_grad_and_hess_y(_phi_B, ym_h[1])
            g_fm = self._split_halves_transpose(g_Am, g_Bm, k_folds)

            return (
                x_phys,
                d1_tail,
                d1_fb,
                clip_f,
                S_expz,
                S,
                F0,
                Fmean,
                v,
                inv_vsum,
                g_f0,
                W_A0,
                W_B0,
                g_fm,
                W_Am,
                W_Bm,
            )

        def _one_col_lin(p, cache, mt):
            (
                x_phys,
                d1_tail,
                d1_fb,
                clip_f,
                S_expz,
                S,
                F0,
                Fmean,
                v,
                inv_vsum,
                g_f0,
                W_A0,
                W_B0,
                g_fm,
                W_Am,
                W_Bm,
            ) = cache
            lk_obs = mt[1]
            lk_f = mt[3]

            dp_pm = p[:nparams]
            dp_th = p[nparams:]
            if nparams > 0:
                _, dr = jax.jvp(self._eval_rnorm_pm, (x_phys[:nparams],), (dp_pm,))
            else:
                dr = jnp.zeros((self.nbins, self.nproc), dtype=self.dtype)

            dmta = dp_th if sym else jnp.concatenate([dp_th, d1_tail * dp_th], axis=0)
            if split_lk:
                dz_f_raw = self._logk_folds_matvec(lk_f, dmta)
                if use_fold_bound:
                    dz_full = self._logk_matvec(lk_obs, dmta, full=False)
                    dz_f_eff = dz_full[None, :, :] + d1_fb * (dz_f_raw - dz_full[None, :, :])
                else:
                    dz_f_eff = dz_f_raw
            else:
                dz_full = self._logk_matvec(lk_obs, dmta, full=False)
                dz_f_eff = jnp.broadcast_to(dz_full[None, :, :], (k_folds, self.nbins, self.nproc))

            dS = S * (dz_f_eff * clip_f) + S_expz * dr[None, :, :]

            def _x_T(F_, g_f, WA, WB):
                dy_h = split_halves(F_ * dS)
                d2_A = jnp.einsum("bpq,bq->bp", WA, dy_h[0])
                d2_B = jnp.einsum("bpq,bq->bp", WB, dy_h[1])
                d2_f = self._split_halves_transpose(d2_A, d2_B, k_folds)
                return g_f * dS + S * d2_f

            def _cov_apply(u):
                vu = jnp.sum(v * u, axis=0, keepdims=True)
                return v * u - v * (vu * inv_vsum)

            def _q_S(F_, g_f, WA, WB, w):
                dy_h = split_halves(S * w)
                d2_A = jnp.einsum("bpq,bq->bp", WA, dy_h[0])
                d2_B = jnp.einsum("bpq,bq->bp", WB, dy_h[1])
                d2_f = self._split_halves_transpose(d2_A, d2_B, k_folds)
                return g_f * w + F_ * d2_f

            u_z = _x_T(F0, g_f0, W_A0, W_B0)
            u_0 = _x_T(Fmean, g_fm, W_Am, W_Bm)
            wl = _cov_apply(u_0)
            wq = _cov_apply(u_z - u_0)
            w_m = wl - 0.5 * wq
            w_0 = 0.5 * wq

            q_S = _q_S(Fmean, g_fm, W_Am, W_Bm, w_m) + _q_S(F0, g_f0, W_A0, W_B0, w_0)
            u_zeff = q_S * S * clip_f

            if split_lk:
                if use_fold_bound:
                    hv_mta = self._logk_folds_rmatvec(lk_f, u_zeff * d1_fb) + self._logk_rmatvec(
                        lk_obs, jnp.sum(u_zeff * (1.0 - d1_fb), axis=0)
                    )
                else:
                    hv_mta = self._logk_folds_rmatvec(lk_f, u_zeff)
            else:
                hv_mta = self._logk_rmatvec(lk_obs, jnp.sum(u_zeff, axis=0))

            hv_th = hv_mta if sym else (hv_mta[:nsyst] + d1_tail * hv_mta[nsyst:])
            if nparams > 0:
                _, vjp_r = jax.vjp(self._eval_rnorm_pm, x_phys[:nparams])
                hv_pm = vjp_r(jnp.sum(q_S * S_expz, axis=0))[0]
                return jnp.concatenate([hv_pm, hv_th], axis=0)
            return hv_th

        self._jit_lin_split_meat_build = wrap(_build)
        self._jit_lin_split_meat_chunk = wrap(jax.vmap(_one_col_lin, in_axes=(0, None, None)))
        return self._jit_lin_split_meat_build, self._jit_lin_split_meat_chunk

    # --- Bin-Chunked cuBLAS FP64 DGEMM Hessian / Fisher / Split-Meat Engine ---
    # Implementation lives in `rabbit_jax/bin_dgemm.py`; thin delegates preserve API compatibility.

    def _can_use_bin_dgemm(self, *, use_kfold: bool = True, meat: bool = False) -> bool:
        return self._response_mesh is None and _bd.can_use_bin_dgemm(
            self, use_kfold=use_kfold, meat=meat)

    def _make_bin_chunk_materializer(
        self, *, is_folds: bool, cb: int
    ) -> tuple[Callable[..., jax.Array], Optional[np.ndarray], Optional[HybridLogkSpec]]:
        return _bd.make_bin_chunk_materializer(self, is_folds=is_folds, cb=cb)

    def _chunk_sparse_ptrs(
        self,
        indptr_h: Optional[np.ndarray],
        spec: Optional[HybridLogkSpec],
        r0: int,
        rc: int,
    ) -> tuple[jax.Array, jax.Array]:
        return _bd.chunk_sparse_ptrs(self, indptr_h, spec, r0, rc)

    def _get_log_linear_pm_table(
        self,
    ) -> Optional[
        tuple[np.ndarray, np.ndarray, jax.Array, jax.Array, jax.Array, jax.Array]
    ]:
        return _bd.get_log_linear_pm_table(self)

    def _assemble_pm_rows_only(
        self,
        chunk_fn: Callable[..., jax.Array],
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
        h_np: np.ndarray,
        *,
        extra_factor: float = 1.0,
        pm_indices: Optional[np.ndarray] = None,
    ) -> None:
        return _bd.assemble_pm_rows_only(
            self, chunk_fn, cache, mt, h_np, extra_factor=extra_factor, pm_indices=pm_indices
        )

    @staticmethod
    def _slice_pad_bins(arr: jax.Array, b0: jax.Array, rc: jax.Array, cb: int) -> jax.Array:
        return _bd.slice_pad_bins(arr, b0, rc, cb)

    def _finalize_bin_dgemm_matrix(
        self,
        H_tt: jax.Array,
        pm_chunk_fn: Optional[Callable[..., Any]],
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
        *,
        extra_factor: float = 1.0,
        H_pt: Optional[jax.Array] = None,
        H_pp: Optional[jax.Array] = None,
        lin_param_idxs: Optional[np.ndarray] = None,
        covered_pm_mask: Optional[np.ndarray] = None,
        return_jax: bool = False,
    ) -> np.ndarray | jax.Array:
        return _bd.finalize_bin_dgemm_matrix(
            self,
            H_tt,
            pm_chunk_fn,
            cache,
            mt,
            extra_factor=extra_factor,
            H_pt=H_pt,
            H_pp=H_pp,
            lin_param_idxs=lin_param_idxs,
            covered_pm_mask=covered_pm_mask,
            return_jax=return_jax,
        )

    def _get_bin_dgemm_hess_kernels(self, **kwargs: Any) -> tuple[Any, ...]:
        return _bd.get_bin_dgemm_hess_kernels(self, **kwargs)

    def _assemble_hessian_bin_dgemm(
        self,
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
        *,
        use_kfold: bool,
        meat: bool,
        return_jax: bool = False,
    ) -> np.ndarray | jax.Array:
        return _bd.assemble_hessian_bin_dgemm(
            self, cache, mt, use_kfold=use_kfold, meat=meat, return_jax=return_jax
        )

    def _get_bin_dgemm_fisher_kernels(self, **kwargs: Any) -> tuple[Any, ...]:
        return _bd.get_bin_dgemm_fisher_kernels(self, **kwargs)

    def _assemble_fisher_bin_dgemm(
        self,
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
        *,
        debiased: bool,
        return_jax: bool = False,
    ) -> np.ndarray | jax.Array:
        return _bd.assemble_fisher_bin_dgemm(
            self, cache, mt, debiased=debiased, return_jax=return_jax
        )

    def _assemble_split_meat_bin_dgemm(
        self,
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
    ) -> np.ndarray:
        return _bd.assemble_split_meat_bin_dgemm(self, cache, mt)

    def _current_args(self) -> tuple[Any, ...]:
        beta0 = self.bbstat.beta0 if self.bbstat.enabled else None
        return (
            self._nobs_j,
            self._lognobs_j,
            self._varnobs_j,
            jnp.asarray(self.x0, dtype=self.dtype),
            beta0,
            self._model_tensors(),
        )


    @property
    def execution_config(self) -> dict[str, Any]:
        """Frozen audit snapshot of effective backend, precision, and Verus-guard settings."""
        devs = _shards.devices(self.options)
        dev0 = devs[0]
        return {
            "framework": "rabbit",
            **({"response_devices": [str(d) for d in devs]}
               if self._response_mesh is not None or getattr(self.options, "devices", None) is not None
               else {}),
            "sparse": bool(getattr(self.indata, "sparse", False)),
            "bb_mode": str(getattr(self.options, "binByBinStatMode", "lite")),
            "bb_type": str(getattr(self.options, "binByBinStatType", "automatic")),
            "jit_compile": bool(getattr(self.options, "jitCompile", True)),
            "dtype": str(self.dtype),
            "jax_x64": bool(jax.config.jax_enable_x64),
            "matmul_precision": str(getattr(jax.config, "jax_default_matmul_precision", "default")),
            "device_platform": str(dev0.platform) if dev0 is not None else "unknown",
            "device_kind": str(dev0.device_kind) if dev0 is not None else "unknown",
            "verus_guards_active": bool(getattr(self, "_rv", None) is not None),
            "npar": int(self.npar),
            "nbins": int(getattr(self.indata, "nbins", 0)),
        }
    def _choose_hvp_chunk_size(
        self,
        n_active: int,
        *,
        extra_factor: float = 1.0,
        linearized: bool = False,
    ) -> int:
        """Choose adaptive memory-budgeted HVP chunk size from problem dimensions and free GPU memory."""
        if n_active <= 0:
            return 1
        chosen_devices = _shards.devices(self.options)
        on_gpu = any(d.platform == "gpu" for d in chosen_devices)
        default_cap = 128 if (on_gpu and linearized) else (64 if on_gpu else 32)
        cap = int(self.hvp_batch) if (self.hvp_batch is not None and self.hvp_batch > 0) else default_cap
        cap = max(1, min(cap, n_active))

        if linearized:
            # Linearized HVP carries NO bbstat/exp autodiff tape: working set per direction
            # is strictly O(nbins * nproc * (1 + n_folds)) + O(npar).
            n_f = int(self._n_folds) if (self._fold_debias_active() and self._n_folds) else 0
            bytes_per_dir = max(
                1024,
                int(self.nbins * self.nproc * 8 * 14 * (1 + n_f) * extra_factor)
                + int(self.npar * 8 * 8),
            )
        else:
            fold_mult = (2.5 * self._n_folds) if self._fold_debias_active() and self._n_folds else 1.0
            bb_mult = 2.0 if (self.bbstat.enabled and self.bbstat.binByBinStatMode == "full") else 1.0
            bytes_per_dir = max(
                1024,
                int(self.nbins * self.nproc * 8 * 56 * fold_mult * bb_mult * extra_factor)
                + int(self.npar * 8 * 16),
            )

        budget_bytes = int(2.0 * (1024**3))
        if on_gpu:
            free_b = _shards.free_memory(chosen_devices)
            if free_b is not None:
                # Scale smoothly with free VRAM (V100 32 GiB stays bounded by frac*free_b; H200 141 GiB uses up to 48/24 GiB)
                max_bud = 48.0 * (1024**3) if linearized else 24.0 * (1024**3)
                frac = 0.35 if linearized else 0.22
                budget_bytes = int(max(128.0 * (1024**2), min(max_bud, frac * free_b)))
            else:
                budget_bytes = int((4.0 if linearized else 2.0) * (1024**3))

        chosen = _vd.choose_hessian_batch_size_safe(
            n_active,
            bytes_per_dir,
            budget_bytes,
            cap,
        )
        logger.info(
            f"[hvp] chunk={chosen} (cap={cap}, n_active={n_active}, lin={linearized}, "
            f"est={bytes_per_dir / (1024**2):.1f} MiB/dir, budget={budget_bytes / (1024**3):.2f} GiB)"
        )
        return chosen

    def _assemble_hessian_linearized_chunked(
        self,
        chunk_fn: Callable[..., jax.Array],
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
        *,
        extra_factor: float = 1.0,
    ) -> np.ndarray:
        """Assemble symmetric [npar, npar] Hessian using cached linearized chunked HVPs."""
        active = np.where(~self.frozen_mask)[0]
        h_np = np.zeros((self.npar, self.npar), dtype=np.float64)
        if active.size == 0:
            return h_np

        chunk = self._choose_hvp_chunk_size(int(active.size), extra_factor=extra_factor, linearized=True)
        while True:
            try:
                eye_buf = np.zeros((chunk, self.npar), dtype=np.float64)
                for start in range(0, active.size, chunk):
                    sl = active[start : start + chunk]
                    eye_buf.fill(0.0)
                    eye_buf[np.arange(sl.size), sl] = 1.0
                    hv_block = np.asarray(
                        chunk_fn(jnp.asarray(eye_buf, dtype=self.dtype), cache, mt),
                        dtype=np.float64,
                    )
                    h_np[sl, :] = hv_block[: sl.size, :]
                break
            except Exception as exc:
                if _is_oom_error(exc) and chunk > 1:
                    new_chunk = max(1, chunk // 2)
                    logger.warning(
                        f"Linearized HVP Hessian assembly OOM at chunk={chunk}; retrying with chunk={new_chunk}."
                    )
                    chunk = new_chunk
                    continue
                raise

        h_np = 0.5 * (h_np + h_np.T)
        h_np[self.frozen_mask, :] = 0.0
        h_np[:, self.frozen_mask] = 0.0
        return h_np

    def _assemble_hessian_chunked(
        self,
        chunk_fn: Callable[..., jax.Array],
        xv: jax.Array,
        args: tuple[Any, ...],
        *,
        extra_factor: float = 1.0,
        block: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Assemble a full Hessian or an ordered principal block, halving on OOM."""
        active = np.flatnonzero(~self.frozen_mask) if block is None else np.asarray(block, dtype=int)
        if active.ndim != 1 or np.any((active < 0) | (active >= self.npar)):
            raise ValueError("Invalid Hessian block indices")
        size = self.npar if block is None else active.size
        h_np = np.zeros((size, size), dtype=np.float64)
        if active.size == 0:
            return h_np

        chunk = self._choose_hvp_chunk_size(int(active.size), extra_factor=extra_factor)
        while True:
            try:
                eye_buf = np.zeros((chunk, self.npar), dtype=np.float64)
                for start in range(0, active.size, chunk):
                    sl = active[start : start + chunk]
                    eye_buf.fill(0.0)
                    for row_i, col_i in enumerate(sl):
                        eye_buf[row_i, col_i] = 1.0
                    hv_block = np.asarray(
                        chunk_fn(xv, jnp.asarray(eye_buf, dtype=self.dtype), *args),
                        dtype=np.float64,
                    )
                    if block is None:
                        h_np[sl, :] = hv_block[: sl.size, :]
                    else:
                        h_np[start : start + sl.size, :] = hv_block[: sl.size, active]
                break
            except Exception as exc:
                if _is_oom_error(exc) and chunk > 1:
                    new_chunk = max(1, chunk // 2)
                    logger.warning(
                        f"HVP Hessian assembly OOM at chunk={chunk}; retrying with chunk={new_chunk}."
                    )
                    chunk = new_chunk
                    continue
                raise

        h_np = 0.5 * (h_np + h_np.T)
        if block is None:
            h_np[self.frozen_mask, :] = 0.0
            h_np[:, self.frozen_mask] = 0.0
        return h_np

    def reduced_nll(self, x: Optional[Any] = None) -> float:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        fn = self._jit_val_ordinary if self._mcstat_debias_suspended else self._jit_val
        return float(fn(xv, *self._current_args()))

    def full_nll_offset(self) -> float:
        """Evaluate absolute normalizations once, outside the optimizer.

        Delete-one weights sum to one, so the data and beta constants
        enter once even for folded fits. Gaussian data objectives retain
        the framework's chi-square convention.
        """
        total = _vk.gaussian_constraint_full_offset(self.cw) + self.bbstat.full_nll_offset()
        if not (self.chisqFit or self.covarianceFit):
            total = total + saturated_offset(self._nobs_j, poisson=True)
        terms = self.external_terms_non_mcstat if self._mcstat_debias_suspended else self.external_terms
        return float(total) + sum(float(t.get("lognorm", 0.)) for t in terms)

    def full_nll(self, x: Optional[Any] = None) -> float:
        return self.reduced_nll(x) + self.full_nll_offset()

    def loss_val(self, x: Optional[Any] = None) -> float:
        return self.reduced_nll(x)

    def loss_val_grad(self, x: Optional[Any] = None) -> tuple[float, np.ndarray]:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        fn = self._jit_val_grad_ordinary if self._mcstat_debias_suspended else self._jit_val_grad
        v, g = fn(xv, *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        g_np[self.frozen_mask] = 0.0
        return float(v), g_np

    def loss_hessp(self, p: Any, x: Optional[Any] = None) -> np.ndarray:
        """Single Hessian-vector product with exact cached linearization at `x`."""
        x_np = self.x if x is None else np.asarray(x, dtype=np.float64).ravel()
        if self._has_frozen:
            p_np = np.asarray(p, dtype=np.float64).ravel().copy()
            p_np[self.frozen_mask] = 0.0
        else:
            p_np = np.asarray(p, dtype=np.float64).ravel()
        if self._can_use_linearized_hvp():
            use_kf = not self._mcstat_debias_suspended
            cache = self._get_linearized_cache(x_np, use_kfold=use_kf, meat=False)
            _, single_j, _ = self._get_linearized_hvp_kernels(use_kfold=use_kf, meat=False)
            hv = single_j(jnp.asarray(p_np, dtype=self.dtype), cache, self._model_tensors())
        else:
            xv = jnp.asarray(x_np, dtype=self.dtype)
            fn = self._jit_hessp_only_ordinary if self._mcstat_debias_suspended else self._jit_hessp_only
            hv = fn(xv, jnp.asarray(p_np, dtype=self.dtype), *self._current_args())
        if self._has_frozen:
            hv_np = np.asarray(hv, dtype=np.float64).copy()
            hv_np[self.frozen_mask] = 0.0
            return hv_np
        return np.asarray(hv, dtype=np.float64)

    def _stationarity_block(self, active: np.ndarray) -> Optional[np.ndarray]:
        """Batch observed HVPs at the current point without computing a covariance."""
        # External callbacks can support a single direction but not vmap.
        if (self.external_terms or self.unbinned_terms or self._regularizers
                or self.regularizer is not None or not _can_batch_stationarity(self.param_model)):
            return None
        xv = jnp.asarray(self.x, dtype=self.dtype)
        ordinary = self._mcstat_debias_suspended
        if self._can_use_linearized_hvp():
            cache = self._get_linearized_cache(self.x, use_kfold=not ordinary, meat=False)
            _, _, hvp = self._get_linearized_hvp_kernels(use_kfold=not ordinary, meat=False)

            def product(_x, directions, state, tensors):
                return hvp(directions, state, tensors)

            return self._assemble_hessian_chunked(
                product, xv, (cache, self._model_tensors()), block=active)
        kernel = self._jit_hessp_ordinary_chunk if ordinary else self._jit_hessp_chunk
        return self._assemble_hessian_chunked(kernel, xv, self._current_args(), block=active)

    def loss_val_grad_hessp(self, p: Any, x: Optional[Any] = None) -> tuple[float, np.ndarray, np.ndarray]:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        p_np = np.asarray(p, dtype=np.float64).ravel().copy()
        p_np[self.frozen_mask] = 0.0
        if self._mcstat_debias_suspended:
            v, g = self._jit_val_grad_ordinary(xv, *self._current_args())
            hv = self._jit_hessp_only_ordinary(xv, jnp.asarray(p_np, dtype=self.dtype), *self._current_args())
        else:
            v, g, hv = self._jit_val_grad_hessp(xv, jnp.asarray(p_np, dtype=self.dtype), *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        hv_np = np.asarray(hv, dtype=np.float64).copy()
        g_np[self.frozen_mask] = 0.0
        hv_np[self.frozen_mask] = 0.0
        return float(v), g_np, hv_np

    def _use_small_hessian(self) -> bool:
        return (self.npar <= 32 and not self._mcstat_debias_suspended
                and not self._force_bin_dgemm and not self.unbinned_terms)

    def loss_val_grad_hess(
        self, x: Optional[Any] = None, *, return_jax: bool = False
    ) -> tuple[float, np.ndarray, np.ndarray | jax.Array]:
        x_np = np.asarray(self.x if x is None else x, dtype=np.float64).ravel()
        xv = jnp.asarray(x_np, dtype=self.dtype)
        args = self._current_args()
        if self._use_small_hessian():
            v, g, h = self._jit_val_grad_hess(xv, *args)
            g_np = np.asarray(g, dtype=np.float64).copy()
            g_np[self.frozen_mask] = 0.0
            if return_jax:
                h_j = 0.5 * (h + h.T)
                if self._has_frozen:
                    am = jnp.asarray(~self.frozen_mask, dtype=self.dtype)
                    h_j = h_j * am[:, None] * am[None, :]
                return float(v), g_np, h_j
            h_np = np.asarray(h, dtype=np.float64).copy()
            h_np = 0.5 * (h_np + h_np.T)
            h_np[self.frozen_mask, :] = 0.0
            h_np[:, self.frozen_mask] = 0.0
            return float(v), g_np, h_np

        v, g_np = self.loss_val_grad(x_np)
        return float(v), g_np, self._assemble_loss_hess(x_np, xv, args, return_jax)

    def loss_hess(
        self, x: Optional[Any] = None, *, return_jax: bool = False
    ) -> np.ndarray | jax.Array:
        """Assemble the exact `[npar, npar]` Hessian at `x` without re-evaluating `loss_val_grad`."""
        x_np = np.asarray(self.x if x is None else x, dtype=np.float64).ravel()
        if self._use_small_hessian():
            return self.loss_val_grad_hess(x_np, return_jax=return_jax)[2]
        return self._assemble_loss_hess(
            x_np, jnp.asarray(x_np, dtype=self.dtype), self._current_args(), return_jax
        )

    def _assemble_loss_hess(self, x_np, xv, args, return_jax):
        """Use the same dispatch during minimization, preconditioning and postfit."""
        mode = "ordinary" if self._mcstat_debias_suspended else "observed"
        direct = _direct_loo.assemble(self, xv, mode, return_jax=return_jax)
        if direct is not None:
            return direct
        if self._can_use_linearized_hvp():
            use_kf = not self._mcstat_debias_suspended
            cache = self._get_linearized_cache(x_np, use_kfold=use_kf, meat=False)
            if self._can_use_bin_dgemm(use_kfold=use_kf, meat=False):
                h_out = self._assemble_hessian_bin_dgemm(
                    cache,
                    self._model_tensors(),
                    use_kfold=use_kf,
                    meat=False,
                    return_jax=return_jax,
                )
                return h_out
            _, _, chunk_j = self._get_linearized_hvp_kernels(use_kfold=use_kf, meat=False)
            h_np = self._assemble_hessian_linearized_chunked(chunk_j, cache, self._model_tensors())
            return (jnp.asarray(h_np, dtype=self.dtype) if return_jax else h_np)

        chunk_fn = self._jit_hessp_chunk
        if self._mcstat_debias_suspended:
            chunk_fn = self._jit_hessp_ordinary_chunk
        h_np = self._assemble_hessian_chunked(chunk_fn, xv, args)
        return (jnp.asarray(h_np, dtype=self.dtype) if return_jax else h_np)

    def fisher_curvature(self, x: Optional[Any] = None, *, debiased: bool = True) -> np.ndarray:
        """Exact Gauss-Newton Fisher information curvature (1:1 upstream `fisher_curvature`)."""
        x_np = np.asarray(self.x if x is None else x, dtype=np.float64).ravel()
        xv = jnp.asarray(x_np, dtype=self.dtype)
        args = self._current_args()
        direct = _direct_loo.assemble(self, xv, "fisher" if debiased else "fisher_full")
        if direct is not None:
            return direct
        if self._can_use_linearized_hvp():
            build_j, chunk_j = self._get_linearized_fisher_kernels(debiased=debiased)
            cache = build_j(xv, *args)
            if self._can_use_bin_dgemm(use_kfold=debiased, meat=False):
                return self._assemble_fisher_bin_dgemm(cache, self._model_tensors(), debiased=debiased)
            return self._assemble_hessian_linearized_chunked(chunk_j, cache, self._model_tensors(), extra_factor=1.0)
        chunk_fn = self._jit_hessp_fisher_deb_chunk if debiased else self._jit_hessp_fisher_full_chunk
        return self._assemble_hessian_chunked(chunk_fn, xv, args, extra_factor=1.2)

    def hess_ordinary_meat(self, x: Optional[Any] = None) -> np.ndarray:
        """Observed Hessian of the ordinary full-sample likelihood (sandwich meat)."""
        x_np = np.asarray(self.x if x is None else x, dtype=np.float64).ravel()
        xv = jnp.asarray(x_np, dtype=self.dtype)
        args = self._current_args()
        direct = _direct_loo.assemble(self, xv, "meat")
        if direct is not None:
            return direct
        if self._can_use_linearized_hvp():
            cache = self._get_linearized_cache(x_np, use_kfold=False, meat=True)
            if self._can_use_bin_dgemm(use_kfold=False, meat=True):
                return self._assemble_hessian_bin_dgemm(
                    cache, self._model_tensors(), use_kfold=False, meat=True
                )
            _, _, chunk_j = self._get_linearized_hvp_kernels(use_kfold=False, meat=True)
            return self._assemble_hessian_linearized_chunked(chunk_j, cache, self._model_tensors())
        return self._assemble_hessian_chunked(self._jit_hessp_meat_chunk, xv, args)

    def _build_split_meat_chunk_kernel(self) -> Callable[..., jax.Array]:
        if self._jit_split_meat_chunk is not None:
            return self._jit_split_meat_chunk

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)
        def _replica_loss(x, F, nobs, lognobs, varnobs, beta0, mt):
            if self._use_loo:
                total = self._replica_loss_sum(x, mt, nobs, lognobs, varnobs, beta0, raw=F)
                return _vk.mcstat_loo_combine(0.0, total, self._n_folds)
            assert self._jackknife_weights is not None
            _, w_A, w_B = self._jackknife_weights
            n_halves, norm_halves = self._compute_fold_yields_jax(
                x, mt, halves=True, return_norm=True, norm_folds_override=F
            )
            term_A = self._profile_single_term(
                n_halves[0],
                norm_halves[0],
                nobs,
                lognobs,
                varnobs,
                beta0,
                profile=True,
                full_nll=False,
                add_ubeta=False,
            )
            term_B = self._profile_single_term(
                n_halves[1],
                norm_halves[1],
                nobs,
                lognobs,
                varnobs,
                beta0,
                profile=True,
                full_nll=False,
                add_ubeta=False,
            )
            return -w_A * term_A - w_B * term_B

        def _one_col(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            del x0
            F0 = mt[2]
            v = mt[4]
            assert F0 is not None and v is not None
            Fmean = jnp.broadcast_to(jnp.mean(F0, axis=0, keepdims=True), F0.shape)
            vsum = jnp.sum(v, axis=0, keepdims=True)

            def cov_apply(u):
                vu = jnp.sum(v * u, axis=0, keepdims=True)
                return v * u - v * jnp.where(vsum > 0.0, vu / jnp.where(vsum > 0.0, vsum, 1.0), 0.0)

            def x_transpose(F_, pv_):
                return jax.grad(
                    lambda F__: jax.jvp(
                        lambda z_: _replica_loss(z_, F__, nobs, lognobs, varnobs, beta0, mt), (x,), (pv_,)
                    )[1]
                )(F_)

            def x_times(F_, w_):
                return jax.grad(
                    lambda z_: jax.jvp(
                        lambda F__: _replica_loss(z_, F__, nobs, lognobs, varnobs, beta0, mt), (F_,), (w_,)
                    )[1]
                )(x)

            u_z = x_transpose(F0, p)
            u_0 = x_transpose(Fmean, p)
            wl = jax.lax.stop_gradient(cov_apply(u_0))
            wq = jax.lax.stop_gradient(cov_apply(u_z - u_0))
            return x_times(Fmean, wl - 0.5 * wq) + x_times(F0, 0.5 * wq)

        self._jit_split_meat_chunk = wrap(
            jax.vmap(_one_col, in_axes=(None, 0, None, None, None, None, None, None))
        )
        return self._jit_split_meat_chunk

    def mcstat_split_meat(self, x: Optional[Any] = None) -> np.ndarray:
        """Exact k-fold split-contrast meat B_split (1:1 upstream, linearized chunked HVP)."""
        if not self._fold_debias_active():
            return np.zeros((self.npar, self.npar), dtype=np.float64)
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        use_lin_sm = bool(
            self._can_use_linearized_hvp() and self.systematic_type == "log_normal"
        )

        if use_lin_sm:
            build_j, chunk_j = self._get_linearized_split_meat_kernels()
            use_dgemm_sm = self._can_use_bin_dgemm(use_kfold=False, meat=True)

            def _eval_once() -> np.ndarray:
                cache = build_j(xv, *self._current_args())
                if use_dgemm_sm:
                    return self._assemble_split_meat_bin_dgemm(cache, self._model_tensors())
                return self._assemble_hessian_linearized_chunked(
                    chunk_j, cache, self._model_tensors(), extra_factor=1.3
                )
        else:
            chunk_fn = self._build_split_meat_chunk_kernel()

            def _eval_once() -> np.ndarray:
                direct = _direct_loo.assemble(self, xv, "split")
                if direct is not None:
                    return direct
                return self._assemble_hessian_chunked(
                    chunk_fn, xv, self._current_args(), extra_factor=3.5
                )

        if not self._mcstat_asimov_on:
            return _eval_once()

        # Asimov sigma-point averaging (1:1 upstream _at_data_sigma_points)
        saved_nobs = self.nobs_np.copy()
        saved_var = None if self.varnobs_np is None else self.varnobs_np.copy()
        if self.varnobs_np is not None:
            var = self.varnobs_np
        elif self.covarianceFit:
            assert self.data_cov_inv_j is not None
            var = np.diag(np.linalg.inv(np.asarray(self.data_cov_inv_j, dtype=np.float64)))
        else:
            var = saved_nobs
        parts = []
        try:
            for sign in (1.0, -1.0):
                y = saved_nobs + sign * np.sqrt(np.maximum(var, 0.0))
                if self.chisqFit:
                    y = np.maximum(y, 1e-3 * saved_nobs)
                elif not self.covarianceFit:
                    y = np.maximum(y, 0.0)
                self.set_nobs(y, saved_var)
                parts.append(_eval_once())
        finally:
            self.set_nobs(saved_nobs, saved_var)
        return 0.5 * (parts[0] + parts[1])

    def mcstat_meat(self, cov_mode: Optional[str] = None, x: Optional[Any] = None) -> np.ndarray:
        """Dense sandwich meat H for k-fold debiasing (ordinary curvature + split-contrast meat)."""
        mode = self.covMode if cov_mode is None else str(cov_mode)
        if mode == "fisher":
            H = self.fisher_curvature(x, debiased=False)
        else:
            H = self.hess_ordinary_meat(x)
        if self._fold_debias_active():
            H = H + self.mcstat_split_meat(x)
        return 0.5 * (H + H.T)

    # --- Batched JAX vmap API (1:1 replacement for TF batched_api / batched_nll) ---

    def loss_val_batched(self, x_batch: np.ndarray) -> np.ndarray:
        xb = jnp.asarray(x_batch, dtype=self.dtype)
        return np.asarray(self._jit_val_batched(xb, *self._current_args()), dtype=np.float64)

    def loss_val_grad_batched(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xb = jnp.asarray(x_batch, dtype=self.dtype)
        v, g = self._jit_val_grad_batched(xb, *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        g_np[:, self.frozen_mask] = 0.0
        return np.asarray(v, dtype=np.float64), g_np

    def loss_val_grad_hessp_batched(
        self, x_batch: np.ndarray, p_batch: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xb = jnp.asarray(x_batch, dtype=self.dtype)
        pb = np.asarray(p_batch, dtype=np.float64).copy()
        pb[:, self.frozen_mask] = 0.0
        v, g, hv = self._jit_val_grad_hessp_batched(xb, jnp.asarray(pb, dtype=self.dtype), *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        hv_np = np.asarray(hv, dtype=np.float64).copy()
        g_np[:, self.frozen_mask] = 0.0
        hv_np[:, self.frozen_mask] = 0.0
        return np.asarray(v, dtype=np.float64), g_np, hv_np

    def hessians_batched(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xb = jnp.asarray(x_batch, dtype=self.dtype)
        v, g, h = self._jit_val_grad_hess_batched(xb, *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        h_np = np.asarray(h, dtype=np.float64).copy()
        g_np[:, self.frozen_mask] = 0.0
        h_np[:, self.frozen_mask, :] = 0.0
        h_np[:, :, self.frozen_mask] = 0.0
        return np.asarray(v, dtype=np.float64), g_np, h_np

    # --- Postfit Covariance & EDM (Observed, Fisher, Sandwich) -------------

    def _postfit_plan(self, cov_mode=None):
        mode_str = self.covMode if cov_mode is None else str(cov_mode)
        return _vd.build_fit_dispatch_plan(
            _vd.FitDispatchRequest(
                cov_mode=_vd.CovMode(mode_str),
                debias_mode=_vd.DebiasMode(self.mcStatDebias),
                debias_cov_mode=_vd.DebiasCovMode(self.mcStatDebiasCov),
                has_folds=self._fold_debias_active(),
                has_mcstat_m=self.mcstat_M is not None,
                want_global_impacts=False,
                global_impacts_ok=True,
                has_external_postfit=False,
                external_has_cov=False,
                no_fit=False,
                prefit_only=False,
                no_hessian=False,
                no_edm=False,
                is_asimov=bool(self._mcstat_asimov_g0_j is not None),
            )
        )


    def _postfit_bread(self, plan):
        if plan.effective_cov_mode == _vd.CovMode.FISHER:
            value, g = self.loss_val_grad()
            bread = self.fisher_curvature(debiased=True)
            meat_mode = "fisher"
        else:
            value, g, bread = self.loss_val_grad_hess()
            meat_mode = "observed"
        return value, g, bread, meat_mode

    def _check_saved_constraint_point(self) -> None:
        """An unconstrained minimum may violate the current hard bounds."""
        if not self.constraints:
            return
        comp = CompositeConstraint(self.constraints)
        comp.set_layout([p.decode("utf-8") if isinstance(p, bytes) else str(p)
                         for p in self.parms])

        def values(x):
            return comp.values(self._to_physical_x(x))

        point = jnp.asarray(self.x, dtype=jnp.float64)
        current = np.asarray(values(point), dtype=np.float64)
        if not np.isfinite(current).all():
            raise ValueError("Saved point has non-finite hard constraint values. Refit without --noFit.")
        violation = _constraint_violation(current, comp.lower, comp.upper)
        if not np.all(violation == 0.):
            # Test outside points in the original coordinates. Never let
            # the activity tolerance waive a violation, or use the scale
            # of an unrelated bound at the other end of the interval.
            jac = np.asarray(jax.jacrev(values)(point))
            slope = np.max(np.abs(jac[:, ~self.frozen_mask]), axis=1, initial=0.)
            boundary = np.clip(current, comp.lower, comp.upper)
            size = np.maximum(np.abs(current), np.abs(boundary))
            size = np.maximum(size, _constraint_term_sizes(jac, np.asarray(point)))
            tol = 1.e-8*slope + 1.e-12*size
            if not np.all(np.isfinite(tol) & (violation <= tol)):
                raise ValueError("Saved point violates a hard constraint. Refit without --noFit.")

    def _constraint_active_tol(self) -> Optional[float]:
        tol = getattr(self.options, "constraintActiveTol", getattr(self.options, "activeTol", None))
        return None if tol is None else float(tol)

    def compute_postfit_covariances(
        self, cov_mode: Optional[str] = None, *, keep_external_cov: bool = False
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(edm, bread, cov_curv, cov_reported)` via Verus-verified `FitDispatchPlan`."""
        plan = self._postfit_plan(cov_mode)
        if keep_external_cov and not (
            self.external_cov_loaded and plan.use_sandwich_cov
        ):
            raise ValueError("Preserving external covariance requires a saved sandwich covariance")
        active = np.where(~self.frozen_mask)[0]

        _, g, bread, meat_mode = self._postfit_bread(plan)

        cov_curv = np.zeros((self.npar, self.npar), dtype=np.float64)
        edm = 0.0
        on_gpu = any(d.platform == "gpu" for d in jax.devices())
        cov_act_j: Optional[jax.Array] = None
        if active.size > 0 and self.constraints and (not plan.use_sandwich_cov):
            comp = CompositeConstraint(self.constraints)
            comp.set_layout(
                [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in self.parms]
            )
            fmask = ~self.frozen_mask
            fmask_j = jnp.asarray(fmask)
            x_j = jnp.asarray(self.x, dtype=jnp.float64)

            def _c_raw(xr: jnp.ndarray) -> jnp.ndarray:
                x_eff = jnp.where(fmask_j, xr, jax.lax.stop_gradient(xr))
                return comp.values(self._to_physical_x(x_eff))

            c_val = np.asarray(_c_raw(x_j), dtype=np.float64).reshape(-1)
            c_jac = np.array(jax.jacrev(_c_raw)(x_j), dtype=np.float64, copy=True).reshape(
                len(c_val), self.npar
            )
            c_jac[:, ~fmask] = 0.0

            def _c_hess(v_np: np.ndarray) -> np.ndarray:
                if not np.any(v_np != 0.0):
                    return np.zeros((self.npar, self.npar), dtype=np.float64)
                vj = jnp.asarray(v_np, dtype=jnp.float64).reshape(-1)
                hc = np.array(
                    jax.hessian(lambda xr: jnp.dot(vj, _c_raw(xr)))(x_j),
                    dtype=np.float64,
                    copy=True,
                ).reshape(self.npar, self.npar)
                hc = 0.5 * (hc + hc.T)
                hc[~fmask, :] = 0.0
                hc[:, ~fmask] = 0.0
                return hc

            b_sym = 0.5 * (bread + bread.T)
            b_sym[~fmask, :] = 0.0
            b_sym[:, ~fmask] = 0.0
            active_tol = self._constraint_active_tol()
            pf = face_held_covariance(
                g,
                b_sym,
                c_val,
                c_jac,
                _c_hess,
                comp.lower,
                comp.upper,
                comp.labels,
                floating_mask=fmask,
                active_tol=active_tol,
            )
            cov_curv = np.asarray(pf["cov_held"], dtype=np.float64).copy()
            cov_rep = cov_curv.copy()
            edm = float(pf.get("edm_tangent", 0.0) or 0.0)
            self.bread = bread
            self.cov_curv = cov_curv
            self._clear_external_covariance()
            self.cov = cov_rep
            self.edmval = edm
            self.mcstat_extra_var = None
            return edm, bread, cov_curv, cov_rep

        if active.size > 0:
            b_act = 0.5 * (bread[np.ix_(active, active)] + bread[np.ix_(active, active)].T)
            if not np.isfinite(b_act).all() or not np.isfinite(g[active]).all():
                self.status = 1
                raise CurvatureError(self._nonfinite_postfit_message())
            if on_gpu and active.size >= 256:
                if self._jit_cho_inv is None:
                    @jax.jit
                    def _cho_inv(A):
                        c, lo = jax.scipy.linalg.cho_factor(A, lower=True)
                        eye = jnp.eye(A.shape[0], dtype=A.dtype)
                        inv_m = jax.scipy.linalg.cho_solve((c, lo), eye)
                        return 0.5 * (inv_m + inv_m.T)

                    self._jit_cho_inv = _cho_inv
                try:
                    candidate = self._jit_cho_inv(jnp.asarray(b_act, dtype=self.dtype))
                    cov_act = np.asarray(candidate, dtype=np.float64)
                    if np.isfinite(cov_act).all():
                        cov_act_j = candidate
                except RuntimeError as exc:
                    if not _is_oom_error(exc):
                        raise
                    logger.warning("GPU Cholesky ran out of memory, retrying Cholesky on CPU")
            if cov_act_j is None:
                # Also confirm a non-finite GPU factorization on CPU. A generic
                # inverse or pseudoinverse can hide a saddle point or a flat direction.
                import scipy.linalg as sl
                try:
                    factor = sl.cho_factor(b_act, lower=True, check_finite=False)
                    inverse = sl.cho_solve(factor, np.eye(active.size), check_finite=False)
                except np.linalg.LinAlgError as exc:
                    self.status = 1
                    error = CurvatureError(
                        f"Postfit curvature is not positive definite on {active.size} floating parameters"
                    )
                    error.failed_block = b_act
                    raise error from exc
                cov_act = 0.5 * (inverse + inverse.T)
                if not np.isfinite(cov_act).all():
                    self.status = 1
                    raise CurvatureError("Non-finite inverse of the postfit curvature")
            cov_curv[np.ix_(active, active)] = cov_act
            g_act = g[active]
            if cov_act_j is not None:
                g_j = jnp.asarray(g_act, dtype=self.dtype)
                edm = float(0.5 * jnp.dot(g_j, cov_act_j @ g_j))
            else:
                edm = float(0.5 * (g_act @ cov_act @ g_act))
            if not np.isfinite(edm) or edm < 0:
                self.status = 1
                raise CurvatureError("Invalid EDM from the postfit curvature")

        def _sandwich_mul(c_act: np.ndarray, m_act: np.ndarray) -> np.ndarray:
            if on_gpu and c_act.shape[0] >= 256:
                try:
                    cj = cov_act_j if (cov_act_j is not None and cov_act_j.shape == c_act.shape) else jnp.asarray(c_act, dtype=self.dtype)
                    mj = jnp.asarray(m_act, dtype=self.dtype)
                    s_np = np.asarray(cj @ mj @ cj, dtype=np.float64)
                    if np.all(np.isfinite(s_np)):
                        return 0.5 * (s_np + s_np.T)
                except Exception:
                    pass
            s_act = c_act @ m_act @ c_act
            return 0.5 * (s_act + s_act.T)

        # Sandwich covariance governed strictly by Verus-verified `plan.use_sandwich_cov`
        if keep_external_cov:
            # A saved result contains the reported covariance. Recover just
            # the missing curvature at its loaded minimum, without refitting.
            cov_rep = self.cov
        elif not plan.use_sandwich_cov:
            cov_rep = cov_curv.copy()
        elif plan.debias_active and self.mcStatDebias == "continuousM" and self.mcstat_M is not None:
            meat = bread + self.mcstat_M
            cov_rep = np.zeros((self.npar, self.npar), dtype=np.float64)
            if active.size > 0:
                cov_rep[np.ix_(active, active)] = _sandwich_mul(
                    cov_curv[np.ix_(active, active)], meat[np.ix_(active, active)]
                )
        elif plan.debias_active and self.mcStatDebias == "kfold":
            meat = self.mcstat_meat(meat_mode)
            cov_rep = np.zeros((self.npar, self.npar), dtype=np.float64)
            if active.size > 0:
                cov_rep[np.ix_(active, active)] = _sandwich_mul(
                    cov_curv[np.ix_(active, active)], meat[np.ix_(active, active)]
                )
        elif plan.effective_cov_mode == _vd.CovMode.SANDWICH:
            # Explicit `--covMode sandwich` on an ordinary fit: Huber-White H_obs^-1 I_fisher H_obs^-1
            meat = self.fisher_curvature(debiased=False)
            cov_rep = np.zeros((self.npar, self.npar), dtype=np.float64)
            if active.size > 0:
                cov_rep[np.ix_(active, active)] = _sandwich_mul(
                    cov_curv[np.ix_(active, active)], meat[np.ix_(active, active)]
                )
        else:
            cov_rep = cov_curv.copy()

        self.bread = bread
        self.cov_curv = cov_curv
        if not keep_external_cov:
            self._clear_external_covariance()
        self.cov = cov_rep
        self.edmval = edm
        self.mcstat_extra_var = (
            np.diag(cov_rep) - np.diag(cov_curv) if (plan.debias_active or plan.use_sandwich_cov) else None
        )
        return edm, bread, cov_curv, cov_rep

    def _nonfinite_postfit_message(self) -> str:
        message = "Non-finite postfit gradient or curvature on floating parameters"
        bb = self.bbstat
        if (bb.enabled and not (self.chisqFit or self.covarianceFit)
                and bb.binByBinStatType == "gamma" and bb.binByBinStatMode == "full"):
            # Only re-evaluate on an existing failure. Report indices, never
            # blinded parameters, event counts or predicted yields.
            try:
                bad = np.flatnonzero(~np.isfinite(np.asarray(self.expected_yield(profile=True))))
            except Exception:
                return message
            if bad.size:
                shown = ", ".join(map(str, bad[:8]))
                more = ", ..." if bad.size > 8 else ""
                message += (f". Non-finite full gamma Poisson prediction in observed bin(s) "
                            f"{shown}{more} (zero-based). Check signed process yields and MC variances.")
        return message

    def _scan_point_edm(self, active: np.ndarray) -> float:
        """Use the nominal EDM definition with one RHS at a fixed scan point.

        Only the central fit supplies the covariance for the scan grid and
        the profile adjustment. Off-centre points need the local curvature
        and gradient, even when the reported covariance is a sandwich.
        """
        _, gradient, bread, _ = self._postfit_bread(self._postfit_plan())
        g = np.asarray(gradient, dtype=np.float64)[active]
        block = np.asarray(bread, dtype=np.float64)[np.ix_(active, active)]
        block = 0.5 * (block + block.T)
        if not np.isfinite(block).all() or not np.isfinite(g).all():
            raise CurvatureError(self._nonfinite_postfit_message())
        if active.size >= 256 and any(d.platform == "gpu" for d in _shards.devices(self.options)):
            try:
                value = float(_scan_cholesky(jnp.asarray(block), jnp.asarray(g)))
                if np.isfinite(value) and value >= 0.:
                    return value
            except RuntimeError as exc:
                if not _is_oom_error(exc):
                    raise
                logger.warning("Scan Cholesky ran out of GPU memory, retrying on CPU")
        # A failed GPU factorization also gets a second check on the host.
        import scipy.linalg as sl
        try:
            factor = sl.cho_factor(block, lower=True, check_finite=False)
            step = sl.cho_solve(factor, g, check_finite=False)
        except np.linalg.LinAlgError as exc:
            raise CurvatureError(
                f"Postfit curvature is not positive definite on {active.size} floating parameters"
            ) from exc
        edm = float(_vk.edm_dot_half(jnp.asarray(g), jnp.asarray(step)))
        if not np.isfinite(edm) or edm < 0.:
            raise CurvatureError("Invalid EDM from the postfit curvature")
        return edm

    def _compute_cov_and_edm(self) -> tuple[float, np.ndarray]:
        edm, _, _, cov_rep = self.compute_postfit_covariances()
        return edm, cov_rep

    # --- Minimization (Unconstrained & Hard-Constrained) -------------------

    @contextmanager
    def _ordinary_likelihood(self):
        prev = self._mcstat_debias_suspended
        self._mcstat_debias_suspended = True
        try:
            yield
        finally:
            self._mcstat_debias_suspended = prev

    def gauss_newton_hess(self, x=None, *, return_jax=False):
        """Positive semidefinite data curvature for the optional warm start."""
        if not can_use_gauss_newton(self):
            raise ValueError("Gauss-Newton warm start is unavailable for this model")
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        h = _direct_loo.assemble(self, xv, "gn", return_jax=return_jax)
        if h is not None:
            return h
        h = self._assemble_hessian_chunked(self._jit_hessp_gn_chunk, xv, self._current_args())
        return jnp.asarray(h, dtype=self.dtype) if return_jax else h

    def _build_preconditioner(self, point=None):
        if not self.precondition:
            return None
        return preconditioning.build(self, self.x if point is None else point)

    def minimize(
        self,
        method: Optional[str] = None,
        maxiter: Optional[int] = None,
        *,
        mcstat_warm_start: bool = True,
        no_hessian: Optional[bool] = None,
        no_edm: Optional[bool] = None,
        compute_postfit: Optional[bool] = None,
        _scan_edm_only: bool = False,
    ) -> Any:
        if self._regularizers and not self._regularizers_armed:
            self.arm_regularizers()
        m = str(method or getattr(self.options, "minimizerMethod", "trust-exact"))
        active = np.where(~self.frozen_mask)[0]
        eff_no_hessian = (
            bool(getattr(self.options, "noHessian", False))
            if no_hessian is None
            else bool(no_hessian)
        )
        eff_no_edm = (
            bool(getattr(self.options, "noEDM", False))
            if no_edm is None
            else bool(no_edm)
        )

        # An external fit can seed this minimization. It cannot supply
        # postfit covariance for the new minimum, even with --noHessian.
        self._clear_external_covariance()
        self.cov_curv = self.bread = self.mcstat_extra_var = None
        if self.constraints:
            validate_minimizer_method(m, bool(self.constraints))
            self._last_minimizer_method = m
            cur_args = self._current_args()
            if compute_postfit is not None:
                eff_compute_postfit = bool(compute_postfit) and (not eff_no_hessian)
                eff_compute_hessian = eff_compute_postfit
            else:
                eff_compute_hessian = not eff_no_hessian
                eff_compute_postfit = not eff_no_hessian
            active_tol = self._constraint_active_tol()
            periodic = None
            if self.snapshot_file and self.snapshot_interval > 0.0:
                periodic = _FitterCallback(
                    self.x, snapshot_file=self.snapshot_file,
                    snapshot_interval_hours=self.snapshot_interval, parms=self.parms,
                    frozen_mask=self.frozen_mask, mcstat=self._snapshot_mcstat(),
                ).maybe_snapshot
            res = solve_trust_constr(
                on_iterate=periodic,
                before_hessian=(lambda point: self._save_optimizer_snapshot("unchecked", point))
                if self.snapshot_file else None,
                loss_fn=lambda xv: self._compute_nll_jax(xv, *cur_args),
                x0=self.x.copy(),
                constraints=self.constraints,
                preconditioner=self._build_preconditioner(),
                method=m,
                floating_mask=~self.frozen_mask,
                to_physical=self._to_physical_x,
                coordinatewise=True,
                parms=[p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in self.parms],
                gtol=float(getattr(self.options, "minimizerGtol", 1e-10) or 1e-10),
                xtol=float(getattr(self.options, "minimizerXtol", 1e-10) or 1e-10),
                barrier_tol=float(getattr(self.options, "minimizerBarrierTol", 1e-10) or 1e-10),
                maxiter=int(getattr(self.options, "minimizerMaxiter", maxiter or 500) or 500),
                active_tol=active_tol,
                compute_postfit=eff_compute_postfit,
                compute_hessian=eff_compute_hessian,
            )
            self.x = np.asarray(res["x"], dtype=np.float64).copy()
            if self.bbstat.enabled:
                self._profile_beta()
            pf = res.get("postfit")
            if eff_compute_postfit and isinstance(pf, dict) and pf.get("cov_held") is not None:
                self.cov = np.asarray(pf["cov_held"], dtype=np.float64).copy()
                self.edmval = 0.0 if eff_no_edm else float(pf.get("edm_tangent", 0.0) or 0.0)
            else:
                self.cov = np.zeros((self.npar, self.npar), dtype=np.float64)
                self.edmval = 0.0
            self.minimizer_result = res
            self.status = 0 if res.get("success", False) else 1
            self._save_optimizer_snapshot("converged" if self.status == 0 else "stopped")
            logger.info(
                f"[minimize] done: method={m}, nit={res.get('nit', -1)}, nfev={res.get('nfev', -1)}, "
                f"fun={float(res.get('fun', float('nan'))):.6f}, opt={float(res.get('optimality', float('nan'))):.3e}, "
                f"barrier={float(res.get('barrier_parameter', float('nan'))):.3e}, "
                f"viol={float(res.get('constr_violation', 0.0)):.3e}, status={self.status}"
            )
            return res

        if active.size == 0:
            self._last_minimizer_method = m
            self.cov = np.zeros((self.npar, self.npar), dtype=np.float64)
            self.cov_curv = self.cov.copy()
            self.edmval = 0.0
            self.status = 0
            res = SimpleNamespace(
                x=self.x.copy(),
                success=True,
                status=0,
                nit=0,
                nfev=0,
                fun=self.reduced_nll(),
                jac=np.zeros(0, dtype=np.float64),
                message="No floating parameters to minimize.",
            )
            self.minimizer_result = res
            return res

        scipy_method = m[3:] if m in ("tf-trust-exact", "tf-trust-ncg", "tf-trust-krylov") else m
        self._last_minimizer_method = scipy_method
        opt_gtol = getattr(self.options, "minimizerGtol", None)
        opt_maxiter = getattr(self.options, "minimizerMaxiter", None)
        eff_maxiter = int(opt_maxiter) if opt_maxiter is not None else (int(maxiter) if maxiter is not None else None)
        eff_gtol = float(opt_gtol) if opt_gtol is not None else None

        # Upstream 1:1 MC-stat debiasing warm start: minimize ordinary likelihood first
        if (
            mcstat_warm_start
            and self.mcstat_debias_active
            and not self._mcstat_debias_suspended
            and not self.is_linear
        ):
            logger.info(
                "MC-stat de-biasing: minimizing ordinary likelihood first for warm start."
            )
            warm_gtol = max(0.0 if eff_gtol is None else eff_gtol, 1e-3)
            with self._ordinary_likelihood():
                self._minimize_unconstrained_leg(
                    scipy_method, active, gtol=warm_gtol, maxiter=eff_maxiter
                )

        res = self._minimize_unconstrained_leg(
            scipy_method, active, gtol=eff_gtol, maxiter=eff_maxiter
        )
        self.minimizer_result = res
        if self.bbstat.enabled:
            self._profile_beta()

        grad_norm = float(np.linalg.norm(res.jac)) if hasattr(res, "jac") and np.all(np.isfinite(res.jac)) else float("inf")
        finite = np.isfinite(grad_norm) and np.isfinite(getattr(res, "fun", np.nan))
        optimizer_ok = finite and (bool(getattr(res, "success", False)) or grad_norm < 1e-6)
        # A large absolute gradient can correspond to negligible displacement
        # on high-statistics data. Keep explicit iteration stops and the
        # covariance-free off-centre scan path separate from this check.
        recheck = (not optimizer_ok and not _scan_edm_only and finite
                   and (eff_maxiter is None or getattr(res, "nit", 0) < eff_maxiter))
        if eff_no_hessian or (compute_postfit is False):
            edm = 0.0
            self.edmval = 0.0
            self.cov = np.zeros((self.npar, self.npar), dtype=np.float64)
            self.cov_curv = None
            self.bread = None
            if recheck and compute_postfit is not False:
                # Nested projected and asymmetric fits check their own stops.
                from .saturated_projection import _stationary
                optimizer_ok = _stationary(self, None)
            self.status = 0 if optimizer_ok else 1
        else:
            if _scan_edm_only:
                edm = self.edmval = 0.0 if eff_no_edm else self._scan_point_edm(active)
            else:
                edm, _ = self._compute_cov_and_edm()
            stationary = np.isfinite(edm) and 0.0 <= edm < 1e-5
            if eff_no_edm:
                # Covariance computation already evaluated the decrement.
                self.edmval = 0.0
                self.status = 0 if optimizer_ok or (recheck and stationary) else 1
            else:
                self.status = 0 if stationary else 1
        self._save_optimizer_snapshot("converged" if self.status == 0 else "stopped")
        reported_edm = np.nan if eff_no_edm or eff_no_hessian or compute_postfit is False else edm
        logger.info(
            f"[minimize] done: method={scipy_method}, nit={getattr(res, 'nit', -1)}, "
            f"nfev={getattr(res, 'nfev', -1)}, nhev={getattr(res, 'nhev', -1)}, "
            f"fun={float(getattr(res, 'fun', float('nan'))):.6f}, ||g||={grad_norm:.3e}, "
            f"edm={reported_edm:.3e}, status={self.status}"
        )
        return res

    # --- Post-fit Diagnostics: Significance, Limits, Scans, Impacts, Chi2 --

    def mcstat_bb_compensator_value(self) -> float:
        """The changing-variance offset in the objective is not part of the GoF."""
        if not self._mcstat_bb_comp_active or self._mcstat_debias_suspended:
            return 0.0
        mt = self._model_tensors()
        y = self._expected_norm_jax(jnp.asarray(self.x, dtype=self.dtype), mt)
        u = self._mcstat_bb_u(y)
        if u is None:
            return 0.0
        return float(self._profile_correction(u, mt, kfold=self._fold_debias_active(), meat=False))

    def _mcstat_gof_bin_inputs(self, with_split=False):
        """Residual shrinkage and total/split MC to data variance ratios."""
        norm = self._expected_norm_jax(jnp.asarray(self.x, dtype=self.dtype))
        nexp = jnp.sum(norm, axis=-1)
        if self.bbstat.enabled:
            def total(obs):
                prediction, _, _ = self.bbstat.profile_and_apply(
                    nexp, norm, obs, self._varnobs_j, self._lognobs_j,
                    profile=True, full=False, beta0=self.bbstat.beta0,
                )
                return jnp.sum(prediction)
            shrink = 1. - jax.grad(total)(self._nobs_j)
        else:
            shrink = jnp.ones_like(nexp)

        if self.chisqFit:
            data_var = self._varnobs_j[:self.nbins]
        elif self.covarianceFit:
            data_var = jnp.diag(jnp.linalg.inv(self.data_cov_inv_j))[:self.nbins]
        else:
            data_var = nexp

        def ratio(num, den):
            return jnp.where(den != 0., num / jnp.where(den != 0., den, 1.), 0.)

        sumw = jnp.asarray(self._sumw_np[:self.nbins], dtype=self.dtype)
        sumw2 = jnp.asarray(self._sumw2_np[:self.nbins], dtype=self.dtype)
        if sumw2.ndim == 2:
            mc_var = _vk.bb_dynamic_variance(norm, sumw, sumw2)
        else:
            nominal = jnp.sum(sumw, axis=-1) if sumw.ndim == 2 else sumw
            mc_var = sumw2 * jnp.square(ratio(nexp, nominal))
        rho = ratio(mc_var, data_var)
        if not with_split:
            return shrink, rho
        # Sum after low-stat opt-outs. Shared background variance affects
        # the full residual, but contributes no jackknife fluctuations.
        split = jnp.sum(self._sumw2_folds_j, axis=0)
        if self.sparse:
            split = _sparse_loo.scatter(self, split)
        if sumw.ndim != 2:
            raise ValueError("Split MC-stat variance requires per-process sumw")
        split_var = _vk.bb_dynamic_variance(norm, sumw, split)
        return shrink, rho, ratio(split_var, data_var)

    def mcstat_gof(self, q: float, trace_AinvH=None) -> dict[str, float]:
        if not self._fold_debias_active():
            raise ValueError("MC-stat goodness of fit needs active fold debiasing")
        k = self._n_folds
        s, rho, *split = self._mcstat_gof_bin_inputs(with_split=self._use_loo)
        nfloat = int(np.count_nonzero(~self.frozen_mask))
        return mcstat_gof(
            q, s, rho, (k // 2, k - k // 2), nfloat=nfloat,
            n_constrained=nfloat - self.nfreeparms, trace_AinvH=trace_AinvH,
            rho_split=split[0] if split else None,
        )

    def saturated_test(self, reduced_nll=None, *, no_hessian=False):
        """Persist the saturated statistic separately from mapped residual tests."""
        nll = self.reduced_nll() if reduced_nll is None else float(reduced_nll)
        if self.unbinned_terms:
            # A log density has no saturated offset. Evaluate just the
            # binned likelihood plus constraints at the joint solution,
            # avoiding cancellation against a large candidate sum. Keep
            # the same free parameter count as for the joint likelihood.
            value = self._jit_binned_ordinary if self._mcstat_debias_suspended else self._jit_binned
            binned = float(value(jnp.asarray(self.x, dtype=self.dtype), *self._current_args()))
            logger.info("Unbinned NLL contribution %.8g excluded from saturated chi2", nll - binned)
            nll = binned
        out = {"ndfsat": self.ndfsat, "ndf": self.ndfsat, "chi2": 2.0 * nll}
        if self._fold_debias_active():
            trace = None
            if not no_hessian and self.cov_curv is not None and self.bread is not None:
                if self.mcStatDebiasCov == "sandwich":
                    c, h = self.cov, self.bread
                else:
                    c, h = self.cov_curv, self.mcstat_meat()
                trace = float(np.einsum("ij,ji->i", c, h)[~self.frozen_mask].sum())
            else:
                logger.warning("MC-stat GoF without a Hessian uses the floating parameter count")
            q = 2.0 * (nll - self.mcstat_bb_compensator_value())
            reference = self.mcstat_gof(q, trace)
            out["chi2"] = q
            for key in ("q", "pvalue", "mean", "var"):
                out["mcstat_gof_" + key] = reference[key]
            logger.info("Fold-debiased saturated test q=%.8g, mean=%.8g, std=%.8g, p=%.8g",
                        q, reference["mean"], math.sqrt(reference["var"]), reference["pvalue"])
        elif self.mcstat_debias_active and self.mcStatDebias == "continuousM":
            # This objective contains a quadratic moment penalty. Never
            # interpret it as an ordinary chi-square reference.
            out["mcstat_gof_pvalue"] = float("nan")
        return out

    @contextmanager
    def _profile_state(self, param=None):
        """Isolate profile fits, including their freeze and postfit state."""
        keys = ("x", "x0", "frozen_mask", "frozen_params", "_has_frozen", "cov", "cov_curv",
                "bread", "mcstat_extra_var", "minimizer_result", "status", "edmval",
                "_last_minimizer_method", "snapshot_file", "external_cov_loaded", "external_cov_mask",
                "_external_frozen_mask", "_external_point_complete", "_external_point_failed", "_external_test",
                "_external_cov_options", "_external_fold_estimator")
        saved = {k: getattr(self, k) for k in keys}
        beta = self.bbstat.beta if self.bbstat.enabled else None
        try:
            self.x = self.x.copy()
            self.x0 = self.x0.copy()
            self.frozen_mask = self.frozen_mask.copy()
            self.frozen_params = list(self.frozen_params)
            if param is not None:
                self.freeze_params(param)
            # Profile points must not replace a converged global snapshot.
            self.snapshot_file = None
            yield
        finally:
            for k, value in saved.items():
                setattr(self, k, value)
            if self.bbstat.enabled:
                self.bbstat.beta = beta
            self._invalidate_lin_cache()

    def global_asym_impacts_parms(self, include=None, exclude=None, sigma=1.,
                                  linear_warmstart=False):
        from .global_asym_impacts import refit
        return refit(self, include=include, exclude=exclude, sigma=sigma,
                     linear_warmstart=linear_warmstart)

    def profiled_nll_at_poi(self, param: str, value: float, mapping: Any = None) -> float:
        idx = self._parm_to_idx[param]
        check_profile_unblinded(self.blinding, param_index=idx, mapping=mapping)
        with self._profile_state(param):
            self.x[idx] = float(value)
            # An unconstrained signal-only nuisance can be flat at zero signal.
            self.minimize(mcstat_warm_start=False, no_hessian=True)
            if self.status != 0:
                raise ProfileFitError("The conditional fit did not converge.")
            return self.reduced_nll()

    def _profile_adjustments(self, idx, deltas):
        """Use the covariance at the global minimum, before any point is frozen."""
        offsets = np.asarray(deltas, dtype=np.float64).reshape(-1, 1)
        if not self.mcstat_debias_active or self.mcStatDebiasCov == "curvature":
            return np.ones(len(offsets))
        if self.cov_curv is None or self.cov is None:
            raise ValueError("Adjusted MC-stat profiles need postfit curvature and reported covariance")
        scales = [self.cov_curv[idx, idx], self.cov[idx, idx]]
        if not np.all(np.isfinite(scales)) or min(scales) <= 0.:
            raise ValueError("Adjusted MC-stat profiles require positive finite variances")
        return mcstat_scan_adjustment(self.cov_curv, self.cov, [idx], offsets)

    def significance(self, param: str) -> dict[str, float]:
        if param not in self._parm_to_idx:
            raise ValueError(f"significance: unknown parameter {param!r}")
        idx = self._parm_to_idx[param]
        if idx >= self.npoi:
            raise ValueError(f"significance: {param} is not a POI")
        if self.frozen_mask[idx]:
            raise ValueError(f"significance: {param} is frozen in this fit")
        check_profile_unblinded(self.blinding, param_index=idx)
        if self.status != 0 or self._external_point_failed:
            raise ProfileFitError("The nominal fit did not converge.")

        mu_hat = float(self.x[idx])
        if not self.allowNegativeParam:
            mu_hat = mu_hat * mu_hat
        if mu_hat <= 0.0:
            return {"q0": 0.0, "Z": 0.0, "p0": 0.5, "poi_hat": mu_hat}

        nll_min = self.reduced_nll()
        factor = self._profile_adjustments(idx, [-float(self.x[idx])])[0]
        nll_0 = self.profiled_nll_at_poi(param, 0.0)
        q0 = float(_vk.profile_q_stat(nll_0, nll_min, factor))
        z0 = float(_vk.positivity_sqrt_init(jnp.asarray(q0, dtype=self.dtype)))
        p0 = float(scipy_norm.sf(z0))
        return {"q0": q0, "Z": z0, "p0": p0, "poi_hat": mu_hat}

    def nll_scan(
        self, param: str, scan_range: float = 2.0, n_points: int = 7
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the requested number of grid points, nonnegative 2ΔNLL and EDM."""
        scan = self.nll_scan_result(param, scan_range, n_points, centered=False)
        return scan["grid"], scan["delta_2nll"], scan["edms"]

    def nll_scan_result(
        self, param: str, scan_range: float, n_points: int, *, centered: bool = True
    ) -> dict[str, np.ndarray]:
        """Retain signed ΔNLL for Rabbit's histograms and the existing test statistic."""
        idx = self._parm_to_idx[param]
        if self.frozen_mask[idx]:
            raise ValueError(f"nll_scan: {param} is frozen in this fit")
        x_hat = float(self.x[idx])
        best = self.reduced_nll()
        variance = float(self.cov[idx, idx])
        if centered:
            # The CLI, like Rabbit, includes the original minimum even for even counts.
            if n_points < 1 or not math.isfinite(scan_range) or scan_range <= 0.:
                raise ValueError("A scan requires positive scanPoints and finite positive scanRange")
            if not math.isfinite(variance) or variance <= 0.:
                raise ValueError(f"Expected a positive finite postfit variance for the scan of {param}")
            offsets = np.linspace(0., scan_range, n_points // 2 + 1) * math.sqrt(variance)
            grid = x_hat + np.concatenate((-offsets[:0:-1], offsets))
        else:
            sigma = math.sqrt(max(variance, 1e-12))
            grid = np.linspace(x_hat - scan_range * sigma, x_hat + scan_range * sigma, int(n_points))
        factors = self._profile_adjustments(idx, grid - x_hat)
        nlls = np.empty(grid.size, dtype=np.float64)
        edms = np.empty(grid.size, dtype=np.float64)
        saved_x = self.x.copy()
        best_edm = self.edmval
        with self._profile_state(param):
            for k, gv in enumerate(grid):
                if centered and k == grid.size // 2:
                    nlls[k] = best
                    edms[k] = best_edm
                    continue
                self.x = saved_x.copy()
                self.x[idx] = float(gv)
                try:
                    self.minimize(mcstat_warm_start=False, _scan_edm_only=not self.constraints)
                    edms[k] = self.edmval
                except CurvatureError as exc:
                    # The profiled likelihood remains defined at a flat point.
                    logger.warning("Scan of %s at point %d has no EDM: %s", param, k, exc)
                    edms[k] = np.nan
                nlls[k] = self.reduced_nll()
        if np.any(nlls < best - 1.e-8):
            logger.warning(
                "Scan of %s reached a lower NLL than the global fit by %.6g. "
                "Check convergence before interpreting the clipped profile.",
                param, best - float(np.nanmin(nlls)),
            )
        d2nll = np.asarray(
            _vk.profile_q_stat(
                jnp.asarray(nlls, dtype=self.dtype),
                jnp.asarray(best, dtype=self.dtype),
                jnp.asarray(factors, dtype=self.dtype),
            ),
            dtype=np.float64,
        )
        # A lower minimum on a refit is diagnostic. Preserve its sign for the
        # stock plotter even though profile_q_stat clips the test statistic.
        raw = nlls - best
        result = dict(grid=grid, delta_2nll=d2nll, edms=edms, delta_nll=raw)
        if self.mcstat_debias_active and self.mcStatDebiasCov != "curvature":
            result["delta_nll_unadjusted"] = raw
            result["delta_nll"] = 0.5 * np.asarray(_vk.mcstat_adjusted_d2nll(raw, factors))
        return result

    def traditional_impact_group_labels(self, *, has_mcstat_extra: bool = False) -> list[str]:
        """Exact upstream `getGroupedImpactsAxes` column ordering for traditional impacts (no extra Total)."""
        names = [
            g.decode("utf-8") if isinstance(g, bytes) else str(g)
            for g in getattr(self.indata, "systgroups", [])
        ]
        names.append("stat")
        if self.bbstat.enabled:
            names.append("binByBinStat")
        if has_mcstat_extra:
            names.extend(["mcStatDebias", "mcStat"])
        return names

    def hess_stat_no_bbb(
        self, stat_indices: Sequence[int], x: Optional[Any] = None, *, at_centres: bool = False
    ) -> Optional[np.ndarray]:
        """Exact `(nstat, nstat)` sub-Hessian with bin-by-bin stat `beta` frozen (`profile=False`).

        Matches upstream `WMass/rabbit` `Fitter.impacts_parms` (`loss_val_grad_hess(profile=False)` /
        `hessian_from_hvps(block=..., profile=False)`) so grouped traditional impacts separate
        pure data statistics (`stat`) from MC template statistics (`binByBinStat`).
        With `at_centres`, hold beta at the current auxiliary observations, including
        fluctuated centres in toys. Leave the stored conditional optimum unchanged.
        """
        if not self.bbstat.enabled:
            return None
        s_idx = [int(i) for i in stat_indices]
        nstat = len(s_idx)
        if nstat == 0:
            return np.zeros((0, 0), dtype=np.float64)

        if self._jit_hessp_no_bbb_chunk is None:
            use_jit = bool(getattr(self.options, "jitCompile", True))
            wrap = jax.jit if use_jit else (lambda fn: fn)

            def _obj_no_bbb(xv, nobs, lognobs, varnobs, x0, beta0, fitted_beta, mt):
                # None and an array have different JAX tree structures, so
                # the two conventions trace separately. beta0 stays dynamic.
                at_centres = fitted_beta is None
                return self._compute_nll_jax(
                    xv,
                    nobs,
                    lognobs,
                    varnobs,
                    x0,
                    beta0,
                    mt,
                    profile=False,
                    full_nll=False,
                    use_kfold=True,
                    meat=False,
                    fixed_beta=beta0 if at_centres else fitted_beta,
                    fixed_replica_beta=beta0 if at_centres else None,
                )

            def _hessp_no_bbb(xv, pv, nobs, lognobs, varnobs, x0, beta0, fixed_beta, mt):
                _, hv = jax.jvp(
                    lambda z: jax.grad(_obj_no_bbb, argnums=0)(
                        z, nobs, lognobs, varnobs, x0, beta0, fixed_beta, mt
                    ),
                    (xv,),
                    (pv,),
                )
                return hv

            self._jit_hessp_no_bbb_chunk = wrap(
                jax.vmap(
                    _hessp_no_bbb,
                    in_axes=(None, 0, None, None, None, None, None, None, None),
                )
            )

        if not at_centres and self.bbstat.beta is None:
            self._profile_beta()
        fixed_beta_j = None if at_centres else jnp.asarray(self.bbstat.beta, dtype=self.dtype)
        x_np = np.asarray(self.x if x is None else x, dtype=np.float64).ravel()
        xv = jnp.asarray(x_np, dtype=self.dtype)
        nobs, lognobs, varnobs, x0, beta0, mt = self._current_args()

        return self._assemble_hessian_chunked(
            self._jit_hessp_no_bbb_chunk, xv,
            (nobs, lognobs, varnobs, x0, beta0, fixed_beta_j, mt), block=s_idx,
        )

    def global_impact_group_labels(self, *, has_mcstat_extra: bool = False) -> list[str]:
        """Exact upstream `getGroupedImpactsAxes` column ordering for global impacts."""
        names = [
            g.decode("utf-8") if isinstance(g, bytes) else str(g)
            for g in getattr(self.indata, "systgroups", [])
        ]
        names.append("stat")
        if self.bbstat.enabled:
            names.append("binByBinStat")
            if self.bbstat.binByBinStatMode == "full":
                procs = [
                    p.decode("utf-8") if isinstance(p, bytes) else str(p)
                    for p in getattr(self.indata, "procs", [])
                ]
                names.extend([f"binByBinStat{p}" for p in procs])
        if has_mcstat_extra:
            names.extend(["mcStatDebias", "mcStat"])
        return names

    def _build_global_impacts_beta_kernels(self) -> tuple[Callable[..., jax.Array], Callable[..., jax.Array]]:
        if self._jit_beta_jvp_single is not None and self._jit_lbeta_d2 is not None:
            return self._jit_beta_jvp_single, self._jit_lbeta_d2

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)

        def _profiled_beta(xv, nobs, lognobs, varnobs, beta0, mt):
            norm = self._expected_norm_jax(xv, mt, full=False)
            nexp = jnp.sum(norm, axis=-1)
            _, _, beta = self.bbstat.profile_and_apply(
                nexp,
                norm,
                nobs,
                varnobs,
                lognobs,
                profile=True,
                full=False,
                add_ubeta=False,
                beta0=beta0,
            )
            assert beta is not None
            return beta

        def _beta_jvp(xv, tangent_x, nobs, lognobs, varnobs, beta0, mt):
            _, dbeta = jax.jvp(
                lambda z: _profiled_beta(z, nobs, lognobs, varnobs, beta0, mt),
                (xv,),
                (tangent_x,),
            )
            return dbeta

        def _lbeta_d2(xv, nobs, lognobs, varnobs, beta0, mt):
            beta_hat = jax.lax.stop_gradient(_profiled_beta(xv, nobs, lognobs, varnobs, beta0, mt))
            u0 = jnp.zeros_like(beta_hat)

            def _lbeta_of_u(u):
                lb = self.bbstat.lbeta(beta_hat + u, full_nll=False, beta0=beta0)
                return jnp.asarray(0.0, dtype=self.dtype) if lb is None else lb

            # Diagonal of d^2 lbeta / d u^2 (lbeta is strictly separable across entries!)
            _, d2 = jax.jvp(jax.grad(_lbeta_of_u), (u0,), (jnp.ones_like(u0),))
            return jnp.sqrt(jnp.maximum(d2, 0.0))

        self._jit_beta_jvp_single = wrap(_beta_jvp)
        self._jit_beta_jvp_batch = wrap(
            jax.vmap(_beta_jvp, in_axes=(None, 0, None, None, None, None, None))
        )
        self._jit_lbeta_d2 = wrap(_lbeta_d2)
        return self._jit_beta_jvp_single, self._jit_lbeta_d2

    def global_impacts_parms(
        self,
        cov: Optional[np.ndarray] = None,
        mcstat_extra_var: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact likelihood-based global impacts (1:1 upstream JVP mode, O(n_beta) memory).

        Never materializes the `[npar, n_beta]` dense Jacobian (which OOMed at 5.4-6.97 GiB
        on 18,432-bin full-BB fits). Uses forward-mode JVP `sbeta * (dbeta/dx @ cov_col)`
        per POI/NOI target, matching `rabbit/impacts/global_impacts.py` 1:1.

        Returns `(impacts_x0, impacts_grouped)`:
          - `impacts_x0`: shape `(n_targets, npar)` over all parameters (unconstrained entries = 0).
          - `impacts_grouped`: shape `(n_targets, len(global_impact_group_labels(...)))`.
        """
        noi_global = [self.nparams + int(i) for i in getattr(self.indata, "noiidxs", [])]
        targets = list(range(self.npoi)) + noi_global
        n_t = len(targets)
        has_mc_extra = mcstat_extra_var is not None
        group_labels = self.global_impact_group_labels(has_mcstat_extra=has_mc_extra)
        self._last_global_impact_group_labels = group_labels
        if n_t == 0:
            return (
                np.zeros((0, self.npar), dtype=np.float64),
                np.zeros((0, len(group_labels)), dtype=np.float64),
            )

        cov_use = self._global_impact_response(cov, gaussian=False)
        x_j = jnp.asarray(self.x, dtype=self.dtype)
        nobs_j, lognobs_j, varnobs_j, _, beta0_j, mt = self._current_args()

        cov_t = cov_use[targets, :]  # (n_t, npar)
        # Per-parameter x0 global impact over ALL npar parameters (Verus-verified kernel):
        # impacts_x0[t, j] = cov[t, j] * sqrt(max(cw[j], 0))
        imp_x0 = np.asarray(
            _vk.global_impacts_x0(
                jnp.asarray(cov_t, dtype=self.dtype),
                jnp.asarray(self.cw_np, dtype=self.dtype),
            ),
            dtype=np.float64,
        )
        imp_x0_sq = np.square(imp_x0)

        # Systematic groups (shifted into full-x by nparams)
        sgroup_idxs = list(getattr(self.indata, "systgroupidxs", []))
        cols: list[np.ndarray] = []
        for members in sgroup_idxs:
            mem_full = [self.nparams + int(m) for m in members]
            if mem_full:
                cols.append(np.sqrt(np.sum(imp_x0_sq[:, mem_full], axis=1)))
            else:
                cols.append(np.zeros(n_t, dtype=np.float64))

        # Bin-by-bin stat global impact via exact O(n_beta) forward-mode JVP,
        # bounded by Verus-verified `choose_global_impacts_chunk_size_safe`.
        var_bb = np.zeros(n_t, dtype=np.float64)
        imp_bb_proc: Optional[np.ndarray] = None
        if self.bbstat.enabled and beta0_j is not None:
            jvp_fn, d2_fn = self._build_global_impacts_beta_kernels()
            jvp_batch_fn = self._jit_beta_jvp_batch
            assert jvp_batch_fn is not None
            sbeta = d2_fn(x_j, nobs_j, lognobs_j, varnobs_j, beta0_j, mt)
            is_full = self.bbstat.binByBinStatMode == "full"
            if is_full:
                imp_bb_proc = np.zeros((n_t, self.nproc), dtype=np.float64)
            n_beta_est = int(self.nbins * (self.nproc if is_full else 1))
            bytes_per_target = max(1024, int(n_beta_est * 8 * 16 + self.npar * 8 * 4))
            gi_budget = 1024 * 1024 * 1024
            gi_chunk = _vd.choose_global_impacts_chunk_size_safe(
                n_t,
                bytes_per_target,
                gi_budget,
                64,
            )
            for start in range(0, n_t, gi_chunk):
                end = min(n_t, start + gi_chunk)
                c_blk = jnp.asarray(cov_t[start:end], dtype=self.dtype)
                if end - start == 1:
                    dbeta_blk = jvp_fn(x_j, c_blk[0], nobs_j, lognobs_j, varnobs_j, beta0_j, mt)[None, ...]
                else:
                    dbeta_blk = jvp_batch_fn(x_j, c_blk, nobs_j, lognobs_j, varnobs_j, beta0_j, mt)
                imp_b_sq = np.asarray(jnp.square(sbeta[None, ...] * dbeta_blk), dtype=np.float64)
                if is_full:
                    v_proc = np.sum(imp_b_sq, axis=1)  # (chunk, nproc)
                    imp_bb_proc[start:end, :] = np.sqrt(np.maximum(v_proc, 0.0))
                    var_bb[start:end] = np.sum(v_proc, axis=1)
                else:
                    var_bb[start:end] = np.sum(imp_b_sq, axis=1)

        # Data stat remainder (clamped >= 0, Verus-verified kernel)
        var_tot = np.array([cov_use[t, t] for t in targets], dtype=np.float64)
        imp_stat = np.asarray(
            _vk.global_impacts_data_stat_rem(
                jnp.asarray(var_tot, dtype=self.dtype),
                jnp.asarray(cov_t, dtype=self.dtype),
                jnp.asarray(self.cw_np, dtype=self.dtype),
                jnp.asarray(var_bb, dtype=self.dtype),
            ),
            dtype=np.float64,
        )
        cols.append(imp_stat)

        if self.bbstat.enabled:
            cols.append(np.sqrt(np.maximum(var_bb, 0.0)))
            if imp_bb_proc is not None:
                for pi in range(self.nproc):
                    cols.append(imp_bb_proc[:, pi])

        if mcstat_extra_var is not None:
            mc_ex = np.asarray(mcstat_extra_var, dtype=np.float64).ravel()
            var_deb = np.maximum(mc_ex[targets], 0.0)
            var_mcstat = var_deb + (var_bb if self.bbstat.enabled else 0.0)
            cols.append(np.sqrt(var_deb))
            cols.append(np.sqrt(np.maximum(var_mcstat, 0.0)))

        grouped = np.stack(cols, axis=1) if cols else np.zeros((n_t, 0), dtype=np.float64)
        return imp_x0, grouped

    def chi2_mapping_response(
        self,
        mapping_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
        *,
        obs_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
        ndf_reduction: int = 0,
        rtol: float = 1e-10,
    ) -> dict[str, Any]:
        """Compute postfit mapping chi2 including local BB score directions."""
        from ._fitter_helpers import chi2_mapping_response
        return chi2_mapping_response(
            self, mapping_fn, obs_fn=obs_fn, ndf_reduction=ndf_reduction, rtol=rtol,
        )

    def run_projected_saturated_fit(
        self,
        output_indices: Sequence[int] | dict[str, Sequence[int]],
        n_groups: Optional[int] = None,
        *,
        mapping_tag: str = "projected",
        parent_snapshot_path: Optional[str] = None,
        channel_info: Optional[dict[str, Any]] = None,
        no_hessian: bool = False,
    ) -> dict[str, Any]:
        """Fit projected bin scales in an independent copy of the likelihood."""
        from .saturated_projection import run
        return run(self, output_indices, n_groups, mapping_tag=mapping_tag,
                   parent_snapshot_path=parent_snapshot_path, channel_info=channel_info,
                   no_hessian=no_hessian)

    def toyassign(
        self,
        rng: Optional[np.random.Generator] = None,
        *,
        randomize_parameters: bool = False,
        bayesian: bool = False,
        syst_randomize: Optional[str] = None,
    ) -> None:
        """Generate one sample, preserving randomized auxiliary observations."""
        gen = np.random.default_rng() if rng is None else rng
        mode = syst_randomize if syst_randomize is not None else (
            "bayesian" if bayesian else "frequentist"
        )
        if mode not in ("frequentist", "bayesian", "none"):
            raise ValueError(f"Unknown systematic randomization {mode!r}")
        if self.covarianceFit:
            raise ValueError("Poisson toys do not support a full data covariance")
        initial = self.x.copy()
        con = self.cw_np > 0.0
        std = np.zeros_like(self.cw_np)
        std[con] = 1.0 / np.sqrt(self.cw_np[con])
        if mode == "frequentist":
            self.x0 = self.x0 + gen.standard_normal(self.npar) * std
            self.bbstat.randomize_frequentist(gen)
        elif mode == "bayesian":
            self.x = initial + gen.standard_normal(self.npar) * std
            self.bbstat.randomize_bayes(gen)
        try:
            nexp = np.asarray(self.expected_yield(profile=False, full=False), dtype=np.float64)
            if self.chisqFit:
                var = self.mc_variance_np if self.chisqVariance == "mc" else (
                    self.varnobs_np if self.varnobs_np is not None else nexp
                )
                if not np.all(np.isfinite(var) & (var > 0)):
                    raise ValueError("Toy variances must be finite and positive")
                self.set_nobs(gen.normal(nexp, np.sqrt(var)), var)
            else:
                self.set_nobs(gen.poisson(nexp).astype(np.float64))
        finally:
            self.x = initial
            self.bbstat.beta_default_assign()
            self._invalidate_lin_cache()
        if randomize_parameters:
            self.x = initial + gen.standard_normal(self.npar) * std
            self.bbstat.randomize_postfit(gen)


def make_fitter(
    indata: JaxFitInputData,
    param_model: JaxParamModel,
    options: Optional[Any] = None,
    *,
    do_blinding: bool = False,
    constraints: Optional[Sequence[Constraint]] = None,
    regularizer: Optional[Callable[[jax.Array], jax.Array]] = None,
    regularizers: Optional[Sequence[Any]] = None,
) -> JaxFitter:
    return JaxFitter(
        indata,
        param_model,
        options,
        do_blinding=do_blinding,
        constraints=constraints,
        regularizer=regularizer,
        regularizers=regularizers,
    )


def run_jax_fit(
    h5_path: str,
    *,
    param_model: str | Sequence[str] = "Mu",
    asimov: bool = False,
    bbstat: str = "lite",
    bbstat_type: str = "gamma",
    bbstat_dynamic: bool = False,
    likelihood: str = "poisson",
    chisq_variance: Optional[str] = None,
    blind: bool = False,
    mcstat_debias: str = "none",
    cov_mode: str = "observed",
    minimizer: str = "trust-exact",
) -> dict[str, Any]:
    """High-level single-call entry point for fitting a rabbit HDF5 workspace."""
    indata = JaxFitInputData(h5_path)
    if isinstance(param_model, str):
        pm_tokens = param_model.strip().split()
        if len(pm_tokens) == 1:
            key = pm_tokens[0].lower()
            spec = ["Mu"] if key == "mu" else (["Ones"] if key == "ones" else pm_tokens)
        else:
            spec = pm_tokens
    else:
        spec = list(param_model)

    pm = load_models([spec], indata, allowNegativeParam=True)
    like_l = str(likelihood).lower()
    opts = _default_options(
        noBinByBinStat=(str(bbstat).lower() == "none"),
        binByBinStatMode="full" if str(bbstat).lower() == "full" else "lite",
        binByBinStatType=bbstat_type,
        binByBinStatDynamic=bool(bbstat_dynamic),
        chisqFit=(like_l == "chisq"),
        chisqVariance=chisq_variance if like_l == "chisq" else None,
        covarianceFit=(like_l in ("cov", "covariance")),
        mcStatDebias=mcstat_debias,
        covMode=cov_mode,
        minimizerMethod=minimizer,
    )
    fitter = JaxFitter(indata, pm, opts, do_blinding=bool(blind))
    if asimov:
        obs = np.asarray(fitter.expected_yield(profile=False, full=False), dtype=np.float64)
        fitter.set_nobs(obs)
        if fitter.mcstat_debias_active:
            fitter.set_mcstat_asimov(True)
    res = fitter.minimize(method=minimizer)
    return {
        "fitter": fitter,
        "result": res,
        "x": fitter.x.copy(),
        "cov": fitter.cov.copy(),
        "nll": fitter.reduced_nll(),
        "edm": fitter.edmval,
        "status": fitter.status,
    }


__all__ = ["JaxFitter", "make_fitter", "run_jax_fit"]
