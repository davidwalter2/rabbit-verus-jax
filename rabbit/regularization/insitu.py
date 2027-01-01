"""Pass and fail efficiency bounds on the fitted nuisance coefficients."""

import logging

import jax
import jax.numpy as jnp
import numpy as np

from rabbit.regularization.regularizer import Regularizer
from rabbit_jax import _verified_kernels as vk

logger = logging.getLogger(__name__)
AUX_NAME = "insitu_efficiency_bound"


class InSituEfficiencyBound(Regularizer):
    """Penalize small pass or fail scale factors on the auxiliary MC grid.

    Coefficients follow the current parameter order. The basis, nuisance
    step size and relinearization offsets come from the same card as the
    yields. The penalty is independent of those yields.
    """

    needs_observables = False

    def __init__(
        self,
        mapping,
        dtype,
        indata=None,
        failFloor=0.05,
        failWidth=0.02,
        passFloor=0.5,
        passWidth=0.1,
        smooth=0.0,
        smoothKind="rational",
    ):
        if indata is None:
            raise ValueError(
                "InSituEfficiencyBound needs the input data to read the "
                f"'{AUX_NAME}' auxiliary bundle"
            )
        aux = getattr(indata, "auxiliary", None) or {}
        if AUX_NAME not in aux:
            raise ValueError(
                f"input file has no '{AUX_NAME}' auxiliary bundle; write it "
                "from setupRabbit with --muonInsituEfficiency"
            )
        bundle = aux[AUX_NAME]

        self.mapping = mapping
        self.dtype = dtype
        self.fail_floor = float(failFloor)
        self.fail_width = float(failWidth)
        self.pass_floor = float(passFloor)
        self.pass_width = float(passWidth)
        self.smooth = float(smooth)
        self.smooth_kind = str(smoothKind)
        if (
            not np.isfinite(self.fail_floor)
            or self.fail_floor < 0.0
            or self.fail_floor >= 1.0
        ):
            raise ValueError(
                f"{AUX_NAME}: failFloor must lie in [0, 1), got {failFloor}"
            )
        if (
            not np.isfinite(self.pass_floor)
            or self.pass_floor < 0.0
            or self.pass_floor >= 1.0
        ):
            raise ValueError(
                f"{AUX_NAME}: passFloor must lie in [0, 1), got {passFloor}"
            )
        if not np.isfinite(self.fail_width) or self.fail_width <= 0.0:
            raise ValueError(f"{AUX_NAME}: failWidth must be positive, got {failWidth}")
        if not np.isfinite(self.pass_width) or self.pass_width <= 0.0:
            raise ValueError(f"{AUX_NAME}: passWidth must be positive, got {passWidth}")
        if not np.isfinite(self.smooth) or self.smooth < 0.0:
            raise ValueError(f"{AUX_NAME}: smooth must be >= 0, got {smooth}")
        if self.smooth_kind not in ("rational", "softplus"):
            raise ValueError(
                f"{AUX_NAME}: unknown smoothKind {smoothKind!r}; "
                "expected 'rational' or 'softplus'"
            )

        required = ("effmc", "basis", "coeff_index", "labels")
        missing_keys = [k for k in required if k not in bundle]
        if missing_keys:
            raise ValueError(
                f"{AUX_NAME}: auxiliary bundle is missing required key(s) {missing_keys}"
            )

        # (n_cells,) MC efficiency, (n_cells, k) basis values and the labels of
        # the coefficients they multiply. k is the widest block (idip uses only
        # the pt coefficients and is zero padded).
        effmc = np.asarray(bundle["effmc"], dtype=np.float64)
        if effmc.ndim != 1:
            raise ValueError(
                f"{AUX_NAME}: effmc must be 1-dimensional, got shape {effmc.shape}"
            )
        if not np.all(np.isfinite(effmc)) or np.any((effmc < 0.0) | (effmc >= 1.0)):
            raise ValueError(
                f"{AUX_NAME}: effmc entries must be finite and satisfy 0 <= effmc < 1"
            )
        n_cells = effmc.shape[0]
        self.effmc = jnp.asarray(effmc, dtype=dtype)
        # 1 - eMC, the denominator of the fail factor. The bundle clamps eMC to
        # effMC_max < 1, so this is bounded away from zero.
        self.headroom = jnp.asarray(1.0 - effmc, dtype=dtype)
        self.basis = np.asarray(bundle["basis"], dtype=np.float64)
        raw_coeff_index = np.asarray(bundle["coeff_index"])
        if not np.issubdtype(raw_coeff_index.dtype, np.integer):
            raise ValueError(
                f"{AUX_NAME}: coeff_index must have an integer dtype, "
                f"got {raw_coeff_index.dtype}"
            )
        self.coeff_index = raw_coeff_index.astype(np.int64)
        if self.basis.ndim != 2 or self.coeff_index.ndim != 2:
            raise ValueError(
                f"{AUX_NAME}: basis and coeff_index must be 2-dimensional, "
                f"got {self.basis.shape} and {self.coeff_index.shape}"
            )
        if self.basis.shape != self.coeff_index.shape:
            raise ValueError(
                f"{AUX_NAME}: basis shape {self.basis.shape} does not match "
                f"coeff_index shape {self.coeff_index.shape}"
            )
        if self.basis.shape[0] != n_cells:
            raise ValueError(
                f"{AUX_NAME}: effmc length {n_cells} does not match "
                f"basis cell count {self.basis.shape[0]}"
            )
        if not np.all(np.isfinite(self.basis)):
            raise ValueError(f"{AUX_NAME}: basis contains non-finite values")
        # fit nuisance -> polynomial coefficient. The histmaker folds the
        # variation step into the stored response, so the two differ by it;
        # taking the nuisance for the coefficient evaluates the polynomial
        # orders of magnitude too large and the penalty swamps the likelihood.
        if "coeff_scale" not in bundle:
            logger.warning(
                f"{AUX_NAME}: bundle has no 'coeff_scale'; defaulting to 1.0 "
                "(check that the scale factor nuisance step matches)"
            )
            self.coeff_scale = 1.0
        else:
            cs = np.asarray(bundle["coeff_scale"], dtype=np.float64).ravel()
            if cs.size != 1 or not np.isfinite(cs[0]):
                raise ValueError(
                    f"{AUX_NAME}: coeff_scale must be a finite scalar, got {bundle['coeff_scale']!r}"
                )
            self.coeff_scale = float(cs[0])
        # P(theta_central) per cell: the scale factor the histmaker already
        # applied when it re-linearised. Zero on iteration 0, and absent from
        # bundles written before it existed, so default to zero. Without it the
        # bound is imposed on 1 + delta*P(n) rather than on the total scale
        # factor, i.e. at the wrong point on every iteration after the first.
        offset = bundle.get("offset")
        if offset is not None:
            offset_arr = np.asarray(offset, dtype=np.float64)
            if not np.all(np.isfinite(offset_arr)):
                raise ValueError(f"{AUX_NAME}: offset contains non-finite values")
            if offset_arr.ndim == 0:
                pass
            elif offset_arr.shape == (1,):
                offset_arr = offset_arr.reshape(())
            elif offset_arr.shape != (n_cells,):
                raise ValueError(
                    f"{AUX_NAME}: offset must be a scalar or shape ({n_cells},), "
                    f"got {offset_arr.shape}"
                )
            self.offset = jnp.asarray(offset_arr, dtype=dtype)
        else:
            self.offset = jnp.asarray(0.0, dtype=dtype)
        self.labels = [
            x.decode() if isinstance(x, bytes) else str(x) for x in bundle["labels"]
        ]
        if len(set(self.labels)) != len(self.labels):
            raise ValueError(f"{AUX_NAME}: coefficient labels must be unique")
        if len(self.labels) == 0:
            raise ValueError(f"{AUX_NAME}: labels must be non-empty")
        if self.coeff_index.size > 0 and (
            int(self.coeff_index.min()) < 0
            or int(self.coeff_index.max()) >= len(self.labels)
        ):
            raise ValueError(
                f"{AUX_NAME}: coeff_index entries must lie in [0, {len(self.labels)}), "
                f"got range [{int(self.coeff_index.min())}, {int(self.coeff_index.max())}]"
            )
        self.param_index = None
        self.design = None
        self._slice_start = None
        self._slice_stop = None
        self._sorted_pos_np = None
        self._grouped = None

    def set_expectations(self, initial_params, initial_observables, parms=None):
        """Resolve the coefficient names against the current parameter layout.

        Positions are re-resolved here rather than cached from construction:
        the fitter can swap in a different ParamModel mid-session, which
        reorders the parameter vector.
        """
        found = self.resolve_indices(parms, self.labels, who=type(self).__name__)
        positions = np.array([found[name] for name in self.labels], dtype=np.int64)
        n_coeff = len(self.labels)

        # Sort parameters by their position in the full parameter vector so
        # contiguous parameter blocks can be extracted with a plain slice
        # instead of an index gather / segment-sum adjoint.
        order = np.argsort(positions)
        sorted_pos = positions[order]
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(n_coeff, dtype=np.int64)

        is_contig = (n_coeff > 0) and bool(np.all(np.diff(sorted_pos) == 1))
        if is_contig:
            self._slice_start = int(sorted_pos[0])
            self._slice_stop = int(sorted_pos[-1]) + 1
            self.param_index = None
        else:
            self._slice_start = None
            self._slice_stop = None
            self.param_index = jnp.asarray(sorted_pos, dtype=jnp.int32)
        self._sorted_pos_np = sorted_pos

        # Remap coeff_index into sorted-coefficient coordinates [0, n_coeff).
        ci_remapped = inv_order[self.coeff_index]
        n_cells, k = ci_remapped.shape

        # Combine duplicate coefficient indices before grouping cells by
        # their active parameter sets. Zero padding cannot join two groups.
        groups = {}
        for c_idx in range(n_cells):
            # Sum duplicate coefficient indices within the row and skip exact-zero
            # basis entries (e.g. idip padding) so zero-weighted padding indices
            # cannot create spurious cross-block coupling or force dense fallback.
            acc = {}
            for col, val in zip(ci_remapped[c_idx], self.basis[c_idx]):
                v = float(val)
                if v == 0.0:
                    continue
                col_i = int(col)
                acc[col_i] = acc.get(col_i, 0.0) + v
            key = tuple(sorted(j for j, v in acc.items() if v != 0.0))
            groups.setdefault(key, []).append((c_idx, [acc[j] for j in key]))

        G = len(groups)
        max_c = max((len(v) for v in groups.values()), default=0)
        max_k = max((len(k_t) for k_t in groups.keys()), default=0)

        use_grouped = (
            G > 0
            and max_c > 0
            and max_k > 0
            and (G * max_c * max_k) < (n_cells * n_coeff * 0.5)
        )

        if use_grouped:
            B_grp = np.zeros((G, max_c, max_k), dtype=np.float64)
            grp_coeff_idx = np.zeros((G, max_k), dtype=np.int32)
            mask_grp = np.zeros((G, max_c), dtype=bool)
            effmc_np = np.asarray(self.effmc)
            headroom_np = np.asarray(self.headroom)
            offset_np = (
                np.asarray(self.offset)
                if self.offset.ndim > 0
                else np.full(n_cells, float(np.asarray(self.offset)), dtype=np.float64)
            )
            effmc_grp = np.zeros((G, max_c), dtype=np.float64)
            headroom_grp = np.ones((G, max_c), dtype=np.float64)
            offset_grp = np.zeros((G, max_c), dtype=np.float64)

            for g_idx, (key, entries) in enumerate(groups.items()):
                grp_coeff_idx[g_idx, : len(key)] = key
                for local_c, (c_idx, bvals) in enumerate(entries):
                    B_grp[g_idx, local_c, : len(key)] = bvals
                    mask_grp[g_idx, local_c] = True
                    effmc_grp[g_idx, local_c] = effmc_np[c_idx]
                    headroom_grp[g_idx, local_c] = headroom_np[c_idx]
                    offset_grp[g_idx, local_c] = offset_np[c_idx]

            self._grouped = {
                "B": jnp.asarray(B_grp, dtype=self.dtype),
                "grp_coeff_idx": jnp.asarray(grp_coeff_idx, dtype=jnp.int32),
                "mask": jnp.asarray(mask_grp, dtype=jnp.bool_),
                "effmc": jnp.asarray(effmc_grp, dtype=self.dtype),
                "headroom": jnp.asarray(headroom_grp, dtype=self.dtype),
                "offset": jnp.asarray(offset_grp, dtype=self.dtype),
            }
            self.design = None
            logger.debug(
                f"in-situ bound: compact grouped basis {(G, max_c, max_k)} "
                f"({B_grp.nbytes / 1024**2:.1f} MiB, "
                f"contiguous={is_contig}), replacing dense {(n_cells, n_coeff)} "
                f"({n_cells * n_coeff * 8 / 1024**3:.2f} GiB)"
            )
        else:
            design = np.zeros((n_cells, n_coeff), dtype=np.float64)
            rows = np.repeat(np.arange(n_cells), k)
            np.add.at(design, (rows, ci_remapped.ravel()), self.basis.ravel())
            self.design = jnp.asarray(design, dtype=self.dtype)
            self._grouped = None
            msg = (
                f"in-situ bound: dense design {design.shape} "
                f"({design.nbytes / 1024**3:.2f} GiB, contiguous={is_contig})"
            )
            if design.nbytes > 100 * 1024**2:
                logger.warning(msg)
            else:
                logger.debug(msg)

    def _polynomial(self, params):
        if self._sorted_pos_np is None:
            raise RuntimeError("InSituEfficiencyBound.set_expectations() must run before evaluation")
        if self.param_index is None:
            theta = params[self._slice_start : self._slice_stop]
        else:
            theta = params[self.param_index]
        grp = self._grouped
        if grp is None:
            return self.design @ theta
        return jnp.einsum("gck,gk->gc", grp["B"], theta[grp["grp_coeff_idx"]])

    def _penalty(self, polynomial):
        grp = self._grouped
        offset = self.offset if grp is None else grp["offset"]
        efficiency = self.effmc if grp is None else grp["effmc"]
        headroom = self.headroom if grp is None else grp["headroom"]
        sf = vk.insitu_eff_sf(polynomial, offset, self.coeff_scale)
        fail = vk.insitu_eff_fail(sf, efficiency, headroom)
        hinge = (vk.insitu_softplus_hinge if self.smooth and self.smooth_kind == "softplus"
                 else vk.insitu_rational_hinge)
        loss = hinge(fail, self.fail_floor, self.fail_width, self.smooth)
        if self.pass_floor > 0.:
            loss = loss + hinge(sf, self.pass_floor, self.pass_width, self.smooth)
        if grp is not None:
            loss = jnp.where(grp["mask"], loss, 0.)
        return jnp.sum(loss)

    def compute_nll_penalty(self, params, observables=None):
        return self._penalty(self._polynomial(jnp.asarray(params, dtype=self.dtype)))

    def compute_nll_penalty_hessian(self, params, n_out=None):
        """Form each small basis block once and accumulate into the requested principal block."""
        params = jnp.asarray(params, dtype=self.dtype)
        n = params.size if n_out is None else int(n_out)
        if n < 0 or n > params.size:
            raise ValueError("Invalid efficiency-bound Hessian dimension")
        pol = self._polynomial(params)
        # Each cell depends on its own polynomial. One directional derivative
        # gives the exact diagonal without a per-parameter Hessian trace.
        _, weight = jax.jvp(jax.grad(self._penalty), (pol,), (jnp.ones_like(pol),))
        positions = jnp.asarray(self._sorted_pos_np)
        if self._grouped is None:
            h = self.design.T @ (weight[:, None] * self.design)
            idx = positions
        else:
            basis = self._grouped["B"]
            h = jnp.einsum("gci,gcj->gij", basis, weight[..., None] * basis)
            idx = positions[self._grouped["grp_coeff_idx"]]
        # A coefficient can occur in multiple groups. Out-of-block entries
        # are deliberately dropped for the partial Hessian requested by n_out.
        result = jnp.zeros((n, n), dtype=self.dtype)
        if n == 0:
            return result
        return result.at[idx[..., :, None], idx[..., None, :]].add(h, mode="drop")
