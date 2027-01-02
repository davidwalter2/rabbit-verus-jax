"""Hard constraints, trust-constr warm-start adapter, and post-fit KKT algebra in JAX.

Pure JAX / NumPy / SciPy 1:1 port of upstream ``WMass/rabbit@cc42af608d3``:
- ``rabbit/constraints/constraints.py``
- ``rabbit/constraints/scipy_adapter.py``
- ``rabbit/constraints/warm_start.py``
- ``rabbit/constraints/postfit.py``
- ``Fitter.fit`` / ``Fitter._release_step`` / ``Fitter._face_held_impacts_parms``

Zero TensorFlow dependencies. All constraint Jacobians, Hessian-vector products,
and weighted constraint Hessians are computed via exact JAX autodiff in float64.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import re
from typing import Any, Callable, Mapping, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.sparse.linalg

from . import _verified_kernels as _vk
from . import _verus_native as _vn

logger = logging.getLogger(__name__)

#: Minimizers that honour hard constraints.
CONSTRAINED_METHODS = ("trust-constr",)

#: A face whose release lowers the NLL by less than this is "weakly binding":
#: the optimum beyond it is within one sigma, so the interval along it is
#: one-sided and should be quoted from a likelihood scan.
WEAKLY_BINDING_DNLL = 0.5

#: Barrier parameter of a warm start when no row near its bound carries a
#: binding multiplier (nothing to centre on): the scale a converged fit ends on.
WARM_INITIAL_BARRIER = 1e-9

#: Range the centred barrier parameter is clipped to (see centred_barrier).
WARM_BARRIER_RANGE = (1e-12, 1e-3)

#: Slack floor for rows on or across their bound, relative to the barrier parameter.
WARM_SLACK_FLOOR_REL = 1e-3

#: Release rounds (release step + warm leg) before the last-resort cold leg.
WARM_RELEASE_ROUNDS = 3


def _vk_f64(x: Any) -> jnp.ndarray:
    return jnp.asarray(x, dtype=jnp.float64)


def _constraint_violation(c: Any, lb: Any, ub: Any) -> np.ndarray:
    return np.asarray(_vk.constraint_violation_vec(_vk_f64(c), _vk_f64(lb), _vk_f64(ub)), dtype=np.float64)


def _edm_quad(g: Any, m: Any) -> float:
    return float(_vk.constraint_edm_quad(_vk_f64(g), _vk_f64(m)))


def _normalize_floating_indices(
    n: int,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
) -> np.ndarray:
    """Convert a floating mask, index list, or None into int64 indices via Verus-verified Rust."""
    _, idx = _vn.normalize_floating_mask(n, floating)
    return idx


def _floating_bool_mask(
    n: int,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
) -> np.ndarray:
    """Return a boolean mask of length n indicating floating parameters via Verus-verified Rust."""
    mask, _ = _vn.normalize_floating_mask(n, floating)
    return mask


# =============================================================================
# Constraint classes (1:1 with rabbit/constraints/constraints.py + extensions)
# =============================================================================

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?inf"
_BOUND_RE = [
    # a<=name<=b
    (re.compile(rf"^\s*({_NUM})\s*<=\s*([^<>=\s]+)\s*<=\s*({_NUM})\s*$"), "both"),
    # name>=v
    (re.compile(rf"^\s*([^<>=\s]+)\s*>=\s*({_NUM})\s*$"), "lower"),
    # name<=v
    (re.compile(rf"^\s*([^<>=\s]+)\s*<=\s*({_NUM})\s*$"), "upper"),
]


class Constraint:
    """Base class for hard constraints ``lower <= c(x) <= upper``.

    Subclasses provide ``set_layout(parms)``, ``values(x)`` (returning a 1-D
    twice-differentiable JAX array), and populate ``labels``, ``lower``, and
    ``upper``. Optionally override ``parameter_indices()`` to restrict dense
    weighted Hessian evaluation to the referenced columns.
    """

    def __init__(
        self,
        indata: Any = None,
        *,
        labels: Sequence[str] | None = None,
        lower: Sequence[float] | np.ndarray | None = None,
        upper: Sequence[float] | np.ndarray | None = None,
    ):
        self.indata = indata
        self.dtype = jnp.float64
        self.labels: list[str] = [] if labels is None else [str(l) for l in labels]
        self.lower: np.ndarray = (
            np.zeros(0, dtype=np.float64)
            if lower is None
            else np.asarray(lower, dtype=np.float64).reshape(-1)
        )
        self.upper: np.ndarray = (
            np.zeros(0, dtype=np.float64)
            if upper is None
            else np.asarray(upper, dtype=np.float64).reshape(-1)
        )

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "Constraint":
        return cls(indata, *args, **kwargs)

    def set_layout(self, parms: Sequence[str]) -> None:
        """Resolve parameter names to positions in the full parameter vector."""
        raise NotImplementedError

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        """Evaluate ``c(x)`` as a 1-D float64 JAX array of length ``len(labels)``."""
        raise NotImplementedError

    def parameter_indices(self) -> list[int] | None:
        """Positions in the current layout read by :meth:`values`, or None."""
        return None

    @staticmethod
    def resolve_indices(
        parms: Sequence[Any], names: Sequence[str], who: str = "Constraint"
    ) -> dict[str, int]:
        """Map parameter names to positions in ``parms``, raising if any is absent."""
        decoded = [
            p.decode() if isinstance(p, bytes) else str(p)
            for p in np.asarray(parms).reshape(-1)
        ]
        index = {name: i for i, name in enumerate(decoded)}
        missing = [n for n in names if n not in index]
        if missing:
            raise ValueError(f"{who}: {missing} not in the fit's parameter vector")
        return {n: index[n] for n in names}

    def eval_values(self, x: np.ndarray | jnp.ndarray) -> np.ndarray:
        """Evaluate ``c(x)`` as a 1-D float64 NumPy array."""
        x_jax = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
        return np.asarray(self.values(x_jax), dtype=np.float64).reshape(-1)

    def eval_val_jac(
        self,
        x: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical value ``c(x)`` and Jacobian ``J(x)`` via ``jax.jacrev``.

        Columns corresponding to frozen parameters (where ``floating_mask`` is
        False) are zeroed.
        """
        x_jax = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
        n = int(x_jax.shape[0])
        c_val = jnp.asarray(self.values(x_jax), dtype=jnp.float64).reshape(-1)
        m = int(c_val.shape[0])
        if m == 0:
            return np.zeros(0, dtype=np.float64), np.zeros((0, n), dtype=np.float64)
        jac_fn = jax.jacrev(lambda xv: jnp.asarray(self.values(xv), dtype=jnp.float64).reshape(-1))
        J = np.array(jac_fn(x_jax), dtype=np.float64, copy=True).reshape(m, n)
        if floating_mask is not None:
            fmask = _floating_bool_mask(n, floating_mask)
            J[:, ~fmask] = 0.0
        return np.asarray(c_val, dtype=np.float64), J

    def eval_hvp(
        self,
        x: np.ndarray | jnp.ndarray,
        v: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> scipy.sparse.linalg.LinearOperator:
        """Exact weighted constraint Hessian-vector product operator for ``sum_i v_i c_i``.

        Uses forward-over-reverse autodiff ``jax.jvp(jax.grad(...))``.
        """
        x_jax = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
        v_jax = jnp.asarray(v, dtype=jnp.float64).reshape(-1)
        n = int(x_jax.shape[0])
        fmask = None if floating_mask is None else _floating_bool_mask(n, floating_mask)
        fmask_jax = None if fmask is None else jnp.asarray(fmask)

        def weighted_c(xv: jnp.ndarray) -> jnp.ndarray:
            return jnp.dot(v_jax, jnp.asarray(self.values(xv), dtype=jnp.float64).reshape(-1))

        grad_fn = jax.grad(weighted_c)

        def matvec(p: np.ndarray) -> np.ndarray:
            p_arr = np.asarray(p, dtype=np.float64).reshape(n)
            if fmask is not None:
                p_arr = np.where(fmask, p_arr, 0.0)
            p_jax = jnp.asarray(p_arr, dtype=jnp.float64)
            _, hv = jax.jvp(grad_fn, (x_jax,), (p_jax,))
            if fmask_jax is not None:
                hv = jnp.where(fmask_jax, hv, 0.0)
            return np.asarray(hv, dtype=np.float64).reshape(n)

        return scipy.sparse.linalg.LinearOperator(
            (n, n), matvec=matvec, rmatvec=matvec, dtype=np.float64
        )

    def eval_hessian(
        self,
        x: np.ndarray | jnp.ndarray,
        v: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> np.ndarray:
        """Exact dense weighted constraint Hessian ``sum_i v_i H_{c_i}(x)`` via ``jax.hessian``.

        If :meth:`parameter_indices` returns a subset of indices, differentiates
        only over those active coordinates and scatters into ``[n, n]``.
        """
        x_jax = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
        v_jax = jnp.asarray(v, dtype=jnp.float64).reshape(-1)
        n = int(x_jax.shape[0])
        if int(v_jax.shape[0]) == 0 or not np.any(np.asarray(v_jax) != 0.0):
            return np.zeros((n, n), dtype=np.float64)

        fmask = None if floating_mask is None else _floating_bool_mask(n, floating_mask)
        pidx = self.parameter_indices()
        if pidx is not None:
            sub = sorted(set(int(i) for i in pidx))
            if fmask is not None:
                sub = [i for i in sub if fmask[i]]
            if not sub:
                return np.zeros((n, n), dtype=np.float64)
            sub_idx = jnp.asarray(sub, dtype=jnp.int32)

            def weighted_sub(x_sub: jnp.ndarray) -> jnp.ndarray:
                x_full = x_jax.at[sub_idx].set(x_sub)
                return jnp.dot(
                    v_jax, jnp.asarray(self.values(x_full), dtype=jnp.float64).reshape(-1)
                )

            H_sub = np.asarray(jax.hessian(weighted_sub)(x_jax[sub_idx]), dtype=np.float64)
            H = np.zeros((n, n), dtype=np.float64)
            H[np.ix_(sub, sub)] = 0.5 * (H_sub + H_sub.T)
            return H

        def weighted_full(xv: jnp.ndarray) -> jnp.ndarray:
            return jnp.dot(v_jax, jnp.asarray(self.values(xv), dtype=jnp.float64).reshape(-1))

        H = np.array(jax.hessian(weighted_full)(x_jax), dtype=np.float64, copy=True).reshape(n, n)
        H = 0.5 * (H + H.T)
        if fmask is not None:
            H[~fmask, :] = 0.0
            H[:, ~fmask] = 0.0
        return H


# Upstream alias
Constraints = Constraint


class BoundsConstraint(Constraint):
    """Simple box bounds on named or indexed parameters.

    Supports both upstream token syntax:
        ``BoundsConstraint("lambda2_nu>=0", "pdfEig3<=2", "-1<=bkg_norm<=1")``
        ``BoundsConstraint(indata, "x>=0", "y<=2")``
    and explicit arrays:
        ``BoundsConstraint(names=["x", "y"], lower=[0.0, -np.inf], upper=[np.inf, 2.0])``
        ``BoundsConstraint(indices=[0, 1], lower=[0.0, -np.inf], upper=[np.inf, 2.0])``
    """

    def __init__(
        self,
        *args: Any,
        names: Sequence[str] | None = None,
        indices: Sequence[int] | None = None,
        lower: Sequence[float] | np.ndarray | None = None,
        upper: Sequence[float] | np.ndarray | None = None,
        labels: Sequence[str] | None = None,
        indata: Any = None,
    ):
        # Support upstream calling convention Bounds(indata, 'x>=0', ...)
        tokens = list(args)
        if tokens and not isinstance(tokens[0], str) and names is None and indices is None:
            indata = tokens.pop(0)

        super().__init__(indata)

        if tokens:
            if names is not None or indices is not None:
                raise ValueError("BoundsConstraint: specify either bound tokens or names/indices")
            p_names, lows, ups = [], [], []
            for tok in tokens:
                for regex, kind in _BOUND_RE:
                    m = regex.match(tok)
                    if m is None:
                        continue
                    if kind == "both":
                        lo, name, up = float(m.group(1)), m.group(2), float(m.group(3))
                    elif kind == "lower":
                        name, lo, up = m.group(1), float(m.group(2)), np.inf
                    else:
                        name, lo, up = m.group(1), -np.inf, float(m.group(2))
                    break
                else:
                    raise ValueError(
                        f"Bounds: cannot parse '{tok}'; expected 'name>=v', "
                        "'name<=v' or 'a<=name<=b'"
                    )
                if not lo <= up:
                    raise ValueError(f"Bounds: empty interval in '{tok}'")
                p_names.append(name)
                lows.append(lo)
                ups.append(up)
            if len(set(p_names)) != len(p_names):
                raise ValueError(f"Bounds: a parameter appears twice in {list(tokens)}")
            self.names: list[str] | None = p_names
            self.labels = [tok.strip() for tok in tokens]
            self.lower = np.asarray(lows, dtype=np.float64)
            self.upper = np.asarray(ups, dtype=np.float64)
            self._pos: list[int] | None = None
            self._idx: jnp.ndarray | None = None
        elif names is not None or indices is not None:
            m = len(names) if names is not None else len(indices)  # type: ignore[arg-type]
            if m == 0:
                raise ValueError(
                    "Bounds: give at least one 'name>=v', 'name<=v' or 'a<=name<=b'"
                )
            lb = (
                np.full(m, -np.inf, dtype=np.float64)
                if lower is None
                else np.broadcast_to(np.asarray(lower, dtype=np.float64), (m,)).copy()
            )
            ub = (
                np.full(m, np.inf, dtype=np.float64)
                if upper is None
                else np.broadcast_to(np.asarray(upper, dtype=np.float64), (m,)).copy()
            )
            if not _vn.validate_constraint_bounds(lb, ub):
                raise ValueError("Bounds: empty interval (lower > upper)")
            self.names = None if names is None else [str(n) for n in names]
            if self.names is not None and len(set(self.names)) != len(self.names):
                raise ValueError(f"Bounds: duplicate parameter names in {self.names}")
            self.lower = lb
            self.upper = ub
            if labels is not None:
                self.labels = [str(l) for l in labels]
            else:
                tag_names = self.names if self.names is not None else [f"x[{i}]" for i in indices]  # type: ignore[union-attr]
                auto_labels = []
                for nm, l_i, u_i in zip(tag_names, lb, ub):
                    if np.isfinite(l_i) and np.isfinite(u_i):
                        auto_labels.append(f"{l_i:g}<={nm}<={u_i:g}")
                    elif np.isfinite(l_i):
                        auto_labels.append(f"{nm}>={l_i:g}")
                    else:
                        auto_labels.append(f"{nm}<={u_i:g}")
                self.labels = auto_labels
            if indices is not None:
                self._pos = [int(i) for i in indices]
                self._idx = jnp.asarray(self._pos, dtype=jnp.int32)
            else:
                self._pos = None
                self._idx = None
        else:
            raise ValueError(
                "Bounds: give at least one 'name>=v', 'name<=v' or 'a<=name<=b'"
            )

    def set_layout(self, parms: Sequence[Any]) -> None:
        if self.names is not None:
            index = self.resolve_indices(parms, self.names, "Bounds")
            self._pos = [index[n] for n in self.names]
            self._idx = jnp.asarray(self._pos, dtype=jnp.int32)

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        if self._idx is None:
            raise RuntimeError("BoundsConstraint: call set_layout(parms) before values(x)")
        return jnp.take(x, self._idx)

    def parameter_indices(self) -> list[int] | None:
        return None if self._pos is None else list(self._pos)

    def eval_hessian(
        self,
        x: np.ndarray | jnp.ndarray,
        v: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> np.ndarray:
        n = int(np.asarray(x).reshape(-1).shape[0])
        return np.zeros((n, n), dtype=np.float64)


# Upstream alias
Bounds = BoundsConstraint


class LinearConstraint(Constraint):
    """Linear constraint ``lower <= A @ x + offset <= upper``.

    Can be constructed either from:
    - a matrix ``A`` of shape ``(m, n)`` (or ``(m, len(names))`` when ``names`` is given), or
    - a mapping ``coeffs: dict[str, float]`` (single row) or sequence of such dicts.
    """

    def __init__(
        self,
        A: np.ndarray | Sequence[Sequence[float]] | Mapping[str, float] | Sequence[Mapping[str, float]],
        lower: float | Sequence[float] | np.ndarray = -np.inf,
        upper: float | Sequence[float] | np.ndarray = np.inf,
        *,
        labels: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        offset: float | Sequence[float] | np.ndarray | None = None,
        indata: Any = None,
    ):
        super().__init__(indata)
        self._coeffs_list: list[dict[str, float]] | None = None
        self._col_names: list[str] | None = None
        self._A_sub: np.ndarray | None = None
        self._A_full: jnp.ndarray | None = None
        self._pos: list[int] | None = None

        if isinstance(A, Mapping):
            self._coeffs_list = [{str(k): float(v) for k, v in A.items()}]
            m = 1
        elif (
            isinstance(A, Sequence)
            and len(A) > 0
            and isinstance(A[0], Mapping)
        ):
            self._coeffs_list = [
                {str(k): float(v) for k, v in row.items()} for row in A  # type: ignore[union-attr]
            ]
            m = len(self._coeffs_list)
        else:
            A_arr = np.atleast_2d(np.asarray(A, dtype=np.float64))
            m = int(A_arr.shape[0])
            if names is not None:
                self._col_names = [str(nm) for nm in names]
                if len(self._col_names) != A_arr.shape[1]:
                    raise ValueError(
                        f"LinearConstraint: A has {A_arr.shape[1]} columns for "
                        f"{len(self._col_names)} names"
                    )
                self._A_sub = A_arr
            else:
                self._A_full = jnp.asarray(A_arr, dtype=jnp.float64)
                nz_cols = np.flatnonzero(np.any(A_arr != 0.0, axis=0))
                self._pos = [int(i) for i in nz_cols]

        lb = np.broadcast_to(np.asarray(lower, dtype=np.float64), (m,)).copy()
        ub = np.broadcast_to(np.asarray(upper, dtype=np.float64), (m,)).copy()
        if not np.all(lb <= ub):
            raise ValueError("LinearConstraint: empty interval (lower > upper)")
        self.lower = lb
        self.upper = ub
        self.offset = (
            np.zeros(m, dtype=np.float64)
            if offset is None
            else np.broadcast_to(np.asarray(offset, dtype=np.float64), (m,)).copy()
        )
        self._offset_jax = jnp.asarray(self.offset, dtype=jnp.float64)
        if labels is not None:
            self.labels = [str(l) for l in labels]
        else:
            self.labels = [f"linear_{i}" for i in range(m)]

    def set_layout(self, parms: Sequence[Any]) -> None:
        n = len(parms)
        if self._coeffs_list is not None:
            all_names = sorted({k for row in self._coeffs_list for k in row})
            idx_map = self.resolve_indices(parms, all_names, "LinearConstraint")
            A_full = np.zeros((len(self._coeffs_list), n), dtype=np.float64)
            for r, row in enumerate(self._coeffs_list):
                for name, coeff in row.items():
                    A_full[r, idx_map[name]] = coeff
            self._A_full = jnp.asarray(A_full, dtype=jnp.float64)
            self._pos = sorted(idx_map.values())
        elif self._col_names is not None and self._A_sub is not None:
            idx_map = self.resolve_indices(parms, self._col_names, "LinearConstraint")
            A_full = np.zeros((self._A_sub.shape[0], n), dtype=np.float64)
            for c, name in enumerate(self._col_names):
                A_full[:, idx_map[name]] = self._A_sub[:, c]
            self._A_full = jnp.asarray(A_full, dtype=jnp.float64)
            self._pos = sorted(idx_map.values())

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        if self._A_full is None:
            raise RuntimeError("LinearConstraint: call set_layout(parms) before values(x)")
        return _vk.linear_constraint_eval(self._A_full, x, self._offset_jax)

    def parameter_indices(self) -> list[int] | None:
        return None if self._pos is None else list(self._pos)

    def eval_hessian(
        self,
        x: np.ndarray | jnp.ndarray,
        v: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> np.ndarray:
        n = int(np.asarray(x).reshape(-1).shape[0])
        return np.zeros((n, n), dtype=np.float64)

    def eval_hvp(
        self,
        x: np.ndarray | jnp.ndarray,
        v: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> scipy.sparse.linalg.LinearOperator:
        n = int(np.asarray(x).reshape(-1).shape[0])
        zero = lambda p: np.zeros(n, dtype=np.float64)
        return scipy.sparse.linalg.LinearOperator(
            (n, n), matvec=zero, rmatvec=zero, dtype=np.float64
        )


class NonlinearConstraint(Constraint):
    """Twice-differentiable nonlinear constraint ``lower <= fn(x) <= upper``.

    Uses ``jax.jacrev`` for exact Jacobian and ``jax.hessian`` / ``jax.jvp(jax.grad)``
    for exact weighted constraint Hessian ``sum_i v_i H_{c_i}(x)``.

    If ``names`` is provided, ``fn`` receives the slice ``x[indices]`` (in the
    order of ``names``) after :meth:`set_layout` resolves them; otherwise ``fn``
    receives the full physical parameter vector ``x``.
    """

    def __init__(
        self,
        fn: Callable[[jnp.ndarray], jnp.ndarray],
        lower: float | Sequence[float] | np.ndarray = -np.inf,
        upper: float | Sequence[float] | np.ndarray = np.inf,
        *,
        labels: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        indices: Sequence[int] | None = None,
        indata: Any = None,
    ):
        super().__init__(indata)
        self.fn = fn
        self.names = None if names is None else [str(n) for n in names]
        self._pos: list[int] | None = (
            None if indices is None else [int(i) for i in indices]
        )
        self._idx: jnp.ndarray | None = (
            None if self._pos is None else jnp.asarray(self._pos, dtype=jnp.int32)
        )

        lb_arr = np.atleast_1d(np.asarray(lower, dtype=np.float64)).reshape(-1)
        ub_arr = np.atleast_1d(np.asarray(upper, dtype=np.float64)).reshape(-1)
        m = max(lb_arr.size, ub_arr.size, 0 if labels is None else len(labels))
        lb = np.broadcast_to(lb_arr, (m,)).copy()
        ub = np.broadcast_to(ub_arr, (m,)).copy()
        if not np.all(lb <= ub):
            raise ValueError("NonlinearConstraint: empty interval (lower > upper)")
        self.lower = lb
        self.upper = ub
        self.labels = (
            [f"nonlinear_{i}" for i in range(m)]
            if labels is None
            else [str(l) for l in labels]
        )

    def set_layout(self, parms: Sequence[Any]) -> None:
        if self.names is not None:
            idx_map = self.resolve_indices(parms, self.names, "NonlinearConstraint")
            self._pos = [idx_map[n] for n in self.names]
            self._idx = jnp.asarray(self._pos, dtype=jnp.int32)

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        if self.names is not None and self._idx is None:
            raise RuntimeError(
                "NonlinearConstraint: call set_layout(parms) before values(x)"
            )
        arg = x if self._idx is None else jnp.take(x, self._idx)
        out = jnp.asarray(self.fn(arg), dtype=jnp.float64)
        return jnp.atleast_1d(out).reshape(-1)

    def parameter_indices(self) -> list[int] | None:
        return None if self._pos is None else list(self._pos)


class CompositeConstraint(Constraint):
    """Concatenation of multiple :class:`Constraint` objects."""

    def __init__(self, constraints: Sequence[Constraint], *, indata: Any = None):
        super().__init__(indata)
        self.constraints: list[Constraint] = list(constraints)
        self._refresh_metadata()

    def _refresh_metadata(self) -> None:
        if not self.constraints:
            self.labels = []
            self.lower = np.zeros(0, dtype=np.float64)
            self.upper = np.zeros(0, dtype=np.float64)
            return
        self.labels = [lab for c in self.constraints for lab in c.labels]
        self.lower = np.concatenate(
            [np.asarray(c.lower, dtype=np.float64).reshape(-1) for c in self.constraints]
        )
        self.upper = np.concatenate(
            [np.asarray(c.upper, dtype=np.float64).reshape(-1) for c in self.constraints]
        )

    def set_layout(self, parms: Sequence[Any]) -> None:
        for c in self.constraints:
            c.set_layout(parms)
        self._refresh_metadata()

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        if not self.constraints:
            return jnp.zeros(0, dtype=jnp.float64)
        parts = [
            jnp.atleast_1d(jnp.asarray(c.values(x), dtype=jnp.float64)).reshape(-1)
            for c in self.constraints
        ]
        return jnp.concatenate(parts, axis=0)

    def parameter_indices(self) -> list[int] | None:
        if not self.constraints:
            return []
        collected: set[int] = set()
        for c in self.constraints:
            pidx = c.parameter_indices()
            if pidx is None:
                return None
            collected.update(int(i) for i in pidx)
        return sorted(collected)


# =============================================================================
# Warm-start slack recovery (1:1 with rabbit/constraints/warm_start.py)
# =============================================================================


def _tip_module():
    from scipy.optimize._trustregion_constr import tr_interior_point

    return tr_interior_point


def scipy_supports_slack_override() -> tuple[bool, str]:
    """``(ok, reason)``: whether :func:`consistent_slacks` can work on this SciPy."""
    try:
        tip = _tip_module()
        sub = tip.BarrierSubproblem
        names = list(inspect.signature(sub.__init__).parameters)
        src = inspect.getsource(tip.tr_interior_point)
    except Exception as e:
        return False, f"scipy trust-constr internals not found ({e})"
    for name in ("s0", "constr_ineq0"):
        if name not in names:
            return False, f"BarrierSubproblem.__init__ has no argument '{name}'"
    i_sub = src.find("BarrierSubproblem(")
    i_z = src.find("z = np.hstack((x0, s0))")
    if i_sub < 0 or i_z < 0 or i_z < i_sub:
        return False, "tr_interior_point no longer builds z from the s0 it passes on"
    return True, ""


@contextlib.contextmanager
def consistent_slacks(floor: float | np.ndarray):
    """Start feasible inequalities at their slack, keeping SciPy's start for violated ones."""
    ok, why = scipy_supports_slack_override()
    if not ok:
        raise RuntimeError(f"cannot set trust-constr's starting slacks: {why}")
    tip = _tip_module()
    orig = tip.BarrierSubproblem
    sig = inspect.signature(orig.__init__)

    class _ConsistentSlackSubproblem(orig):
        def __init__(self, *args, **kwargs):
            bound = sig.bind(self, *args, **kwargs)
            s0 = bound.arguments["s0"]
            c_ineq0 = np.asarray(bound.arguments["constr_ineq0"], dtype=np.float64)
            # Starting an infeasible row with vanishing slack can
            # suppress the motion into the interior at a crossing.
            s0[:] = np.where(c_ineq0 > 0., s0, np.maximum(-c_ineq0, floor))
            super().__init__(*args, **kwargs)

    tip.BarrierSubproblem = _ConsistentSlackSubproblem
    try:
        yield
    finally:
        tip.BarrierSubproblem = orig


def _near_multipliers(
    grad: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None,
    near_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares multipliers of the rows near a bound."""
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    J = np.atleast_2d(np.asarray(jac, dtype=np.float64))
    c = np.asarray(cval, dtype=np.float64).reshape(-1)
    lb = np.asarray(lower, dtype=np.float64).reshape(-1)
    ub = np.asarray(upper, dtype=np.float64).reshape(-1)
    F = _normalize_floating_indices(len(g), floating)
    empty = (
        np.zeros(0, dtype=int),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
    )
    if not len(c) or not len(F):
        return empty

    def near(b: np.ndarray) -> np.ndarray:
        fin = np.isfinite(b)
        scale = np.maximum(1.0, np.abs(np.where(fin, b, 0.0)))
        return fin & (np.abs(c - np.where(fin, b, 0.0)) <= near_tol * scale)

    near_lo, near_up = near(lb), near(ub)
    live = np.abs(J[:, F]).sum(axis=1) > 0
    rows = np.flatnonzero((near_lo ^ near_up) & live)  # equality rows: no sign
    if not len(rows):
        return empty
    mu = np.linalg.lstsq(J[np.ix_(rows, F)].T, g[F], rcond=None)[0]
    side = np.where(near_lo[rows], 1.0, -1.0)
    dist = np.where(side > 0, c[rows] - lb[rows], ub[rows] - c[rows])
    return rows, side, mu, dist


def centred_barrier(
    grad: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    near_tol: float = 1e-3,
) -> float:
    """Barrier parameter putting the start on the central path: ``max_i mu_i * s_i``."""
    rows, side, mu, dist = _near_multipliers(
        grad, cval, jac, lower, upper, floating, near_tol
    )
    comp = np.asarray(_vk.constraint_centred_barrier_terms(_vk_f64(side), _vk_f64(mu), _vk_f64(dist)), dtype=np.float64)
    if not len(comp) or not np.any(comp > 0):
        return WARM_INITIAL_BARRIER
    return float(np.clip(np.max(comp), *WARM_BARRIER_RANGE))


def release_direction(
    jac: np.ndarray,
    release: Sequence[int] | np.ndarray,
    release_side: Sequence[float] | np.ndarray,
    hold: Sequence[int] | np.ndarray,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
) -> np.ndarray | None:
    """Unit step moving ``release`` rows into the allowed region while holding ``hold``."""
    J = np.atleast_2d(np.asarray(jac, dtype=np.float64))
    n = J.shape[1]
    F = _normalize_floating_indices(n, floating)
    JF = J[:, F]
    d = np.zeros(len(F), dtype=np.float64)
    for i, sd in zip(release, release_side):
        norm = np.linalg.norm(JF[int(i)])
        if norm > 0:
            d += float(sd) * JF[int(i)] / norm
    hold_arr = np.asarray(hold, dtype=int)
    if len(hold_arr):
        A = JF[hold_arr]
        d -= A.T @ np.linalg.lstsq(A @ A.T, A @ d, rcond=None)[0]
    norm = np.linalg.norm(d)
    if not norm > 0:
        return None
    out = np.zeros(n, dtype=np.float64)
    out[F] = d / norm
    return out


def classify_near_rows(
    grad: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    near_tol: float = 1e-6,
    rel_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(rows, side, mu, distance, releasing)`` for rows near a bound."""
    rows, side, mu, dist = _near_multipliers(
        grad, cval, jac, lower, upper, floating, near_tol
    )
    if not len(rows):
        return rows, side, mu, dist, np.zeros(0, dtype=bool)
    tol = rel_tol * max(1.0, float(np.max(np.abs(mu))))
    return rows, side, mu, dist, side * mu < -tol


def releasing_rows(
    grad: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    labels: Sequence[str],
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    near_tol: float = 1e-6,
    rel_tol: float = 1e-6,
) -> list[tuple[str, float, float]]:
    """Rows near a bound whose multiplier has the releasing sign."""
    rows, side, mu, dist, bad = classify_near_rows(
        grad, cval, jac, lower, upper, floating, near_tol, rel_tol
    )
    return [
        (str(labels[int(i)]), float(m), float(d))
        for i, m, d in zip(rows[bad], mu[bad], dist[bad])
    ]


# =============================================================================
# SciPy adapter & solver (1:1 with rabbit/constraints/scipy_adapter.py)
# =============================================================================


def validate_minimizer_method(method: str, has_constraints: bool) -> None:
    """Reject non-constrained minimizers when hard constraints are present."""
    if has_constraints and method not in CONSTRAINED_METHODS:
        raise ValueError(
            f"--constraints needs a constrained minimizer "
            f"({', '.join(CONSTRAINED_METHODS)}); --minimizerMethod "
            f"{method} would silently ignore them."
        )


def _constraint_term_sizes(jac, point, comp, to_physical, rows=slice(None)):
    """Scale before cancellation in both fitter and physical coordinates."""
    sizes = np.abs(jac[rows]) @ np.abs(point)
    if to_physical is not None:
        # A zero fitted coordinate can represent a nonzero physical
        # value. Only flat starting rows and feasibility checks need
        # this scale, never the optimizer's iterative Jacobian calls.
        physical = to_physical(jnp.asarray(point, dtype=jnp.float64))
        if not np.array_equal(physical, point):
            direct = jax.jacrev(lambda x: comp.values(x)[rows])(physical)
            sizes = np.maximum(sizes, np.abs(np.asarray(direct)) @ np.abs(np.asarray(physical)))
    if not np.isfinite(sizes).all():
        raise ValueError("Non-finite constraint evaluation scale")
    return sizes


def _constraint_feasibility_tol(values, jac, point, floating, comp, to_physical):
    """Test in the original units, independently of solver normalization."""
    slope = np.max(np.abs(jac[:, floating]), axis=1, initial=0.)
    nearest = np.clip(values, comp.lower, comp.upper)
    size = np.maximum(np.abs(values), np.abs(nearest))
    size = np.maximum(size, _constraint_term_sizes(jac, point, comp, to_physical))
    tol = 1.e-8*slope + 1.e-12*size
    if not np.isfinite(tol).all():
        raise ValueError("Non-finite constraint feasibility tolerance")
    return tol


def _fixed_constraint_rows(constraint, floating):
    """Find constant rows from their physical parameter dependencies."""
    if not np.any(floating):
        return np.ones(len(constraint.lower), dtype=bool)
    if isinstance(constraint, CompositeConstraint) and constraint.constraints:
        return np.concatenate([_fixed_constraint_rows(c, floating) for c in constraint.constraints])
    if type(constraint) is LinearConstraint:
        return ~np.any(np.asarray(constraint._A_full)[:, floating] != 0., axis=1)
    if type(constraint) is BoundsConstraint:
        return ~floating[constraint.parameter_indices()]
    indices = getattr(constraint, "parameter_indices", lambda: None)()
    fixed = indices is not None and not np.any(floating[np.asarray(indices, dtype=int)])
    return np.full(len(constraint.lower), fixed, dtype=bool)


def build_nonlinear_constraints(
    val_jac: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    hvp: Callable[[np.ndarray, np.ndarray], scipy.sparse.linalg.LinearOperator],
    xstart: np.ndarray,
    lower: Sequence[float] | np.ndarray,
    upper: Sequence[float] | np.ndarray,
    labels: Sequence[str],
    to_physical: Callable[[np.ndarray], np.ndarray] | None = None,
    jac_to_internal: Callable[[np.ndarray], np.ndarray] | None = None,
    hessp_to_internal: Callable[[np.ndarray, Callable], np.ndarray] | None = None,
    hold_feasible: bool = True,
    fixed_rows: np.ndarray | None = None,
    fixed_scale: np.ndarray | None = None,
) -> tuple[list[scipy.optimize.NonlinearConstraint], dict[str, Any]]:
    """Build the SciPy constraints for ``lower <= c(x) <= upper``.

    Only rows known to be constant in all optimizer coordinates can be
    dropped. Pass their boolean mask as ``fixed_rows`` when available.
    ``fixed_scale`` gives the size of the terms in those rows before
    cancellation, expressed in the same units as the bounds.
    """
    if to_physical is None:

        def to_physical(v):
            return v

    if jac_to_internal is None:

        def jac_to_internal(j):
            return j

    lb_all = np.reshape(np.asarray(lower, dtype=np.float64), [-1])
    ub_all = np.reshape(np.asarray(upper, dtype=np.float64), [-1])
    labels_all = [str(lab) for lab in labels]

    c_all, j_all = val_jac(np.asarray(xstart, dtype=np.float64))
    c_all = np.asarray(c_all, dtype=np.float64).reshape(-1)
    j_all = np.atleast_2d(np.asarray(j_all, dtype=np.float64))
    if not (c_all.shape == lb_all.shape == ub_all.shape and len(labels_all) == len(lb_all)):
        raise ValueError(
            f"constraints returned {c_all.shape} values for {lb_all.shape} lower "
            f"bounds, {ub_all.shape} upper bounds and {len(labels_all)} labels"
        )
    m = len(lb_all)
    # A zero derivative at one point does not prove a row is constant.
    # For example x**2 <= 1 still bounds motion away from x = 0.
    live = np.ones(m, dtype=bool)
    if fixed_rows is not None:
        fixed = np.asarray(fixed_rows, dtype=bool)
        if fixed.shape != (m,) or np.any(j_all[fixed] != 0.):
            raise ValueError("Inconsistent fixed constraint rows")
        live = ~fixed
    if not live.all():
        # An unrelated, distant endpoint cannot set the tolerance of a
        # violated bound. Compare in the units of the nearer endpoint.
        nearest = np.clip(c_all, lb_all, ub_all)
        size = np.maximum(np.abs(c_all), np.abs(nearest))
        if fixed_scale is not None:
            if fixed_scale.shape != size.shape or not np.all(np.isfinite(fixed_scale) & (fixed_scale >= 0.)):
                raise ValueError("Invalid fixed constraint scales")
            size = np.maximum(size, fixed_scale)
        tol = 1.e-12 * size
        dead_bad = int(np.sum((~live) & (np.abs(c_all - nearest) > tol)))
        if dead_bad:
            raise ValueError(
                f"{dead_bad} constraint(s) depending only on frozen parameters "
                "are VIOLATED at the start; the fit cannot satisfy them."
            )
        logger.info(
            f"[minimize] {int((~live).sum())} constraint(s) depend only on frozen "
            "parameters and are satisfied; dropped"
        )
    info: dict[str, Any] = {"live": live}
    if not live.any():
        return [], info

    lb, ub, c0 = lb_all[live], ub_all[live], c_all[live]
    live_labels = [lab for lab, keep in zip(labels_all, live) if keep]

    finite_abs = np.maximum(
        np.abs(np.where(np.isfinite(lb), lb, 0.0)),
        np.abs(np.where(np.isfinite(ub), ub, 0.0)),
    )
    atol = 64.0 * np.finfo(np.float64).eps * np.maximum(1.0, finite_abs)
    viol = _constraint_violation(c0, lb, ub)
    if not hold_feasible:
        keep = np.zeros(len(lb), dtype=bool)
    elif np.any(viol > atol):
        keep = np.zeros(len(lb), dtype=bool)
        logger.warning(
            f"[minimize] starting point violates {int(np.sum(viol > atol))}/"
            f"{len(lb)} constraint(s) (worst by {float(np.max(viol)):.3g}); "
            "keep_feasible=False so the minimizer can walk INTO the allowed region."
        )
    else:
        on_bound = (np.abs(c0 - lb) <= atol) | (np.abs(ub - c0) <= atol)
        keep = ~on_bound
    info.update(lower=lb, upper=ub, labels=live_labels, keep_feasible=keep, start_values=c0)

    cache: dict[str, Any] = {"key": None, "val": None, "jac": None}

    def cached(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(to_physical(y), dtype=np.float64)
        key = x.tobytes()
        if cache["key"] != key:
            c, j = val_jac(x)
            cache.update(key=key, val=c[live], jac=j[live])
        return cache["val"], cache["jac"]

    def hess(y: np.ndarray, v: np.ndarray) -> scipy.sparse.linalg.LinearOperator:
        vfull = np.zeros(m, dtype=np.float64)
        vfull[live] = np.asarray(v, dtype=np.float64)
        op = hvp(np.asarray(to_physical(y), dtype=np.float64), vfull)
        if hessp_to_internal is None:
            return op

        def matvec(p: np.ndarray) -> np.ndarray:
            return hessp_to_internal(np.ravel(p), op.matvec)

        return scipy.sparse.linalg.LinearOperator(
            op.shape, matvec=matvec, rmatvec=matvec, dtype=np.float64
        )

    return [
        scipy.optimize.NonlinearConstraint(
            fun=lambda y: cached(y)[0],
            lb=lb,
            ub=ub,
            jac=lambda y: jac_to_internal(cached(y)[1]),
            hess=hess,
            keep_feasible=keep,
        )
    ], info


# =============================================================================
# Post-fit KKT algebra (1:1 with rabbit/constraints/postfit.py)
# =============================================================================


def _chol_inv(M: np.ndarray) -> np.ndarray | None:
    """Inverse of a symmetric matrix via Cholesky; None if not positive definite."""
    M = np.asarray(M, dtype=np.float64)
    if M.shape == (0, 0):
        return np.zeros((0, 0), dtype=np.float64)
    try:
        L = np.linalg.cholesky(0.5 * (M + M.T))
    except np.linalg.LinAlgError:
        return None
    Li = np.linalg.inv(L)
    return Li.T @ Li


_FACE_DTYPE = np.longdouble
# Use the same change of basis for the tangent space and normal forces.
_FACE_REFINEMENT_RATIO = np.cbrt(np.finfo(float).eps)


def _leading_face_product(weights, faces):
    """Accurately sum exact leading products over independent columns.

    Use TwoSum for the running total and its correction. If adding
    corrections loses a bit, defer just that column to math.fsum. Work
    one row at a time so the extra arrays have parameter length only.
    """
    from math import fsum

    def add(a, b):
        total = a + b
        part = total - a
        return total, (a - (total - part)) + (b - part)

    rows = np.empty((len(weights), faces.shape[1]), dtype=_FACE_DTYPE)
    for i, row in enumerate(weights):
        total = row[0] * faces[0]
        correction = np.zeros_like(total)
        fallback = np.zeros_like(total, dtype=bool)
        for factor, face in zip(row[1:], faces[1:], strict=True):
            total, low = add(total, factor * face)
            correction, lost = add(correction, low)
            fallback |= lost != 0.
        rows[i] = total + correction
        for j in np.flatnonzero(fallback):
            rows[i, j] = fsum(row * faces[:, j])
    return rows


def _face_product(weights, faces, offset=None):
    """Evaluate offset + weights @ faces for nearly parallel constraints.

    A small singular value amplifies roundoff in the row combinations.
    Split the operands into leading 24-bit significands and remainders.
    The leading products fit in a double, so the larger terms can cancel
    before adding the correction. Accumulate both parts in extended
    precision where available.
    """
    def high(x):
        frac, power = np.frexp(x)
        return np.ldexp(np.trunc(frac * 2.**24), power - 24)

    w, a = high(weights), high(faces)
    if (offset is None and len(a) > 2) or (
            offset is not None and np.finfo(_FACE_DTYPE).eps == np.finfo(float).eps):
        from math import fsum
        # The leading products can lose a small term before the other
        # terms cancel. Even extended precision can miss it if the
        # rotation has very different weights along different normals.
        if offset is None and a.shape[1] >= 128:
            rows = _leading_face_product(w, a)
        elif offset is None:
            rows = np.array([[fsum(row * col) for col in a.T] for row in w], dtype=_FACE_DTYPE)
        else:
            rows = np.array([fsum([g, *(row * a)]) for g, row in zip(offset, w, strict=True)])
    else:
        rows = np.matmul(w, a, dtype=_FACE_DTYPE)
        if offset is not None:
            rows += offset
    rows += (np.matmul(weights - w, faces, dtype=_FACE_DTYPE)
             + np.matmul(w, faces - a, dtype=_FACE_DTYPE))
    return np.asarray(rows, dtype=float)


def _normal_residual(gradient, normals, multipliers):
    if np.finfo(_FACE_DTYPE).eps == np.finfo(float).eps:
        return _face_product(normals, -multipliers, gradient)
    force = np.matmul(normals, multipliers, dtype=_FACE_DTYPE)
    return np.asarray(gradient - force, dtype=float)


def _face_units(rows: np.ndarray, rank: int | None = None) -> np.ndarray | None:
    """Recover independent normals hidden by different constraint units.

    Return the binary exponents to remove, or None to keep the original
    units. A redundant equation must not prevent recovering another
    independent direction.
    """
    m, n = rows.shape
    if m < 2 or n == 0 or rank == min(m, n):
        return None
    sizes = np.max(np.abs(rows), axis=1)
    exponents = np.frexp(sizes)[1]
    if np.ptp(exponents) == 0:
        return None
    if rank is None:
        rank = np.linalg.matrix_rank(rows)
    if rank == min(m, n):
        return None
    scaled = np.ldexp(rows, -exponents[:, None])
    if np.linalg.matrix_rank(scaled) <= rank:
        return None
    return exponents


def face_tangent_basis(A: np.ndarray) -> np.ndarray:
    """Orthonormal basis ``Z [n, k]`` of the directions along the faces, ``A d = 0``.

    A coordinate pinned by a row with a single non-zero entry gets an EXACTLY
    zero row in ``Z`` so a parameter held on a bound has exactly zero variance
    and covariance, just as a frozen one does.
    """
    A = np.atleast_2d(np.asarray(A, dtype=np.float64))
    m, n = A.shape
    free = np.ones(n, dtype=bool)
    rows = np.ones(m, dtype=bool)
    changed = True
    while changed:
        changed = False
        for i in np.flatnonzero(rows):
            support = np.flatnonzero((A[i] != 0) & free)
            if len(support) <= 1:
                rows[i] = False
                if len(support) == 1:
                    free[support[0]] = False
                    changed = True
    idx = np.flatnonzero(free)
    if rows.any():
        faces = A[np.ix_(rows, idx)]
        left, sv, vh = scipy.linalg.svd(faces)
        rank = int(np.sum(sv > np.finfo(float).eps * max(faces.shape) * sv[0]))
        units = _face_units(faces, rank)
        if units is not None:
            faces = np.ldexp(faces, -units[:, None])
            left, sv, vh = scipy.linalg.svd(faces)
            rank = int(np.sum(sv > np.finfo(float).eps * max(faces.shape) * sv[0]))
        Zf = vh[rank:].T
        if rank > 1 and sv[rank - 1] < _FACE_REFINEMENT_RATIO * sv[0]:
            # Form well scaled linear combinations of the original rows
            # with extended accumulation before computing the null space.
            basis = _face_product(left[:, :rank].T, faces) / sv[:rank, None]
            Zf = scipy.linalg.null_space(basis)
    else:
        Zf = np.eye(len(idx), dtype=np.float64)
    Z = np.zeros((n, Zf.shape[1]), dtype=np.float64)
    Z[idx] = Zf
    return Z


def face_held_inverse(
    W: np.ndarray,
    A: np.ndarray,
    idx: Sequence[int] | np.ndarray,
    n: int | None = None,
) -> np.ndarray:
    """``Z (Z^T W Z)^-1 Z^T`` on coordinates ``idx``, embedded in ``[n, n]``."""
    W = np.asarray(W, dtype=np.float64)
    n = W.shape[0] if n is None else int(n)
    idx_arr = np.asarray(idx, dtype=int)
    A_arr = np.atleast_2d(np.asarray(A, dtype=np.float64))
    if A_arr.size == 0:
        A_sub = np.zeros((0, len(idx_arr)), dtype=np.float64)
    else:
        A_sub = A_arr[:, idx_arr]
    Z = face_tangent_basis(A_sub)
    T = _chol_inv(Z.T @ W[np.ix_(idx_arr, idx_arr)] @ Z)
    if T is None:
        raise ValueError(
            "face_held_inverse: the Hessian of the Lagrangian is not positive "
            "definite along the held faces on this block."
        )
    out = np.zeros((n, n), dtype=np.float64)
    CI = Z @ T @ Z.T
    out[np.ix_(idx_arr, idx_arr)] = 0.5 * (CI + CI.T)
    return out


def held_directions_in_group(
    A: np.ndarray,
    floating: Sequence[int] | np.ndarray,
    group: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Basis ``[len(group), r]`` of the held directions that lie inside ``group``."""
    A = np.atleast_2d(np.asarray(A, dtype=np.float64))
    group_arr = np.asarray(group, dtype=int)
    if A.shape[0] == 0 or len(group_arr) == 0:
        return np.zeros((len(group_arr), 0), dtype=np.float64)
    others = np.setdiff1d(np.asarray(floating, dtype=int), group_arr)
    # The row span is unchanged by choice of units. Equilibrate for
    # both projections, even when raw units would give the same rank.
    rows = A[:, np.union1d(others, group_arr)]
    units = _constraint_units(rows)
    if len(others):
        # Only the right singular vectors are needed. A full SVD of a
        # tall complement would allocate a square matrix of parameters.
        block = (A[:, others] / units[:, None]).T
        _, sv, vh = scipy.linalg.svd(block, full_matrices=len(others) < len(A))
        cutoff = np.finfo(float).eps * max(block.shape) * sv[0]
        Nw = vh[np.count_nonzero(sv > cutoff):].T
    else:
        Nw = np.eye(len(A), dtype=np.float64)
    if Nw.shape[1] == 0:
        return np.zeros((len(group_arr), 0), dtype=np.float64)
    U = (A[:, group_arr] / units[:, None]).T @ Nw
    if not np.any(U):
        return np.zeros((len(group_arr), 0), dtype=np.float64)
    if len(A) == 1:
        return scipy.linalg.orth(U)
    # A combination annihilating all columns belongs to the complement
    # null space but contributes no held direction. Use the rank difference
    # so roundoff in U cannot promote a duplicate to an independent bound.
    rank = np.linalg.matrix_rank(rows / units[:, None])
    dimension = rank - (len(A) - Nw.shape[1])
    if dimension <= 0:
        return np.zeros((len(group_arr), 0), dtype=np.float64)
    return scipy.linalg.svd(U, full_matrices=False)[0][:, :dimension]


def face_held_group_impact(
    cov: np.ndarray,
    v: np.ndarray,
    group: Sequence[int] | np.ndarray,
    A: np.ndarray,
    floating: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Grouped conditional-uncertainty impact with active faces held."""
    C = np.asarray(cov, dtype=np.float64)
    v_arr = np.atleast_2d(np.asarray(v, dtype=np.float64))
    group_arr = np.asarray(group, dtype=int)
    vg = v_arr[:, group_arr]
    Cgg = C[np.ix_(group_arr, group_arr)]
    U = held_directions_in_group(A, floating, group_arr)
    if U.shape[1]:
        Q = scipy.linalg.null_space(U.T)
        vg = vg @ Q
        Cgg = Q.T @ Cgg @ Q
    if Cgg.shape[0] == 0:
        return np.zeros(v_arr.shape[0], dtype=np.float64)
    sol = np.linalg.solve(Cgg, vg.T).T
    return np.asarray(_vk.group_impact_from_solve(_vk_f64(vg), _vk_f64(sol)), dtype=np.float64)


def _constraint_units(jac):
    """Power-of-two row units from the largest floating derivative."""
    size = np.max(np.abs(jac), axis=1, initial=0.)
    if not np.isfinite(size).all():
        raise ValueError("Non-finite constraint Jacobian")
    _, exponents = np.frexp(size)
    return np.ldexp(np.ones_like(size), np.where(size > 0., exponents - 1, 0))


def _solver_row_units(values, jac, lower, upper, point, evaluate):
    """Use derivative units unless a linear step misses the bound."""
    units = _constraint_units(jac)
    nearest = np.clip(values, lower, upper)
    size = np.maximum(np.abs(values), np.abs(nearest))
    outside = (values != nearest) & (size < units) & np.any(jac != 0., axis=1)
    for i in np.flatnonzero(outside):
        # Test whether the linear estimate actually reaches the bound.
        # Normalize first to avoid squaring a derivative in input units.
        row = jac[i] / units[i]
        distance = nearest[i]/units[i] - values[i]/units[i]
        trial = point + row * (distance / (row @ row))
        predicted = float(np.asarray(evaluate(trial))[i])
        if np.isfinite(predicted):
            with np.errstate(over="ignore"):
                residual = abs((predicted - nearest[i]) / units[i])
            roundoff = (1.e-12 * np.abs(row)) @ np.abs(point)
            if residual <= max(.1 * abs(distance), roundoff):
                continue
        # For example, near the domain boundary of -log(x), the
        # current derivative understates the distance to feasibility.
        units[i] = max(_constraint_units(size[i:i+1, None])[0], units[i]/2.**16)
    return units


def _active_tolerances(jac, released):
    """Use a fraction of the local unconstrained width for each bound."""
    units = _constraint_units(jac)
    rows = jac / units[:, None]
    widths = np.linalg.norm(rows, axis=1)
    if released is not None:
        var = np.einsum("ij,ij->i", rows @ released, rows)
        widths = np.sqrt(np.where(var > 0., var, widths**2))
    return units * (1.e-5 * widths)


def _dependent_multipliers(rows, units, rank, score, decomposition):
    """Minimum-norm multipliers in the original units of dependent rows.

    In an orthonormal basis Q of the scaled row space we need to solve
    (D rows Q).T mu = Q.T score, where D restores the input units. Find
    Q one direction at a time and normalize each equation by its pivot
    magnitude. This changes neither the feasible set nor the norm of mu.
    """
    m, n = rows.shape
    # Stay in the rank already established by the scaled SVD. In the
    # ambient space roundoff from two nearly parallel rows could otherwise
    # promote their linear combination to a spurious pivot.
    left, sv, right = decomposition
    if rank < n:
        span = right[:rank].T
        if sv[rank-1] < _FACE_REFINEMENT_RATIO * sv[0]:
            basis = _face_product(left[:, :rank].T, rows) / sv[:rank, None]
            span = scipy.linalg.qr(basis.T, mode="economic")[0]

    # Several rows below the usual cutoff can jointly resolve a direction.
    # Limit the absolute cutoff using the last retained singular value.
    # At each step keep at least the best resolved remaining row.
    tol = min(np.finfo(float).eps * max(m, n) * sv[0], .5*sv[rank-1]/np.sqrt(m))
    # Eliminating a row with a small residual amplifies input errors
    # when a later row needs a large multiple of it. Track the magnitude
    # of the row operations so that roundoff cannot become a pivot.
    growth = np.ones(m)
    available = np.ones(m, dtype=bool)
    pivots = []
    block = np.zeros((m, rank))
    rhs = np.empty(rank)
    residual = rows.copy()
    for j in range(rank):
        # Size candidates only in the retained space. A discarded
        # direction can dominate a residual in the original units.
        projected = residual @ span if rank < n else residual
        norms = np.linalg.norm(projected, axis=1)
        quality = np.where(available, norms / growth, 0.)
        live = quality > min(tol, .5 * quality.max())
        candidates = np.flatnonzero(live)
        if not len(candidates):
            raise ValueError("Could not resolve constraint rank across different units")
        # Pivot on the original row length times its remaining fraction.
        # Compare binary exponents before mantissas to avoid overflow.
        frac, power = np.frexp(norms)
        power += units
        i = candidates[np.lexsort((frac[candidates], power[candidates]))[-1]]
        pivots.append(i)
        pivot = residual[i].copy()
        # Project the pivot, leaving the input rows in their original
        # coordinates for accurate subtraction of nearly equal normals.
        direction = span @ projected[i] if rank < n else pivot
        length = np.linalg.norm(direction)
        if not np.isfinite(length) or length == 0.:
            raise ValueError("Could not project a constraint into the retained row space")
        direction = direction / length
        diagonal = pivot @ direction
        ratio = (residual @ direction) / diagonal
        # Subtract a common copy of the pivot before projecting. This
        # preserves small separations of nearly equal or opposite rows.
        common = np.where(np.abs(ratio) > .5, np.sign(ratio), 0.)
        residual -= common[:, None] * pivot
        remaining = residual @ direction
        residual -= remaining[:, None] * direction
        correction = residual @ direction
        residual -= correction[:, None] * direction
        coeff = common * diagonal + remaining + correction
        # Express this equation in units of the strongest remaining
        # normal, keeping the unknown multipliers in their original units.
        block[live, j] = np.ldexp(coeff[live] / frac[i], units[live] - power[i])
        rhs[j] = np.ldexp((score @ direction) / frac[i], -power[i])
        growth += np.abs(coeff) * (growth[i] / norms[i])
        available[i] = False

    # Solve block.T @ mu = rhs by thin QR, without normal equations.
    # Keep the pivots first so tiny coefficients remain below the diagonal.
    order = np.r_[pivots, np.flatnonzero(available)]
    q, r = scipy.linalg.qr(block[order], mode="economic")
    result = np.empty(m)
    result[order] = q @ scipy.linalg.solve_triangular(r.T, rhs, lower=True)
    return result


def active_faces(
    grad: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    floating: np.ndarray | Sequence[int] | Sequence[bool],
    active_tol: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify active rows at a point, their multipliers ``mu``, and sides."""
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    J = np.atleast_2d(np.asarray(jac, dtype=np.float64))
    c = np.asarray(cval, dtype=np.float64).reshape(-1)
    lb = np.asarray(lower, dtype=np.float64).reshape(-1)
    ub = np.asarray(upper, dtype=np.float64).reshape(-1)
    F = _normalize_floating_indices(len(g), floating)
    if len(c) == 0 or len(F) == 0:
        return (
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=np.float64),
            np.zeros(len(c), dtype=int),
        )
    live = np.abs(J[:, F]).sum(axis=1) > 0
    near_lo = np.isfinite(lb) & (np.abs(c - lb) <= active_tol)
    near_up = np.isfinite(ub) & (np.abs(c - ub) <= active_tol)
    side = np.where(near_lo & near_up, 0, np.where(near_lo, 1, -1))
    active = np.flatnonzero((near_lo | near_up) & live)
    mu = np.zeros(0, dtype=np.float64)
    while len(active):
        normals = J[np.ix_(active, F)].T
        mu, _, rank, sv = np.linalg.lstsq(normals, g[F], rcond=None)
        units = _face_units(normals.T, rank)
        if units is not None:
            normals = np.ldexp(normals, -units)
            # Use the same row SVD and rank rule as the tangent basis.
            # A least-squares solve on the transpose can classify a
            # singular value on the other side of the cutoff.
            decomposition = scipy.linalg.svd(normals.T, full_matrices=False)
            left, sv, right = decomposition
            rank = int(np.sum(sv > np.finfo(float).eps * max(normals.shape) * sv[0]))
            if rank == len(active):
                mu = left @ ((right @ g[F]) / sv)
        if rank == len(active) and sv[-1] < _FACE_REFINEMENT_RATIO * sv[0]:
            # The gradient may have a component along the faces. Solving
            # again in the original ill-conditioned basis can turn a small
            # part of that component into a large spurious multiplier.
            # Change coordinates in the full-rank normal space, and reuse
            # the resulting thin QR to refine the solution once.
            if units is None:
                _, _, rotation = scipy.linalg.svd(normals, full_matrices=False)
            else:
                rotation = left.T
            basis = _face_product(rotation, normals.T) / sv[:, None]
            Q, R = scipy.linalg.qr(basis.T, mode="economic")

            def solve(rhs):
                coords = scipy.linalg.solve_triangular(R, Q.T @ rhs)
                return rotation.T @ (coords / sv)

            mu = solve(g[F])
            residual = _face_product(normals, -mu, g[F])
            mu += solve(residual)
        if units is not None:
            # Convert the KKT multipliers back before computing the
            # Lagrangian Hessian or reporting them.
            if rank == len(active):
                mu = np.ldexp(mu, -units)
            else:
                mu = _dependent_multipliers(normals.T, units, rank, g[F], decomposition)
        wrong = ((side[active] == 1) & (mu < 0)) | ((side[active] == -1) & (mu > 0))
        if not wrong.any():
            if (units is not None and np.any(side[active] == 0)
                    and sv[rank-1] <= np.sqrt(np.finfo(float).eps)*sv[0]):
                logger.warning(
                    "The rank of nearly dependent equality constraints changed after "
                    "unit scaling. Check input precision and remove redundant equations "
                    "before using the covariance.")
            break
        active = active[~wrong]
    if not len(active):
        mu = np.zeros(0, dtype=np.float64)
    return active, mu, side


def face_held_covariance(
    grad: np.ndarray,
    hess: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    *args: Any,
    constraint_hessian: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
    lb: Sequence[float] | np.ndarray | None = None,
    ub: Sequence[float] | np.ndarray | None = None,
    lower: Sequence[float] | np.ndarray | None = None,
    upper: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    cov_base: np.ndarray | None = None,
    active_tol: float | None = 1e-6,
) -> dict[str, Any]:
    """Face-held and released covariance, EDMs, and active-face KKT summary.

    Supports both calling conventions cleanly:
    1. ``face_held_covariance(grad, hess, cval, jac, constraint_hessian, lb, ub, labels, floating_mask=None, active_tol=1e-6)``
    2. Upstream ``face_held_covariance(grad, hess, cval, jac, lower, upper, labels, constraint_hessian, floating=None, cov_base=None, active_tol=1e-5)``
    and keyword arguments with either ``lb``/``ub`` or ``lower``/``upper``, and
    ``floating_mask`` or ``floating``. Pass ``active_tol=None`` to use the
    solver's width-dependent tolerance instead of the absolute API default.
    """
    # Resolve positional arguments cleanly across both signatures
    if args:
        first = args[0]
        is_ch_first = callable(first) or (
            isinstance(first, np.ndarray) and first.ndim == 2
        )
        if is_ch_first:
            # Signature (1): (constraint_hessian, lb, ub, labels[, floating_mask[, active_tol]])
            if constraint_hessian is None:
                constraint_hessian = args[0]
            if len(args) > 1 and lb is None and lower is None:
                lb = args[1]
            if len(args) > 2 and ub is None and upper is None:
                ub = args[2]
            if len(args) > 3 and labels is None:
                labels = args[3]
            if len(args) > 4 and floating_mask is None and floating is None:
                floating_mask = args[4]
            if len(args) > 5:
                active_tol = None if args[5] is None else float(args[5])
        else:
            # Signature (2) upstream: (lower, upper, labels, constraint_hessian[, floating[, cov_base[, active_tol]]])
            if lb is None and lower is None:
                lower = args[0]
            if len(args) > 1 and ub is None and upper is None:
                upper = args[1]
            if len(args) > 2 and labels is None:
                labels = args[2]
            if len(args) > 3 and constraint_hessian is None:
                constraint_hessian = args[3]
            if len(args) > 4 and floating is None and floating_mask is None:
                floating = args[4]
            if len(args) > 5 and cov_base is None:
                cov_base = args[5]
            if len(args) > 6:
                active_tol = None if args[6] is None else float(args[6])

    if active_tol is not None and not (np.isfinite(active_tol) and active_tol >= 0.):
        raise ValueError("active_tol must be finite and nonnegative")
    lo_val = lb if lb is not None else lower
    up_val = ub if ub is not None else upper
    fl_val = floating_mask if floating_mask is not None else floating

    if lo_val is None or up_val is None:
        raise TypeError("face_held_covariance requires lower/lb and upper/ub bounds")

    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    H = np.asarray(hess, dtype=np.float64)
    n = g.shape[0]
    c = np.asarray(cval, dtype=np.float64).reshape(-1)
    m = c.shape[0]
    J = (
        np.zeros((0, n), dtype=np.float64)
        if m == 0
        else np.asarray(jac, dtype=np.float64).reshape(m, n)
    )
    lo = np.asarray(lo_val, dtype=np.float64).reshape(-1)
    up = np.asarray(up_val, dtype=np.float64).reshape(-1)
    lab_list = (
        [f"c{i}" for i in range(m)] if labels is None else [str(lab) for lab in labels]
    )

    F = _normalize_floating_indices(n, fl_val)
    base = np.zeros((n, n), dtype=np.float64) if cov_base is None else np.asarray(cov_base, dtype=np.float64)

    def embed(CF: np.ndarray) -> np.ndarray:
        C = np.array(base, dtype=np.float64, copy=True)
        C[np.ix_(F, F)] = CF
        return C

    gF = g[F]
    Hi = _chol_inv(H[np.ix_(F, F)])
    tolerance = _active_tolerances(J[:, F], Hi) if active_tol is None else active_tol
    active, mu, side = active_faces(g, c, J, lo, up, F, tolerance)
    out: dict[str, Any] = {
        "cov_released": None if Hi is None else embed(Hi),
        "edm_released": None if Hi is None else _edm_quad(gF, Hi),
    }

    if not len(active):
        if Hi is None:
            raise ValueError(
                "face_held_covariance: no constraint is active and the loss "
                "Hessian is not positive definite on the floating parameters: "
                "this is not a minimum."
            )
        out.update(
            cov_held=out["cov_released"],
            edm_tangent=out["edm_released"],
            hess_lagrangian=H,
            jacobian_active=np.zeros((0, n), dtype=np.float64),
            hess_constraints=None,
            active=[],
            release_dnll_joint=0.0,
        )
        return out

    vfull = np.zeros(m, dtype=np.float64)
    vfull[active] = mu
    if constraint_hessian is None:
        Hc = np.zeros((n, n), dtype=np.float64)
    elif callable(constraint_hessian):
        Hc = np.asarray(constraint_hessian(vfull), dtype=np.float64).reshape(n, n)
    else:
        Hc = np.asarray(constraint_hessian, dtype=np.float64).reshape(n, n)

    W = H - Hc
    WF = W[np.ix_(F, F)]
    A = J[np.ix_(active, F)]

    Z = face_tangent_basis(A)
    T = _chol_inv(Z.T @ WF @ Z)
    if T is None:
        raise ValueError(
            "face_held_covariance: the Hessian of the Lagrangian is not positive "
            "definite along the active faces, so this is not a constrained "
            "minimum (or a direction along a face is flat)."
        )
    Chel = Z @ T @ Z.T
    Chel = 0.5 * (Chel + Chel.T)
    # At a constrained minimum the normal force can dwarf the tangent
    # score. Subtract the fitted normal force before projecting so the
    # roundoff in Z.T @ A.T is not amplified by the multipliers.
    r = Z.T @ _normal_residual(gF, A.T, mu)
    edm_tangent = _edm_quad(r, T)

    # Bordered Schur update for per-face release_dnll
    gains: list[float] = []
    for k in range(len(active)):
        a = A[k].copy()
        others = np.delete(A, k, axis=0)
        score = gF
        if len(others):
            # Keep the same SVD rank as orth(others.T), and use the
            # right singular vectors to subtract large normal forces
            # in the original coordinates before projecting the score.
            Q, sv, Vh = scipy.linalg.svd(others.T, full_matrices=False)
            rank = int(np.sum(sv > np.finfo(float).eps * max(others.shape) * sv[0]))
            units = _face_units(others, rank)
            if units is not None:
                others = np.ldexp(others, -units[:, None])
                Q, sv, Vh = scipy.linalg.svd(others.T, full_matrices=False)
                rank = int(np.sum(sv > np.finfo(float).eps * max(others.shape) * sv[0]))
            # A redundant row frees no direction. Projection alone may
            # leave a small residual and give an unbounded Schur gain.
            if rank >= len(F) - Z.shape[1]:
                gains.append(0.)
                continue
            Q = Q[:, :rank]
            a -= Q @ (Q.T @ a)
            a -= Q @ (Q.T @ a)
            coeff = Vh[:rank].T @ ((Q.T @ gF) / sv[:rank])
            score = _normal_residual(gF, others.T, coeff)
        anorm = np.linalg.norm(a)
        if anorm <= np.finfo(float).eps * max(A.shape) * np.linalg.norm(A[k]):
            gains.append(0.0)
            continue
        z = a / anorm
        u = Z.T @ (WF @ z)
        s = float(_vk.schur_face_release_curvature(_vk_f64(z), _vk_f64(WF), _vk_f64(u), _vk_f64(T)))
        q = float(z @ score - u @ T @ r)
        gains.append(float(_vk.quad_ratio_half(_vk_f64(q), _vk_f64(s))) if s > 0 else np.inf)

    Wi = _chol_inv(WF)
    gain_joint = np.inf if Wi is None else _edm_quad(gF, Wi) - edm_tangent

    bound = np.where(side[active] == -1, up[active], lo[active])
    out.update(
        cov_held=embed(Chel),
        edm_tangent=edm_tangent,
        hess_lagrangian=W,
        jacobian_active=J[active],
        hess_constraints=Hc,
        active=[
            {
                "label": lab_list[int(i)],
                "value": float(c[int(i)]),
                "bound": float(b),
                "distance": float(c[int(i)] - b),
                "multiplier": float(m_val),
                "release_dnll": float(gn),
                "weakly_binding": bool(gn < WEAKLY_BINDING_DNLL),
            }
            for i, b, m_val, gn in zip(active, bound, mu, gains)
        ],
        release_dnll_joint=float(gain_joint),
    )
    return out


# =============================================================================
# Face-held impacts (traditional, grouped, global)
# =============================================================================


def face_held_impacts(
    hess: np.ndarray,
    cov_held: np.ndarray,
    jacobian_active: np.ndarray | None = None,
    hess_constraints: np.ndarray | None = None,
    *,
    hess_no_bbb: np.ndarray | None = None,
    npoi: int = 1,
    npou: int = 0,
    nsystnoconstraint: int = 0,
    noiidxs: Sequence[int] = (),
    systgroupidxs: Sequence[Sequence[int]] = (),
    param_groupidxs: Sequence[Sequence[int]] | None = None,
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    cw: np.ndarray | None = None,
    var_beta0: np.ndarray | None = None,
    mcstat_extra_var: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Traditional, grouped, and global impacts with active constraint faces held.

    Matches upstream ``Fitter._face_held_impacts_parms`` and
    ``Fitter.global_impacts_parms`` (tested in ``test_face_held_impacts.py``):
    - Every covariance entering traditional impacts is face-held (full ``cov_held``,
      stat block ``Z (Z^T W_stat Z)^-1 Z^T`` with ``W = H - Hc``, and per-group
      ``face_held_group_impact``).
    - Global impacts propagate global observables through ``cov_held``:
      ``impact_global[i, j] = cov_held[target_i, j] * sqrt(cw[j])`` with data-stat
      remainder ``sqrt(max(0, diag(C) - sum_j impact_global^2 - var_beta0))``.
    """
    H = np.asarray(hess, dtype=np.float64)
    C = np.asarray(cov_held, dtype=np.float64)
    n = H.shape[0]
    nmodel = npoi + npou
    nstat = nmodel + nsystnoconstraint
    floating = _normalize_floating_indices(n, floating_mask)
    stat_floating = floating[floating < nstat]

    has_faces = (
        jacobian_active is not None
        and np.asarray(jacobian_active).size > 0
        and np.asarray(jacobian_active).shape[0] > 0
    )
    A = (
        np.asarray(jacobian_active, dtype=np.float64).reshape(-1, n)
        if has_faces
        else np.zeros((0, n), dtype=np.float64)
    )
    Hc = (
        np.zeros((n, n), dtype=np.float64)
        if hess_constraints is None
        else np.asarray(hess_constraints, dtype=np.float64).reshape(n, n)
    )

    # Target rows: POIs followed by valid NOIs
    noi_arr = np.asarray(list(noiidxs), dtype=int)
    nsyst = n - nmodel
    valid_noi = (noi_arr >= 0) & (noi_arr < nsyst)
    target_indices = list(range(npoi)) + [
        nmodel + int(idx) for idx, ok in zip(noi_arr, valid_noi) if ok
    ]

    def gather_targets(arr: np.ndarray) -> np.ndarray:
        v_poi = arr[:npoi]
        if len(noi_arr) == 0:
            return v_poi
        safe = np.where(valid_noi, noi_arr, 0)
        v_noi = arr[nmodel:][safe]
        mask = valid_noi.astype(np.float64).reshape(
            (len(noi_arr),) + (1,) * (arr.ndim - 1)
        )
        return np.concatenate([v_poi, v_noi * mask], axis=0)

    # Traditional per-parameter impacts: C_ij / sqrt(C_jj) (Verus-verified kernel)
    v = gather_targets(C)
    impacts = np.asarray(_vk.constraint_traditional_impacts(_vk_f64(v), _vk_f64(np.diag(C))), dtype=np.float64)

    # Stat-block face-held covariances (with and without bin-by-bin stat)
    def _cov_stat(H_mat: np.ndarray | None) -> np.ndarray | None:
        if H_mat is None:
            return None
        if nstat == 0:
            return np.zeros((0, 0), dtype=np.float64)
        W_stat = np.asarray(H_mat, dtype=np.float64)[:nstat, :nstat] - Hc[:nstat, :nstat]
        if has_faces:
            return face_held_inverse(W_stat, A[:, :nstat], stat_floating, n=nstat)
        out_s = np.zeros((nstat, nstat), dtype=np.float64)
        inv_s = _chol_inv(W_stat[np.ix_(stat_floating, stat_floating)])
        if inv_s is None:
            raise ValueError("face_held_impacts: stat-block Hessian is not positive definite")
        out_s[np.ix_(stat_floating, stat_floating)] = inv_s
        return out_s

    cov_stat = _cov_stat(H)
    cov_stat_no_bbb = _cov_stat(hess_no_bbb)

    def _gather_stat_diag(mat: np.ndarray) -> np.ndarray:
        full_diag = np.zeros(n, dtype=np.float64)
        full_diag[: mat.shape[0]] = np.diag(mat)
        return gather_targets(full_diag)

    impacts_bbb_sq = None
    if cov_stat_no_bbb is not None and cov_stat is not None:
        impacts_data_stat = np.sqrt(np.maximum(_gather_stat_diag(cov_stat_no_bbb), 0.0))[:, None]
        impacts_bbb_sq = _gather_stat_diag(cov_stat - cov_stat_no_bbb)
        impacts_bbb = np.sqrt(np.maximum(impacts_bbb_sq, 0.0))[:, None]
        grouped_parts = [impacts_data_stat, impacts_bbb]
    else:
        impacts_data_stat = np.sqrt(np.maximum(_gather_stat_diag(cov_stat), 0.0))[:, None]  # type: ignore[arg-type]
        grouped_parts = [impacts_data_stat]

    def _group_impact(idxs: Sequence[int]) -> np.ndarray:
        g_idx = np.asarray(idxs, dtype=int)
        if len(g_idx) == 0:
            return np.zeros(v.shape[0], dtype=np.float64)
        if has_faces:
            return face_held_group_impact(C, v, g_idx, A, floating)
        vg = v[:, g_idx]
        Cgg = C[np.ix_(g_idx, g_idx)]
        sol = np.linalg.solve(Cgg, vg.T).T
        return np.asarray(_vk.group_impact_from_solve(_vk_f64(vg), _vk_f64(sol)), dtype=np.float64)

    if len(systgroupidxs):
        syst_cols = np.stack(
            [_group_impact([nmodel + int(i) for i in grp]) for grp in systgroupidxs],
            axis=1,
        )
        grouped_parts = [syst_cols] + grouped_parts

    if param_groupidxs:
        param_cols = [
            _group_impact([int(i) for i in grp])[:, None] for grp in param_groupidxs
        ]
        grouped_parts.extend(param_cols)

    if mcstat_extra_var is not None:
        var_debias = np.maximum(
            gather_targets(np.asarray(mcstat_extra_var, dtype=np.float64)), 0.0
        )
        bbb_var = impacts_bbb_sq if impacts_bbb_sq is not None else np.zeros_like(var_debias)
        sigma_mcstat = np.asarray(
            _vk.quadrature_sum_sigma(_vk_f64(var_debias), _vk_f64(bbb_var)),
            dtype=np.float64,
        )
        grouped_parts.append(np.sqrt(var_debias)[:, None])
        grouped_parts.append(sigma_mcstat[:, None])

    grouped = np.concatenate(grouped_parts, axis=1)

    result: dict[str, np.ndarray] = {
        "impacts": impacts,
        "grouped": grouped,
    }

    # Global impacts (when prior precision vector cw is provided; Verus-verified kernels)
    if cw is not None:
        cw_arr = np.asarray(cw, dtype=np.float64).reshape(n)
        v_j, cw_j = _vk_f64(v), _vk_f64(cw_arr)
        global_imp = np.asarray(_vk.global_impacts_x0(v_j, cw_j), dtype=np.float64)
        global_sq = np.square(global_imp)
        var_tot = gather_targets(np.diag(C))
        var_b0 = (
            np.zeros_like(var_tot)
            if var_beta0 is None
            else np.asarray(var_beta0, dtype=np.float64).reshape(var_tot.shape)
        )
        impacts_nobs = np.asarray(_vk.global_impacts_data_stat_rem(_vk_f64(var_tot), v_j, cw_j, _vk_f64(var_b0)), dtype=np.float64)[:, None]

        g_parts: list[np.ndarray] = []
        if len(systgroupidxs):
            s_cols = np.stack(
                [
                    np.asarray(
                        _vk.grouped_quadrature_impact(
                            _vk_f64(global_imp[:, [nmodel + int(i) for i in grp]])
                        ),
                        dtype=np.float64,
                    )
                    for grp in systgroupidxs
                ],
                axis=1,
            )
            g_parts.append(s_cols)
        g_parts.append(impacts_nobs)
        if var_beta0 is not None:
            g_parts.append(np.sqrt(np.maximum(var_b0, 0.0))[:, None])
        if param_groupidxs:
            for grp in param_groupidxs:
                g_parts.append(
                    np.asarray(
                        _vk.grouped_quadrature_impact(
                            _vk_f64(global_imp[:, [int(i) for i in grp]])
                        ),
                        dtype=np.float64,
                    )[:, None]
                )
        if mcstat_extra_var is not None:
            var_debias = np.maximum(
                gather_targets(np.asarray(mcstat_extra_var, dtype=np.float64)), 0.0
            )
            sigma_mcstat_g = np.asarray(
                _vk.quadrature_sum_sigma(
                    _vk_f64(var_debias),
                    _vk_f64(var_b0 if var_beta0 is not None else np.zeros_like(var_debias)),
                ),
                dtype=np.float64,
            )
            g_parts.append(np.sqrt(var_debias)[:, None])
            g_parts.append(sigma_mcstat_g[:, None])

        result["global"] = global_imp
        result["global_grouped"] = np.concatenate(g_parts, axis=1)

    return result


# =============================================================================
# Constrained trust-constr solver with warm-start & regularizer preservation
# =============================================================================


class _RefinedCoordinates:
    """Apply a diagonal rescaling after the caller's affine preconditioner."""

    def __init__(self, base, point, scale):
        if base is None:
            from rabbit.preconditioner import Preconditioner
            base = Preconditioner.identity(point)
        self.base, self.scale = base, scale
        self.n, self.blocks = base.n, base.blocks
        self.centre = base.from_physical(point)

    def to_physical(self, y):
        return self.base.to_physical(self.centre + self.scale*y)

    def from_physical(self, x):
        return (self.base.from_physical(x) - self.centre)/self.scale

    def grad_to_internal(self, g):
        return self.scale*self.base.grad_to_internal(g)

    def jac_to_internal(self, jac):
        return self.scale*self.base.jac_to_internal(jac)

    def hessp_to_internal(self, p, product):
        return self.scale*self.base.hessp_to_internal(self.scale*p, product)


_BARRIER_EDM_TOL = 1.e-5
_RELEASE_PRODUCT_LIMIT = 512


def _barrier_rows(result, lower, upper, live, limit):
    """Select live inequalities with a large force times slack."""
    lo, hi = lower[live], upper[live]
    v = np.asarray(result.v[0])
    if not np.isfinite(v).all():
        raise ValueError("Non-finite constraint multipliers")
    gap = np.abs(result.constr[0] - np.where(v < 0., lo, hi))
    valid = (lo < hi) & (v != 0.) & (gap > 0.) & np.isfinite(gap)
    # Use square roots to compare |v|*gap to the threshold without
    # multiplying large scales directly.
    valid[valid] &= np.sqrt(gap[valid])*np.sqrt(np.abs(v[valid])) > np.sqrt(limit)
    return valid, gap


def _barrier_refinement(result, lower, upper, live, limit=1.e-8):
    """Return local variable scales when an inequality has a large duality gap.

    SciPy tests the Lagrangian gradient in scaled slack variables. For a
    very narrow parameter, that gradient can vanish numerically even
    when the bound is still far away in units of the uncertainty. Test
    complementarity in objective units, independent of the row units.
    """
    if live is None or not result.v:
        return None
    valid, gap = _barrier_rows(result, lower, upper, live, limit)
    v = np.asarray(result.v[0])
    if not valid.any():
        return None
    # Scale by the largest square root of each barrier curvature
    # contribution (|v| / gap) J_i^T J_i. No dense Hessian is required.
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        weight = np.sqrt(np.abs(v[valid])) / np.sqrt(gap[valid])
        strength = np.max(np.abs(result.jac[0][valid])*weight[:, None], axis=0)
    if not np.isfinite(strength).all():
        raise ValueError("Non-finite constraint refinement scale")
    return 1./np.maximum(1., strength)


def solve_trust_constr(
    loss_fn: Callable[[jnp.ndarray], jnp.ndarray],
    x0: np.ndarray | Sequence[float],
    constraints: Constraint | Sequence[Constraint] | None = None,
    *,
    regularizers: Sequence[Callable[[jnp.ndarray], jnp.ndarray]] | None = None,
    method: str = "trust-constr",
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    to_physical: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    parms: Sequence[str] | None = None,
    warm_start: bool = False,
    warm_start_mode: str = "auto",
    gtol: float = 1e-10,
    xtol: float = 1e-10,
    barrier_tol: float = 1e-10,
    maxiter: int = 1000,
    initial_barrier_parameter: float | None = None,
    initial_barrier_tolerance: float | None = None,
    initial_tr_radius: float | None = None,
    preconditioner: Any = None,
    max_release_rounds: int = WARM_RELEASE_ROUNDS,
    active_tol: float | None = None,
    compute_postfit: bool = True,
    compute_hessian: bool | None = None,
    on_iterate: Callable[[np.ndarray], None] | None = None,
    before_hessian: Callable[[np.ndarray], None] | None = None,
    coordinatewise: bool = False,
) -> dict[str, Any]:
    """Solve a constrained minimization problem with SciPy ``trust-constr`` and JAX AD.

    When supplied, ``on_iterate`` receives an independent copy in the same
    parameter coordinates as ``x0``, once per iteration including any
    accepted final Newton correction. The optional
    ``before_hessian`` callback receives the final point in the same coordinates
    before the dense postfit Hessian is formed. If ``to_physical`` acts on
    each coordinate independently, ``coordinatewise=True`` allows removal of
    constraints that depend only on frozen parameters.

    Features matching upstream ``rabbit`` 1:1:
    - Rejects non-constrained minimizers when hard constraints are supplied.
    - Preserves all ``regularizers`` in the objective alongside hard constraints.
    - Exact JAX ``value_and_grad``, ``hessp`` (forward-over-reverse HVP), constraint
      Jacobians, and weighted constraint Hessian-vector products.
    - Handles non-finite trial steps by returning ``(+inf, zeros)`` so the trust
      radius shrinks instead of NaN-stalling.
    - Warm-start mode (``warm_start=True`` under ``warm_start_mode="auto"`` or
      ``"on"``): sets consistent initial slacks for feasible rows,
      centres the initial barrier
      parameter on ``max_i mu_i * s_i``, detects releasing faces after a warm
      leg, takes a Newton release step along :func:`release_direction` with
      backtracking, and falls back to a cold release leg only if needed.
    """
    if active_tol is not None and not (np.isfinite(active_tol) and active_tol >= 0.):
        raise ValueError("active_tol must be finite and nonnegative")
    x_init = np.asarray(x0, dtype=np.float64).reshape(-1).copy()
    n = x_init.shape[0]
    fmask = _floating_bool_mask(n, floating_mask)
    fmask_jax = jnp.asarray(fmask)
    floating_idx = np.flatnonzero(fmask).astype(int)

    # Normalize constraints into a single CompositeConstraint (or None)
    if constraints is None:
        comp: CompositeConstraint | None = None
    elif isinstance(constraints, Constraint):
        comp = (
            constraints
            if isinstance(constraints, CompositeConstraint)
            else CompositeConstraint([constraints])
        )
    else:
        clist = list(constraints)
        comp = CompositeConstraint(clist) if clist else None

    has_constraints = comp is not None and len(comp.constraints) > 0
    validate_minimizer_method(method, has_constraints)

    if comp is not None and parms is not None:
        comp.set_layout(parms)

    reg_list = list(regularizers) if regularizers is not None else []
    phys_map = (lambda xv: xv) if to_physical is None else to_physical

    def total_loss_jax(x_raw: jnp.ndarray) -> jnp.ndarray:
        x_eff = jnp.where(fmask_jax, x_raw, jax.lax.stop_gradient(x_raw))
        val = jnp.asarray(loss_fn(x_eff), dtype=jnp.float64)
        if reg_list:
            x_phys = phys_map(x_eff)
            for reg in reg_list:
                val = val + jnp.asarray(reg(x_phys), dtype=jnp.float64)
        return val

    val_and_grad_jit = jax.jit(jax.value_and_grad(total_loss_jax))
    grad_fn = jax.grad(total_loss_jax)

    @jax.jit
    def derivative_jit(x, v):
        return jax.jvp(total_loss_jax, (x,), (v,))[1]

    @jax.jit
    def hvp_jit(x_raw: jnp.ndarray, p_raw: jnp.ndarray) -> jnp.ndarray:
        p_eff = jnp.where(fmask_jax, p_raw, 0.0)
        _, hv = jax.jvp(grad_fn, (x_raw,), (p_eff,))
        return jnp.where(fmask_jax, hv, 0.0)

    def eval_loss_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = val_and_grad_jit(jnp.asarray(x_np, dtype=jnp.float64))
        vf = float(v)
        gnp = np.array(g, dtype=np.float64, copy=True).reshape(n)
        if not np.isfinite(vf) or not np.all(np.isfinite(gnp)):
            return float(np.inf), np.zeros(n, dtype=np.float64)
        gnp[~fmask] = 0.0
        return vf, gnp

    def eval_hessp(x_np: np.ndarray, p_np: np.ndarray) -> np.ndarray:
        hv = hvp_jit(
            jnp.asarray(x_np, dtype=jnp.float64),
            jnp.asarray(p_np, dtype=jnp.float64),
        )
        out = np.array(hv, dtype=np.float64, copy=True).reshape(n)
        out[~fmask] = 0.0
        return out

    # Constraint evaluators in raw coordinates (applying to_physical via JAX chain rule)
    def constr_values_raw(x_raw: jnp.ndarray) -> jnp.ndarray:
        assert comp is not None
        x_eff = jnp.where(fmask_jax, x_raw, jax.lax.stop_gradient(x_raw))
        return comp.values(phys_map(x_eff))

    if has_constraints and comp is not None:
        c_val_jit = jax.jit(constr_values_raw)
        # Preserve frozen derivatives until we have estimated the
        # evaluation scale. Never pass those columns to the solver.
        c_jac_jit = jax.jit(jax.jacrev(lambda x: comp.values(phys_map(x))))

        @jax.jit
        def c_hvp_jit(
            x_raw: jnp.ndarray, v_raw: jnp.ndarray, p_raw: jnp.ndarray
        ) -> jnp.ndarray:
            p_eff = jnp.where(fmask_jax, p_raw, 0.0)
            g_wc = jax.grad(lambda xr: jnp.dot(v_raw, constr_values_raw(xr)))
            _, hv = jax.jvp(g_wc, (x_raw,), (p_eff,))
            return jnp.where(fmask_jax, hv, 0.0)

        def eval_c_val_jac(x_np: np.ndarray, *, mask=True) -> tuple[np.ndarray, np.ndarray]:
            xj = jnp.asarray(x_np, dtype=jnp.float64)
            cv = np.asarray(c_val_jit(xj), dtype=np.float64).reshape(-1)
            cj = np.array(c_jac_jit(xj), dtype=np.float64, copy=True).reshape(len(cv), n)
            if mask:
                cj[:, ~fmask] = 0.0
            return cv, cj

        def eval_c_hvp(
            x_np: np.ndarray, v_np: np.ndarray
        ) -> scipy.sparse.linalg.LinearOperator:
            xj = jnp.asarray(x_np, dtype=jnp.float64)
            vj = jnp.asarray(v_np, dtype=jnp.float64).reshape(-1)

            def mv(p: np.ndarray) -> np.ndarray:
                pj = jnp.asarray(np.asarray(p, dtype=np.float64).reshape(n), dtype=jnp.float64)
                out = np.array(c_hvp_jit(xj, vj, pj), dtype=np.float64, copy=True).reshape(n)
                out[~fmask] = 0.0
                return out

            return scipy.sparse.linalg.LinearOperator(
                (n, n), matvec=mv, rmatvec=mv, dtype=np.float64
            )

        def eval_c_hess(x_np: np.ndarray, v_np: np.ndarray) -> np.ndarray:
            if not np.any(v_np != 0.0):
                return np.zeros((n, n), dtype=np.float64)
            xj = jnp.asarray(x_np, dtype=jnp.float64)
            vj = jnp.asarray(v_np, dtype=jnp.float64).reshape(-1)
            H_c = np.array(
                jax.hessian(lambda xr: jnp.dot(vj, constr_values_raw(xr)))(xj),
                dtype=np.float64,
                copy=True,
            ).reshape(n, n)
            H_c = 0.5 * (H_c + H_c.T)
            H_c[~fmask, :] = 0.0
            H_c[:, ~fmask] = 0.0
            return H_c
    else:
        eval_c_val_jac = None  # type: ignore[assignment]
        eval_c_hvp = None  # type: ignore[assignment]
        eval_c_hess = None  # type: ignore[assignment]

    # A constraint written as 2**-60 * x >= 0 must not look satisfied
    # at x = -1. Use fixed row units during each SciPy solve,
    # including warm starts. Report values and multipliers in the
    # caller's units. Changing the scale during a leg would give the
    # solver a Jacobian inconsistent with its constraint values.
    if has_constraints:
        initial_values, initial_jac = eval_c_val_jac(x_init, mask=False)
        flat = ~np.any(initial_jac[:, fmask] != 0., axis=1)
        term_sizes = np.zeros_like(initial_values)
        if flat.any():
            term_sizes[flat] = _constraint_term_sizes(initial_jac, x_init, comp, to_physical, flat)
        initial_jac[:, ~fmask] = 0.
        if not np.isfinite(initial_values).all():
            raise ValueError("Non-finite initial constraint values")
        units = _solver_row_units(initial_values, initial_jac, comp.lower, comp.upper, x_init, c_val_jit)
        fixed_rows = None
        if flat.any():
            # Use the value and the nearest finite nonzero endpoint for
            # initially flat rows. This also keeps the feasibility test
            # of a frozen row meaningful in very small units.
            ends = np.abs(np.stack((comp.lower, comp.upper)))
            end = np.min(np.where(ends > 0., ends, np.inf), axis=0)
            sizes = np.maximum(np.abs(initial_values), np.where(np.isfinite(end), end, 0.))
            # A small residual from e.g. p + q - r = 0 must not be
            # rescaled into a unit violation in a mixed constraint.
            sizes = np.maximum(sizes, term_sizes)
            units[flat] = _constraint_units(sizes[flat, None])
            if to_physical is None or coordinatewise or not fmask.any():
                fixed_rows = _fixed_constraint_rows(comp, fmask)
                term_sizes[~fixed_rows] = 0.
        with np.errstate(over="raise"):
            lower, upper = comp.lower / units, comp.upper / units

        def solver_jac(x):
            values, jac = eval_c_val_jac(x)
            return values / units, jac / units[:, None]

        def solver_hvp(x, v):
            return eval_c_hvp(x, v / units)
    else:
        solver_jac = solver_hvp = None

    # Decide warm-start usage
    use_warm = False
    if has_constraints and warm_start_mode != "off":
        if warm_start_mode == "on" or (warm_start_mode == "auto" and warm_start):
            ok_ws, why_ws = scipy_supports_slack_override()
            if ok_ws:
                use_warm = True
            else:
                logger.warning(
                    f"[minimize] trust-constr warm start unavailable ({why_ws}); "
                    "starting from scipy's default interior-point start instead"
                )

    loss_history: list[float] = []
    total_nit = 0
    total_nfev = 0
    total_njev = 0
    total_nhev = 0
    last_res: Any = None
    last_live: np.ndarray | None = None
    x_curr = x_init.copy()

    def _solve_once(tc_start, warm_barrier, remaining, rescale, refined=None):
        nonlocal x_curr, total_nit, total_nfev, total_njev, total_nhev, last_res, last_live
        # Only SciPy uses transformed coordinates. Active-face detection,
        # release steps, KKT analysis and the returned covariance remain in x.
        pc = preconditioner if refined is None else refined
        if pc is None:
            start = x_curr
            objective, product = eval_loss_grad, eval_hessp
            values_jac, weighted_hvp = solver_jac, solver_hvp
        else:
            if pc.n != n or any(not np.all(fmask[b.idx]) for b in pc.blocks):
                raise ValueError("Preconditioner must act only on floating parameters")
            start = pc.from_physical(x_curr)

            def objective(y):
                val, grad = eval_loss_grad(pc.to_physical(y))
                return val, pc.grad_to_internal(grad)

            def product(y, p):
                return pc.hessp_to_internal(p, lambda q: eval_hessp(pc.to_physical(y), q))

            def values_jac(y):
                vals, jac = solver_jac(pc.to_physical(y))
                return vals, pc.jac_to_internal(jac)

            def weighted_hvp(y, v):
                op = solver_hvp(pc.to_physical(y), v)

                def matvec(p):
                    return pc.hessp_to_internal(p.reshape(n), op.matvec)

                return scipy.sparse.linalg.LinearOperator(
                    (n, n), matvec=matvec, rmatvec=matvec, dtype=np.float64
                )

        scipy_cons = []
        if has_constraints and comp is not None:
            scipy_cons, c_info = build_nonlinear_constraints(
                values_jac,
                weighted_hvp,
                start,
                lower,
                upper,
                comp.labels,
                hold_feasible=(tc_start == "cold"),
                fixed_rows=fixed_rows,
                fixed_scale=term_sizes / units if fixed_rows is not None else None,
            )
            last_live = c_info.get("live")

        opts: dict[str, Any] = {
            "gtol": float(gtol),
            "xtol": float(xtol),
            "barrier_tol": float(barrier_tol),
            "maxiter": remaining,
        }
        if initial_barrier_parameter is not None:
            opts["initial_barrier_parameter"] = float(initial_barrier_parameter)
        if initial_barrier_tolerance is not None:
            opts["initial_barrier_tolerance"] = float(initial_barrier_tolerance)
        if initial_tr_radius is not None:
            opts["initial_tr_radius"] = float(initial_tr_radius)
        if tc_start == "warm" and warm_barrier is not None:
            opts.setdefault("initial_barrier_parameter", float(warm_barrier))
            opts.setdefault("initial_barrier_tolerance", float(warm_barrier))
        elif scipy_cons:
            # The default SciPy barrier may stop well inside a binding
            # inequality before the activity tolerance is reached.
            opts.setdefault("initial_barrier_parameter", WARM_INITIAL_BARRIER)
            opts.setdefault("initial_barrier_tolerance", WARM_INITIAL_BARRIER)

        def fit_point(y: np.ndarray) -> np.ndarray:
            """Restore fitter coordinates and the original frozen values."""
            x = np.asarray(y, dtype=np.float64).copy()
            if pc is not None:
                x = pc.to_physical(x)
            x[~fmask] = x_init[~fmask]
            return x

        if refined is not None:
            # Refine with a smaller barrier and stricter optimality.
            for key in ("initial_barrier_parameter", "initial_barrier_tolerance"):
                opts[key] = min(opts[key], 1.e-13)
            opts["gtol"] = min(opts["gtol"], 1.e-14)
        base_slope = next_units = None
        was_infeasible = False

        def cb(xk: np.ndarray, state: Any = None) -> bool:
            nonlocal base_slope, next_units, was_infeasible
            if state is not None and hasattr(state, "fun"):
                loss_history.append(float(state.fun))
            else:
                v, _ = objective(xk)
                loss_history.append(v)
            if on_iterate is not None:
                on_iterate(fit_point(xk))
            # Check the first feasible iterate too. A large increase
            # in slope can occur on the step across the boundary.
            # Keep the units fixed within each SciPy solve.
            if (rescale and scipy_cons and state is not None and state.nit < remaining
                    and (base_slope is None or was_infeasible or state.constr_violation > 0.)):
                was_infeasible = state.constr_violation > 0.
                slope = np.max(np.abs(state.jac[0]), axis=1, initial=0.)
                if base_slope is None:
                    base_slope = slope
                elif np.any((slope > 0.) & ((slope <= base_slope/16.)
                                           | (slope/16. >= base_slope))):
                    point = fit_point(xk)
                    values, jac = eval_c_val_jac(point)
                    local = _solver_row_units(values, jac, comp.lower, comp.upper, point, c_val_jit)
                    changed = np.any(jac != 0., axis=1) & (
                        (local <= units/16.) | (local/16. >= units)
                    )
                    if changed.any():
                        next_units = np.where(changed, local, units)
                        return True
            return False

        ctx = (
            consistent_slacks(WARM_SLACK_FLOOR_REL * opts["initial_barrier_parameter"])
            if (tc_start == "warm" and len(scipy_cons) > 0)
            else contextlib.nullcontext()
        )
        with ctx:
            res = scipy.optimize.minimize(
                objective,
                start,
                method=method,
                jac=True,
                hessp=product,
                constraints=scipy_cons,
                options=opts,
                callback=cb,
            )
        x_curr = fit_point(res.x)
        total_nit += int(getattr(res, "nit", 0) or 0)
        total_nfev += int(getattr(res, "nfev", 0) or 0)
        total_njev += int(getattr(res, "njev", 0) or 0)
        total_nhev += int(getattr(res, "nhev", 0) or 0)
        last_res = res
        return next_units

    def _run_leg(tc_start, warm_barrier=None):
        nonlocal units, lower, upper
        budget = int(maxiter)
        # Preserve the iteration budget across up to eight rescalings.
        for i in range(9):
            local = _solve_once(tc_start, warm_barrier, budget, i < 8)
            if local is None:
                return
            units = local
            with np.errstate(over="raise"):
                lower, upper = comp.lower / units, comp.upper / units
            budget -= last_res.nit

    def _release_step(max_halvings: int = 40) -> bool:
        nonlocal x_curr
        assert comp is not None and eval_c_val_jac is not None
        f0, g = eval_loss_grad(x_curr)
        c, J = solver_jac(x_curr)
        rows, side, _, _, bad = classify_near_rows(
            g, c, J, lower, upper, floating=floating_idx
        )
        if not np.any(bad):
            return False
        d = release_direction(J, rows[bad], side[bad], rows[~bad], floating=floating_idx)
        if d is None:
            return False
        slope = float(g @ d)
        if not slope < 0.0:
            return False
        hd = eval_hessp(x_curr, d)
        curv = float(np.dot(d, hd))
        t = float(
            _vk.constraint_release_step_size(
                _vk_f64(slope),
                _vk_f64(curv),
                _vk_f64(float(J[rows[bad][0]] @ d)),
            )
        )

        def violation(cv: np.ndarray) -> float:
            return float(np.max(_constraint_violation(cv, lower, upper)))

        v0 = violation(c)
        x_base = x_curr.copy()
        for _ in range(max_halvings):
            cand = x_base + t * d
            cand[~fmask] = x_init[~fmask]
            ft, _ = eval_loss_grad(cand)
            ct = np.asarray(c_val_jit(jnp.asarray(cand, dtype=jnp.float64)), dtype=np.float64).reshape(-1)
            if ft < f0 and violation(ct / units) <= v0:
                x_curr = cand
                loss_history.append(ft)
                return True
            t *= 0.5
        x_curr = x_base
        return False

    def _release_distance(drop, pc):
        """Estimate the loss decrease after dropping suspect barrier forces.

        Work in the coordinates of the last SciPy solve. Form the
        residual from the retained multipliers, without subtracting
        two large estimates of the force. Only use this to confirm
        stationarity when a constraint screen would otherwise fail.
        """
        v = np.where(drop, 0., last_res.v[0])
        r = last_res.grad + last_res.jac[0].T @ v
        if not np.isfinite(r).all():
            return np.inf
        norm = np.linalg.norm(r)
        if not np.any(r):
            return 0.
        if not 0. < norm < np.inf:
            return np.inf

        def product(p):
            nonlocal total_nhev
            if not np.isfinite(p).all():
                raise np.linalg.LinAlgError("Non-finite release direction")
            total_nhev += 1
            if pc is None:
                y = eval_hessp(x_curr, p)
            else:
                y = pc.hessp_to_internal(p, lambda q: eval_hessp(x_curr, q))
            if not np.isfinite(y).all() or not 0. < p @ y < np.inf:
                raise np.linalg.LinAlgError("Invalid curvature on release")
            return y

        H = scipy.sparse.linalg.LinearOperator((n, n), matvec=product, dtype=np.float64)
        try:
            # One signed probe is exact for independent parameters.
            # It is only a preconditioner. Check the actual equation
            # separately. Long chains of correlated parameters can need
            # hundreds of CG iterations even for a small residual.
            # Reserve one product for the probe and one for the
            # independent residual check.
            signs = np.sign(r)
            scale = signs * product(signs)
            M = None
            if np.all(scale[signs != 0.] > 0.):
                scale[signs == 0.] = 1.
                M = scipy.sparse.linalg.LinearOperator(
                    (n, n), matvec=lambda p: p / scale, dtype=np.float64)
            step, info = scipy.sparse.linalg.cg(
                H, r, M=M, rtol=1.e-7, atol=0., maxiter=_RELEASE_PRODUCT_LIMIT-2)
            if info or not np.isfinite(step).all():
                return np.inf
            if not np.linalg.norm(product(step) - r) <= 1.e-6 * norm:
                return np.inf
            edm = float(_vk.edm_dot_half(_vk_f64(r), _vk_f64(step)))
            return edm if 0. <= edm < np.inf else np.inf
        except (np.linalg.LinAlgError, FloatingPointError):
            return np.inf

    def _stalled_at_bound(limit, pc=preconditioner):
        """Identify multipliers that can hide a genuine displacement."""
        if last_live is None or not last_res.v:
            return None
        lo, hi = lower[last_live], upper[last_live]
        v, value = last_res.v[0], last_res.constr[0]
        dl, dh = np.abs(value - lo), np.abs(hi - value)
        wrong = ((v < 0.) & (dh < dl)) | ((v > 0.) & (dl < dh))
        if not wrong.any():
            return None
        # SciPy includes the slack coordinate in its stopping test.
        # The unresolved force in a parameter can be as small as
        # |v| max|J| gap² / (||J||² + gap²). Include the actual row
        # length after preconditioning, even for sums over many bins.
        gap = np.minimum(dl, dh)[wrong]
        rows = last_res.jac[0][wrong]
        if not np.isfinite(rows).all():
            raise ValueError("Non-finite constraint Jacobian")
        size = np.max(np.abs(rows), axis=1, initial=0.)
        denom = np.hypot(np.hypot.reduce(rows, axis=1), gap)
        fraction = np.divide(gap, denom, out=np.zeros_like(gap), where=denom > 0.)
        tol = max(gtol, np.finfo(float).eps)
        force = np.sqrt(np.abs(v[wrong])) * np.sqrt(size)
        suspect = wrong.copy()
        # Step-size termination can precede the gradient tolerance.
        # The force can still be material even away from the bound.
        suspect[wrong] = (force > np.sqrt(tol)) & (
            (last_res.status == 2) | (force*fraction <= np.sqrt(32.*tol)))
        if not suspect.any() or _release_distance(suspect, pc) < limit:
            return None
        return suspect

    def _polish_inequality(*, release=False):
        """Try a local Newton correction after a precision-limited barrier solve."""
        nonlocal x_curr, total_nit, total_nfev, total_njev, total_nhev, release_gain
        release_gain = 0.
        if last_live is None or np.count_nonzero(last_live) != 1:
            return False
        i = np.flatnonzero(last_live)[0]
        c, J = solver_jac(x_curr)
        row = J[i]
        size = np.linalg.norm(row)
        if not (0. < size < np.inf and lower[i] <= c[i] <= upper[i]):
            return False
        value, g = eval_loss_grad(x_curr)
        total_nfev += 1
        total_njev += 1

        if not np.isfinite(value):
            return False

        def hvp(at, p):
            nonlocal total_nhev
            total_nhev += 1
            return eval_hessp(at, p)

        # First predict where the free Newton step would land. With
        # correlated parameters, a gradient along the bound normal does
        # not determine which side of the face the minimum lies on.
        zero = np.zeros_like(g)
        normal = zero
        pivot = None

        def tangent(v):
            # Reproject to suppress leakage from a large normal force.
            y = v - normal*(normal @ v)
            return y - normal*(normal @ y)

        def tangent_score(v):
            score = tangent(v)
            if pivot is not None and np.max(np.abs(score)) <= 8.*np.finfo(float).eps*np.max(np.abs(v)):
                # Even two projections can leave a purely normal remainder
                # for a sum of rates. Remove the common force in row units
                # before projecting, without dropping a small tangent score.
                force = np.array([v[pivot]/row[pivot]])
                return tangent(_normal_residual(v, row[:, None], force))
            return score

        def endpoint_score(at, grad):
            """Measure small tangent derivatives before adding the normal force."""
            nonlocal total_njev, total_nfev
            score = tangent_score(grad)
            if pivot is None:
                return score, None
            # Cancellation at the scale of the CG tolerance can create a
            # spurious force in a flat direction or hide a real weak force.
            eps = np.finfo(float).eps
            peak = np.max(np.abs(grad))
            if peak == 0. or np.max(np.abs(score)) > (16.*eps/1.e-9)*peak:
                return score, None
            ids = np.flatnonzero(row)
            if not 2 <= len(ids) <= 64:
                return score, None
            # Pair each coefficient with the largest one. Keep the
            # direction exactly tangent by scaling both by a power of two.
            a = row / _constraint_units(row[None, :])[0]
            reduced = grad.copy()
            reduced[pivot] = 0.
            for j in ids:
                if j == pivot:
                    continue
                v = np.zeros_like(row)
                v[j], v[pivot] = a[pivot], -a[j]
                try:
                    slope = float(derivative_jit(jnp.asarray(at), jnp.asarray(v)))
                except TypeError as exc:
                    # A custom reverse rule need not support forward AD.
                    if "custom_vjp" in str(exc):
                        return score, None
                    raise
                total_njev += 1
                total_nfev += 1
                reduced[j] = slope / a[pivot]
                common = grad[pivot]*(a[j]/a[pivot])
                tol = (32.*eps)*abs(grad[j]) + (32.*eps)*abs(common)
                if not abs(reduced[j] - (grad[j] - common)) <= tol:
                    # Summing many bins can lose much more than an ulp of
                    # the net gradient. Confirm that the directional rule
                    # is finite and odd, then retain the original projection.
                    if not np.isfinite(slope):
                        return None, None
                    other = float(derivative_jit(jnp.asarray(at), jnp.asarray(-v)))
                    total_njev += 1
                    total_nfev += 1
                    if not np.isfinite(other):
                        return None, None
                    if abs(other + slope) <= (32.*eps)*abs(slope):
                        return score, None
                    # Sparse GPU reductions can sum the same bins in a
                    # different order on successive calls. Only retry
                    # opposite signs within the local CG accuracy scale.
                    limit = (1.e-9*abs(a[pivot]))*max(abs(grad[j]), abs(common))
                    if np.sign(slope) != -np.sign(other) or abs(other + slope) > limit:
                        return None, None
                    # Confirm one of the two original measurements at
                    # the original tolerance. Never average the slopes.
                    for _ in range(4):
                        for d, original, opposite in ((-v, other, slope), (v, slope, other)):
                            check = float(derivative_jit(jnp.asarray(at), jnp.asarray(d)))
                            total_njev += 1
                            total_nfev += 1
                            if (not np.isfinite(check) or np.sign(check) != np.sign(original)
                                    or abs(check - original) > limit):
                                return None, None
                            if abs(check + opposite) <= (32.*eps)*min(abs(check), abs(opposite)):
                                return score, None
                    return None, None
            # With exactly two floating parameters this tangent spans
            # the entire face. Reuse it for the curvature check.
            return tangent(reduced), v if len(floating_idx) == 2 else None

        def direction(at, score, shift):
            def matvec(v):
                product = tangent(hvp(at, tangent(v)))
                if not 0. < v @ product < np.inf:
                    raise np.linalg.LinAlgError("Invalid tangent curvature")
                return product

            # Each solve gets its own 128 products. A difficult prediction
            # must not use up the budget for the final endpoint check.
            H = scipy.sparse.linalg.LinearOperator((n, n), matvec=matvec, dtype=np.float64)
            try:
                z, failed = scipy.sparse.linalg.cg(
                    H, -score, rtol=1.e-9, atol=0.,
                    maxiter=128)
            except np.linalg.LinAlgError:
                return None
            step = shift + tangent(z)
            return None if failed or not np.isfinite(step).all() else step

        step = direction(x_curr, g, zero)
        if step is None:
            # A restricted minimum can have invalid free curvature.
            # Retain the original one-dimensional bound prediction,
            # provided the normal step itself has positive curvature.
            end = upper[i] if g @ row < 0. else lower[i]
            if not np.isfinite(end):
                return False
            bind = True
        else:
            predicted = c[i] + row @ step
            if not np.isfinite(predicted):
                return False
            end = np.clip(predicted, lower[i], upper[i])
            bind = end != predicted
        if release and bind:
            return False
        if bind:
            normal = row / size
            pivot = np.argmax(np.abs(row))
            with np.errstate(over="ignore", invalid="ignore"):
                offset = normal * ((end - c[i]) / size)
            if not np.isfinite(offset).all():
                return False
            initial = hvp(x_curr, offset)
            if step is None and not 0. < offset @ initial < min(-g @ offset, 1.):
                return False
            step = direction(x_curr, tangent_score(g + initial), offset)
            if step is None:
                return False

        def allowed_change(at, grad, direction, image=None):
            curvature = direction @ (hvp(at, direction) if image is None else image)
            if not 0. < curvature < min(1., -2.*(grad @ direction)):
                return None
            # A longer correction must realize at least half of the
            # decrease predicted by the local quadratic model.
            predicted = -grad @ direction - .5*curvature
            return _BARRIER_EDM_TOL if max(.5*curvature, predicted) < _BARRIER_EDM_TOL else -.5*predicted

        def trial(at, loss, grad, step, image=None, *, previous_slack=0.):
            nonlocal total_nfev, total_njev
            limit = allowed_change(at, grad, step, image)
            if limit is None:
                return None
            new = at + step
            if not np.isfinite(new).all():
                return None
            vals, jac = solver_jac(new)
            if bind:
                # A dot product can miss the face by the rounding of
                # its individual terms, especially after cancellation.
                slack = abs(vals[i] - end)
                tol = (1.e-12*np.abs(row)) @ np.abs(new)
                # A step ending at zero can lose the last bits of
                # the starting point. Bound this additional allowance
                # by the floating-slope part of the feasibility check.
                if slack > tol:
                    update = (8.*np.finfo(float).eps*np.abs(row)) @ np.abs(at)
                    if not np.isfinite(update):
                        return None
                    # The endpoint and the constraint value can share
                    # a fixed offset absent from the floating row. Their
                    # difference can lose a few ulps at that scale.
                    update = max(update, 8.*np.finfo(float).eps*abs(end))
                    # Add only this update's rounding to the previous
                    # slack. Cap each term before adding to avoid overflow.
                    cap = 1.e-8*np.max(np.abs(row))
                    carried = min(previous_slack, cap) + min(update, cap)
                    tol = max(tol, min(carried, cap))
                if not (np.isfinite(tol) and slack <= tol and np.array_equal(jac[i], row)):
                    return None
            elif release:
                if not lower[i] < vals[i] < upper[i]:
                    return None
            elif not lower[i] <= vals[i] <= upper[i]:
                return None
            val, score = eval_loss_grad(new)
            total_nfev += 1
            total_njev += 1
            # Check the true objective, multiplier sign and KKT residual.
            # For a released row the residual is the entire score.
            v = -(score @ normal)/size
            if not np.isfinite(v) or (bind and np.sign(v) != np.sign(end-c[i])):
                return None
            if bind and np.sqrt(slack)*np.sqrt(abs(v)) > 1.e-4:
                return None
            if not (np.isfinite(val) and val <= loss + limit) or (release and val > loss):
                return None
            residual = np.linalg.norm(score + v*row)
            if not np.isfinite(residual):
                return None
            return new, val, score, v, slack if bind else 0., residual

        first = trial(x_curr, value, g, step)
        if first is None:
            return False
        if release:
            # Even without a spare iteration, a lower feasible loss is
            # evidence against accepting the old point. Keep it separate
            # from the optimizer state until both steps are verified.
            release_gain = value - first[1]
            if total_nit >= maxiter:
                return False
        steps = [first]

        @jax.jit
        def mixed_derivative(at, d, step):
            return jax.jvp(lambda x: derivative_jit(x, d), (at,), (step,))[1]

        def remaining(at, score, pair):
            # The score left along a face can be small because of the
            # parameter units. Estimate the distance in that same space.
            if pair is None:
                step = direction(at, score, zero)
                if step is None:
                    return None
                image = hvp(at, step)
            else:
                # Even the Hessian product can lose its entire tangent
                # component. Solve the scalar Newton equation directly
                # and check the actual step with another derivative.
                def product(v):
                    nonlocal total_nhev
                    total_nhev += 1
                    return float(mixed_derivative(jnp.asarray(at), jnp.asarray(pair), jnp.asarray(v)))

                curvature = product(pair)
                if not 0. < curvature < np.inf:
                    return None
                with np.errstate(over="ignore", invalid="ignore"):
                    step = pair*(-(score @ pair)/curvature)
                if not np.isfinite(step).all():
                    return None
                image = pair*(product(step)/(pair @ pair))
                if not np.isfinite(image).all():
                    return None
            cost, gain = step @ image, -score @ step
            confirmed = np.linalg.norm(tangent(image) + score) <= 1.e-6*np.linalg.norm(score)
            return step, image, cost, gain, confirmed

        large_score = first[-1] >= 1.e-6
        score, pair = endpoint_score(first[0], first[2])
        if score is None:
            return False
        if large_score or np.any(score):
            if large_score and total_nit + 2 > maxiter:
                return False
            check = remaining(first[0], score, pair)
            if check is None:
                return False
            step, image, cost, gain, confirmed = check
            # A narrow direction with a large score only qualifies
            # for the much smaller numerical-resolution exception.
            limit = 1.e-16 if large_score else 2.*_BARRIER_EDM_TOL
            if not (0. < cost < limit and 0. < gain < limit and confirmed):
                if total_nit + 2 > maxiter:
                    return False
                if (not bind or not large_score) and not (confirmed and cost >= limit and gain >= limit):
                    return False
                second = trial(*first[:3], step, image, previous_slack=first[4])
                if second is None or second[-1] >= 1.e-6:
                    return False
                # For a tiny final step, the score can improve while
                # the computed loss rises by roundoff. Keep the same
                # per-step tolerance as trial() and forbid a net rise
                # in that case. Warm releases still test every step.
                if not bind and second[1] > max(first[1], value):
                    return False
                combined = allowed_change(x_curr, g, second[0] - x_curr)
                if combined is None or not second[1] <= value + combined:
                    return False
                steps.append(second)

        if len(steps) == 2:
            score, pair = endpoint_score(steps[-1][0], steps[-1][2])
            if score is None:
                return False
        if len(steps) == 2 and np.any(score):
            check = remaining(steps[-1][0], score, pair)
            if check is None:
                return False
            _, _, cost, gain, confirmed = check
            if not (0. < cost < 2.*_BARRIER_EDM_TOL and 0. < gain < 2.*_BARRIER_EDM_TOL and confirmed):
                return False

        for new, val, _, v, _, _ in steps:
            x_curr = new
            total_nit += 1
            loss_history.append(val)
            if on_iterate is not None:
                on_iterate(new.copy())
        last_res.v[0][0] = v
        last_res.message = "Converged after local inequality correction."
        return True

    refined = None
    unresolved = corrected = False
    release_gain = 0.
    warm_info: dict[str, Any] | None = None
    if not use_warm:
        _run_leg("cold")
    else:
        assert comp is not None and eval_c_val_jac is not None
        warm_info = {"legs": [], "releasing": [], "barrier": None}
        for rnd in range(max_release_rounds + 1):
            _, g = eval_loss_grad(x_curr)
            c, J = solver_jac(x_curr)
            wb = centred_barrier(g, c, J, lower, upper, floating=floating_idx)
            if warm_info["barrier"] is None:
                warm_info["barrier"] = wb
            _run_leg("warm", warm_barrier=wb)
            warm_info["legs"].append("warm")
            _, g_after = eval_loss_grad(x_curr)
            c_after, J_after = solver_jac(x_curr)
            bad = releasing_rows(
                g_after, c_after, J_after, lower, upper, comp.labels,
                floating=floating_idx,
            )
            if not bad:
                break
            warm_info["releasing"].extend(lab for lab, _, _ in bad)
            if rnd == max_release_rounds or not _release_step():
                # Fresh slacks can take a narrow parameter far from a
                # nearby interior solution. Try a checked free Newton
                # correction before starting the full release leg.
                if last_res.success and total_nit < maxiter and _polish_inequality(release=True):
                    warm_info["legs"].append("release-newton")
                    corrected = True
                    break
                _run_leg("release")
                warm_info["legs"].append("release")
                break
            warm_info["legs"].append("release-step")

    if has_constraints and last_res.success and not corrected:
        suspect = _stalled_at_bound(1.e-6)
        # Step-size stops need not have a small gradient. A single
        # bound can hide an interior minimum even with the expected
        # multiplier sign and outside the near-bound release test.
        if (warm_info is not None and warm_info["legs"][-1] == "warm"
                and last_res.status == 2
                and (suspect is not None or last_res.optimality > max(gtol, np.finfo(float).eps))):
            if _polish_inequality(release=True):
                warm_info["legs"].append("release-newton")
                corrected = True
                suspect = None
            elif suspect is None and release_gain >= _BARRIER_EDM_TOL:
                # An uncommitted feasible trial disproves convergence.
                last_res.success = False
                last_res.status = 0
                last_res.message = "Unresolved interior decrease after a warm step-size stop."
                logger.warning("[minimize] %s", last_res.message)
        if suspect is not None and total_nit < maxiter:
            # Start with order-one slacks in the solver coordinates.
            # Without this change of units, a wide preconditioned
            # parameter can still pin the restart to its old bound.
            indices = np.flatnonzero(last_live)[suspect]
            slopes = last_res.jac[0][suspect]
            factors = np.maximum(_constraint_units(slopes), 1.)
            safe = units[indices] <= np.finfo(float).max / factors
            units[indices[safe]] *= factors[safe]
            lower, upper = comp.lower / units, comp.upper / units
            _solve_once("release", None, maxiter-total_nit, False)
            if last_res.success:
                suspect = _stalled_at_bound(_BARRIER_EDM_TOL)
        if suspect is not None and last_res.success:
            last_res.success = False
            last_res.status = 0
            last_res.message = "Unresolved multiplier sign after constrained minimization."
            logger.warning("[minimize] %s", last_res.message)

    if has_constraints and last_res.success and not corrected and np.any(lower < upper):
        stalled = False
        scales = _barrier_refinement(last_res, lower, upper, last_live)
        if scales is not None and total_nit < maxiter:
            # A single correction with the same objective and bounds,
            # confined to the remaining iteration budget.
            refined = _RefinedCoordinates(preconditioner, x_curr, scales)
            _solve_once("cold", None, maxiter-total_nit, False, refined=refined)
            if last_res.success:
                scales = _barrier_refinement(last_res, lower, upper, last_live)
                # A new multiplier can point to the missing endpoint
                # of a one-sided interval. It then has no finite gap
                # for the barrier test. Check it in this solve's units.
                if scales is None:
                    stalled = _stalled_at_bound(_BARRIER_EDM_TOL, refined) is not None
        unresolved = last_res.success and scales is not None
        if (unresolved or stalled) and total_nit < maxiter:
            corrected = _polish_inequality()
        if stalled and not corrected:
            last_res.success = False
            last_res.status = 0
            last_res.message = "Unresolved multiplier sign after barrier refinement."
            logger.warning("[minimize] %s", last_res.message)

    # Final loss, gradient, optional dense Hessian, and optional postfit KKT analysis
    eff_compute_hessian = (
        bool(compute_postfit) if compute_hessian is None else bool(compute_hessian)
    )
    eff_compute_postfit = bool(compute_postfit) and eff_compute_hessian

    f_final, g_final = eval_loss_grad(x_curr)
    H_final: np.ndarray | None = None
    if eff_compute_hessian:
        if before_hessian is not None:
            before_hessian(x_curr.copy())
        H_final = np.array(
            jax.hessian(total_loss_jax)(jnp.asarray(x_curr, dtype=jnp.float64)),
            dtype=np.float64,
            copy=True,
        ).reshape(n, n)
        H_final = 0.5 * (H_final + H_final.T)
        H_final[~fmask, :] = 0.0
        H_final[:, ~fmask] = 0.0

    raw_opt = getattr(last_res, "optimality", None)
    optimality = (
        float(raw_opt)
        if raw_opt is not None
        else (float(np.max(np.abs(g_final))) if g_final.size else 0.0)
    )
    raw_bp = getattr(last_res, "barrier_parameter", None)
    barrier_parameter = float(raw_bp) if raw_bp is not None else float("nan")
    raw_bt = getattr(last_res, "barrier_tolerance", None)
    barrier_tolerance = float(raw_bt) if raw_bt is not None else float("nan")
    raw_tr = getattr(last_res, "tr_radius", None)
    tr_radius = float(raw_tr) if raw_tr is not None else float("nan")

    raw_v = getattr(last_res, "v", None)
    if raw_v is not None and len(raw_v) > 0:
        v_live = np.concatenate(
            [np.asarray(vi, dtype=np.float64).reshape(-1) for vi in raw_v]
        )
        if last_live is not None and v_live.size == int(np.count_nonzero(last_live)):
            multipliers = np.zeros(len(last_live), dtype=np.float64)
            multipliers[last_live] = v_live
        else:
            multipliers = v_live
    elif has_constraints and comp is not None:
        multipliers = np.zeros(len(comp.lower), dtype=np.float64)
    else:
        multipliers = np.zeros(0, dtype=np.float64)

    if has_constraints:
        multipliers = multipliers / units

    if preconditioner is not None or refined is not None or corrected:
        # Report the same physical KKT residual as an untransformed fit.
        lagrangian = g_final
        if has_constraints and multipliers.size:
            _, jac = eval_c_val_jac(x_curr)
            lagrangian = lagrangian + jac.T @ multipliers
        optimality = float(np.max(np.abs(lagrangian), initial=0.))

    out: dict[str, Any] = {
        "method": str(method),
        "x": x_curr,
        "fun": f_final,
        "grad": g_final,
        "hess": H_final,
        "success": bool(getattr(last_res, "success", False)),
        "status": int(getattr(last_res, "status", -1)),
        "message": str(getattr(last_res, "message", "")),
        "nit": total_nit,
        "nfev": total_nfev,
        "njev": total_njev,
        "nhev": total_nhev,
        "optimality": optimality,
        "barrier_parameter": barrier_parameter,
        "barrier_tolerance": barrier_tolerance,
        "tr_radius": tr_radius,
        "multipliers": multipliers,
        "v": multipliers,
        "loss_history": loss_history,
        "constr_violation": float(getattr(last_res, "constr_violation", 0.0)),
    }
    if warm_info is not None:
        out["warm_start_legs"] = list(warm_info["legs"])
        out["warm_start_releasing"] = list(warm_info["releasing"])
        out["warm_start_barrier"] = float(warm_info["barrier"])

    if has_constraints and comp is not None and eval_c_val_jac is not None:
        c_final, J_final = eval_c_val_jac(x_curr, mask=False)
        violations = _constraint_violation(c_final, comp.lower, comp.upper)
        if not np.isfinite(c_final).all():
            raise ValueError("Non-finite final constraint values")
        if out["success"] and np.any(violations > 0.):
            tol = _constraint_feasibility_tol(c_final, J_final, x_curr, fmask, comp, to_physical)
            if not np.all(violations <= tol):
                out.update(success=False, status=4, message="Final point violates a hard constraint.")
                logger.warning("[minimize] %s", out["message"])
        J_final[:, ~fmask] = 0.
        viol_final = float(np.max(violations, initial=0.))
        out.update(
            constr_violation=viol_final,
            constraint_values=c_final,
            constraint_jacobian=J_final,
            constraint_lower_bounds=comp.lower.copy(),
            constraint_upper_bounds=comp.upper.copy(),
            constraint_labels=list(comp.labels),
        )
        if eff_compute_postfit and H_final is not None:
            out["postfit"] = face_held_covariance(
                g_final,
                H_final,
                c_final,
                J_final,
                lambda v: eval_c_hess(x_curr, v),
                comp.lower,
                comp.upper,
                comp.labels,
                floating_mask=fmask,
                active_tol=active_tol,
            )
        if unresolved and out["success"]:
            # Small errors in SciPy's multipliers can dominate the gap
            # even at a stationary point. Prefer the measured tangent
            # distance after refinement. Without postfit curvature,
            # verify the distance after releasing large gap terms.
            if refined is None:
                bad = True  # no remaining iteration for the refinement
            elif "postfit" in out:
                bad = not 0. <= out["postfit"]["edm_tangent"] < _BARRIER_EDM_TOL
            else:
                # A small multiplier error on a slack bound can
                # outweigh the gap cutoff, particularly when many
                # parameters have positive lower limits. Check the
                # distance without those forces before rejecting.
                bad = False
                if not corrected:
                    drop, gap = _barrier_rows(last_res, lower, upper, last_live, _BARRIER_EDM_TOL)
                    inequalities = lower[last_live] < upper[last_live]
                    force = np.abs(last_res.v[0])
                    charged = inequalities & (force > 0.) & (gap > 0.)
                    retained = 0.
                    if np.count_nonzero(charged) > 1:
                        # The linearized dual bound includes the gaps
                        # of all retained inequality forces. A sign
                        # pointing to an infinite bound cannot be kept.
                        drop |= charged & ~np.isfinite(gap)
                        keep = charged & ~drop
                        terms = np.zeros_like(gap)
                        # Finite retained terms are individually at
                        # most the distance tolerance.
                        terms[keep] = force[keep] * gap[keep]
                        if terms.sum() >= _BARRIER_EDM_TOL:
                            # Keep the strongest forces relative to their
                            # slack first. Order by the log ratio to avoid
                            # overflow. Release tied rows together so that
                            # permuting the bounds cannot change the choice.
                            rows = np.flatnonzero(keep)
                            rank = np.log2(force[rows]) - np.log2(gap[rows])
                            order = np.argsort(-rank)
                            sums = np.cumsum(terms[rows[order]])
                            at = min(np.searchsorted(sums, _BARRIER_EDM_TOL), len(order)-1)
                            drop[rows[rank <= rank[order[at]]]] = True
                        retained = terms[~drop].sum()
                    if drop.any():
                        distance = _release_distance(drop, refined) + retained
                        if _BARRIER_EDM_TOL <= distance < np.inf:
                            # Other slack inequalities can still carry enough
                            # spurious force to dominate the distance. Check
                            # the larger space without any inequality forces,
                            # retaining equalities. A small decrease even there
                            # suffices. Never retry an unconfirmed solve.
                            if np.any(inequalities & ~drop & (last_res.v[0] != 0.)):
                                # Both equations can involve the same
                                # long correlation chain. Give each its
                                # own bounded solve.
                                distance = _release_distance(inequalities, refined)
                        bad = not distance < _BARRIER_EDM_TOL
                        out["nhev"] = total_nhev
            if bad:
                out.update(success=False, status=0, message="Unresolved inequality after constrained minimization.")
                logger.warning("[minimize] %s", out["message"])

    return out


__all__ = [
    "CONSTRAINED_METHODS",
    "WEAKLY_BINDING_DNLL",
    "WARM_INITIAL_BARRIER",
    "WARM_BARRIER_RANGE",
    "WARM_SLACK_FLOOR_REL",
    "WARM_RELEASE_ROUNDS",
    "Constraint",
    "Constraints",
    "BoundsConstraint",
    "Bounds",
    "LinearConstraint",
    "NonlinearConstraint",
    "CompositeConstraint",
    "scipy_supports_slack_override",
    "consistent_slacks",
    "centred_barrier",
    "release_direction",
    "classify_near_rows",
    "releasing_rows",
    "validate_minimizer_method",
    "build_nonlinear_constraints",
    "face_tangent_basis",
    "face_held_inverse",
    "held_directions_in_group",
    "face_held_group_impact",
    "active_faces",
    "face_held_covariance",
    "face_held_impacts",
    "solve_trust_constr",
]
