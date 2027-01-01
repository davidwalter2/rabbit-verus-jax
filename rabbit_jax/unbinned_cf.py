"""Single-host characteristic-function mass likelihoods.

Only names, dimensions and configuration travel with a traced function.
Candidate columns and tables are arguments, so changing a dataset does
not turn those arrays into HLO constants.
"""
import logging
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import _verified_kernels as vk
from . import cf_fluctuation, cf_material, cf_window

logger = logging.getLogger(__name__)


ALPHA_UNIT = FBKG_UNIT = 1.e-3
FLOOR_SCALE = 1.e-9
SIGMA_FLOOR = .2


class PhysicsKernel:
    kind = "base"
    param_names = ()

    def log_cf(self, values, t_abs):
        return None, None

    def mass_shift(self, values):
        return None

    def config(self):
        return {"type": self.kind}


class DeltaKernel(PhysicsKernel):
    kind = "delta"


class BreitWignerKernel(PhysicsKernel):
    kind = "breitwigner"

    def __init__(self, width_param, mass_param=None, width_unit=1.0, mass_unit=1.0):
        self.width_param = width_param
        self.mass_param = mass_param
        self.width_unit = float(width_unit)
        self.mass_unit = float(mass_unit)
        self.param_names = tuple(p for p in (mass_param, width_param) if p is not None)

    def log_cf(self, values, t_abs):
        gamma = values[self.width_param] * self.width_unit
        return -0.5 * gamma * t_abs, None

    def mass_shift(self, values):
        if self.mass_param is None:
            return None
        return values[self.mass_param] * self.mass_unit

    def config(self):
        return {
            "type": self.kind,
            "width_param": self.width_param,
            "mass_param": self.mass_param,
            "width_unit": self.width_unit,
            "mass_unit": self.mass_unit,
        }


class TabulatedLineshapeKernel(PhysicsKernel):
    """An external, JAX-compatible log characteristic function."""
    kind = "tabulated"

    def __init__(self, param_names=None, provider=None):
        if isinstance(provider, dict):
            from rabbit.lineshapes import make_provider

            provider = make_provider(provider)
        self.provider = provider

        own = getattr(provider, "param_names", None)
        if param_names is None:
            if own is None:
                raise ValueError(
                    "TabulatedLineshapeKernel needs param_names, or a provider "
                    "that declares its own param_names"
                )
            param_names = own
        elif own is not None and tuple(param_names) != tuple(own):
            raise ValueError(
                f"TabulatedLineshapeKernel: param_names {tuple(param_names)} "
                f"disagree with the provider's {tuple(own)}"
            )
        self.param_names = tuple(param_names)

    def log_cf(self, values, t_abs):
        if self.provider is None:
            raise NotImplementedError(
                "TabulatedLineshapeKernel is an interface stub: supply a "
                "provider(values, t_abs) -> (re, im) returning the log-CF of "
                "the numerical lineshape (see the class docstring)."
            )
        return self.provider(values, t_abs)

    def config(self):
        cfg = {"type": self.kind, "param_names": list(self.param_names)}
        provider_config = getattr(self.provider, "config", None)
        if callable(provider_config):
            cfg["provider"] = provider_config()
        return cfg


# ---------------------------------------------------------------------------


class BackgroundPdf:
    kind = "base"
    param_names = ()

    def __init__(self, window):
        self.window = tuple(map(float, window))
        if len(self.window) != 2 or not np.all(np.isfinite(self.window)) or self.width <= 0.:
            raise ValueError("Invalid mass window for background")

    @property
    def width(self):
        return self.window[1] - self.window[0]

    def pdf(self, values, m):
        raise NotImplementedError

    def config(self):
        return {"type": self.kind, "window": list(self.window)}


class UniformBackground(BackgroundPdf):
    kind = "uniform"

    def pdf(self, values, m):
        return jnp.array(1. / self.width, dtype=m.dtype)


class BernsteinBackground(BackgroundPdf):
    kind = "bernstein"

    def __init__(self, window, param_names):
        super().__init__(window)
        self.param_names = tuple(param_names)
        self.degree = len(self.param_names) - 1
        if self.degree < 0:
            raise ValueError("BernsteinBackground needs at least one coefficient")
        n = self.degree
        self._binom = np.array([float(math.comb(n, k)) for k in range(n + 1)])

    def pdf(self, values, m):
        x = jnp.clip((m - self.window[0]) / self.width, 0., 1.)
        coeff = jax.nn.softplus(jnp.stack([values[p] for p in self.param_names]))
        result = sum(c * self._binom[k] * x**k * (1. - x)**(self.degree-k)
                     for k, c in enumerate(coeff))
        return result / (self.width * jnp.mean(coeff))

    def config(self):
        cfg = super().config()
        # THE KEY IS THE CONSTRUCTOR ARGUMENT'S NAME.  `_make_background`
        # splats the stored dict into the class, so a key that does not match
        # the signature makes the card unreadable (`TypeError` at load), and a
        # card is only ever read back.  Same convention as
        # `TabulatedLineshapeKernel.config()`.
        cfg["param_names"] = list(self.param_names)
        return cfg


_BACKGROUNDS = {
    "uniform": UniformBackground,
    "bernstein": BernsteinBackground,
}
_KERNELS = {
    "delta": DeltaKernel,
    "breitwigner": BreitWignerKernel,
    "tabulated": TabulatedLineshapeKernel,
}


def _make_kernel(cfg):
    cfg = dict(cfg or {"type": "delta"})
    typ = cfg.pop("type")
    if typ not in _KERNELS:
        raise ValueError(f"unknown physics kernel type '{typ}'")
    return _KERNELS[typ](**cfg)


def _make_background(cfg):
    cfg = dict(cfg or {"type": "uniform", "window": [0.0, 1.0]})
    typ = cfg.pop("type")
    if typ not in _BACKGROUNDS:
        raise ValueError(f"unknown background type '{typ}'")
    return _BACKGROUNDS[typ](**cfg)




def _clip(x, lo, hi):
    """Match the input-side derivative of clip_by_value at both limits."""
    return jnp.where(x < lo, lo, jnp.where(x > hi, hi, x))


def _uniform_phi(t, table):
    freq, re, im = table
    dt = (freq[-1] - freq[0]) / (freq.size - 1)
    u = (_clip(t, freq[0], freq[-1]) - freq[0]) / dt
    i = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, freq.size - 2)
    def interp(x):
        return x[i] + (x[i+1] - x[i]) * (u - i)
    return interp(re), interp(im)


def _numeric(name, value, shape, *, dtype=None):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name}, expected finite real array of shape {shape}")
    return a.astype(dtype, copy=False) if dtype is not None else a


def _jacobian(jac, n, p):
    indices, coefficients, shape = map(np.asarray, jac)
    if (p == 0 or shape.dtype.kind not in "iu" or not np.array_equal(shape, [n, p])
            or indices.dtype.kind not in "iu" or indices.shape != (coefficients.size, 2)
            or np.any(indices < 0) or np.any(indices >= shape)):
        raise ValueError("Invalid sparse Jacobian or jac_params")
    values = _numeric("jac_values", coefficients, (len(indices),), dtype=np.float64)
    return indices.astype(np.int64, copy=False), values


class MassCFTerm:
    """Candidate likelihood with bounded-size Fourier quadrature blocks."""
    kind = "MassCF"

    def __init__(
        self,
        name,
        sigma,
        mobs,
        tgrid,
        families,
        vgf=None,
        phik=None,
        phik_grid=None,
        kernel=None,
        background=None,
        m_ref=0.0,
        scale_param=None,
        scale_unit=ALPHA_UNIT,
        bkg_frac_param=None,
        bkg_frac=0.0,
        bkg_frac_unit=FBKG_UNIT,
        jac=None,
        jac_params=(),
        jac_dense=None,
        floor="softplus",
        floor_scale=FLOOR_SCALE,
        chunk=32768,
        weights=None,
        a_res=None,
        self_consistent_sigma=True,
        jensen_s2=None,
        jensen_mode="exact",
        jensen_scale=1.0,
        jensen_disc_floor=0.1,
        corr_clip=0.0,
        corr_form="residual",
        corr_coeff_max=0.08,
        corr_a_max=0.0,
        corr_mass=None,
        vpow=None,
        sigma_floor=SIGMA_FLOOR,
        norm_window=None,
        norm_window_sigma=False,
        norm_tpoints=8192,
        upsample=1,
        norm=None,
        channel=None,
        dtype=np.float64,
        param_defaults=None,
        param_prior_sigmas=None,
        param_prior_means=None,
        param_is_poi=None,
    ):
        self.name, self.channel = name, channel
        self.dtype = np.dtype(dtype)
        self.npdt = self.dtype.type
        self.m_ref = float(m_ref)
        self.scale_param = scale_param
        self.scale_unit = float(scale_unit)
        self.bkg_frac_param = bkg_frac_param
        self.bkg_frac = float(bkg_frac)
        self.bkg_frac_unit = float(bkg_frac_unit)
        self.floor = floor
        self.floor_scale = float(floor_scale)
        self.self_consistent_sigma = bool(self_consistent_sigma)
        self.sigma_floor = float(sigma_floor)
        self.kernel = kernel if kernel is not None else DeltaKernel()
        self.background = (
            background
            if background is not None
            else UniformBackground((m_ref - 0.5, m_ref + 0.5))
        )
        self.jac_params = list(jac_params)

        if self.dtype != np.float64:
            raise ValueError("MassCF requires float64 parameter precision")
        sigma = np.asarray(sigma)
        if sigma.ndim != 1:
            raise ValueError("Expected a vector of candidate resolutions")
        self.n = len(sigma)
        shape = (self.n,)
        sigma = _numeric("sigma", sigma, shape, dtype=np.float64)
        if np.any(sigma <= 0.):
            raise ValueError("sigma must be positive")
        mobs = _numeric("mobs", mobs, shape, dtype=np.float64)
        rows = dict(mobs=mobs, sigma=sigma)
        aux = {}
        self._rows, self._aux = rows, aux
        self.rechunk(chunk)
        self.upsample = int(upsample)
        t = np.asarray(tgrid, np.float64)
        if (t.ndim != 1 or len(t) < 2 or t[0] < 0. or not np.isfinite(t).all()
                or np.any(np.diff(t) <= 0.) or self.upsample < 1):
            raise ValueError("Invalid frequency grid or upsample factor")
        self.nt = len(t)
        self.tgrid_stored = t
        if self.upsample > 1:
            from scipy.interpolate import CubicSpline
            fine = np.linspace(t[0], t[-1], (self.nt - 1) * self.upsample + 1)
            aux["up"] = CubicSpline(t, np.eye(self.nt), axis=0)(fine)
            t = fine
        self.nt_int = len(t)
        aux["t"] = t
        aux["dt"] = np.diff(t)
        self.corr_form = corr_form
        self.corr_coeff_max, self.corr_a_max = float(corr_coeff_max), float(corr_a_max)
        self.corr_clip = float(corr_clip)
        self.vpow = None if vpow is None else float(vpow)
        if isinstance(self.kernel, TabulatedLineshapeKernel):
            from rabbit.lineshapes import ZGammaLineshape

            provider = self.kernel.provider
            if isinstance(provider, ZGammaLineshape) and provider.vpow != self.vpow:
                raise ValueError(
                    f"Unbinned term {self.name!r}: ZGammaLineshape and MassCFTerm must use "
                    f"the same vpow (provider={provider.vpow!r}, term={self.vpow!r})"
                )
            if self.n and type(provider) is ZGammaLineshape:
                # A production FSR table can approach 1 GiB. Keep it out of
                # the compiled program even if JAX was imported before Rabbit.
                aux["lineshape"] = provider.cf_operands()
        self.jensen_mode, self.jensen_scale = jensen_mode, float(jensen_scale)
        self.jensen_disc_floor = float(jensen_disc_floor)
        self.norm_window = norm_window
        self.norm_window_sigma = bool(norm_window_sigma)
        self.norm_tpoints = int(norm_tpoints)
        self.norm_fixed = []
        if norm_window is None and norm is not None:
            raise ValueError("Resolution classes require norm_window")
        if corr_form not in ("residual", "fluctuation"):
            raise ValueError("Expected residual or fluctuation for corr_form")
        if self.vpow is not None and (corr_form != "fluctuation" or not np.isfinite(self.vpow)):
            raise ValueError("vpow requires a finite exponent and corr_form='fluctuation'")
        if not np.isfinite([self.corr_a_max, self.corr_coeff_max]).all():
            raise ValueError("Correction bounds must be finite")
        if jensen_mode not in ("off", "shift", "exact"):
            raise ValueError("Invalid jensen_mode")
        if floor not in (None, "none", "raw", "clip", "softplus"):
            raise ValueError("Invalid density floor")
        scales = [self.sigma_floor, self.floor_scale, self.jensen_disc_floor]
        if (not np.all(np.isfinite(scales + [self.corr_clip, self.jensen_scale, self.m_ref,
                self.scale_unit, self.bkg_frac_unit, self.bkg_frac]))
                or min(scales) <= 0. or self.corr_clip < 0.):
            raise ValueError("Invalid mass likelihood scale, floor or correction")
        for key, column in (("weights", weights), ("a_res", a_res), ("vgf", vgf),
                            ("s2", jensen_s2), ("mass", corr_mass)):
            if column is not None:
                rows[key] = _numeric(key, column, shape, dtype=np.float64)
        if jensen_s2 is not None and np.any(rows["s2"] < 0.):
            raise ValueError("jensen_s2 must be nonnegative")
        self._prepare_corrections()
        self.families = []
        for fam in families:
            item = dict(name=fam["name"], param=fam["param"], kind=fam.get("kind", "tab"))
            if item["kind"] == "gauss":
                if vgf is None:
                    raise ValueError("Gaussian family requires vgf")
            else:
                for part in ("re", "im"):
                    if fam.get(part) is not None:
                        key = f"S_{part}_{item['name']}"
                        if key in rows:
                            raise ValueError(f"Duplicate family table {key}")
                        rows[key] = _numeric(key, fam[part], (self.n, self.nt))
                        item[part] = key
                if not {"re", "im"}.intersection(item):
                    raise ValueError(f"Missing components for {item['name']}")
            self.families.append(item)
        if phik_grid is not None:
            if self.upsample > 1 or self._dyn_sigma or phik is not None:
                raise ValueError("phik_grid cannot serve a moving or upsampled grid")
            rows["phi_re"], rows["phi_im"] = (
                _numeric("phik_grid", v, (self.n, self.nt), dtype=np.float64) for v in phik_grid)
        elif phik is not None:
            tt, re, im = phik
            if len(tt) < 2:
                raise ValueError("Kernel CF table too short")
            tab = tuple(_numeric("phik", v, (len(tt),), dtype=np.float64) for v in phik)
            step = np.diff(tab[0])
            if np.any(step <= 0.):
                raise ValueError("Kernel CF table must have increasing frequencies")
            if (self.upsample > 1 or self._dyn_sigma) and not np.allclose(step, step[0]):
                raise ValueError("A moving grid requires a uniformly spaced kernel CF table")
            aux["phik"] = tab
        if norm_window is not None:
            cf_window.prepare(self, norm)
        if jac is not None:
            aux["jac"] = _jacobian(jac, self.n, len(self.jac_params))

        names = []
        if scale_param is not None:
            names.append(scale_param)
        for f in self.families:
            if f["param"] not in names:
                names.append(f["param"])
        for p in self._extra_param_names():
            if p not in names:
                names.append(p)
        for p in self.kernel.param_names:
            if p not in names:
                names.append(p)
        for p in self.background.param_names:
            if p not in names:
                names.append(p)
        if bkg_frac_param is not None and bkg_frac_param not in names:
            names.append(bkg_frac_param)
        for p in self.jac_params:
            if p not in names:
                names.append(p)
        self.param_names = names

        npar = len(names)
        self.param_defaults = (
            np.zeros(npar) if param_defaults is None else np.asarray(param_defaults)
        )
        self.param_prior_sigmas = (
            np.full(npar, np.nan)
            if param_prior_sigmas is None
            else np.asarray(param_prior_sigmas)
        )
        self.param_prior_means = (
            self.param_defaults.copy()
            if param_prior_means is None
            else np.asarray(param_prior_means)
        )
        self.param_is_poi = (
            np.zeros(npar, dtype=np.int8)
            if param_is_poi is None
            else np.asarray(param_is_poi).astype(np.int8)
        )
        for arr, label in (
            (self.param_defaults, "param_defaults"),
            (self.param_prior_sigmas, "param_prior_sigmas"),
            (self.param_prior_means, "param_prior_means"),
            (self.param_is_poi, "param_is_poi"),
        ):
            if arr.shape != (npar,):
                raise ValueError(
                    f"{label} has shape {arr.shape}, expected {(npar,)} for "
                    f"parameters {names}"
                )

    # -- internals ---------------------------------------------------------
    def _prepare_corrections(self):
        rows = self._rows
        self._jensen = (self.jensen_mode != "off" and self.jensen_scale != 0.
                        and "s2" in rows and bool(np.any(rows["s2"])))
        if self.corr_form == "fluctuation":
            cf_fluctuation.prepare(self, self._jensen)
            self._jensen = False
        if self._jensen:
            rows.setdefault("mass", rows["mobs"] + self.m_ref)
            if self.jensen_mode == "exact" and np.any(rows["mass"] == 0.):
                raise ValueError("Jensen correction needs nonzero masses")
        self._dyn_sigma = (self.corr_form == "residual" and "a_res" in rows
                           and self.self_consistent_sigma
                           and bool(np.any(rows["a_res"])))

    def _extra_param_names(self):
        """Parameter names a subclass contributes (see ``MaterialCFTerm``)."""
        return ()

    @property
    def nparams(self):
        return len(self.param_names)

    def rechunk(self, chunk):
        if int(chunk) < 1:
            raise ValueError("chunk must be positive")
        self.chunk = min(int(chunk), self.n) if self.n else 1
        self.nchunk = (self.n + self.chunk - 1) // self.chunk
        return self

    graph_chunkable = True

    @property
    def chunk_mode(self):
        return getattr(self, "_chunk_mode", "graph")

    @chunk_mode.setter
    def chunk_mode(self, mode):
        if mode not in (None, "graph", "eager"):
            raise ValueError("Expected graph or eager for unbinnedChunkMode")
        self._chunk_mode = mode or "graph"

    def operands(self):
        return jax.tree_util.tree_map(jnp.asarray, (self._rows, self._aux))

    def _norm_z(self, values, aux=None):
        if aux is None:
            window = jax.tree_util.tree_map(jnp.asarray, self._aux["window"])
        else:
            window = aux["window"]
        table = None if aux is None else aux.get("kernel_table")
        return cf_window.integrate(self, values, window, table)

    def _kernel_log_cf(self, values, t, table):
        if table is not None:
            return self.kernel.provider.log_cf_from_table(table, t)
        return self.kernel.log_cf(values, t)

    def _mass_shift(self, values):
        """Predicted mass minus ``m_ref``: the scalar (candidate-independent) part."""
        shift = None
        if self.scale_param is not None:
            shift = values[self.scale_param] * self.npdt(self.scale_unit * self.m_ref)
        dm = self.kernel.mass_shift(values)
        if dm is not None:
            shift = dm if shift is None else shift + dm
        return shift

    def _residual(self, values, rows):
        shift = self._mass_shift(values)
        delta = rows["mobs"]
        if shift is not None:
            delta = delta - shift
        if "jac_shift" in rows:
            delta = delta - rows["jac_shift"]
        logjac = 0.
        sigma = rows["sigma"]

        def bound(x):
            if self.corr_clip <= 0.:
                return x
            bound = self.corr_clip * sigma
            return _clip(x, -bound, bound)

        if "mean_scale" in rows:
            delta = vk.cf_fluct_delta(delta, .5 * self.jensen_scale, rows["s2"], rows["mean_scale"])
        if self._jensen:
            s2 = self.jensen_scale * rows["s2"]
            mass = rows["mass"]
            if self.jensen_mode == "shift":
                delta = delta - 1.5*s2*mass
            else:
                dc = bound(delta)
                disc = vk.cf_jensen_disc(dc, mass, s2, self.jensen_disc_floor)
                logjac = vk.cf_jensen_logjac(disc, (delta != dc).astype(self.dtype))
                delta = vk.cf_jensen_residual(disc, mass, delta - dc)
        if self._dyn_sigma:
            corrected = sigma - rows["a_res"] * bound(delta)
            limit = self.sigma_floor * sigma
            sigma = jnp.where(corrected < limit, limit, corrected)
        return delta, sigma, logjac

    def _exponent(self, values, rows, aux):
        gaussian = re = im = None
        for fam in self.families:
            k = values[fam["param"]]
            if fam["kind"] == "gauss":
                v = k * rows["vgf"]
                gaussian = v if gaussian is None else gaussian + v
            for c in ("re", "im"):
                if c in fam:
                    v = k * rows[fam[c]].astype(self.dtype)
                    if c == "re":
                        re = v if re is None else re + v
                    else:
                        im = v if im is None else im + v
        if isinstance(self, cf_material.MaterialMixin):
            re, im, gaussian = self._add_material(values, rows, aux, re, im, gaussian)
        wr, wi = cf_fluctuation.correction(rows, aux, re, im, gaussian)
        if "up" in aux:
            if re is not None:
                re = re @ aux["up"].T
            if im is not None:
                im = im @ aux["up"].T
        if gaussian is not None:
            g = vk.cf_resolution_log(gaussian[:, None], aux["t"][None, :])
            re = g if re is None else re + g
        return (0. if re is None else re), (0. if im is None else im), wr, wi

    def _density(self, values, rows, aux):
        delta, sigma, logjac = self._residual(values, rows)
        t = aux["t"][None, :] / sigma[:, None]
        sr, si, wr, wi = self._exponent(values, rows, aux)
        kr, ki = self._kernel_log_cf(values, t, aux.get("kernel_table"))
        if kr is not None:
            sr = sr + kr
        if ki is not None:
            si = si + ki
        if "phik" in aux:
            freq, re, im = aux["phik"]
            if self._dyn_sigma or self.upsample > 1:
                pr, pi = _uniform_phi(t, aux["phik"])
            else:
                pr, pi = jnp.interp(t, freq, re), jnp.interp(t, freq, im)
        else:
            pr, pi = rows.get("phi_re", 1.), rows.get("phi_im", 0.)
        val = vk.cf_mass_integrand(t, delta[:, None], sr, si, pr, pi, wr, wi)
        integral = jnp.sum(aux["dt"] * (val[:, 1:] + val[:, :-1]) * .5, axis=1)
        return integral / (np.pi * sigma), logjac

    def _mixture(self, values, rows, signal):
        if self.floor == "softplus":
            signal = vk.cf_soft_floor(signal, self.floor_scale)
        elif self.floor == "clip":
            signal = jnp.where(signal < 0., 0., signal)
        if self.bkg_frac_param is None and self.bkg_frac == 0.:
            return signal
        frac = (self.bkg_frac if self.bkg_frac_param is None
                else values[self.bkg_frac_param] * self.bkg_frac_unit)
        background = self.background.pdf(values, rows["mobs"] + self.m_ref)
        return vk.cf_mixture(signal, background, frac)

    def _setup(self, params, buffers):
        params = jnp.asarray(params, dtype=self.dtype)
        if params.shape != (self.nparams,):
            raise ValueError(f"Expected {self.nparams} parameters for unbinned term {self.name}")
        values = {name: params[i] for i, name in enumerate(self.param_names)}
        rows, aux = self.operands() if buffers is None else buffers
        if "lineshape" in aux:
            # Keep the shared FFT local to this call, outside the chunk loop.
            table = self.kernel.provider.cf_tab_ext(values, **aux["lineshape"])
            aux = dict(aux, kernel_table=table)
        if "jac" in aux:
            ids, coeff = aux["jac"]
            theta = jnp.stack([values[p] for p in self.jac_params])
            shift = jnp.zeros(self.n, dtype=self.dtype).at[ids[:, 0]].add(coeff * theta[ids[:, 1]])
            rows = dict(rows, jac_shift=shift)
        return values, rows, aux

    def nll(self, params, full_nll=False, *, buffers=None):
        """Accumulate the likelihood in blocks, rematerializing for reverse AD."""
        values, rows, aux = self._setup(params, buffers)
        zero = jnp.zeros((), dtype=self.dtype)
        if not self.n:
            return zero
        z = self._norm_z(values, aux) if self.norm_window is not None else None

        def step(i, total):
            first = i * self.chunk
            # Cover a partial tail by backing up one tile and masking the
            # overlap. Every input row, including masked padding, is valid.
            lo = jnp.minimum(first, self.n - self.chunk)
            chunk = jax.tree_util.tree_map(
                lambda a: jax.lax.dynamic_slice_in_dim(a, lo, self.chunk), rows)
            signal, logjac = self._density(values, chunk, aux)
            if z is not None:
                prob = z[chunk["norm_class"]]
                signal = vk.cf_conditional_density(signal, prob)
            density = self._mixture(values, chunk, signal)
            losses = vk.cf_candidate_nll(density, logjac, chunk.get("weights", 1.))
            valid_density = (density > 0.) & jnp.isfinite(density)
            if z is not None:
                valid_density &= (prob > 0.) & jnp.isfinite(prob)
            losses = jnp.where(valid_density, losses, jnp.inf)
            valid = lo + jnp.arange(self.chunk) >= first
            return total + jnp.sum(jnp.where(valid, losses, 0.))

        step = jax.checkpoint(step, prevent_cse=False)
        if self.chunk_mode == "eager":
            total = zero
            for i in range(self.nchunk):
                total = step(i, total)
            return total
        return jax.lax.fori_loop(0, self.nchunk, step, zero)

    def raw_density(self, params):
        values, rows, aux = self._setup(params, None)
        result = []
        for lo in range(0, self.n, self.chunk):
            block = {key: a[lo:lo+self.chunk] for key, a in rows.items()}
            result.append(self._density(values, block, aux)[0])
        return jnp.concatenate(result) if result else jnp.empty(0, dtype=self.dtype)

    def config(self):
        """JSON-serialisable structural description (written to the datacard)."""
        return {
            "kind": self.kind,
            "channel": self.channel,
            "m_ref": self.m_ref,
            "scale_param": self.scale_param,
            "scale_unit": self.scale_unit,
            "bkg_frac_param": self.bkg_frac_param,
            "bkg_frac": self.bkg_frac,
            "bkg_frac_unit": self.bkg_frac_unit,
            "floor": self.floor,
            "floor_scale": self.floor_scale,
            "self_consistent_sigma": self.self_consistent_sigma,
            "jensen_mode": self.jensen_mode,
            "jensen_scale": self.jensen_scale,
            "jensen_disc_floor": self.jensen_disc_floor,
            "corr_clip": self.corr_clip,
            "corr_form": self.corr_form,
            "corr_coeff_max": self.corr_coeff_max,
            "corr_a_max": self.corr_a_max,
            "vpow": self.vpow,
            "sigma_floor": self.sigma_floor,
            "chunk": self.chunk,
            "norm_window": None if self.norm_window is None else list(self.norm_window),
            "norm_window_sigma": self.norm_window_sigma,
            "norm_tpoints": self.norm_tpoints,
            "upsample": self.upsample,
            "families": [
                {"name": f["name"], "param": f["param"], "kind": f["kind"]}
                for f in self.families
            ],
            "kernel": self.kernel.config(),
            "background": self.background.config(),
            "jac_params": list(self.jac_params),
            **({"norm_fixed": list(self.norm_fixed)} if self.norm_fixed else {}),
        }



class MaterialCFTerm(cf_material.MaterialMixin, MassCFTerm):
    """Mass likelihood with physical material, hit and beam resolution parameters."""
    kind = "MaterialCF"


def from_record(record):
    """Bind HDF5 columns to the evaluator without duplicating candidate tables."""
    from .unbinned_io import TermRecord
    if not isinstance(record, TermRecord):
        if not isinstance(record, MassCFTerm):
            raise TypeError("Expected an unbinned term or a card record")
        return record
    cfg = record.config()
    data = dict(record.datasets)
    kind = cfg.pop("kind", "MassCF")
    if kind not in ("MassCF", "MaterialCF"):
        raise NotImplementedError(f"Unsupported unbinned likelihood {kind!r}")
    families = []
    for f in cfg.pop("families"):
        item = dict(f)
        for comp in ("re", "im"):
            key = f"S_{comp}_{f['name']}"
            if key in data:
                item[comp] = data.pop(key)
        families.append(item)
    extras = {"norm": cf_window.from_card(cfg, families, data)}
    if kind == "MaterialCF":
        extras.update(cf_material.from_card(cfg, data, extras["norm"]))
    for key, fields in (("phik", ("phik_t", "phik_re", "phik_im")),
                        ("phik_grid", ("phik_grid_re", "phik_grid_im")),
                        ("jac", ("jac_indices", "jac_values", "jac_shape"))):
        if any(field in data for field in fields):
            if not all(field in data for field in fields):
                raise ValueError(f"Incomplete {key} for {record.name}")
            extras[key] = tuple(data.pop(field) for field in fields)
    for key in ("sigma", "mobs", "tgrid", "vgf", "weights", "a_res", "jensen_s2", "corr_mass"):
        if key in data:
            extras[key] = data.pop(key)
    if data:
        raise ValueError(f"Unexpected unbinned datasets in {record.name}: {sorted(data)}")
    term_type = MaterialCFTerm if kind == "MaterialCF" else MassCFTerm
    term = term_type(
        record.name, families=families, kernel=_make_kernel(cfg.pop("kernel", None)),
        background=_make_background(cfg.pop("background", None)),
        param_defaults=record.param_defaults, param_prior_sigmas=record.param_prior_sigmas,
        param_prior_means=record.param_prior_means, param_is_poi=record.param_is_poi, **extras, **cfg)
    if term.param_names != record.param_names:
        raise ValueError(f"Inconsistent parameter order for {record.name}: "
                         f"{record.param_names} vs {term.param_names}")
    return term


def _configure(record, form, a_max, coeff_max):
    """Resolve model overrides before tracing. Never mutate a reusable input record."""
    from copy import copy
    from dataclasses import replace
    from .unbinned_io import TermRecord

    stored = isinstance(record, TermRecord)
    if not stored and not isinstance(record, MassCFTerm):
        raise TypeError("Expected an unbinned term or a card record")
    if stored:
        cfg = record.config()
        kernel = (cfg.get("kernel") or {}).get("type", "delta")
        original, vpow = cfg.get("corr_form", "residual"), cfg.get("vpow")
    else:
        kernel = record.kernel.kind
        original, vpow = record.corr_form, record.vpow
    if original not in ("residual", "fluctuation"):
        raise ValueError(f"Unsupported correction form {original!r}")
    target = original
    if vpow is None:
        if form == "auto" and kernel == "delta":
            target = "residual"
        elif form in ("residual", "fluctuation"):
            target = form
    changes = {}
    if target != original:
        logger.info("Unbinned term %s (%s kernel) switches from %s to %s corrections",
                    record.name, kernel, original, target)
        changes["corr_form"] = target
    for k, v in (("corr_a_max", a_max), ("corr_coeff_max", coeff_max)):
        if v is not None:
            changes[k] = float(v)
            logger.info("Unbinned term %s uses %s=%g from the fit options", record.name, k, v)
    if stored:
        return from_record(replace(record, structure=dict(cfg, **changes)))
    bound = copy(record)
    if changes:
        # A shallow copy shares the immutable source columns, including the
        # potentially large detector tables. Rebuild only derived corrections.
        bound._rows = record._rows.copy()
        bound._aux = record._aux.copy()
        for key in ("slope", "quadratic", "mean_scale"):
            bound._rows.pop(key, None)
        bound._aux.pop("derivatives", None)
        for key, value in changes.items():
            setattr(bound, key, value)
        bound._prepare_corrections()
        if bound._dyn_sigma and "phi_re" in bound._rows:
            raise ValueError("A moving resolution requires the phik tabulation, not phik_grid")
        if bound._dyn_sigma and "phik" in bound._aux:
            dt = np.diff(bound._aux["phik"][0])
            if not np.allclose(dt, dt[0]):
                raise ValueError("A moving grid requires a uniformly spaced kernel CF table")
    return bound


def bind(records, parms, *, chunk=0, mode="graph", delta_form="auto",
         corr_a_max=None, corr_coeff_max=None):
    """Resolve the local parameter order against the full fit coordinates."""
    if delta_form not in ("auto", "off", "residual", "fluctuation"):
        raise ValueError("Invalid unbinnedDeltaKernelForm")
    if any(v is not None and (not np.isfinite(v) or v < 0.)
           for v in (corr_a_max, corr_coeff_max)):
        raise ValueError("Unbinned correction overrides must be finite and non-negative")
    if not records:
        return []
    lookup = {name: i for i, name in enumerate(np.asarray(parms).astype(str))}
    if len(lookup) != len(parms):
        raise ValueError("Duplicate fit parameters when resolving unbinned terms")
    terms = []
    for record in records:
        term = _configure(record, delta_form, corr_a_max, corr_coeff_max)
        term.chunk_mode = mode
        if chunk:
            term.rechunk(chunk)
        try:
            positions = [lookup[p] for p in term.param_names]
        except KeyError as exc:
            raise ValueError(f"Missing parameter {exc} for {term.name}. "
                             "Declare it with --paramModel UnbinnedParams.") from exc
        terms.append((term, np.asarray(positions, dtype=np.int64)))
    return terms


def compute_unbinned_nll(terms, x, buffers):
    return sum(term.nll(x[idx], buffers=buf) for (term, idx), buf in zip(terms, buffers, strict=True))
