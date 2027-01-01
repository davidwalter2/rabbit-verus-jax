"""Resolution-class normalization of a truncated mass likelihood."""

import jax
import jax.numpy as jnp
import numpy as np

from . import _verified_kernels as vk

_VECTOR_LIMIT = 1 << 20


def _vector(value, name):
    x = np.asarray(value)
    if x.ndim != 1 or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError(f"Invalid norm {name} vector")
    return x.astype(np.float64, copy=False)


def prepare(term, norm):
    """Resample class tables once onto a fine, positive midpoint grid."""
    if norm is None:
        raise ValueError("norm_window requires norm resolution classes")
    window = _vector(term.norm_window, "window")
    if len(window) != 2 or window[1] <= window[0]:
        raise ValueError("Expected increasing norm_window endpoints")
    term.norm_window = tuple(map(float, window))
    nt = term.norm_tpoints
    if nt < 16:
        raise ValueError("norm_tpoints must be at least 16")
    sigma = _vector(norm["sigma"], "sigma")
    nc = len(sigma)
    if not nc or np.any(sigma <= 0.):
        raise ValueError("Expected positive norm class resolutions")
    cls = np.asarray(norm["class"])
    if (cls.shape != (term.n,) or cls.dtype.kind not in "iu" or nc > np.iinfo(np.int32).max
            or np.any(cls < 0) or np.any(cls >= nc)):
        raise ValueError("Invalid norm class index")
    term._rows["norm_class"] = cls.astype(np.int32)
    dt = float(term.tgrid_stored[-1]) / nt
    mid = (np.arange(nt) + .5) * dt
    if mid[0] <= 0.:
        raise ValueError("Invalid norm midpoint grid")

    tables = dict(sigma=sigma)
    if norm.get("vgf") is not None:
        vgf = _vector(norm["vgf"], "vgf")
        if len(vgf) != nc:
            raise ValueError("Expected one norm vgf per class")
        tables["vgf"] = vgf

    def resample(key, array):
        x = np.asarray(array)
        if (x.ndim != 2 or len(x) != nc or x.shape[1] not in (nt, term.nt)
                or x.dtype.kind not in "iuf" or not np.isfinite(x).all()):
            raise ValueError(f"Invalid norm family table {key}")
        x = x.astype(np.float64, copy=False)
        if x.shape[1] != nt:
            from scipy.interpolate import CubicSpline
            x = CubicSpline(term.tgrid_stored, x, axis=1)(mid)
        return x

    supplied = norm.get("families", ())
    by_name = {f["name"]: f for f in supplied}
    if len(by_name) != len(supplied):
        raise ValueError("Duplicate norm family")
    term._norm_families = []
    names = set()
    for fixed, collection in ((False, term.families), (True, norm.get("fixed", ()))):
        for family in collection:
            name = family["name"]
            kind = family.get("kind", "tab")
            if name in names:
                raise ValueError(f"Duplicate norm family {name}")
            names.add(name)
            source = family if fixed else by_name.pop(name, {})
            if fixed:
                term.norm_fixed.append(dict(name=name, kind=kind))
            entry = dict(name=name, kind=kind, param=None if fixed else family["param"])
            if kind == "gauss":
                if "vgf" not in tables:
                    raise ValueError("Gaussian norm family requires vgf")
            else:
                for comp in ("re", "im"):
                    if not fixed and comp not in family:
                        continue
                    if source.get(comp) is None:
                        if fixed:
                            continue
                        raise ValueError(f"Missing norm {comp} for family {name}")
                    key = f"S_{comp}_{name}"
                    tables[key] = resample(key, source[comp])
                    entry[comp] = key
                if "re" not in entry and "im" not in entry:
                    raise ValueError(f"Missing components of fixed norm family {name}")
            term._norm_families.append(entry)
    if by_name:
        raise ValueError(f"Unknown norm families {sorted(by_name)}")
    if "phi_re" in term._rows:
        raise ValueError("norm_window needs the phik tabulation, not a per-candidate phik_grid")
    if "phik" in term._aux:
        freq, re, im = term._aux["phik"]
        t = mid[None, :] / sigma[:, None]
        if t.max() > freq[-1] * (1. + 1.e-9):
            raise ValueError("Kernel CF table does not cover the norm window grid")
        tables["phire"] = np.interp(t, freq, re)
        tables["phiim"] = np.interp(t, freq, im)
    term._aux["window"] = mid, tables
    term._norm_dt = dt


def integrate(term, values, window, kernel_table=None):
    """One probability per resolution class, shared by all candidate blocks."""
    mid, arrays = window
    shift = term._mass_shift(values)
    lo, hi = term.norm_window

    def evaluate(rows):
        sigma = rows["sigma"][:, None]
        t = mid[None, :] / sigma
        real, imag = 0., 0.
        for family in term._norm_families:
            pname = family["param"]
            k = 1. if pname is None else values[pname]
            if family["kind"] == "gauss":
                real = real + k * vk.cf_resolution_log(rows["vgf"][:, None], mid[None, :])
            if "re" in family:
                real = real + k * rows[family["re"]]
            if "im" in family:
                imag = imag + k * rows[family["im"]]
        if hasattr(term, "_window_material"):
            real, imag = term._window_material(values, rows, mid, real, imag)
        kr, ki = term._kernel_log_cf(values, t, kernel_table)
        if kr is not None:
            real = real + kr
        if ki is not None:
            imag = imag + ki
        if term.norm_window_sigma:
            left, right = lo * sigma, hi * sigma
        else:
            left, right = lo - term.m_ref, hi - term.m_ref
        if shift is not None:
            left, right = left - shift, right - shift
        g = vk.cf_window_integrand(t, mid, left, right, real, imag,
                                    rows.get("phire", 1.), rows.get("phiim", 0.))
        return jnp.sum(g, axis=-1) * (term._norm_dt / np.pi)

    if max(x.size for x in arrays.values()) <= _VECTOR_LIMIT and len(arrays["sigma"]) * len(mid) <= _VECTOR_LIMIT:
        return evaluate(arrays)

    @jax.checkpoint
    def single(row):
        return evaluate({key: a[None] for key, a in row.items()})[0]
    return jax.lax.map(single, arrays)


def from_card(config, families, data):
    """Move resolution columns out of the card record before term validation."""
    fixed = config.pop("norm_fixed", ())
    if "norm_sigma" not in data:
        if config.get("norm_window") is not None or fixed:
            raise ValueError("Missing norm_sigma in unbinned term")
        return None
    if "norm_class" not in data:
        raise ValueError("Missing norm_class in unbinned term")
    norm = dict(sigma=data.pop("norm_sigma"), vgf=data.pop("norm_vgf", None),
                families=[], fixed=[])
    norm["class"] = data.pop("norm_class")
    for dest, items in (("families", families), ("fixed", fixed)):
        for family in items:
            kind = family.get("kind", "tab")
            if dest == "families" and kind == "gauss":
                continue
            entry = dict(name=family["name"], kind=kind)
            for comp in ("re", "im"):
                key = f"S_{comp}_{entry['name']}_norm"
                if key in data:
                    entry[comp] = data.pop(key)
            norm[dest].append(entry)
    return norm
