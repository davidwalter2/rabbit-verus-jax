"""First-order corrections in the fluctuation coordinate of a resolution CF."""

import logging
import numpy as np

from . import _verified_kernels as vk


def _bounded(a, limit, label, name):
    if limit <= 0.:
        return a
    count = np.count_nonzero(np.abs(a) > limit)
    if count:
        logging.getLogger(__name__).info("Unbinned term %s bounds %s for %d of %d candidates",
                                        name, label, count, len(a))
    return np.clip(a, -limit, limit)


def prepare(term, jensen):
    """Tabulate parameter-independent coefficients and spline operators once."""
    rows, aux = term._rows, term._aux
    if term.jensen_mode == "shift":
        raise ValueError("The fluctuation form does not support jensen_mode='shift'")
    mass = rows.get("mass")
    if mass is None:
        if term.vpow is not None:
            raise ValueError("vpow requires the physical corr_mass")
        mass = rows["mobs"] + term.m_ref
    elif term.vpow is not None and np.any(mass <= 0.):
        raise ValueError("vpow requires positive physical corr_mass")
    denom = np.maximum(np.abs(mass), 1.e-9)
    a = np.zeros_like(mass)
    if term.self_consistent_sigma and "a_res" in rows:
        a = rows["a_res"]
    power = term.vpow
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if power is None:
            extra = rows["sigma"] / denom if jensen else 0.
            factor = mass
        else:
            ratio = rows["sigma"] * denom**power / denom
            a = a - power * ratio
            extra = (float(jensen) - .5 * power) * ratio
            factor = mass**(1. - power)
        a = _bounded(a, term.corr_a_max, "slope", term.name)
        g = _bounded(-a + extra, term.corr_coeff_max, "quadratic", term.name)
    if jensen:
        rows["mean_scale"] = factor
    if not np.any(a) and not np.any(g):
        return
    if abs(term.tgrid_stored[0]) > 1.e-12:
        raise ValueError("Active fluctuation correction requires a grid starting at zero")
    from scipy.interpolate import CubicSpline
    basis = CubicSpline(term.tgrid_stored, np.eye(term.nt), axis=0)
    aux["derivatives"] = (basis(aux["t"], 1), basis(aux["t"], 2))
    rows["slope"], rows["quadratic"] = a, g


def correction(rows, aux, real, imag, gaussian):
    """Differentiate the detector resolution before adding the physics kernel."""
    if "slope" not in rows:
        return 0., 0.
    first, second = aux["derivatives"]
    t = aux["t"][None, :]
    # The scalar zero and single-column Gaussian terms broadcast across t.
    r1 = 0. if real is None else real @ first.T
    r2 = 0. if real is None else real @ second.T
    if gaussian is not None:
        r1 = r1 - gaussian[:, None] * t
        r2 = r2 - gaussian[:, None]
    i1 = 0. if imag is None else imag @ first.T
    i2 = 0. if imag is None else imag @ second.T
    r0 = 0. if real is None and gaussian is None else r1[:, :1]
    i0 = 0. if imag is None else i1[:, :1]
    a, g = rows["slope"][:, None], rows["quadratic"][:, None]
    return (vk.cf_fluct_real(a, g, t, r1, i1, i0, i2),
            vk.cf_fluct_imag(a, g, t, r1, i1, r0, r2))
