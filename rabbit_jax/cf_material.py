"""Sparse material, sensor and beam contributions to the resolution exponent.

Candidate CSR tables stay flat. Each traced block gathers a fixed-width
window and masks rows outside the actual candidate interval at the tail.
"""

import jax
import jax.numpy as jnp
import numpy as np

from . import _verified_kernels as vk


BEAM3_ROLES = ("width_x", "width_y", "corr_xy", "tilt_x", "tilt_y")


def _array(label, a, shape, dtype=np.float64):
    x = np.asarray(a)
    if x.shape != shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError(f"Invalid {label}, expected finite array of shape {shape}")
    return x if dtype is None else x.astype(dtype, copy=False)


def _units(label, a, n):
    return np.ones(n) if a is None else _array(label, a, (n,))


def _csr(label, n, ncols, ptr, ids):
    p, i = np.asarray(ptr), np.asarray(ids)
    if (p.shape != (n+1,) or p.dtype.kind not in "iu" or p[0] != 0
            or np.any(p[1:] < p[:-1]) or i.ndim != 1 or p[-1] != len(i)):
        raise ValueError(f"Invalid {label} CSR offsets")
    if max(n, ncols, len(i)) > np.iinfo(np.int32).max:
        raise OverflowError(f"{label} indices exceed int32")
    if len(i) and (i.dtype.kind not in "iu" or i.min() < 0 or i.max() >= ncols):
        raise ValueError(f"Invalid {label} CSR index")
    p = p.astype(np.int32, copy=True)
    seg = np.repeat(np.arange(n, dtype=np.int32), np.diff(p))
    return {"ptr": p, "id": i.astype(np.int32, copy=True), "segment": seg}


def _width(block, n, chunk):
    """Bound all NLL blocks plus the final partial raw-density block."""
    if not n or block is None:
        return 0
    p = block["ptr"]
    starts = np.minimum(np.arange(0, n, chunk, dtype=np.int64), n - chunk)
    return int(np.max(p[starts + chunk] - p[starts]))


def _sum(block, scale, columns, first, count, width):
    # Only a tail or short final block can force the slice to start earlier.
    base = jnp.minimum(block["ptr"][first], len(block["id"]) - width)
    def take(x):
        return jax.lax.dynamic_slice_in_dim(x, base, width)
    index = take(block["segment"]) - first
    weight = scale[take(block["id"])]
    if columns.ndim == 2:
        weight = weight[:, None]
    data = weight * take(columns).astype(weight.dtype)
    # FILL_OR_DROP drops negative and past-the-end segment IDs, including
    # overlapping entries pulled into the window only for static shapes.
    return jax.ops.segment_sum(data, index, count, indices_are_sorted=True,
                               mode=jax.lax.GatherScatterMode.FILL_OR_DROP)


def _scale(values, params, units, mode, clip):
    offset = jnp.stack([values[p] for p in params]) * units
    if clip > 0.:
        offset = jnp.where(offset < -clip, -clip, jnp.where(offset > clip, clip, offset))
    # Stay inside the generated exponential's finite interval. For unusually
    # large user limits or disabled clipping square exp(offset/2) once.
    if mode == "exp" and (clip <= 0. or clip > 500.):
        h = vk.cf_material_scale(.5 * offset, 1.)
        return h * h
    return vk.cf_material_scale(offset, float(mode == "exp"))


def _beam_tables(target, data, n):
    for key, shape in (("q", (n, 6)), ("ref", (n, 5)), ("v0", (n,))):
        if key not in data:
            raise ValueError(f"Missing beam3 {key}")
        target["beam3_" + key] = _array("beam3 " + key, data[key], shape)


def _beam(values, params, units, rows):
    ex, ey, eta, tx, ty = [0. if not p else values[p] * units[i] for i, p in enumerate(params)]
    sx, sy, sz, dx, dy = rows["beam3_ref"].T
    sx2, sy2, sz2 = sx*sx, sy*sy, sz*sz
    vx, vy = (1. + ex) * sx2, (1. + ey) * sy2
    xy = vk.cf_beam_xy(ex, ey, eta, sx, sy)
    xz = vk.cf_beam_longitudinal(dx, tx, dy, ty, xy, sz2, sx2, vx)
    yz = vk.cf_beam_longitudinal(dy, ty, dx, tx, xy, sz2, sy2, vy)
    delta = jnp.stack((vx - sx2, xy, xz, vy - sy2, yz), axis=1)
    contrib = delta * rows["beam3_q"][:, :5] * jnp.array([1., 2., 2., 1., 2.])
    variance = rows["beam3_v0"] + jnp.sum(contrib, axis=1)
    return jnp.where((ex >= -1.) & (ey >= -1.), variance, jnp.nan)


def _plus(old, value):
    return value if old is None else old + value


class MaterialMixin:
    """Extra response tables for fit-dependent material, hit and beam parameters."""

    def __init__(
        self, name, *args, group_params=(), group_families=(), grp_ptr=None, grp_id=None,
        group_units=None, hit_params=(), hit_share=None, hit_units=None,
        beam3_params=(), beam3_units=None, beam3=None, amount_mode="exp",
        hit_mode="linear", amount_clip=5., hit_clip=50., **kwargs,
    ):
        self.group_params, self.hit_params = list(group_params), list(hit_params)
        self.beam3_params = list(beam3_params)
        if (self.beam3_params and len(self.beam3_params) != len(BEAM3_ROLES)
                or bool(self.beam3_params) != (beam3 is not None)):
            raise ValueError("beam3 requires five beam3_params and matching tables")
        if not all(isinstance(p, str) for p in self.beam3_params):
            raise ValueError("Expected beam3 parameter names or empty strings")
        if not all(isinstance(p, str) and p for p in self.group_params + self.hit_params):
            raise ValueError("Expected nonempty group and hit parameter names")
        if amount_mode not in ("exp", "linear") or hit_mode not in ("exp", "linear"):
            raise ValueError("Expected exp or linear for material and hit scales")
        if not np.all(np.isfinite([amount_clip, hit_clip])):
            raise ValueError("Material clip limits must be finite")
        self.amount_mode, self.hit_mode = amount_mode, hit_mode
        self.amount_clip, self.hit_clip = float(amount_clip), float(hit_clip)
        self.group_families = []
        super().__init__(name, *args, **kwargs)
        ng, nh = len(self.group_params), len(self.hit_params)
        self.group_units = _units("group_units", group_units, ng)
        self.hit_units = _units("hit_units", hit_units, nh)
        self.beam3_units = _units("beam3_units", beam3_units, len(BEAM3_ROLES))
        rows, aux = self._rows, self._aux
        aux.update(group_units=self.group_units, hit_units=self.hit_units)
        if ng:
            block = aux["groups"] = _csr("group", self.n, ng, grp_ptr, grp_id)
            seen = set()
            for pos, family in enumerate(group_families):
                key = family["name"]
                if not key or key in seen:
                    raise ValueError("Duplicate or missing material family")
                seen.add(key)
                entry = {"name": key}
                for comp in ("re", "im"):
                    for prefix, dest, length in (("", block, len(block["id"])), ("fix_", rows, self.n)):
                        name = prefix + comp
                        if family.get(name) is not None:
                            field = f"group_{pos}_{name}"
                            dest[field] = _array(field, family[name], (length, self.nt), None)
                            entry[name] = field
                if len(entry) == 1:
                    raise ValueError(f"Missing material components for {key}")
                self.group_families.append(entry)
        elif len(group_families) or grp_ptr is not None or grp_id is not None:
            raise ValueError("Material tables require group_params")
        if hit_share is not None:
            ptr, ids, v, other = hit_share
            block = aux["hits"] = _csr("hit", self.n, nh, ptr, ids)
            block["v"] = _array("hit_v", v, (len(block["id"]),))
            rows["vg_other"] = _array("vg_other", other, (self.n,))
        elif nh:
            raise ValueError("hit_params require hit_share")
        if ng or nh:
            rows["candidate_id"] = np.arange(self.n, dtype=np.int32)
        if beam3 is not None:
            _beam_tables(rows, beam3, self.n)
        self._set_widths()
        if self.norm_window is not None:
            import inspect
            supplied = inspect.signature(super().__init__).bind(name, *args, **kwargs)
            self._prepare_window(supplied.arguments["norm"])

    def _set_widths(self):
        self._g_width = _width(self._aux.get("groups"), self.n, self.chunk)
        self._h_width = _width(self._aux.get("hits"), self.n, self.chunk)

    def rechunk(self, chunk):
        super().rechunk(chunk)
        self._set_widths()
        return self

    def _extra_param_names(self):
        return self.group_params + self.hit_params + [p for p in self.beam3_params if p]

    def _amount(self, values, units):
        return _scale(values, self.group_params, units, self.amount_mode, self.amount_clip)

    def _hitscale(self, values, units):
        return _scale(values, self.hit_params, units, self.hit_mode, self.hit_clip)

    def _add_material(self, values, rows, aux, re, im, gaussian):
        size = len(rows["sigma"])
        if self._g_width:
            scale = self._amount(values, aux["group_units"])
        parts = [re, im]
        for fam in self.group_families:
            for i, c in enumerate(("re", "im")):
                value = None
                if c in fam and self._g_width:
                    groups = aux["groups"]
                    value = _sum(groups, scale, groups[fam[c]], rows["candidate_id"][0],
                                 size, self._g_width)
                if "fix_" + c in fam:
                    value = _plus(value, rows[fam["fix_" + c]].astype(self.dtype))
                if value is not None:
                    parts[i] = _plus(parts[i], value)
        if "vg_other" in rows:
            v = rows["vg_other"]
            if self._h_width:
                scale = self._hitscale(values, aux["hit_units"])
                hits = aux["hits"]
                v = v + _sum(hits, scale, hits["v"], rows["candidate_id"][0], size, self._h_width)
            gaussian = _plus(gaussian, v)
        if self.beam3_params:
            gaussian = _plus(gaussian, _beam(values, self.beam3_params, self.beam3_units, rows))
        return parts[0], parts[1], gaussian

    def config(self):
        return dict(super().config(), group_params=self.group_params, hit_params=self.hit_params,
                    amount_mode=self.amount_mode, hit_mode=self.hit_mode, amount_clip=self.amount_clip,
                    hit_clip=self.hit_clip, beam3_params=self.beam3_params,
                    beam3_units=self.beam3_units.tolist(),
                    group_families=[{"name": f["name"]} for f in self.group_families])

    def _prepare_window(self, norm):
        """Resolution classes have dense shares irrespective of candidate sparsity."""
        mid, arrays = self._aux["window"]
        nc = len(arrays["sigma"])
        groups = {f["name"] for f in self.group_families}
        self._norm_groups = []
        seen = set()
        for i, fam in enumerate(norm.get("group_families", ())):
            if fam["name"] not in groups or fam["name"] in seen:
                raise ValueError("Unknown or duplicate window material family")
            seen.add(fam["name"])
            entry = {}
            for key in ("re", "im", "fix_re", "fix_im"):
                if fam.get(key) is None:
                    continue
                leading = (nc,) if key.startswith("fix_") else (nc, len(self.group_params))
                raw = np.asarray(fam[key])
                if not raw.ndim or raw.shape[-1] not in (len(mid), self.nt):
                    raise ValueError("Invalid number of material window frequencies")
                x = _array(key, raw, (*leading, raw.shape[-1]))
                if x.shape[-1] != len(mid):
                    from scipy.interpolate import CubicSpline
                    x = CubicSpline(self.tgrid_stored, x, axis=-1)(mid)
                name = f"material_{i}_{key}"
                arrays[name] = x
                entry[key] = name
            if not entry:
                raise ValueError("Empty material window family")
            self._norm_groups.append(entry)
        if seen != groups:
            raise ValueError("Missing material window family")
        if norm.get("vg_other") is not None:
            arrays["vg_other"] = _array("window vg_other", norm["vg_other"], (nc,))
        elif "hits" in self._aux or self.beam3_params or norm.get("hit_v") is not None:
            raise ValueError("Truncated material hit or beam shares require window vg_other")
        if norm.get("hit_v") is not None:
            arrays["hit_v"] = _array("window hit_v", norm["hit_v"], (nc, len(self.hit_params)))
        elif self.hit_params:
            raise ValueError("Missing hit_v in material window")
        if self.beam3_params:
            _beam_tables(arrays, {k: norm.get("beam3_" + k) for k in ("q", "ref", "v0")}, nc)
        elif any(k.startswith("beam3_") for k in norm):
            raise ValueError("Unexpected beam3 window tables")

    def _window_material(self, values, rows, mid, real, imag):
        if self._norm_groups:
            scale = self._amount(values, self.group_units)
            parts = [real, imag]
            for family in self._norm_groups:
                for i, c in enumerate(("re", "im")):
                    value = 0.
                    if c in family:
                        value = jnp.einsum("g,kgt->kt", scale, rows[family[c]])
                    if "fix_" + c in family:
                        value = value + rows[family["fix_" + c]]
                    parts[i] = parts[i] + value
            real, imag = parts
        if "vg_other" in rows:
            v = rows["vg_other"]
            if self.hit_params:
                v = v + rows["hit_v"] @ self._hitscale(values, self.hit_units)
            if self.beam3_params:
                v = v + _beam(values, self.beam3_params, self.beam3_units, rows)
            real = real + vk.cf_resolution_log(v[:, None], mid[None, :])
        return real, imag


def from_card(config, data, norm):
    def families(suffix):
        for family in config.get("group_families", ()):
            name = family["name"]
            item = {"name": name}
            for c in ("re", "im"):
                for label, prefix in (("", "Sg"), ("fix_", "Sgfix")):
                    key = f"{prefix}_{c}_{name}{suffix}"
                    if key in data:
                        item[label + c] = data.pop(key)
            yield item
    extra = {"group_families": list(families(""))}
    if norm is not None:
        norm["group_families"] = list(families("_norm"))
        for key in ("beam3_q", "beam3_ref", "beam3_v0", "vg_other", "hit_v"):
            if "norm_" + key in data:
                norm[key] = data.pop("norm_" + key)
    config.pop("group_families", None)
    for key in ("grp_ptr", "grp_id", "group_units", "hit_units"):
        if key in data:
            extra[key] = data.pop(key)
    if "hit_ptr" in data:
        fields = ("hit_ptr", "hit_cls", "hit_v", "vg_other")
        if not all(k in data for k in fields):
            raise ValueError("Incomplete hit_share")
        extra["hit_share"] = tuple(data.pop(k) for k in fields)
    if "beam3_q" in data:
        if not all(k in data for k in ("beam3_ref", "beam3_v0")):
            raise ValueError("Incomplete beam3")
        extra["beam3"] = {k: data.pop("beam3_" + k) for k in ("q", "ref", "v0")}
    return extra
