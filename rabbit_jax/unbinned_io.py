"""TensorWriter and HDF5 interface for unbinned contributions.

The structural configuration and declaration arrays follow rabbit-main.
Keep per-candidate arrays in their stored dtype, including float32 tables.
"""
from dataclasses import dataclass
import json

import h5py
import numpy as np


_FIELDS = ("param_defaults", "param_prior_sigmas", "param_prior_means", "param_is_poi")


def _key(value):
    if (not isinstance(value, str) or not value or value in (".", "..")
            or "/" in value or "\x00" in value):
        raise ValueError(f"Invalid unbinned HDF5 name {value!r}")
    return value


def _text(p):
    return p.decode("utf-8") if isinstance(p, bytes) else str(p)


def _entry(name, config, params, datasets, param_defaults=None,
           param_prior_sigmas=None, param_prior_means=None, param_is_poi=None):
    name = _key(name)
    cfg = json.loads(json.dumps(dict(config), allow_nan=False))
    params = list(map(_text, params))
    if len(set(params)) != len(params) or any(not p or "\x00" in p for p in params):
        raise ValueError(f"Invalid or duplicate parameter names for term '{name}'")
    n = len(params)

    def vector(x, default):
        if x is None:
            x = np.full(n, default)
        value = np.asarray(x, np.float64).ravel()
        if value.shape != (n,):
            raise ValueError(f"unbinned term '{name}': expected {n} entries per parameter")
        return value.copy()

    defaults = vector(param_defaults, 0.)
    sigmas = vector(param_prior_sigmas, np.nan)
    means = vector(param_prior_means, 0.) if param_prior_means is not None else defaults.copy()
    pois = vector(param_is_poi, 0.)
    if (not np.all(np.isfinite(defaults)) or not np.all(np.isfinite(means))
            or np.any(np.isinf(sigmas) | (sigmas < 0.))
            or not np.all((pois == 0.) | (pois == 1.))):
        raise ValueError(f"Invalid parameter declaration in unbinned term '{name}'")
    arrays = {}
    for key, array in datasets.items():
        if _key(key) in ("params", "config", *_FIELDS):
            raise ValueError(f"Reserved unbinned dataset name {key!r}")
        data = np.asarray(array)
        if data.dtype.kind not in "buifc":
            raise ValueError(f"Expected numeric unbinned dataset {key!r}")
        arrays[key] = data
    return dict(name=name, config=cfg, params=params, param_defaults=defaults,
                param_prior_sigmas=sigmas, param_prior_means=means,
                param_is_poi=pois.astype(np.int8), datasets=arrays)


def book(writer, name, *args, **kw):
    if any(entry["name"] == name for entry in writer.unbinned_terms):
        raise RuntimeError(f"unbinned term '{name}' already added")
    writer.unbinned_terms.append(_entry(name, *args, **kw))


def declare_params(term, declarations, default=(0.0, np.nan, 0.0, 0)):
    """Fill a term's parameter declaration arrays from a name-keyed dict.

    ``declarations`` maps a parameter name to
    ``(starting value, Gaussian prior sigma, prior mean, is_poi)``; anything not
    mentioned takes ``default`` (start at 0, free, not a POI). The arrays are
    written back onto the term *in its own parameter order* and returned as the
    four kwargs of :meth:`rabbit.tensorwriter.TensorWriter.add_unbinned_term`::

        term = MassCFTerm("z", ..., kernel=TabulatedLineshapeKernel(provider=zls))
        decl = unbinned.declare_params(term, {
            **zls.param_declarations(gz_prior=2.3),   # m_Z, Gamma_Z as POIs
            "alpha": (0.0, np.nan, 0.0, 1),
        })
        writer.add_unbinned_term(term.name, term.config(), term.param_names,
                                 datasets, **decl)

    Unknown names are an error -- a typo in a POI name would otherwise silently
    leave the parameter free and unreported.
    """
    unknown = set(declarations) - set(term.param_names)
    if unknown:
        raise ValueError(
            f"unbinned term '{term.name}': declarations for {sorted(unknown)} "
            f"which are not among its parameters {list(term.param_names)}"
        )
    rows = [declarations.get(n, default) for n in term.param_names]
    out = {
        "param_defaults": np.array([float(r[0]) for r in rows]),
        "param_prior_sigmas": np.array([float(r[1]) for r in rows]),
        "param_prior_means": np.array([float(r[2]) for r in rows]),
        "param_is_poi": np.array([int(r[3]) for r in rows], dtype=np.int8),
    }
    term.param_defaults = out["param_defaults"]
    term.param_prior_sigmas = out["param_prior_sigmas"]
    term.param_prior_means = out["param_prior_means"]
    term.param_is_poi = out["param_is_poi"]
    return out


def write_unbinned_terms_group(parent, terms, maxChunkBytes=1024**2):
    """Write per-candidate data in chunks under the upstream schema."""
    from .io_and_aux import write_flat_in_chunks
    if not terms:
        return 0
    terms = [_entry(**term) for term in terms]
    if len({t["name"] for t in terms}) != len(terms):
        raise ValueError("Duplicate unbinned term name")
    group = parent.create_group("unbinned_terms")
    nbytes = 0
    for term in terms:
        entry = group.create_group(term["name"])
        for key, values in (("config", [json.dumps(term["config"])]), ("params", term["params"])):
            entry.create_dataset(key, data=values, dtype=h5py.string_dtype(), compression="gzip")
        for key in _FIELDS:
            nbytes += write_flat_in_chunks(term[key], entry, key, maxChunkBytes)
        for key, val in term["datasets"].items():
            nbytes += write_flat_in_chunks(val, entry, key, maxChunkBytes)
    return nbytes


@dataclass
class TermRecord:
    name: str
    structure: dict
    param_names: list
    param_defaults: np.ndarray
    param_prior_sigmas: np.ndarray
    param_prior_means: np.ndarray
    param_is_poi: np.ndarray
    datasets: dict

    @property
    def kind(self):
        return self.structure.get("kind", "MassCF")

    @property
    def channel(self):
        return self.structure.get("channel", self.name)

    def config(self):
        return dict(self.structure)


def read_unbinned_terms_from_h5(group, dtype=np.float64):
    """Decode terms in HDF5 iteration order and validate all declarations."""
    from .io_and_aux import read_h5_array
    if group is None:
        return []
    terms = []
    for name, g in group.items():
        cfg, = g["config"].asstr()[...]
        data = {k: read_h5_array(v) for k, v in g.items() if k not in ("config", "params")}
        declarations = {k: data.pop(k) for k in _FIELDS}
        checked = _entry(name, json.loads(cfg), g["params"].asstr()[...], data, **declarations)
        terms.append(TermRecord(checked.pop("name"), checked.pop("config"),
                                checked.pop("params"), **checked))
    return terms
