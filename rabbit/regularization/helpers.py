"""Regularization class loader (1:1 with upstream `rabbit/regularization/helpers.py`)."""

from __future__ import annotations

import inspect
from typing import Any, Sequence

import jax.numpy as jnp

from rabbit import common
from rabbit.mappings import helpers as mh

baseline_regularizations: dict[str, str] = {
    "SVD": "svd",
    "InSituEfficiencyBound": "insitu",
}


def regularizer_option_names(class_name: str) -> set[str] | None:
    """Return recognized keyword arguments, or None for generic keyword handlers."""
    reg_cls = common.load_class_from_module(
        class_name, baseline_regularizations, base_dir="rabbit.regularization"
    )
    params = inspect.signature(reg_cls.__init__).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return {
        name for name, p in params.items()
        if name not in ("self", "mapping", "dtype", "indata")
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def load_regularizer(class_name: str, *args: Any, **kwargs: Any) -> Any:
    """Resolve and instantiate a baseline or dotted-path (`module.Class`) regularizer."""
    reg_cls = common.load_class_from_module(
        class_name, baseline_regularizations, base_dir="rabbit.regularization"
    )
    if "indata" in kwargs:
        params = inspect.signature(reg_cls.__init__).parameters
        if "indata" not in params and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            kwargs.pop("indata")
    return reg_cls(*args, **kwargs)


def load_regularizers(
    specs: Sequence[Sequence[str]],
    indata: Any,
    *,
    dtype: Any = jnp.float64,
) -> list[Any]:
    """Separate penalty keywords from an optional observable mapping."""
    out: list[Any] = []
    for margs in specs:
        if not margs:
            continue
        reg_name = str(margs[0])
        # Validate regularizer class first so unknown regularizers report a clear error immediately
        reg_cls = common.load_class_from_module(
            reg_name, baseline_regularizations, base_dir="rabbit.regularization"
        )
        options = regularizer_option_names(reg_name)
        tokens, kwargs = [], {}
        for part in margs[1:]:
            key, sep, value = str(part).partition("=")
            if sep and (options is None or key in options):
                kwargs[key] = value
            else:
                tokens.append(part)
        if not tokens and getattr(reg_cls, "needs_observables", True):
            raise ValueError(
                f"Regularization '{reg_name}' requires a mapping specification: "
                f"-r {reg_name} <MappingClass> [mapping_args...]"
            )
        mapping = mh.load_mapping(str(tokens[0]), indata, *tokens[1:]) if tokens else None
        out.append(load_regularizer(reg_name, mapping, dtype=dtype, indata=indata, **kwargs))
    return out


__all__ = [
    "baseline_regularizations",
    "regularizer_option_names",
    "load_regularizer",
    "load_regularizers",
]
