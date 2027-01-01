"""Drop-in `rabbit.param_models` package."""

from __future__ import annotations

from .. import __backend__  # noqa: F401
from .helpers import load_model, load_models
from .external_params import ExternalParams
from .unbinned_params import UnbinnedParams
from .param_model import (
    ABCD,
    ABCDIsoMT,
    AxisBernsteinModel,
    AxisExpModel,
    AxisExpPolyModel,
    AxisNormModel,
    CompositeParamModel,
    ExtendedABCD,
    ExtendedABCDIsoMT,
    Mixture,
    Mu,
    Ones,
    ParamModel,
    SaturatedProjectModel,
    SharedMu,
    SmoothABCD,
    SmoothABCDIsoMT,
    SmoothExtendedABCD,
    SmoothExtendedABCDIsoMT,
)

__all__ = [
    "ExternalParams",
    "UnbinnedParams",
    "ParamModel",
    "Ones",
    "Mu",
    "SharedMu",
    "Mixture",
    "AxisNormModel",
    "AxisExpModel",
    "AxisExpPolyModel",
    "AxisBernsteinModel",
    "ABCD",
    "ExtendedABCD",
    "SmoothABCD",
    "SmoothExtendedABCD",
    "ABCDIsoMT",
    "ExtendedABCDIsoMT",
    "SmoothABCDIsoMT",
    "SmoothExtendedABCDIsoMT",
    "SaturatedProjectModel",
    "CompositeParamModel",
    "load_model",
    "load_models",
]
