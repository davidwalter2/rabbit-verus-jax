"""Unbinned terms survive card round trips with dtypes and declarations intact."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.param_models.unbinned_params import UnbinnedParams
from rabbit.tensorwriter import TensorWriter
from rabbit.unbinned import declare_params
from rabbit_jax.fitter import JaxFitter
from rabbit_jax.param_models import load_model

CONFIG = {"kind": "MassCF", "scale_param": "alpha", "m_ref": 3.0969, "chunk": 7,
          "families": [{"name": "res", "kind": "gauss", "param": "width"}]}
DATA = {"mobs": np.linspace(-.05, .05, 24), "sigma": np.full(24, .025),
        "vgf": np.ones(24), "tgrid": np.linspace(0., 12., 64)}
PARAMS = ["alpha", "width"]


def card(out, sparse=False):
    writer = TensorWriter(sparse=sparse)
    writer.add_dummy_channel()
    for name in ("one", "two"):
        term = SimpleNamespace(name=name, param_names=PARAMS)
        declarations = declare_params(term, {"width": (1., .1, 1.03, 1),
                                            "alpha": (-.25, np.nan, 0., 0)})
        writer.add_unbinned_term(name, dict(CONFIG, channel=name), PARAMS, DATA, **declarations)
    return writer.write(out)


@pytest.mark.parametrize("sparse", [False, True])
def test_roundtrip(tmp_path, sparse):
    src = card(tmp_path, sparse)
    with h5py.File(src, "r") as f:
        assert f["meta"].attrs["narf_h5py_pickle_protocol_version"] == 1
    data = FitInputData(src)
    assert [term.name for term in data.unbinned_terms] == ["one", "two"]
    for term in data.unbinned_terms:
        assert term.param_names == PARAMS
        assert term.channel == term.name
        assert term.config()["families"] == CONFIG["families"]
        for name, value in DATA.items():
            np.testing.assert_array_equal(term.datasets[name], value)
    pm = load_model("UnbinnedParams", data)
    assert isinstance(pm, UnbinnedParams) and pm.allowNegativeParam and not pm.is_linear
    assert pm.npoi == pm.npou == 1
    np.testing.assert_array_equal(pm.params, [b"width", b"alpha"])
    np.testing.assert_allclose(pm.prior_sigmas, [.1, np.nan])
    np.testing.assert_allclose(pm.xparamdefault, [1., -.25])
    np.testing.assert_allclose(pm.prior_means, [1.03, 0.])
    np.testing.assert_array_equal(pm.compute(pm.xparamdefault), [[1.]])
    alt = load_model("rabbit.param_models.unbinned_params.UnbinnedParams",
                     data, "terms:one", "poi:alpha")
    np.testing.assert_array_equal(alt.params, [b"alpha", b"width"])
    with pytest.raises(NotImplementedError, match="Unbinned"):
        JaxFitter(data, pm)
    with pytest.raises(ValueError, match="unknown|not among"):
        load_model("UnbinnedParams", data, "poi:missing")
    with pytest.raises(ValueError, match="no unbinned term"):
        load_model("UnbinnedParams", data, "terms:missing")

    with h5py.File(src, "r+") as f:
        f["unbinned_terms/two/param_prior_means"][0] = -2.
    with pytest.raises(ValueError, match="differently"):
        UnbinnedParams(FitInputData(src))


def test_storage(tmp_path):
    w = TensorWriter()
    w.add_dummy_channel()
    ds = dict(DATA, S_re_res=np.ones((24, 64), np.float32),
              jac_shape=np.array([24, 3], dtype=np.int64), jac_values=np.array([]))
    w.add_unbinned_term("shape", CONFIG, PARAMS, ds, param_defaults=[1., .2])
    src = w.write(tmp_path)
    with h5py.File(src, "r") as f:
        entry = f["unbinned_terms/shape"]
        assert entry["S_re_res"].dtype == np.float32
        assert entry["jac_shape"].dtype == np.int64
        assert entry["jac_values"].size == 0
        assert tuple(entry["S_re_res"].attrs["original_shape"]) == (24, 64)
        np.testing.assert_array_equal(entry["param_prior_means"][...], [1., .2])
        np.testing.assert_array_equal(entry["param_is_poi"][...], [0, 0])


def test_rejected_before_booking():
    w = TensorWriter()
    for kw in ({"param_defaults": [1.]}, {"param_prior_means": [0., np.inf]},
               {"param_is_poi": [0, 256]}, {"param_prior_sigmas": [-1., 1.]}):
        with pytest.raises(ValueError):
            w.add_unbinned_term("shape", CONFIG, PARAMS, DATA, **kw)
    for key in ("", "..", "a/b", "bad\x00name"):
        with pytest.raises(ValueError):
            w.add_unbinned_term(key, CONFIG, PARAMS, DATA)
    for key in ("config", "params", "param_defaults", "../params", "param_prior_sigmas"):
        with pytest.raises(ValueError):
            w.add_unbinned_term("a", CONFIG, PARAMS, {key: np.ones(3)})
    with pytest.raises(ValueError, match="duplicate"):
        w.add_unbinned_term("a", CONFIG, ["param", "param"], DATA)
    assert not w.unbinned_terms
    w.add_unbinned_term("a", CONFIG, PARAMS, DATA)
    with pytest.raises(RuntimeError, match="already"):
        w.add_unbinned_term("a", CONFIG, PARAMS, DATA)
