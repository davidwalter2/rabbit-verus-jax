"""Window acceptance, derivatives and HDF5 interoperability."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp
import jax.scipy as jsp
from rabbit_jax import unbinned_cf as cf
from rabbit_jax import cf_window
from rabbit.inputdata import FitInputData
from rabbit.tensorwriter import TensorWriter


def _example():
    sig = np.array([.5, .8, 1.1])
    cls = np.arange(11) % len(sig)
    return dict(name="g", sigma=sig[cls], mobs=np.linspace(-.6, .55, len(cls)),
                tgrid=np.linspace(0., 12., 192), families=[dict(name="res", kind="gauss", param="k")],
                scale_param="scale", m_ref=91., vgf=np.ones(len(cls)),
                norm={"class": cls, "sigma": sig, "vgf": np.ones(3)},
                norm_window=(90.25, 92.), norm_tpoints=512, chunk=4)


@pytest.mark.parametrize("pull", [False, True])
@pytest.mark.parametrize("tile", [False, True])
def test_conditional_gaussian(pull, tile, monkeypatch):
    if tile:
        monkeypatch.setattr(cf_window, "_VECTOR_LIMIT", 0)
    d = _example()
    if pull:
        d.update(norm_window_sigma=True, norm_window=(-1.4, 1.7))
    model = cf.MassCFTerm(**d)
    point = jnp.array([.17, .86])
    cls = d["norm"]["class"]
    def acceptance(x):
        lo, hi = d["norm_window"]
        s = d["norm"]["sigma"]
        left, right = (lo*s, hi*s) if pull else (lo-91., hi-91.)
        scale = s * jnp.sqrt(x[1])
        return jsp.special.ndtr((right-.091*x[0])/scale) - jsp.special.ndtr((left-.091*x[0])/scale)
    def exact(x):
        v = d["sigma"]**2 * x[1]
        return jnp.sum(.5*jnp.log(2*np.pi*v) + .5*(d["mobs"]-.091*x[0])**2/v
                       + jnp.log(acceptance(x)[cls]))
    np.testing.assert_allclose(model._norm_z(dict(scale=point[0], k=point[1])),
                               acceptance(point), atol=1.e-12, rtol=1.e-13)
    for derivative in (lambda f: f, jax.grad, jax.hessian):
        calc = jax.jit(derivative(lambda x, buffers: model.nll(x, buffers=buffers)))
        np.testing.assert_allclose(calc(point, model.operands()), derivative(exact)(point),
                                   atol=2.e-11, rtol=3.e-11)


def test_norm_hdf5(tmp_path):
    d = _example()
    t = d["tgrid"]
    fixed = -.5*.1 * np.broadcast_to(t**2, (3, len(t)))
    d["norm"]["fixed"] = [dict(name="extra", kind="tab", re=fixed)]
    term = cf.MassCFTerm(**d)
    writer = TensorWriter()
    writer.add_dummy_channel()
    arrays = {k: d[k] for k in ("sigma", "mobs", "vgf", "tgrid")}
    arrays.update(norm_class=d["norm"]["class"], norm_sigma=d["norm"]["sigma"],
                  norm_vgf=d["norm"]["vgf"], S_re_extra_norm=fixed)
    writer.add_unbinned_term(term.name, term.config(), term.param_names, arrays)
    rec, = FitInputData(writer.write(tmp_path)).unbinned_terms
    decoded = cf.from_record(rec)
    assert decoded.norm_fixed == [dict(name="extra", kind="tab")]
    point = np.array([.21, .91])
    np.testing.assert_allclose(term.nll(point), decoded.nll(point), atol=1.e-13)
    np.testing.assert_allclose(term._norm_z(dict(scale=.21, k=.91)),
                               cf.MassCFTerm(**_example())._norm_z(dict(scale=.21, k=1.01)),
                               atol=1.e-12)
    del rec.datasets["norm_class"]
    with pytest.raises(ValueError, match="norm_class"):
        cf.from_record(rec)


@pytest.mark.parametrize("bad", [
    {"sigma": [1., 0., 2.]}, {"class": np.zeros(11)}, {"class": np.full(11, -1)},
    {"class": np.full(11, 3)}, {"vgf": [1.]}, {"vgf": None},
    {"fixed": [dict(name="x")]}, {"fixed": [dict(name="x", im=np.ones((3, 31)))]},
])
def test_invalid_class(bad):
    args = _example()
    args["norm"].update(bad)
    with pytest.raises(ValueError, match="norm"):
        cf.MassCFTerm(**args)


def test_invalid_setup():
    args = _example()
    for config in (dict(norm_window=(0., 0.)), dict(norm_tpoints=15), dict(norm=None),
                   dict(phik=(np.arange(2.), np.ones(2), np.zeros(2))),
                   dict(phik_grid=(np.ones((11,192)), np.zeros((11,192))))):
        with pytest.raises(ValueError, match="norm"):
            cf.MassCFTerm(**(args | config))
