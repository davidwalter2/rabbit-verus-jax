"""Sparse detector contributions against independent dense mass models."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit import unbinned as cf
from rabbit_jax import cf_window, unbinned_cf


def sample():
    rng = np.random.default_rng(778)
    n = 9
    t = np.linspace(0., 10., 59)
    p = np.array([0, 0, 2, 2, 4, 4, 5, 6, 6, 6])
    ix = np.array([1, 0, 1, 1, 0, 0])
    widths = rng.uniform(.55, .75, n)
    event = rng.uniform(-.6, .6, n)
    real = (-rng.uniform(.03, .08, size=(len(ix), 1)) * t**2).astype(np.float32)
    imag = rng.normal(size=(len(ix), 1)) * .01 * t
    fix = -.015 * np.broadcast_to(t**2, (n, len(t)))
    values = rng.uniform(.02, .04, size=len(ix))
    hp = np.cumsum(np.r_[0, np.diff(p)[::-1]])
    args = dict(sigma=widths, mobs=event, tgrid=t, families=[], group_params=["g", "r"],
                group_families=[dict(name="mat", re=real, im=imag, fix_re=fix)],
                grp_ptr=p, grp_id=ix, group_units=[1., .5], hit_params=["h", "t"],
                hit_share=(hp, ix, values, np.ones(n)), hit_units=[2., .5], chunk=4)
    return args


def manual(x, args):
    t = args["tgrid"]
    scale = np.clip(x[:2] * args["group_units"], -.3, .3)
    scale = np.exp(scale) if args["amount_mode"] == "exp" else np.maximum(0., scale + 1.)
    hit = np.clip(x[2:4] * args["hit_units"], -2., 2.)
    hit = np.exp(hit) if args["hit_mode"] == "exp" else np.maximum(0., hit + 1.)
    p = args["grp_ptr"]
    f = args["group_families"][0]
    ptr, ids, v, other = args["hit_share"]
    exponent = f["fix_re"] + 0.j
    for row in range(len(p)-1):
        for i in range(p[row], p[row+1]):
            exponent[row] += scale[args["grp_id"][i]] * (f["re"][i].astype(float) + 1.j*f["im"][i])
        sigma = other[row] + sum(v[j] * hit[ids[j]] for j in range(ptr[row], ptr[row+1]))
        exponent[row] -= .5 * t**2 * sigma
    phase = args["mobs"][:, None] * t / args["sigma"][:, None]
    z = np.exp(exponent - 1.j * phase).real
    return (.5 * (z[:, :-1] + z[:, 1:]) * np.diff(t)).sum(1) / (np.pi * args["sigma"])


@pytest.mark.parametrize("mode", [("exp", "linear"), ("linear", "exp")])
def test_sparse_material(mode):
    args = sample()
    args.update(amount_mode=mode[0], hit_mode=mode[1], amount_clip=.3, hit_clip=2.)
    term = cf.MaterialCFTerm("check", **args)
    x = np.array([.31, -.35, -.65, .6])
    expected = manual(x, args)
    reference = -np.log(expected).sum()
    assert term.param_names == ["g", "r", "h", "t"]
    assert term._aux["groups"]["id"].shape == (6,)
    for chunk in (1, 2, 4, 5, 8, 11):
        term.rechunk(chunk)
        np.testing.assert_allclose(term.raw_density(x), expected, rtol=3.e-13)
        np.testing.assert_allclose(jax.jit(term.nll)(x), reference, atol=1.e-12)
    def oracle(point):
        return -np.log(manual(point, args)).sum()
    h = 1.e-5
    fd = [(oracle(x+step)-oracle(x-step))/(2*h) for step in h*np.eye(4)]
    np.testing.assert_allclose(jax.grad(term.nll)(x), fd, atol=2.e-9)
    term.rechunk(2)
    hess = jax.hessian(term.nll)(x)
    term.rechunk(9)
    np.testing.assert_allclose(hess, jax.hessian(term.nll)(x), atol=5.e-13)


def test_beam_cross_terms():
    args = sample()
    ref = np.tile([.04, .02, 2.1, .001, -.002], (9, 1))
    q = np.random.default_rng(24).normal(size=(9,6))
    beam = dict(q=q, ref=ref, v0=np.full(9, .1))
    x = np.array([.1, .08, -.05, .001, .003])
    term = cf.MaterialCFTerm("beam", **args, beam3_params=["a","b","c","d","e"], beam3=beam)
    def covariance(a,b,c,d,e):
        vx, vy, vz = .04**2*(1+a), .02**2*(1+b), 2.1**2
        xy = np.tanh(c)*np.sqrt(vx*vy)
        u, v = .001+d, -.002+e
        return np.array([vx, 2*xy, 2*(u*(vz-vx)-v*xy), vy, 2*(v*(vz-vy)-u*xy), vz])
    ptr, ids, v, base = args["hit_share"]
    delta = .1 + q @ (covariance(*x) - covariance(*np.zeros(5)))
    args["hit_share"] = ptr, ids, v, base + delta
    ref_term = cf.MaterialCFTerm("ref", **args)
    np.testing.assert_allclose(term.raw_density(np.r_[np.zeros(4),x]),
                               ref_term.raw_density(np.zeros(4)), atol=2.e-14)
    assert np.isfinite(jax.hessian(term.nll)(np.zeros(9))).all()
    assert np.isinf(term.nll(np.r_[np.zeros(4), -1.1, np.zeros(4)]))


def test_reader_and_window(tmp_path, monkeypatch):
    from rabbit.inputdata import FitInputData
    from rabbit.tensorwriter import TensorWriter
    args = sample()
    n = len(args["sigma"])
    t = args["tgrid"]
    mat = args["group_families"][0]
    norm_c = np.arange(n) % 2
    ref = np.tile([.04, .02, 2.1, .001, -.002], (n,1))
    beam = dict(q=np.full((n,6), .01), ref=ref, v0=np.full(n, .1))
    window = {"class":norm_c, "sigma":[.6,.7], "hit_v":np.full((2,2), .03),
              "vg_other":np.ones(2), "beam3_q":beam["q"][:2], "beam3_ref":ref[:2],
              "beam3_v0":beam["v0"][:2], "group_families":[dict(
                  name="mat", re=mat["re"][:4].reshape(2,2,-1),
                  im=mat["im"][:4].reshape(2,2,-1), fix_re=mat["fix_re"][:2])]}
    freq = np.linspace(0., 25., 81)
    kernel = (freq, np.exp(-.5*freq), np.zeros_like(freq))
    term = cf.MaterialCFTerm("m", **args, beam3_params=["","ey","eta","","ty"],
                             beam3=beam, phik=kernel, norm=window, norm_window=(-1.5,2.),
                             norm_tpoints=256)
    ds = {k:args[k] for k in ("grp_ptr", "grp_id", "group_units", "hit_units",
                              "tgrid", "mobs", "sigma")}
    ds.update(zip(("hit_ptr","hit_cls","hit_v","vg_other"), args["hit_share"]))
    ds.update(zip(("phik_t","phik_re","phik_im"), kernel))
    ds.update({f"norm_{k}":v for k,v in window.items() if k != "group_families"})
    ds.update({f"beam3_{k}":v for k,v in beam.items()})
    for family, label in ((mat, ""), (window["group_families"][0], "_norm")):
        for key, field in (("re","Sg_re"), ("im","Sg_im"), ("fix_re","Sgfix_re")):
            ds[field+"_mat"+label] = family[key]
    writer = TensorWriter()
    writer.add_dummy_channel()
    writer.add_unbinned_term("m", term.config(), term.param_names, ds)
    card = FitInputData(writer.write(tmp_path))
    loaded = unbinned_cf.from_record(card.unbinned_terms[0])
    assert isinstance(loaded, cf.MaterialCFTerm)
    point = jnp.arange(7, dtype=jnp.float64)/50.
    y = jax.value_and_grad(term.nll)(point)
    monkeypatch.setattr(cf_window, "_VECTOR_LIMIT", 128)
    z = jax.jit(jax.value_and_grad(loaded.nll))(point)
    for a,b in zip(y,z):
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a,b,atol=2.e-13)
    np.testing.assert_allclose(jax.hessian(loaded.nll)(point),
                               jax.hessian(term.nll)(point), atol=2.e-12)


@pytest.mark.parametrize("field, value", [
    ("grp_ptr", [0,0,1,2,4,3,5,5,6,6]), ("grp_id", [0,1,1,1,1,2]),
    ("grp_id", np.ones(6)*.5), ("hit_share", (np.zeros(10,int),[],[],np.zeros(8))),
    ("hit_units", [1., np.inf]), ("amount_mode","bad"), ("beam3_params", ["a"]),
    ("group_units", [1.]), ("hit_clip",np.nan)])
def test_invalid(field,value):
    args = sample()
    args[field] = value
    with pytest.raises(ValueError):
        cf.MaterialCFTerm("invalid", **args)
