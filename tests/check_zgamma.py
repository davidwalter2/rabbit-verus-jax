"""Compare Z/gamma* mass likelihoods with rabbit-main in separate environments.

Run with 'tf reference.npz' in the reference environment first, then
with 'jax reference.npz' in the JAX environment. Only synthetic events
and the default luminosity table enter this comparison.
"""
import json
from pathlib import Path
import sys

import numpy as np


def sample(cf, mode):
    from rabbit.lineshapes import ZGammaLineshape

    n = 13
    r = np.linspace(-3., 2.5, n)
    sig = np.array([1.1, 1.5, 1.8])[np.arange(n) % 3]
    extra = {}
    options = dict(m_ref=91., nm=512, nfft=8192, window=(62., 120.),
                   shape=2, sin2_param="mixing", tau_max=24.)
    if mode == "running":
        options.update(width_scheme="running", fsr={"r":[1., .97, .85], "w":[.81, .17, .02]},
                       acceptance=dict(lo=60., hi=144., coef=[.2, .74, .56]))
    elif mode == "window":
        options.update(fsr={"m_nodes":[60., 80., 100., 140.], "u_edges":[0., .015, .09],
                            "K":[[.17, .06], [.11, .05], [.14, .02], [.21, .07]],
                            "p0":[.77, .84, .84, .72]}, fsr_minterp="cubic")
        norm = {"sigma":[1.1, 1.5, 1.8], "class":np.arange(n) % 3, "vgf":np.ones(3)}
        extra.update(norm=norm, norm_window=(80., 100.), norm_tpoints=313)
    elif mode in ("power", "power_fsr"):
        if mode == "power_fsr":
            options.update(fsr={"r": [1., .97, .85], "w": [.81, .17, .02]})
        options.update(vpow=.5, tau_max=140.)
        mass = 91. + r
        r = 2.*(np.sqrt(mass) - np.sqrt(91.))
        sig = sig / np.sqrt(mass)
        extra.update(vpow=.5, corr_form="fluctuation", corr_mass=mass,
                     a_res=np.full(n, .0002), jensen_s2=np.full(n, 1.e-5))
    elif mode != "fixed":
        raise ValueError(mode)
    provider = ZGammaLineshape(**options)
    kernel = cf.TabulatedLineshapeKernel(provider=json.loads(json.dumps(provider.config())))
    term = cf.MassCFTerm(
        "zg", sigma=sig, mobs=r, tgrid=np.linspace(0., 12., 128),
        families=[dict(name="res", param="k", kind="gauss")], vgf=np.ones(n),
        weights=np.linspace(.5, 1.4, n), m_ref=91., kernel=kernel, chunk=5, **extra)
    values = dict(k=1.1, m_Z=11.4, Gamma_Z=-14., mixing=.093, shape1=.17, shape2=-.05)
    return term, np.asarray([values[p] for p in term.param_names])


def evaluate(backend, mode):
    if backend == "tf":
        from rabbit import unbinned as cf
        import tensorflow as tf
        term, point = sample(cf, mode)
        x = tf.Variable(point, dtype=tf.float64)
        with tf.GradientTape(persistent=True) as h:
            with tf.GradientTape() as g:
                y = term.nll(x)
            gradient = g.gradient(y, x)
        second = h.jacobian(gradient, x, experimental_use_pfor=False)
        return [np.asarray(a) for a in (term.raw_density(x), y, gradient, second)]
    from rabbit_jax import unbinned_cf as cf
    import jax
    import jax.numpy as jnp
    term, point = sample(cf, mode)
    x = jnp.asarray(point)
    f = lambda x, args: term.nll(x, buffers=args)
    args = term.operands()
    y, gradient = jax.jit(jax.value_and_grad(f))(x, args)
    second = jax.jit(jax.hessian(f))(x, args)
    return [np.asarray(a) for a in (term.raw_density(x), y, gradient, second)]


if __name__ == "__main__":
    backend, output = sys.argv[1:]
    assert backend in ("tf", "jax")
    fields = ("density", "nll", "gradient", "hessian")
    results = {}
    for mode in ("fixed", "running", "window", "power", "power_fsr"):
        for key, value in zip(fields, evaluate(backend, mode), strict=True):
            assert np.all(np.isfinite(value))
            results[f"{mode}_{key}"] = value
    if backend == "tf":
        with Path(output).open("xb") as out:
            np.savez(out, **results)
    else:
        with np.load(output) as original:
            for key, arr in results.items():
                print(key, "max abs", np.max(np.abs(arr-original[key])))
                np.testing.assert_allclose(arr, original[key], rtol=1.e-11, atol=2.e-12)
