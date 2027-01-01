"""Cross-check mass likelihoods with an independent rabbit-main environment.

Run this file in the reference environment with "tf ORACLE.npz", then
in this checkout with "jax ORACLE.npz". The reference is created only
from the deterministic synthetic sample below.
"""
from pathlib import Path
import sys
import numpy as np


def sample(cf, mode):
    rng = np.random.default_rng(122)
    n = 17
    t = np.linspace(0., 12., 69)
    sig = rng.uniform(.45, 1., n)
    entries = rng.uniform(-.03, .04, n)
    jac = (np.column_stack([np.arange(n), np.arange(n) % 2]),
           entries, np.array([n, 2]))
    tt = np.linspace(0., 48., 2048)
    phi = np.exp(-.2*tt + .02j*tt)
    families = [
        dict(name="gaussian", param="k", kind="gauss"),
        dict(name="tail", param="tail", kind="tab",
             re=(-rng.uniform(.01, .03, (n,1))*t**2).astype(np.float32),
             im=(rng.uniform(-.01, .01, (n,1))*t**3).astype(np.float32)),
    ]
    extra = {}
    if mode in ("window", "pull_window"):
        fixed = dict(name="fixed", kind="tab", re=-.002 * np.broadcast_to(t**2, (3, len(t))))
        norm = {"class": np.arange(n) % 3, "sigma": [.6, .7, .8], "vgf": [.8, 1., .9],
                "families": [dict(name="tail", re=families[1]["re"][:3], im=families[1]["im"][:3])],
                "fixed": [fixed]}
        pull = mode == "pull_window"
        extra.update(phik=(tt, phi.real, phi.imag), norm=norm,
                     norm_window=(-2., 1.7) if pull else (89.2, 92.5), norm_tpoints=257,
                     norm_window_sigma=pull)
    elif mode in ("fluct", "fluct_v", "fluct_v_off"):
        extra.update(phik=(tt, phi.real, phi.imag), corr_form="fluctuation",
                     corr_a_max=.025, corr_coeff_max=.018, upsample=2,
                     a_res=rng.uniform(-.04, .04, n), jensen_s2=rng.uniform(0., 1.e-4, n))
        if mode.startswith("fluct_v"):
            extra.update(vpow=.5, corr_mass=rng.uniform(88., 94., n))
        if mode.endswith("_off"):
            extra.update(jensen_mode="off", self_consistent_sigma=False)
    elif mode == "grid":
        grid = t[None, :] / sig[:, None]
        extra.update(phik_grid=(np.interp(grid, tt, phi.real), np.interp(grid, tt, phi.imag)))
    elif mode in ("exact", "shift"):
        extra.update(phik=(tt, phi.real, phi.imag), a_res=rng.uniform(-.04, .04, n),
                     upsample=2, jensen_s2=rng.uniform(0., 1.e-4, n),
                     jensen_mode=mode, corr_clip=1.2)
    term = cf.MassCFTerm(
        "check", sigma=sig, mobs=rng.uniform(-1., 1., n), tgrid=t,
        families=families, vgf=rng.uniform(.7, 1., n), weights=rng.uniform(-.2, 2., n),
        jac=jac, jac_params=["eta0", "eta1"], m_ref=91., scale_param="scale",
        chunk=7, kernel=cf.BreitWignerKernel("width", "dm", .01, .001),
        background=cf.BernsteinBackground((88., 94.), ["b0", "b1", "b2"]),
        bkg_frac_param="frac", **extra)
    point = np.array([.42, 1.3, .07, .35, 1.7, -.2, .3, .8, 70., .4, -.2])
    return term, point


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
    for mode in ("none", "grid", "shift", "exact", "window", "pull_window",
                 "fluct", "fluct_v", "fluct_v_off"):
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
