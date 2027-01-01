"""Round-trip external and continuous-M terms through the public writer."""
import hist
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.param_models.external_params import ExternalParams
from rabbit.tensorwriter import TensorWriter
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.io_and_aux import build_jax_external_terms, compute_external_nll
from rabbit_jax.param_models import load_model

H = np.array([[2., .3], [.3, 3.]])
MU = np.array([.5, -.7])


def histogram(values, labels=("b", "a"), overflow=True):
    axes = [hist.axis.StrCategory(labels, name=f"p{i}", overflow=overflow)
            for i in range(values.ndim)]
    h = hist.Hist(*axes)
    h.values()[...] = values
    return h


def roundtrip(writer, tmp_path):
    writer.add_dummy_channel()
    writer.add_auxiliary("external_params", {
        "params": np.array(["b", "a"]), "is_poi": np.array([0, 1]),
        "defaults": np.array([1., 2.]), "prior_means": np.array([3., -4.]),
    })
    return FitInputData(writer.write(tmp_path, "external"))


def check_gaussian(data):
    pm = load_model("ExternalParams", data)
    assert isinstance(pm, ExternalParams) and pm.allowNegativeParam
    assert pm.npoi == pm.npou == 1
    np.testing.assert_array_equal(pm.params, [b"a", b"b"])
    np.testing.assert_array_equal(pm.xparamdefault, [2., 1.])
    np.testing.assert_array_equal(pm.prior_means, [-4., 3.])
    np.testing.assert_array_equal(pm.compute_batched(jnp.ones((2, 3))), np.ones((1, 1, 3)))
    terms = build_jax_external_terms(data.external_terms, pm.params)
    x = jnp.array([.4, 1.5])
    d = x[::-1] - MU
    target = .5 * d @ H @ d
    def loss(p):
        return compute_external_nll(terms, p)
    np.testing.assert_allclose(loss(x), target, atol=1.e-13)
    np.testing.assert_allclose(compute_external_nll(terms, x, full_nll=True), target + 5.)
    np.testing.assert_allclose(jax.grad(loss)(x), (H @ d)[::-1], atol=1.e-13)
    np.testing.assert_allclose(jax.hessian(loss)(x), H[::-1, ::-1], atol=1.e-13)
    np.testing.assert_allclose(loss(jnp.stack((x, MU[::-1]), axis=1)), [target, 0.], atol=1.e-13)
    fit = JaxFitter(data, pm, _default_options())
    fit.set_nobs(data.data_obs)
    fit.x = np.asarray(x)
    _, g, h = fit.loss_val_grad_hess()
    np.testing.assert_allclose(g, (H @ d)[::-1], atol=1.e-12)
    np.testing.assert_allclose(h, H[::-1, ::-1], atol=1.e-12)


@pytest.mark.parametrize("mode", ["mean", "hist_mean", "gradient"])
def test_external_quadratic(tmp_path, mode):
    writer = TensorWriter()
    kwargs = {"mean": histogram(MU) if mode == "hist_mean" else MU}
    if mode == "gradient":
        kwargs = {"grad": histogram(-H @ MU), "const": .5 * MU @ H @ MU}
    writer.add_external_likelihood_term(hess=histogram(H), lognorm=5., **kwargs)
    data = roundtrip(writer, tmp_path)
    assert data.external_terms[0]["name"] == "ext0"
    check_gaussian(data)
    other = load_model("rabbit.param_models.external_params.ExternalParams",
                       data, "poi:b", "bundle:external_params")
    np.testing.assert_array_equal(other.params, [b"b", b"a"])


@pytest.mark.parametrize("variance", ["bb_inflated", "bare"])
def test_moment_and_gradient_only(tmp_path, variance):
    writer = TensorWriter()
    writer.add_mc_stat_moment(H, ["a", "b"], variance=variance)
    writer.add_external_likelihood_term(name="linear", grad=histogram(MU))
    data = roundtrip(writer, tmp_path)
    assert data.mcstat_moment_variance == {"mcstat_M": variance}
    terms = build_jax_external_terms(data.external_terms, ["a", "b"])
    x = jnp.array([.2, -.3])
    def nll(p):
        return compute_external_nll(terms, p)
    np.testing.assert_allclose(jax.grad(nll)(x), MU[::-1] - H @ x)
    np.testing.assert_array_equal(jax.hessian(nll)(x), -H)


@pytest.mark.parametrize("field", ["grad", "mean", "hess"])
def test_dense_flow(field):
    writer = TensorWriter()
    h = histogram(H if field == "hess" else MU)
    h.view(flow=True)[-1] = 1
    with pytest.raises(ValueError, match="flow"):
        writer.add_external_likelihood_term(**{"hess": histogram(H), field: h})
    assert not writer.external_terms


def test_invalid_declarations():
    w = TensorWriter()
    for kwargs in ({}, {"mean": MU, "grad": histogram(MU)}, {"mean": [1.], "hess": histogram(H)},
                   {"name": "bad/name", "grad": histogram(MU)}, {"grad": histogram(MU), "const": np.inf},
                   {"mean": MU, "grad": histogram(MU), "hess": histogram(H)},
                   {"grad": histogram(MU), "hess": histogram(H, ["a", "b"])}):
        with pytest.raises(ValueError):
            w.add_external_likelihood_term(**kwargs)
    for v, names, name in [("bad", ["a","b"], "mcstat"), ("bare", ["a","b"], "other"),
                           ("bare", ["a","a"], "mcstat"), ("bare", ["a"], "mcstat")]:
        with pytest.raises(ValueError):
            w.add_mc_stat_moment(H, names, variance=v, name=name)
    assert not w.external_terms and not w.mcstat_moment_variance
    w.add_mc_stat_moment(H, ["a", "b"], variance="bare")
    with pytest.raises(RuntimeError, match="already"):
        w.add_mc_stat_moment(H, ["a", "b"], variance="bb_inflated")
    assert w.mcstat_moment_variance == {"mcstat_M": "bare"}


@pytest.mark.parametrize("signed,blind", [(False, False), (True, True), (False, True)])
def test_external_terms_in_fit_coordinates(tmp_path, signed, blind):
    from rabbit_jax.param_models import Mu

    def make(with_term):
        w = TensorWriter()
        w.add_channel([hist.axis.Integer(0, 2, name="x")])
        w.add_process(np.array([5., 4.]), "signal", signal=True)
        w.add_data(np.array([10., 15.]), "ch0")
        w.add_norm_systematic("s", "signal", "ch0", 1.2)
        if with_term:
            w.add_external_likelihood_term(hess=histogram(H, ("signal", "s")), mean=MU)
        data = FitInputData(w.write(tmp_path, f"raw_{with_term}"))
        fit = JaxFitter(data, Mu(data, allowNegativeParam=signed), _default_options())
        np.testing.assert_array_equal(fit.parms.astype(str), ["signal", "s"])
        fit.set_nobs(data.data_obs)
        if blind:
            # Synthetic, deterministic offsets for both coordinate blocks.
            fit.blinding.enabled = True
            fit.blinding.offsets_poi_add = jnp.array([.27])
            fit.blinding.offsets_theta = jnp.array([-.17])
            fit._build_jit_kernels()
        fit.x = np.array([1.25, .25])
        return fit

    with_ext, base = make(True), make(False)
    d = with_ext.x - MU
    for freeze in (False, True):
        if freeze:
            for fit in (with_ext, base):
                fit.freeze_params("signal")
        mask = np.array([float(not freeze), 1.])
        expected = H * np.outer(mask, mask)
        value, grad, hess = with_ext.loss_val_grad_hess()
        v0, g0, h0 = base.loss_val_grad_hess()
        np.testing.assert_allclose(value - v0, .5 * d @ H @ d, atol=2.e-13)
        np.testing.assert_allclose(grad - g0, (H @ d) * mask, atol=2.e-13)
        np.testing.assert_allclose(hess - h0, expected, atol=2.e-12)
        p = np.array([.8, -.38])
        np.testing.assert_allclose(with_ext.loss_hessp(p) - base.loss_hessp(p),
                                   expected @ p, atol=2.e-12)
        np.testing.assert_allclose(with_ext.fisher_curvature() - base.fisher_curvature(),
                                   expected, atol=2.e-12)
