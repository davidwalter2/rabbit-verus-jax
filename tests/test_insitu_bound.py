"""Production nuisance layout, exact curvature and public regularizer APIs."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.param_models.param_model import axes_in_channel_order, Mu
from rabbit.regularization import helpers
from rabbit.regularization.insitu import AUX_NAME, InSituEfficiencyBound
from rabbit_jax.fitter import JaxFitter, _default_options


def data(n=2, **changes):
    bundle = dict(
        effmc=np.linspace(.74, .92, n),
        labels=[f"a{i}" for i in range(n)],
        basis=np.tile([.65, .35, 0.], (n, 1)),
        coeff_index=np.column_stack([np.arange(n), np.arange(n), np.zeros(n, dtype=int)]),
        coeff_scale=np.array([.25]), offset=np.linspace(-.25, .1, n),
    )
    bundle.update(changes)
    return SimpleNamespace(auxiliary={AUX_NAME: bundle})


@pytest.mark.parametrize("n", [2, 9])
@pytest.mark.parametrize("smooth,kind", [(0., "rational"), (.4, "rational"), (.3, "softplus")])
def test_reference_value_derivatives_and_hessian(n, smooth, kind):
    raw = data(n)
    b = raw.auxiliary[AUX_NAME]
    reg, = helpers.load_regularizers(
        [["InSituEfficiencyBound", f"smooth={smooth}", f"smoothKind={kind}"]], raw
    )
    labels = ["other"] + b["labels"][::-1]
    labels.insert(2, "gap")
    reg.set_expectations(None, None, labels)
    assert (reg._grouped is not None) == (n > 2)
    pos = jnp.array([labels.index(name) for name in b["labels"]])
    x = jnp.linspace(3., -3., n + 2)

    def reference(params):
        sf = 1. + b["offset"] + .25 * params[pos]
        fail = (1. - b["effmc"] * sf) / (1. - b["effmc"])
        def hinge(z):
            if not smooth:
                return jax.nn.relu(z)**2
            if kind == "softplus":
                return (smooth * jnp.logaddexp(0., z / smooth))**2
            return jax.nn.relu(z)**3 / (jax.nn.relu(z) + smooth)
        return (hinge((.05 - fail) / .02) + hinge((.5 - sf) / .1)).sum()

    for deriv in [lambda f: f, jax.grad, jax.hessian]:
        np.testing.assert_allclose(jax.jit(deriv(reg))(x), deriv(reference)(x),
                                   atol=1.e-10, rtol=1.e-12)
    h = jax.hessian(reference)(x)
    for nout in (0, n, n + 2):
        np.testing.assert_allclose(reg.compute_nll_penalty_hessian(x, nout),
                                   h[:nout, :nout], atol=1.e-10, rtol=1.e-12)
    reg.set_expectations(None, None, b["labels"])
    # Re-arming the same penalty for a different fitter must discard old indices.
    np.testing.assert_allclose(reg(x[pos]), reference(x), atol=1.e-10)


def test_no_mapping_cli_loader_and_fitter():
    card = FitInputData.from_arrays(
        procs=["sig"], signals=["sig"], norm=np.array([[10.]]), data_obs=np.array([10.]),
        systs=["a0", "a1"], auxiliary=data().auxiliary,
    )
    reg, = helpers.load_regularizers([["InSituEfficiencyBound", "passFloor=0"]], card)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True),
                    _default_options(noBinByBinStat=True), regularizers=[reg])
    fit.defaultassign()
    fit.x = np.array([1., -4., 1.])
    loss, grad, hess = fit.loss_val_grad_hess()
    assert loss > 8.5 and grad[2] > 1.
    assert grad[1] == -4. and hess[1, 1] == 1.
    np.testing.assert_allclose(hess - reg.compute_nll_penalty_hessian(fit.x),
                               np.diag([10., 1., 1.]), atol=1.e-9)
    axes = [SimpleNamespace(name=name) for name in ("eta", "pt", "charge")]
    assert axes_in_channel_order(["charge", "eta"], axes) == [axes[0], axes[2]]


@pytest.mark.parametrize("changes", [
    dict(effmc=[1., 0.]), dict(coeff_scale=[np.nan]), dict(coeff_index=[[1.5]]),
    dict(labels=["repeat", "repeat"]), dict(offset=[1., 2., 3.]), dict(basis=[[np.nan]]),
])
def test_invalid_bundle(changes):
    with pytest.raises(ValueError):
        InSituEfficiencyBound(None, jnp.float64, indata=data(**changes))


def test_required_inputs_and_missing_parameters():
    with pytest.raises(ValueError, match="auxiliary"):
        helpers.load_regularizers([["InSituEfficiencyBound"]], SimpleNamespace())
    with pytest.raises(ValueError, match="mapping"):
        helpers.load_regularizers([["SVD"]], data())
    reg, = helpers.load_regularizers([["InSituEfficiencyBound"]], data())
    with pytest.raises(ValueError, match="a1"):
        reg.set_expectations(None, None, ["a0"])
