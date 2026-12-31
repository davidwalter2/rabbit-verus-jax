"""Check priors and reject incompatible variance conventions before fitting."""
import numpy as np
import pytest

from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu
from tests.test_loo_parity import _card


def test_nonzero_prior_centres_and_overrides():
    card = _card(2)
    model = Mu(card, allowNegativeParam=True)
    model.prior_sigmas = [0.2]
    model.prior_means = [1.6]
    fitter = JaxFitter(card, model, _default_options())
    np.testing.assert_allclose(fitter.cw_np[0], 25.)
    fitter.defaultassign()
    assert fitter.x[0] == fitter.x0[0] == 1.6
    opts = _default_options(setConstraintMinimum=[(model.params[0], 1.4)])
    assert JaxFitter(card, model, opts).x0[0] == 1.4
    model.prior_sigmas = [np.inf]
    assert JaxFitter(card, model, _default_options()).x0[0] == model.xparamdefault[0]


def test_prior_shapes_and_positive_parameterization():
    card = _card(2)
    model = Mu(card, allowNegativeParam=False)
    for attr in ("prior_sigmas", "prior_means"):
        model.prior_sigmas = [0.]
        setattr(model, attr, [[1.]])
        with pytest.raises(ValueError, match=attr):
            JaxFitter(card, model, _default_options())
    model.prior_sigmas = [1.]
    model.prior_means = [1.]
    with pytest.raises(ValueError, match="allowNegativeParam"):
        JaxFitter(card, model, _default_options())


def test_moment_denominator():
    card = _card(2)
    def fit(no_bb=False):
        return JaxFitter(card, Mu(card), _default_options(
            mcStatDebias="continuousM", noBinByBinStat=no_bb))
    with pytest.raises(ValueError, match="moment"):
        fit()
    term = dict(name="mcstat", params=["tilt"], grad_values=None,
                hess_dense=np.array([[-0.02]]), hess_sparse=None, const=0., lognorm=0.)
    card.external_terms = [term]
    with pytest.raises(RuntimeError, match="does not record"):
        fit()
    term["mcstat_variance"] = "bare"
    with pytest.raises(RuntimeError, match="bb_inflated"):
        fit()
    assert fit(True).mcstat_M[-1, -1] == 0.02
    term["mcstat_variance"] = "bblite_inflated"
    assert fit().mcstat_M[-1, -1] == 0.02
    with pytest.raises(RuntimeError, match="bare"):
        fit(True)


def test_disallow_double_counting_and_constrained_debias():
    card = _card(2)
    for opts in (dict(), dict(mcStatDebias="kfold", noBinByBinStat=True)):
        with pytest.raises(ValueError, match="twice"):
            JaxFitter(card, Mu(card), _default_options(chisqFit=True, chisqVariance="mc", **opts))
    with pytest.raises(ValueError, match="--constraints"):
        JaxFitter(card, Mu(card), _default_options(mcStatDebias="kfold"), constraints=[object()])
