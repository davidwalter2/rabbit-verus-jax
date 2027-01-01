"""Budgeting the BB-frozen block of the traditional impact Hessian."""

import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu


def _fit():
    norm = np.array([[10., 20.], [12., 40.], [21., 15.]])
    card = FitInputData.from_arrays(
        procs=["sig", "bg"], signals=["sig"], norm=norm, sumw2=norm,
        data_obs=norm.sum(axis=1), systs=["a", "b", "c", "d"],
        logk=np.arange(24).reshape(3, 2, 4) * 0.01,
    )
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options())
    fit.set_nobs(card.data_obs)
    return fit


def test_stat_hessian_order_and_partial_chunk(monkeypatch):
    fit = _fit()
    fit.freeze_params("a")
    monkeypatch.setattr(fit, "_choose_hvp_chunk_size", lambda n, **kw: min(n, 2))
    # Asimov likelihood with beta held fixed.
    norm = np.asarray(fit.indata.norm)
    jac = np.column_stack((norm[:, 0], np.einsum("bp,bps->bs", norm, fit.indata.logk)))
    h = jac.T @ (jac / norm.sum(axis=1)[:, None]) + np.diag(fit.cw_np)
    block = [3, 0, 2]
    np.testing.assert_allclose(fit.hess_stat_no_bbb(block), h[np.ix_(block, block)], atol=1.e-10)


def test_oom_halves_only_requested_block(monkeypatch):
    fit = _fit()
    calls = []
    h = np.arange(25.).reshape(5, 5)
    h = h + h.T

    def fake(x, e, *args):
        calls.append(len(e))
        if len(e) > 1:
            raise RuntimeError("RESOURCE_EXHAUSTED: test")
        return np.asarray(e) @ h

    monkeypatch.setattr(fit, "_choose_hvp_chunk_size", lambda n, **kw: n)
    fit._jit_hessp_no_bbb_chunk = fake
    block = [4, 2, 0, 3]
    np.testing.assert_array_equal(fit.hess_stat_no_bbb(block), h[np.ix_(block, block)])
    assert calls == [4, 2, 1, 1, 1, 1]
    with pytest.raises(ValueError, match="Invalid Hessian"):
        fit.hess_stat_no_bbb([-1])


@pytest.mark.parametrize("error", ["RESOURCE_EXHAUSTED", "invalid value"])
def test_single_column_failure_propagates(error):
    fit = _fit()

    def fail(*args):
        raise RuntimeError(error)

    fit._jit_hessp_no_bbb_chunk = fail
    with pytest.raises(RuntimeError, match=error):
        fit.hess_stat_no_bbb([0])


@pytest.mark.parametrize("k,legacy", [(2, False), (4, False), (3, True)])
@pytest.mark.parametrize("gaussian", [False, True])
def test_fixed_beta_at_centres_cancels_for_identical_replicas(k, legacy, gaussian):
    """Identical folds give one copy of the fixed-beta data Hessian."""
    from tests.test_loo_parity import _card

    card = _card(k)
    card.norm_folds = np.stack([card.norm / k] * k)
    card.sumw2_folds = np.stack([card.sumw2 / k] * k)
    card.logk_folds = np.stack([card.logk] * k)
    if legacy:
        card.mcstat_fold_logk = None
    fit = JaxFitter(card, Mu(card, allowNegativeParam=gaussian), _default_options(
        allowNegativeParam=gaussian, chisqFit=gaussian, mcStatDebias="kfold",
        binByBinStatMode="lite", binByBinStatType="normal-multiplicative" if gaussian else "gamma",
        mcStatFoldMinKstat=0., mcStatFoldMaxDeviation=0., jitCompile=True,
    ))
    assert fit._use_loo == (not legacy)
    variance = card.norm.sum(axis=1)
    fit.set_nobs(1.4 * variance, variance if gaussian else None)
    signal = card.norm[:, 0]
    for centres in (np.ones(4), np.array([1.1, .8, .9, 1.05])):
        fit.bbstat.set_beta0(centres)
        fit._profile_beta()
        fitted = np.array(fit.bbstat.beta, copy=True)
        # At x=1 the fixed Gaussian mean has derivative beta * signal.
        # For Poisson data with mu=x^2 the log term is independent of beta
        # after differentiation. The compensator is identical in both calls.
        if gaussian:
            delta = np.sum((centres**2 - fitted**2) * signal**2 / variance)
        else:
            delta = 2. * np.sum((centres - fitted) * signal)
        assert abs(delta) > 1.
        order = [True, False, True] if gaussian else [False, True, False]
        blocks = [fit.hess_stat_no_bbb([0], at_centres=setting) for setting in order]
        np.testing.assert_array_equal(blocks[0], blocks[2])
        difference = blocks[order.index(True)] - blocks[order.index(False)]
        np.testing.assert_allclose(difference, [[delta]], rtol=1.e-11, atol=1.e-10)
        np.testing.assert_array_equal(fit.bbstat.beta, fitted)


@pytest.mark.parametrize("sparse", [False, True])
def test_full_beta_centres_with_unequal_delete_one_shapes(tmp_path, sparse):
    """Different response slopes in every replica, with no equal-fold symmetry."""
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_loo_writer import Sample

    n = np.array([[18., 24., 15., 23.], [15., 29., 21., 17.]])
    up = n + [[3., -1., 2., 0.], [1., -4., 3., 5.]]
    k = n.shape[1]
    axes = [SimpleAxis(name="x", size=2), SimpleAxis(name="fold", size=k)]
    writer = TensorWriter(sparse=sparse)
    writer.add_channel(axes[:1], "obs")
    writer.add_data(np.array([98., 73.]), "obs")
    writer.add_process(Sample(axes, n), "sig", "obs", signal=True, fold_axis=-1)
    writer.add_systematic(Sample(axes, up), "tilt", "sig", "obs", fold_axis=-1)
    card = FitInputData(writer.write(tmp_path, "folded"))
    fit = JaxFitter(card, Mu(card), _default_options(
        mcStatDebias="kfold", binByBinStatMode="full", binByBinStatType="gamma",
        mcStatFoldMinKstat=0., mcStatFoldMaxDeviation=0., mcStatFoldBound=0.,
    ))
    fit.set_nobs(card.data_obs)

    def curvature(beta):
        fit.bbstat.set_beta0(beta[:, None])
        return fit.hess_stat_no_bbb([1], at_centres=True)[0, 0]

    # For one process the log of the prediction is linear in tilt.
    # The term proportional to the predicted count gives n * slope**2.
    total, varied = n.sum(1), up.sum(1)
    remaining = total[:, None] - n
    slopes = np.log((varied[:, None] - up) / remaining)
    second = k * total * np.log(varied / total)**2 - (remaining * slopes**2).sum(1)
    shift = np.array([.18, -.13])
    expected = shift @ second
    assert abs(expected) > .01
    actual = curvature(1. + shift) - curvature(np.ones(2))
    np.testing.assert_allclose(actual, expected, rtol=1.e-10, atol=1.e-12)
