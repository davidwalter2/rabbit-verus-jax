"""Integration with the real card reader, fitted priors, curvature and scans."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from rabbit import io_tools
from rabbit.inputdata import FitInputData
from rabbit.param_models.unbinned_params import UnbinnedParams
from rabbit_jax.fitter import JaxFitter, _default_options
from .test_unbinned_writer import DATA, CONFIG, card


def _fit(out, **options):
    inputs = FitInputData(card(out))
    return JaxFitter(inputs, UnbinnedParams(inputs), _default_options(**options))


def reference(x):
    # Two independent copies of the same Gaussian sample plus one shared prior.
    var = .025**2 * x[0]
    residual = jnp.asarray(DATA["mobs"]) - CONFIG["m_ref"] * .001 * x[1]
    return jnp.sum(jnp.log(2.*np.pi*var) + residual**2/var) + .5*((x[0]-1.03)/.1)**2


@pytest.mark.parametrize("mode,chunk", [("graph", 5), ("eager", 17), ("graph", 0)])
def test_gaussian_roundtrip(tmp_path, mode, chunk):
    fit = _fit(tmp_path, unbinnedChunk=chunk, unbinnedChunkMode=mode, hvpBatch=8)
    term, i = fit.unbinned_terms[0]
    assert term.chunk == (chunk or 7) and term.chunk_mode == mode
    np.testing.assert_array_equal(i, [1, 0])
    assert not fit._can_use_linearized_hvp() and not fit.is_linear and fit.hvp_batch == 1
    x = np.array([1.1, -.2])
    ref = jax.hessian(reference)(x)
    val, grad, hess = fit.loss_val_grad_hess(x)
    np.testing.assert_allclose(val, reference(x), atol=2.e-10, rtol=1.e-11)
    np.testing.assert_allclose(grad, jax.grad(reference)(x), atol=2.e-10, rtol=1.e-11)
    for h in [hess, fit.loss_hess(x), fit.fisher_curvature(x), fit.hess_ordinary_meat(x)]:
        np.testing.assert_allclose(h, ref, atol=2.e-10, rtol=1.e-11)
    fit.freeze_params("alpha")
    assert fit.loss_val_grad(x)[1][1] == 0.
    np.testing.assert_allclose(fit.loss_hessp([1., 1.], x), [ref[0,0], 0.], atol=2.e-10)


def test_joint_fit(tmp_path):
    fit = _fit(tmp_path, noBinByBinStat=True)
    fit.minimize()
    assert fit.status == 0
    np.testing.assert_allclose(jax.grad(reference)(fit.x), 0., atol=1.e-5)
    np.testing.assert_allclose(fit.cov, np.linalg.inv(jax.hessian(reference)(fit.x)), atol=2.e-10)
    np.testing.assert_allclose(fit.x[1], 0., atol=1.e-5)


@pytest.mark.parametrize("option", [dict(forceLinear=True), dict(unbinnedChunk=-1),
                                    dict(unbinnedChunkMode="other")])
def test_unsupported_options(tmp_path, option):
    with pytest.raises(ValueError):
        _fit(tmp_path, **option)


def test_unbinned_cli(tmp_path):
    path = card(tmp_path)
    cmd = [sys.executable, "-B", str(Path(__file__).parents[1] / "bin/rabbit_fit.py"),
           str(path), "-o", str(tmp_path), "-t", "0", "--unblind", ".*",
           "--noBinByBinStat", "--paramModel", "UnbinnedParams", "--unbinnedChunk", "5"]
    subprocess.run(cmd, check=True)
    result = io_tools.get_fitresult(tmp_path / "fitresults.hdf5")
    values = result["parms"].get().values()
    np.testing.assert_allclose(result["chi2"], ((values[0] - 1.03) / .1)**2, atol=1.e-10)
    np.testing.assert_allclose(result["nllvalreduced"], reference(values), atol=2.e-10)
    np.testing.assert_allclose(jax.grad(reference)(values), 0., atol=1.e-5)
    # The stock plotter must receive the binned statistic even though
    # nllvalreduced includes the unbinned density at the joint optimum.
    assert not result["postfit_profile"]
    assert result["chi2_saturated"] == result["chi2"]
    assert result["ndf_saturated"] == result["ndfsat"]


def test_blind_transitions(tmp_path):
    inputs = FitInputData(card(tmp_path))
    fit = JaxFitter(inputs, UnbinnedParams(inputs), _default_options(noBinByBinStat=True),
                    do_blinding=True)
    fit.blinding.values_poi_add = np.array([.1])
    x = np.array([1.13, .02])
    for armed in [False, True, False]:
        fit.blinding._arm(armed)
        point = np.asarray(fit._to_physical_x(jnp.asarray(x)))
        assert bool(np.any(point != x)) == armed
        val, grad = fit.loss_val_grad(x)
        np.testing.assert_allclose(val, reference(point), atol=2.e-10, rtol=1.e-11)
        np.testing.assert_allclose(grad, jax.grad(reference)(point), atol=2.e-10, rtol=1.e-11)


@pytest.mark.parametrize("signed", [True, False])
def test_shared_binned_parameters(tmp_path, signed):
    from rabbit_jax.param_models import Mu
    entries = FitInputData(card(tmp_path)).unbinned_terms

    def make(terms):
        inp = FitInputData.from_arrays(
            procs=["width"], signals=["width"], systs=["alpha"], data_obs=np.array([9., 16.]),
            norm=np.array([[10.], [15.]]), sumw2=np.array([[1.], [3.]]),
            logk=np.array([.05, -.02]).reshape(2, 1, 1), unbinned_terms=terms)
        return JaxFitter(inp, Mu(inp, allowNegativeParam=signed), _default_options())

    fit, base = make(entries), make([])
    fit._force_bin_dgemm = True
    assert not fit._can_use_linearized_hvp()
    x = np.array([1.16, -.12])
    def candidate(x):
        v = x[0] if signed else x[0]**2
        return reference(jnp.stack([v, x[1]])) - .5*((v-1.03)/.1)**2
    for fn, derivative in [("loss_hess", jax.hessian(candidate)),
                           ("fisher_curvature", jax.hessian(candidate))]:
        got = getattr(fit, fn)(x) - getattr(base, fn)(x)
        np.testing.assert_allclose(got, derivative(x), rtol=2.e-10, atol=1.e-10)
    f, g = fit.loss_val_grad(x)
    b, gb = base.loss_val_grad(x)
    np.testing.assert_allclose(f - b, candidate(x), atol=2.e-10)
    np.testing.assert_allclose(g-gb, jax.grad(candidate)(x), atol=2.e-10)
    fit.x = x.copy()
    np.testing.assert_allclose(fit.saturated_test(f)["chi2"], 2*b, atol=2.e-10)
    from rabbit_jax.direct_hessian import (
        can_use_direct_hessian, direct_hessian_ineligibility_reason, direct_hessian, direct_fisher,
    )
    assert not can_use_direct_hessian(fit)
    assert direct_hessian_ineligibility_reason(fit) == "unbinned_terms"
    base.use_direct_hessian = False
    for obj, reason in ((fit, "unbinned_terms"), (base, "disabled")):
        for fn in (direct_hessian, direct_fisher):
            with pytest.raises(ValueError, match=reason):
                fn(obj)


def test_folded_joint_gof(tmp_path):
    from rabbit_jax.param_models import Mu
    from tests.test_loo_parity import _card

    def make(terms):
        inp = _card(4)
        inp.procs = np.asarray([b"width", b"bkg"])
        inp.signals = np.asarray([b"width"])
        inp.systs = np.asarray([b"alpha"])
        inp.unbinned_terms = terms
        return JaxFitter(inp, Mu(inp, allowNegativeParam=True),
                         _default_options(mcStatDebias="kfold", allowNegativeParam=True))

    fit, base = make(FitInputData(card(tmp_path)).unbinned_terms), make([])
    fit.x = base.x = np.array([1.02, .05])
    assert abs(fit.reduced_nll() - base.reduced_nll()) > 1.
    assert base.mcstat_bb_compensator_value() > 0.
    got = fit.saturated_test(no_hessian=True)
    ref = base.saturated_test(no_hessian=True)
    for key in ("chi2", "mcstat_gof_q", "mcstat_gof_pvalue"):
        assert np.isfinite(ref[key])
        np.testing.assert_allclose(got[key], ref[key], atol=1.e-10)
