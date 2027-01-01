"""Absolute likelihood reporting, independently of fit-result serialization."""
import math
from pathlib import Path
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import gammaln, xlogy

from rabbit import io_tools
from rabbit.inputdata import FitInputData
from rabbit.tensorwriter import TensorWriter
from rabbit_jax.bbstat import saturated_offset
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.io_and_aux import SimpleAxis
from rabbit_jax.param_models import Mu
from tests.test_loo_writer import Sample
from tests.test_writer_external import histogram


@pytest.mark.parametrize("poisson", [True, False])
def test_count_constant(poisson):
    for x in (0., 1.e-12, .03125, 1., 20., 255., 256., 257., 512., 1024.):
        exact = 0. if not x else gammaln(x + int(poisson)) - xlogy(x, x) + x
        assert float(saturated_offset(x, poisson=poisson)) == pytest.approx(exact, abs=2.e-12)
    x = 1.e22
    direct = 0.5 * (math.log(2. * math.pi) + (1 if poisson else -1) * math.log(x))
    assert float(saturated_offset(x, poisson=poisson)) == pytest.approx(direct, abs=2.e-14)


def card(tmp_path, folds=1):
    w = TensorWriter()
    x = SimpleAxis(name="x", size=2)
    w.add_channel([x])
    w.add_data(np.array([0., 6.]), "ch0")
    if folds == 1:
        w.add_process(np.array([5., 11.]), "A", signal=True, variances=np.array([2., 5.]))
    else:
        f = SimpleAxis(name="fold", size=folds)
        raw = np.array([5., 11.])[:, None] * np.arange(1., folds + 1)
        w.add_process(Sample([x, f], raw), "A", signal=True, fold_axis="fold")
    w.add_norm_systematic("rate", "A", "ch0", 1.1)
    w.add_external_likelihood_term(hess=histogram(np.eye(1), ("rate",)), lognorm=5.)
    return w.write(tmp_path)


@pytest.mark.parametrize("folds", [1, 2, 4])
@pytest.mark.parametrize("kind", ["gamma", "normal-additive", "normal-multiplicative"])
def test_current_full_nll(tmp_path, kind, folds):
    data = FitInputData(card(tmp_path, folds))
    opts = _default_options(binByBinStatType=kind)
    if folds > 1:
        opts.mcStatDebias = "kfold"
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), opts)
    fit.set_nobs(data.data_obs)
    fit.x = np.array([1.3, -.25])
    if kind == "gamma":
        fit.bbstat.set_beta0([.75, 1.05])
    k = np.asarray(fit.bbstat.kstat)
    if kind == "gamma":
        alpha = k * [.75, 1.05]
        extra = (gammaln(alpha) - xlogy(alpha, alpha) + alpha).sum()
    else:
        extra = .5 * np.log(2. * np.pi / k).sum()
    expected = (gammaln(7.) - 6. * np.log(6.) + 6. + extra + 5. + .5 * np.log(2. * np.pi))
    assert fit.full_nll() - fit.reduced_nll() == pytest.approx(expected, abs=1.e-11)
    explicit = fit._compute_nll_jax(jnp.asarray(fit.x), *fit._current_args(), full_nll=True)
    assert np.isfinite(explicit)
    assert fit.full_nll() == pytest.approx(float(explicit), abs=2.e-11)


@pytest.mark.parametrize("full", [False, True])
def test_public_cli_full_nll(tmp_path, full):
    command = [sys.executable, "-B", str(Path(__file__).parents[1] / "bin/rabbit_fit.py"),
               str(card(tmp_path)), "-o", str(tmp_path), "-t", "-1", "--noBinByBinStat"]
    subprocess.run(command + (["--fullNll"] if full else []), check=True)
    result = io_tools.get_fitresult(tmp_path / "fitresults.hdf5", result="asimov")
    assert "nllvalreduced" in result
    if full:
        n = np.array([5., 11.])
        target = (gammaln(n + 1) - xlogy(n, n) + n).sum() + 5. + .5 * np.log(2. * np.pi)
        assert float(result["nllvalfull"]) - float(result["nllvalreduced"]) == pytest.approx(target, abs=2.e-11)
    else:
        assert "nllvalfull" not in result
