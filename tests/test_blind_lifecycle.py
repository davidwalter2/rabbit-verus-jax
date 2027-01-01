"""Use an artificial card with names unrelated to any production blinding group."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from rabbit import io_tools
from rabbit.tensorwriter import TensorWriter
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.io_and_aux import SimpleAxis
from rabbit_jax.param_models import Mu


def tiny(tmp_path):
    w = TensorWriter()
    w.add_channel([SimpleAxis(name="x", size=3)])
    w.add_data(np.array([1018., 1018., 1030.]), "ch0")
    w.add_process(np.array([15., 20., 25.]), "synthLifecycleRate", signal=True,
                  variances=np.array([1., 3., 2.]))
    w.add_process(np.full(3, 1000.), "synthLifecycleBackground", signal=False,
                  variances=np.ones(3))
    return w.write(tmp_path)


def run(card, dest, *options):
    dest.mkdir()
    cmd = [sys.executable, "-B", str(Path(__file__).parents[1] / "bin/rabbit_fit.py"),
           str(card), "-o", str(dest), "--allowNegativeParam", "--noBinByBinStat",
           *options]
    subprocess.run(cmd, check=True)
    return dest / "fitresults.hdf5"


def values(path, result=None):
    return np.asarray(io_tools.get_fitresult(path, result=result)["parms"].get().values())


def test_dataset_order(tmp_path):
    src = tiny(tmp_path)
    mixed = run(src, tmp_path / "ad", "-t", "-1", "0")
    data = run(src, tmp_path / "d", "-t", "0")
    reverse = run(src, tmp_path / "da", "-t", "0", "-1")
    nominal = run(src, tmp_path / "u", "-t", "0", "--unblind", ".*")
    # Do not print offsets in assertion diagnostics.
    # A frame override selects the draw for real data, never an Asimov draw.
    forced = run(src, tmp_path / "frame", "-t", "-1", "0", "--blindingFrame", "mc")
    if not np.allclose(values(forced, "asimov"), 1., atol=1.e-7, rtol=0.):
        pytest.fail("A forced frame blinded a synthetic closure sample")
    reference = values(data)
    assert not bool(np.allclose(reference, values(nominal), atol=1.e-7, rtol=0.))
    for path in (mixed, reverse):
        if not np.allclose(reference, values(path), atol=1.e-7, rtol=0.):
            pytest.fail("Changing the dataset order changed the blinded data result")
        if not np.allclose(values(path, "asimov"), 1., atol=1.e-7, rtol=0.):
            pytest.fail("A data offset leaked into an Asimov result")


@pytest.mark.parametrize("k", [None, 2, 4])
def test_rearm_after_compilation(k):
    from tests.test_loo_parity import _card
    data = _card(k or 2)
    data.noiidxs = np.array([0])
    kwargs = dict(forceBinDgemm=True, allowNegativeParam=True,
                  mcStatDebias="kfold" if k else "none",
                  binByBinStatMode="lite", binByBinStatType="normal-multiplicative")
    def make(blind):
        return JaxFitter(data, Mu(data, allowNegativeParam=True),
                         _default_options(**kwargs), do_blinding=blind)
    fit, ref = make(True), make(False)
    # Artificial, controlled translations keep this test independent of
    # the offset generator and any actual blinded parameter names.
    fit.blinding.values_poi_add = np.array([.12])
    fit.blinding.values_theta = np.array([-.18])
    np.testing.assert_allclose(fit.nexpnom_j, ref.nexpnom_j, rtol=1.e-13)
    point = np.array([.99, -.03])
    def probes(f):
        a, g = f.loss_val_grad(point)
        ab, gb = f.loss_val_grad_batched(np.stack([point, point]))
        h = f.loss_hess(point)
        hv = f.loss_hessp(np.array([.3, -.1]), point)
        fish = f.fisher_curvature(point)
        return [a, g, ab, gb, h, hv, fish]
    ref.x0 = fit.x0.copy()
    fit.defaultassign()
    plain = probes(fit)
    for armed in [True, False, True]:
        fit.blinding._arm(armed)
        got = probes(fit)
        independent = make(True)
        independent.blinding.values_poi_add = np.array([.12])
        independent.blinding.values_theta = np.array([-.18])
        independent.blinding.arm(armed)
        want = probes(independent)
        for actual, expected in zip(got, want):
            np.testing.assert_allclose(actual, expected, atol=1.e-10, rtol=1.e-12)
        assert bool(abs(got[0] - plain[0]) > 1.e-7) == armed
    if k:
        fit.defaultassign()
        baseline = fit.loss_val_grad(point)
        fit.set_mcstat_asimov(True)
        fit.loss_val_grad(point)
        fit.set_mcstat_asimov(False)
        np.testing.assert_allclose(fit.loss_val_grad(point)[1], baseline[1], atol=1.e-10)


def test_frame_and_selective_unblinding():
    from tests.test_loo_parity import _card
    data = _card(2)
    data.noiidxs = np.array([0])
    pm = Mu(data, allowNegativeParam=True)
    fit = JaxFitter(data, pm, _default_options(
        blindingFrame="mc", unblind=["tilt"]), do_blinding=True)
    assert fit.blinding.frame == "mc"
    assert fit.blinding.frame_overrides_card
    assert fit.blinding.blinded_parameter_mask().tolist() == [True, False]
    fit.defaultassign()
    assert not fit.blinding.blinded_parameter_mask().any()
    f = fit._jit_val_grad
    fit.blinding.arm(False)
    assert f is fit._jit_val_grad
    fit.blinding.arm(True)
    assert f is not fit._jit_val_grad


def test_rearming_with_retained_residual_trace():
    """A reference to an earlier compiled function must not keep its offsets live."""
    import jax.numpy as jnp
    from tests.test_loo_parity import _card
    data = _card(4)
    data.noiidxs = np.array([0])
    options = _default_options(
        allowNegativeParam=True, mcStatDebias="kfold", mcStatDebiasCov="sandwich",
        binByBinStatMode="lite", binByBinStatType="normal-multiplicative",
    )
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), options, do_blinding=True)
    fit.defaultassign()
    point = jnp.asarray([.99, -.03], dtype=fit.dtype)
    rows = jnp.eye(fit.npar, dtype=fit.dtype)
    retained = []
    previous = None
    for armed, shift in [(False, 0.), (True, .12), (True, .07), (False, 0.)]:
        # Only synthetic translations on the artificial two-parameter card.
        fit.blinding.values_poi_add = np.array([shift])
        fit.blinding.values_theta = np.array([-.18])
        fit.blinding.arm(armed)
        retained.append(fit._jit_residual_scores)
        inputs = (point, rows, *fit._current_args())
        current = np.asarray(retained[-1](*inputs))
        reference = np.asarray(fit._residual_score_rows(*inputs))
        if previous is not None:
            assert retained[-1] is not retained[-2]
            assert not np.allclose(reference, previous)
        np.testing.assert_allclose(current, reference, rtol=1.e-11, atol=1.e-11)
        previous = reference
