"""Smoke tests for the public multi-model CLI path and its physical defaults."""
import numpy as np
import pytest

from rabbit.param_models.helpers import load_model, load_models
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu
from tests.test_david_report_fixes import _load_rabbit_fit_module
from tests.test_loo_parity import _card


@pytest.mark.parametrize("allow_negative", [False, True])
def test_expected_signals_reach_additive_templates(allow_negative):
    data = _card(2)
    data.systematic_type = "normal"
    cli = _load_rabbit_fit_module()
    args = cli.make_parser().parse_args([
        "input.hdf5", "--prefitOnly", "--paramModel", "Mu",
        "--paramModel", "SharedMu", "bkg", "--expectSignal", "sig", "4",
        "--expectSignal", "r", "9", "--expectSignal", "tilt", "0.2",
        *(["--allowNegativeParam"] if allow_negative else []),
    ])
    model = load_models(args.paramModel, data, expectSignal=args.expectSignal,
                        allowNegativeParam=args.allowNegativeParam)
    internal = [4., 9.] if allow_negative else [2., 3.]
    np.testing.assert_equal(np.asarray(model.xparamdefault), internal)
    for m, value in zip(model.param_models, internal):
        np.testing.assert_equal(np.asarray(m.xparamdefault), [value])
    fit = JaxFitter(data, model, _default_options(noBinByBinStat=True))
    result = cli._run_single_jax_dataset(
        fit, data, args, dataset_kind="data", nobs=data.data_obs, varnobs=None,
        do_blinding=False,
    )
    np.testing.assert_allclose(result["prefit_params"], [*internal, .2])
    np.testing.assert_allclose(fit._additive_scale, [[4., 9.]])
    np.testing.assert_allclose(fit.nexpnom_j, np.asarray(data.norm) @ np.array([4., 9.]))


def test_unrelated_models_do_not_receive_expect_signal(monkeypatch):
    from rabbit_jax import param_models as pm

    class Strict(pm.Ones):
        @classmethod
        def parse_args(cls, indata, *args, **kwargs):
            assert "expectSignal" not in kwargs
            return cls(indata)

    monkeypatch.setitem(pm.BASELINE_MODELS, "Strict", Strict)
    data = _card(2)
    model = load_models([["Strict"], ["Mu"]], data, expectSignal=[("sig", 4.)])
    np.testing.assert_allclose(model.xparamdefault, [2.])
    with pytest.raises(ValueError, match="Unknown"):
        load_models([["Strict"], ["Mu"]], data, expectSignal=[("bogus", 1.)])
    with pytest.raises(ValueError, match="Ambiguous"):
        load_models([["Mu"], ["Mu"]], data, expectSignal=[("sig", 1.)])


def test_only_explicit_module_paths_are_redirected(monkeypatch):
    monkeypatch.setenv("RABBIT_PARAM_MODEL_MODULES", "other.backend=rabbit_jax.param_models")
    assert isinstance(load_model("other.backend.Mu", _card(2)), Mu)
    with pytest.raises(ModuleNotFoundError):
        load_model("other.backend.extra.Mu", _card(2))
    monkeypatch.setenv("RABBIT_PARAM_MODEL_MODULES", "other.backend=x;other.backend=y")
    with pytest.raises(ValueError, match="conflicting"):
        load_model("other.backend.Mu", _card(2))
