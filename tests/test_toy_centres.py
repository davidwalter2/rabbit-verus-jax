"""Exercise the actual per-dataset CLI path including its prefit reset."""
import numpy as np
import pytest

from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu
from tests.test_loo_parity import _card
from tests.test_david_report_fixes import _load_rabbit_fit_module


@pytest.mark.parametrize("mode", ["frequentist", "bayesian", "none"])
def test_cli_toys_keep_randomized_centres_and_initialize_once(mode):
    cli = _load_rabbit_fit_module()
    args = cli.make_parser().parse_args(["input.hdf5", "--prefitOnly", "--toysSystRandomize", mode])
    data = _card(2)
    f = JaxFitter(data, Mu(data), _default_options())
    reference = JaxFitter(data, Mu(data), _default_options())
    rng = np.random.default_rng(7)
    source = np.random.default_rng(7)
    for _ in range(2):
        reference.defaultassign()
        reference.set_nobs(data.data_obs)
        reference.toyassign(source, syst_randomize=mode)
        cli._run_single_jax_dataset(
            f, data, args, dataset_kind="toy", nobs=data.data_obs,
            varnobs=None, do_blinding=False, toy_rng=rng,
        )
        np.testing.assert_equal(f.x0, reference.x0)
        np.testing.assert_equal(f.nobs_np, reference.nobs_np)
        np.testing.assert_array_equal(f.bbstat.beta0, reference.bbstat.beta0)
        assert f.x0[0] == f.x0default_np[0]
        if mode == "frequentist":
            assert f.x0[1] != f.x0default_np[1]
            assert np.any(f.bbstat.beta0 != f.bbstat.default_beta0())
        else:
            np.testing.assert_equal(f.x0, f.x0default_np)
            np.testing.assert_array_equal(f.bbstat.beta0, f.bbstat.default_beta0())
        np.testing.assert_equal(f.x, f.x0default_np)
