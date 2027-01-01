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
        result = cli._run_single_jax_dataset(
            f, data, args, dataset_kind="toy", nobs=data.data_obs,
            varnobs=None, do_blinding=False, toy_rng=rng,
        )
        np.testing.assert_equal(result['prefit_params'], f.x0default_np)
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


def test_frequentist_sample_and_prefit_are_independent_of_the_constraint_draw():
    cli = _load_rabbit_fit_module()
    args = cli.make_parser().parse_args(["input.hdf5", "--prefitOnly", "--noBinByBinStat",
                                         "--toysSystRandomize", "frequentist"])
    data = _card(2)
    fit = JaxFitter(data, Mu(data), _default_options(noBinByBinStat=True))
    rng, ref = np.random.default_rng(9), np.random.default_rng(9)
    for _ in range(2):
        draws = ref.standard_normal(2)
        observations = ref.poisson(data.norm.sum(axis=1))
        out = cli._run_single_jax_dataset(
            fit, data, args, dataset_kind="toy", nobs=data.data_obs,
            varnobs=None, do_blinding=False, toy_rng=rng,
        )
        np.testing.assert_array_equal(fit.x0, [1., draws[1]])
        np.testing.assert_array_equal(fit.nobs_np, observations)
        np.testing.assert_array_equal(out["prefit_params"], [1., 0.])


def test_explicit_prior_mean_survives_expect_signal():
    cli = _load_rabbit_fit_module()
    args = cli.make_parser().parse_args(["input.hdf5", "--prefitOnly", "--expectSignal", "sig", "5"])
    data = _card(2)
    model = Mu(data, allowNegativeParam=True)
    model.prior_means, model.prior_sigmas = [1.6], [0.2]
    fit = JaxFitter(data, model, _default_options())
    result = cli._run_single_jax_dataset(
        fit, data, args, dataset_kind="data", nobs=data.data_obs, varnobs=None, do_blinding=False,
    )
    assert result["prefit_params"][0] == fit.x0[0] == 1.6


def _pseudo_card(tmp_path):
    import hist
    from rabbit.tensorwriter import TensorWriter

    w = TensorWriter()
    w.add_channel([hist.axis.Integer(0, 2, name="bin", flow=False)], "ch0")
    w.add_process(np.array([100., 150.]), "testPseudoRate", signal=True)
    w.add_data(np.array([90., 135.]), "ch0")
    w.add_pseudodata(np.array([110., 165.]), "up", "ch0")
    w.add_pseudodata(np.array([90., 135.]), "down", "ch0")
    return w.write(tmp_path)


def test_named_datasets_follow_toys(tmp_path):
    import h5py
    from rabbit import io_tools

    cli = _load_rabbit_fit_module()
    card = _pseudo_card(tmp_path)

    def run(label, *opts):
        dest = tmp_path / label
        assert cli.main([str(card), "-o", str(dest), "--noBinByBinStat",
                         "--allowNegativeParam", "--saveHists", "--noChi2",
                         "--unblind", ".*", "--seed", "4242", *opts]) == 0
        return dest / "fitresults.hdf5"

    def observed(path, result):
        with h5py.File(path) as f:
            r = io_tools.get_fitresult(f, result)
            return r["mappings"]["BaseMapping"]["channels"]["ch0"]["hist_nobs"].get().values()

    default = run("default", "--pseudoData", "up")
    with h5py.File(default) as f:
        assert {k for k in f if k.startswith("results")} == {"results_asimov_up"}
    np.testing.assert_array_equal(observed(default, "asimov_up"), [100., 150.])

    mixed = run("mixed", "-t", "0", "-1", "2", "--pseudoData")
    repeat = run("repeat", "-t", "2", "--pseudoData")
    with h5py.File(mixed) as f:
        assert {k for k in f if k.startswith("results")} == {
            f"results{suffix}_{label}" for suffix in ("", "_asimov", "_toy1", "_toy2")
            for label in ("up", "down")
        }
    for label, data in [("up", [110., 165.]), ("down", [90., 135.])]:
        np.testing.assert_array_equal(observed(mixed, label), data)
        np.testing.assert_array_equal(observed(mixed, f"asimov_{label}"), [100., 150.])
        for t in (1, 2):
            key = f"toy{t}_{label}"
            np.testing.assert_array_equal(observed(mixed, key), observed(repeat, key))
    assert not np.array_equal(observed(mixed, "toy1_up"), observed(mixed, "toy1_down"))


def test_named_data_blinding_isolated(tmp_path):
    from tests.test_blind_lifecycle import run, values

    card = _pseudo_card(tmp_path)
    mixed = run(card, tmp_path / "mixed", "-t", "0", "-1", "--pseudoData", "down")
    data = run(card, tmp_path / "data", "-t", "0")
    # The selected column has the same contents as this artificial card's
    # observations. Never include offsets in assertion diagnostics.
    if not np.allclose(values(mixed, "down"), values(data), atol=1.e-7, rtol=0.):
        pytest.fail("The named data column used a different blinding policy")
    if not np.allclose(values(mixed, "asimov_down"), 1., atol=1.e-7, rtol=0.):
        pytest.fail("A data offset leaked into a named Asimov fit")


def test_named_data_columns_and_labels():
    from types import SimpleNamespace

    cli = _load_rabbit_fit_module()
    args = SimpleNamespace(pseudoData=[], toys=[-1, 0])
    data = SimpleNamespace(
        pseudodatanames=["a", "b"], data_obs=np.zeros(2),
        pseudodata_obs=np.array([[1., 2.], [3., 4.]]),
        pseudodata_var=np.array([[11., 12.], [13., 14.]]),
    )
    a, b, c, d = list(cli._fit_datasets(args, data))
    assert a[3] is None and b[3] is None
    np.testing.assert_array_equal(c[3], [11., 13.])
    np.testing.assert_array_equal(d[3], [12., 14.])
    data.pseudodata_var = np.ones(3)
    with pytest.raises(ValueError, match="variance shape"):
        list(cli._fit_datasets(args, data))
    data.pseudodatanames = ["a", "a"]
    with pytest.raises(ValueError, match="distinct"):
        list(cli._fit_datasets(args, data))


@pytest.mark.parametrize("requests", [["0", "0"], ["-1", "-1"], ["1", "2"], ["0", "-2"]])
def test_refuse_invalid_fit_list_before_card_io(tmp_path, requests, capsys):
    cli = _load_rabbit_fit_module()
    with pytest.raises(SystemExit) as err:
        cli.main([str(tmp_path / "absent.hdf5"), "-t", *requests])
    assert err.value.code == 2
    assert "error: -t" in capsys.readouterr().err


@pytest.mark.parametrize("collider", ["asimov_a", "toy2_a"])
def test_result_label_conflict_before_first_fit(collider):
    from types import SimpleNamespace

    cli = _load_rabbit_fit_module()
    args = SimpleNamespace(pseudoData=[], toys=[0, -1, 2], seed=317)
    data = SimpleNamespace(
        pseudodatanames=["a", collider], data_obs=np.zeros(2),
        pseudodata_obs=np.ones((2, 2)), pseudodata_var=None,
    )
    with pytest.raises(ValueError, match="Duplicate fit result"):
        next(cli._fit_datasets(args, data))


@pytest.mark.parametrize("variance", ["data", "mc"])
def test_asimov_chi2_variance_is_independent_of_stored_data(tmp_path, variance):
    import h5py
    import hist
    from rabbit import io_tools
    from rabbit.tensorwriter import TensorWriter

    cli = _load_rabbit_fit_module()
    w = TensorWriter()
    w.add_channel([hist.axis.Integer(0, 2, name="bin", flow=False)], "ch0")
    nominal = np.array([100., 150.])
    mc = np.array([29., 52.])
    observed = np.array([235., 480.])
    w.add_process(nominal, "rate", signal=True, variances=mc)
    w.add_data(nominal, "ch0", variances=observed)
    w.add_pseudodata(nominal, "column", "ch0")
    card = str(w.write(tmp_path))

    def run(label, *extra):
        dest = tmp_path / label
        assert cli.main([card, "-o", str(dest), "--chisqFit", "--chisqVariance", variance,
                         "--allowNegativeParam", "--noBinByBinStat", "--unblind", ".*",
                         "-t", "0", "-1", *extra]) == 0
        with h5py.File(dest / "fitresults.hdf5") as f:
            return {key: float(io_tools.get_fitresult(f, result)["parms"].get().variances()[0])
                    for key, result in (("obs", "column" if extra else None),
                                        ("model", "asimov_column" if extra else "asimov"))}

    plain = run("unnamed")
    named = run("named", "--pseudoData", "column")
    # For a linear rate and independent Gaussian bins, the precision is
    # the sum of squared prediction derivatives divided by bin variance.
    def expected(v):
        return 1. / np.sum(nominal**2 / v)

    target = expected(mc if variance == "mc" else nominal)
    assert plain["obs"] == pytest.approx(expected(mc if variance == "mc" else observed), rel=1.e-11)
    assert named["model"] == pytest.approx(target, rel=1.e-11)
    assert plain["model"] == pytest.approx(target, rel=1.e-11)
