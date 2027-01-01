"""Exercise the 1D likelihood scan schema read by rabbit_plot_likelihood_scan.py."""
import os
import sys

import h5py
import numpy as np
import pytest

from rabbit import io_tools
from tests.test_debiased_diagnostics import _model


@pytest.mark.parametrize("fallback", [True, False])
@pytest.mark.parametrize("mode", ["sandwich", "curvature"])
def test_scan_histograms(tmp_path, monkeypatch, mode, fallback):
    if fallback:
        monkeypatch.setitem(sys.modules, "wums", None)
    fit = _model(mcStatDebiasCov=mode)
    fit.x = np.array([1., 0.])
    fit.cov_curv = np.diag([0.25, 0.1])
    fit.cov = np.diag([1., 0.1]) if mode == "sandwich" else fit.cov_curv.copy()
    factor = fit.cov_curv[0, 0] / fit.cov[0, 0]
    fit.edmval = 2.e-12
    points = []

    def minimize(**kwargs):
        assert fit.frozen_mask[0]
        points.append(fit.x[0])
        fit.cov = fit.cov_curv = None
        fit.edmval = 1.e-12

    # Include a refit below the starting minimum. Only the test statistic is clipped.
    monkeypatch.setattr(fit, "minimize", minimize)
    monkeypatch.setattr(fit, "reduced_nll", lambda: 10. + (fit.x[0] - 1.) * fit.x[0])
    scan = fit.nll_scan_result("sig", scan_range=1., n_points=4)
    assert len(points) == 4 and 1. not in points
    grid = np.linspace(1. - np.sqrt(fit.cov[0, 0]), 1. + np.sqrt(fit.cov[0, 0]), 5)
    raw = (grid - 1.) * grid
    np.testing.assert_array_equal(scan["grid"], grid)
    np.testing.assert_array_equal(scan["edms"], [1.e-12, 1.e-12, 2.e-12, 1.e-12, 1.e-12])
    np.testing.assert_array_equal(scan["delta_2nll"], np.maximum(0., 2 * factor * raw))
    assert scan["delta_nll"][1] < 0.
    result = dict(param_names=["sig", "bkg"], params=fit.x, variances=np.diag(fit.cov),
                  prefit_params=fit.x, prefit_variances=np.ones(2), status=0, covstatus=0,
                  nllvalreduced=10., edmval=fit.edmval, scans={"sig": scan})
    path = tmp_path / "results.hdf5"
    io_tools.write_fitresults_hdf5(path, {"results": result}, {})
    with h5py.File(path) as f:
        out = io_tools.get_fitresult(f)
        h = out["nll_scan_sig"].get()
        if fallback:
            assert isinstance(h, io_tools._SimpleHistView)
        elif os.environ.get("RABBIT_TEST_WUMS") == "1":
            import hist
            assert isinstance(h, hist.Hist)
        np.testing.assert_array_equal(np.asarray(h.axes["scan"], dtype=float), grid)
        np.testing.assert_array_equal(h.values(), factor * raw)
        np.testing.assert_array_equal(out["scans"]["sig"]["delta_2nll"], scan["delta_2nll"])
        if mode == "sandwich":
            unadjusted = out["nll_scan_unadjusted_sig"].get()
            np.testing.assert_array_equal(unadjusted.values(), raw)
        else:
            assert "nll_scan_unadjusted_sig" not in out


def test_scan_legacy_units_and_ambiguous_labels():
    old = dict(grid=[0., 1., 2.], delta_2nll=[2., 0., 4.])
    specs = dict(io_tools._scan_histograms({"sig": old}))
    np.testing.assert_equal(specs["nll_scan_sig"]["values"], [1., 0., 2.])
    with pytest.raises(ValueError, match="one value"):
        list(io_tools._scan_histograms({"sig": dict(old, grid=[0.])}))
    with pytest.raises(ValueError, match="distinct finite"):
        list(io_tools._scan_histograms({"sig": dict(old, grid=[0., 1., 1.])}))
    with pytest.raises(ValueError, match="Duplicate"):
        list(io_tools._scan_histograms({"unadjusted_sig": old,
                                       "sig": dict(old, delta_nll_unadjusted=old["delta_2nll"])}))


@pytest.mark.parametrize("options,reason", [
    (["--noHessian"], "Remove --noHessian"),
    (["--prefitOnly"], "Remove --prefitOnly"),
    (["--noHessian", "--snapshot", "initial.hdf5"], "Remove --noHessian"),
    (["--noHessian", "--noFit"], "Remove --noHessian"),
    (["--scanPoints", "0"], "--scanPoints must be positive"),
    (["--scanRange", "-2"], "--scanRange must be finite and positive"),
    (["--scanRange", "0"], "--scanRange must be finite and positive"),
    (["--scanRange", "nan"], "--scanRange must be finite and positive"),
    (["--scanRange", "inf"], "--scanRange must be finite and positive"),
])
def test_scan_options_before_card_loading(options, reason, capsys):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    with pytest.raises(SystemExit) as exc:
        cli.main(["missing.hdf5", "--scan", *options])
    assert exc.value.code == 2
    assert reason in capsys.readouterr().err


@pytest.mark.parametrize("state", ["snapshot", "partial", "complete"])
def test_scan_external_covariance_coverage(monkeypatch, state):
    from tests.test_david_report_fixes import _load_rabbit_fit_module
    cli = _load_rabbit_fit_module()
    fit = _model(mcStatDebias="none")

    def load(*args, **kwargs):
        if state != "snapshot":
            fit.cov = np.eye(fit.npar) * 0.64
            fit.external_cov_loaded = True
            fit.external_cov_mask = np.ones(fit.npar, dtype=bool)
            if state == "partial":
                i = fit._parm_to_idx["tilt"]
                fit.external_cov_mask[i] = False
                fit.cov[i, i] = 1.

    def run(args, parser, argv):
        return cli._run_single_jax_dataset(
            fit, fit.indata, args, dataset_kind="data",
            nobs=fit.indata.data_obs, varnobs=None, do_blinding=False,
        )

    monkeypatch.setattr(fit, "load_fitresult", load)
    monkeypatch.setattr(cli, "_run", run)
    argv = ["in.hdf5", "--scan", "tilt", "--noHessian", "--externalPostfit",
            "saved.hdf5", "--noFit", "--scanPoints", "3", "--scanRange", "1.5"]
    if state == "complete":
        result = cli.main(argv)
        scan = result["scans"]["tilt"]
        np.testing.assert_allclose(scan["grid"], [-1.2, 0., 1.2], atol=1.e-14)
        assert scan["delta_2nll"][1] == 0.
    else:
        with pytest.raises(ValueError, match="covariance"):
            cli.main(argv)
