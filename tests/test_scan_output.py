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
