"""Regression tests for active faces involving more than one parameter."""

import h5py
import numpy as np
import pytest

from rabbit import io_tools
from rabbit.constraints import helpers
from rabbit.tensorwriter import TensorWriter
from rabbit_jax.constraints import LinearConstraint, face_held_covariance
from rabbit_jax.io_and_aux import SimpleAxis
from tests.test_david_report_fixes import _load_rabbit_fit_module


@pytest.mark.parametrize("step", [0., .25])
def test_distance_along_intersection(step):
    # Two binding lower bounds. Only the motion along their intersection
    # contributes, even when both normal components are very large.
    a = np.array([[1., 2., 3.], [2., -1., 1.]])
    tangent = np.cross(*a)
    tangent /= np.linalg.norm(tangent)
    g = a.T @ np.array([1.e6, 2.e6]) + step * tangent
    result = face_held_covariance(g, np.eye(3), np.zeros(2), a,
                                  lower=[0., 0.], upper=[np.inf, np.inf])
    assert len(result["active"]) == 2
    np.testing.assert_allclose(result["cov_held"], np.outer(tangent, tangent), atol=1.e-15)
    assert result["edm_tangent"] >= 0.
    assert result["edm_tangent"] == pytest.approx(.5 * step**2, rel=1.e-8, abs=1.e-16)
    assert result["edm_released"] == pytest.approx(.5 * (g @ g), rel=1.e-14)


def test_curved_face_with_a_frozen_direction():
    # At the origin the binding lower bound is x + 4y + z + x^2 / 4 >= 0.
    # Fix y. The multiplier is six, so the Lagrangian curvature along
    # (1, 0, -1) / sqrt(2) is (7 - 3 + 12) / 2 = 8.
    result = face_held_covariance(
        [8., -1.e7, 4.], np.diag([7., 1., 12.]), [0.], [[1., 4., 1.]],
        lower=[0.], upper=[np.inf], floating_mask=[True, False, True],
        constraint_hessian=lambda multipliers: np.diag([.5 * multipliers[0], 0., 0.]),
    )
    v = np.array([1., 0., -1.])
    np.testing.assert_allclose(result["cov_held"], np.outer(v, v) / 16., atol=1.e-15)
    assert result["edm_tangent"] == pytest.approx(.5, rel=1.e-14)
    assert result["edm_released"] == pytest.approx(.5 * (64. / 7. + 16. / 12.), rel=1.e-14)


def test_fully_pinned_distance():
    a = np.array([[1., 2.], [2., -1.]])
    result = face_held_covariance(a.sum(axis=0), np.eye(2), np.zeros(2), a,
                                  lower=[0., 0.], upper=[np.inf, np.inf])
    np.testing.assert_array_equal(result["cov_held"], np.zeros((2, 2)))
    assert result["edm_tangent"] == 0.


@pytest.mark.parametrize("normal", [(1, 2, 3), (3, 4, 1), (7, 2, 5), (1, 1, 1)])
def test_two_pass_linear_face(tmp_path, monkeypatch, normal):
    """At unit signal strengths the score is normal to the active plane."""
    a = np.array(normal, dtype=np.float64)
    names = ["s0", "s1", "s2"]
    observations = 100. + a
    writer = TensorWriter()
    writer.add_channel([SimpleAxis(name="bin", size=3)])
    writer.add_data(observations, "ch0")
    for name, rate in zip(names, 100. * np.eye(3)):
        writer.add_process(rate, name, signal=True)
    card = str(writer.write(tmp_path))

    class Plane:
        @staticmethod
        def parse_args(indata):
            return LinearConstraint([a], lower=a.sum(), upper=a.sum(), names=names, indata=indata)

    monkeypatch.setitem(helpers.BASELINE_CONSTRAINTS, "Plane", Plane)
    cli = _load_rabbit_fit_module()

    def run(label, *flags):
        dest = tmp_path / label
        assert cli.main([card, "-o", str(dest), "-t", "0", "--unblind", ".*",
                         "--allowNegativeParam", "--noBinByBinStat", "--covMode", "observed",
                         "--minimizerMethod", "trust-constr", "--constraints", "Plane", *flags]) == 0
        path = dest / "fitresults.hdf5"
        with h5py.File(path) as h:
            result = io_tools.get_fitresult(h)
            assert result["status"] == 0
            params = result["parms"].get()
            assert list(params.axes["parms"]) == names
            np.testing.assert_allclose(params.values(), np.ones(3), rtol=0., atol=1.e-12)
            if "--noHessian" in flags:
                assert result["covstatus"] == 0 and "cov" not in result
            else:
                assert result["covstatus"] == 3
                assert 0. <= result["edmval"] < 1.e-20
                # Condition the independent Poisson covariance on a^T x.
                v = a / observations
                expected = np.diag(1. / observations) - np.outer(v, v) / (a @ v)
                np.testing.assert_allclose(result["cov"].get().values(), expected, atol=1.e-14, rtol=1.e-12)
        return str(path)

    saved = run("minimum", "--noHessian", "--noEDM")
    run("reload", "--externalPostfit", saved, "--noFit")
    run("single")
