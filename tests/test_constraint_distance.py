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

    saved = run("minimum", "--noHessian", "--noEDM", "--snapshotInterval", "1")
    snapshot = tmp_path / "minimum" / "fitresults_snapshot.hdf5"
    with h5py.File(snapshot) as h:
        assert h.attrs["reason"] == "converged"
        assert h["parms"].asstr()[...].tolist() == names
        np.testing.assert_allclose(h["x"][...], np.ones(3), rtol=0., atol=1.e-12)
    run("from_snapshot", "--externalPostfit", str(snapshot), "--noFit")
    run("reload", "--externalPostfit", saved, "--noFit")
    run("single")


@pytest.mark.parametrize("iterations", [1, 250])
def test_constrained_checkpoints(tmp_path, monkeypatch, iterations):
    """Save fit coordinates even when the optimizer sees preconditioned inputs."""
    from rabbit_jax import minimization
    from rabbit_jax.constraints import Bounds
    from rabbit_jax.fitter import JaxFitter, _default_options
    from rabbit_jax.param_models import Mu
    from tests.test_loo_parity import _card

    data = _card(2)
    path = tmp_path / "restart.h5"
    options = _default_options(
        minimizerMethod="trust-constr", minimizerMaxiter=iterations,
        precondition=True, preconditionParams=[".*"], preconditionBlocks="none",
        snapshotFile=str(path), snapshotInterval=1.e-15, noBinByBinStat=True,
        freezeParameters=["tilt"],
    )
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), options,
                    constraints=[Bounds(data, "sig<=0.9")])
    fit.x[:] = [.72, -.45]
    initial = fit.x.copy()
    assert fit._build_preconditioner().nblock == 1
    written = []
    write = minimization._write_snapshot_h5

    def record(*args, **kwargs):
        write(*args, **kwargs)
        with h5py.File(path) as h:
            np.testing.assert_array_equal(h["frozen_mask"][...], [False, True])
            assert h.attrs["mcStatDebias"] == "none"
            written.append((h.attrs["reason"], h["x"][...]))

    monkeypatch.setattr(minimization, "_write_snapshot_h5", record)
    fit.minimize()
    expected = "stopped" if iterations == 1 else "converged"
    assert fit.status == int(iterations == 1)
    assert len(written) >= 3
    assert all(reason == "periodic" for reason, _ in written[:-2])
    assert written[-2][0] == "unchecked"
    np.testing.assert_array_equal(written[-2][1], fit.x)
    np.testing.assert_allclose(written[0][1], initial, rtol=0., atol=1.e-14)
    assert all(x[1] == initial[1] for _, x in written)
    assert written[-1][0] == expected
    np.testing.assert_array_equal(written[-1][1], fit.x)
    fit.load_fitresult(path)
    assert fit._external_point_failed == (iterations == 1)
    assert fit._external_point_complete == (iterations != 1)
    if iterations == 1:
        fit.options.minimizerMaxiter = 250
        fit.snapshot_interval = 0.
        fit.minimize()
        assert fit.status == 0
        assert written[-1][0] == "converged"
    assert abs(fit.x[0] - .9) < 1.e-5

    # Nested profiles must leave the main snapshot alone.
    count = len(written)
    with fit._profile_state():
        fit.minimize()
    assert len(written) == count


@pytest.mark.parametrize("sign", [1., -1.])
def test_almost_parallel_multipliers(sign):
    # Rounded inputs from two rotated linear bounds. The 80-digit
    # least-squares solution has two positive lower-bound multipliers.
    a = np.array([
        [-.029351721215006288, -.22988886842488485, -.3224730511369924,
         .5276157259793257, -.6771299799132007, -.09475310799182367, -.3105466155899763],
        [-.029351720620000597, -.22988886895795935, -.32247305138097254,
         .5276157261480615, -.6771299797166842, -.09475310808010098, -.3105466151131219],
    ])
    g = np.array([-293517.2415017835, -2298888.9141377173, -3224730.833842975,
                  5276157.787408983, -6771300.476261987, -947531.1746713448,
                  -3105466.4664463783])
    lo, hi = ([0., 0.], [np.inf, np.inf]) if sign > 0 else ([-np.inf, -np.inf], [0., 0.])
    fit = face_held_covariance(g, np.eye(g.size), np.zeros(2), sign * a, lower=lo, upper=hi)
    faces = fit["active"]
    assert len(faces) == 2
    assert all(sign * f["multiplier"] > 0. and f["weakly_binding"] for f in faces)
    assert fit["edm_tangent"] < 1.e-16
    assert np.trace(fit["cov_held"]) == pytest.approx(5.)
    assert faces[0]["release_dnll"] == pytest.approx(5.0000002254e-5, abs=1.e-12)
    assert 0. <= faces[1]["release_dnll"] < 1.e-16

    # Preserve the sign test when the smaller multiplier really is negative.
    wrong = a.T @ np.array([1.e7, -100.])
    fit = face_held_covariance(wrong, np.eye(g.size), np.zeros(2), sign * a, lower=lo, upper=hi)
    assert len(fit["active"]) == 1


@pytest.mark.parametrize("eps", [0., 1.e-9, 1.e-6, 1.e-3])
def test_release_nearly_parallel_faces(eps):
    # With a unit quadratic and one bound still held, the gain is half
    # the squared length of the score orthogonal to that bound.
    a = np.array([[1., 0., 0.], [1., eps, 0.]])
    mu = np.array([9.e5, 1.1e6])
    g = a.T @ mu + [0., 0., .25]
    fit = face_held_covariance(g, np.eye(3), np.zeros(2), a,
                               lower=[0., 0.], upper=[np.inf, np.inf])
    expected = .5 * eps**2 * mu**2 / [1. + eps**2, 1.]
    np.testing.assert_allclose([f["release_dnll"] for f in fit["active"]], expected,
                               rtol=1.e-12, atol=1.e-16)
    assert [f["weakly_binding"] for f in fit["active"]] == list(expected < .5)
    assert fit["edm_tangent"] == pytest.approx(.5 * .25**2)


def test_releasing_redundant_bound():
    a = np.array([[1., 2., 3.], [2., 4., 6.]])
    fit = face_held_covariance(a.sum(axis=0), np.eye(3), np.zeros(2), a,
                               lower=[0., 0.], upper=[np.inf, np.inf])
    assert [f["release_dnll"] for f in fit["active"]] == [0., 0.]
    assert fit["release_dnll_joint"] == pytest.approx(.5 * (9. * 14.))


@pytest.mark.parametrize("precision", ["native", "float64"])
def test_close_faces_with_nonuniform_curvature(precision, monkeypatch):
    if precision == "float64":
        monkeypatch.setattr("rabbit_jax.constraints._FACE_DTYPE", np.float64)
    # Exact binary inputs. The common tangent is independent of eps.
    eps = 2.**-26
    a = np.array([1., 2., 3.])
    v = np.array([-1., 1., 0.])
    tangent = np.array([-1., -1., 1.])
    rows = np.stack((a, a + eps * v))
    mu = np.array([2.**20, 2.**17])
    d = np.array([1., 3., 7.])
    g = rows.T @ mu
    fit = face_held_covariance(g, np.diag(d), np.zeros(2), rows,
                               lower=[0., 0.], upper=[np.inf, np.inf])
    expected = np.outer(tangent, tangent) / (tangent @ (d * tangent))
    np.testing.assert_allclose(fit["cov_held"], expected, rtol=1.e-10, atol=1.e-13)
    # Gram determinant in the inverse-Hessian metric, evaluated before
    # multiplying by eps squared to avoid subtracting near-equal terms.
    gram = (a @ (a/d)) * (v @ (v/d)) - (a @ (v/d))**2
    remaining = np.sum(rows[::-1]**2 / d, axis=1)
    gain = .5 * mu**2 * eps**2 * gram / remaining
    np.testing.assert_allclose([f["release_dnll"] for f in fit["active"]], gain,
                               rtol=1.e-9, atol=1.e-14)


@pytest.mark.parametrize("failure", ["hessian", "covariance"])
def test_constrained_snapshot_before_curvature(tmp_path, monkeypatch, failure):
    from rabbit_jax import constraints
    from rabbit_jax.constraints import Bounds
    from rabbit_jax.fitter import JaxFitter, _default_options
    from rabbit_jax.param_models import Mu
    from tests.test_loo_parity import _card

    data = _card(2)
    path = tmp_path / "restart.h5"
    options = _default_options(
        minimizerMethod="trust-constr", minimizerMaxiter=250,
        precondition=True, preconditionParams=[".*"], preconditionBlocks="none",
        snapshotFile=str(path), snapshotInterval=0., noBinByBinStat=True,
        freezeParameters=["tilt"],
    )
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), options,
                    constraints=[Bounds(data, "sig<=0.9")])
    fit.x[:] = [.72, -.45]
    hessian = constraints.jax.hessian

    def fail_hessian(fn, *args, **kwargs):
        if getattr(fn, "__name__", "") == "total_loss_jax":
            raise MemoryError("dense postfit Hessian")
        return hessian(fn, *args, **kwargs)

    def fail_covariance(*args, **kwargs):
        raise ValueError("invalid curvature along a face")

    with monkeypatch.context() as m:
        if failure == "hessian":
            m.setattr(constraints.jax, "hessian", fail_hessian)
            with pytest.raises(MemoryError, match="dense postfit Hessian"):
                fit.minimize()
        else:
            m.setattr(constraints, "face_held_covariance", fail_covariance)
            with pytest.raises(ValueError, match="invalid curvature"):
                fit.minimize()
    with h5py.File(path) as h:
        assert h.attrs["reason"] == "unchecked" and h.attrs["mcStatDebias"] == "none"
        np.testing.assert_array_equal(h["frozen_mask"][...], [False, True])
        point = h["x"][...]
        assert abs(point[0] - .9) < 1.e-5 and point[1] == -.45

    fit.load_fitresult(path)
    assert fit._external_point_failed and not fit._external_point_complete
    np.testing.assert_array_equal(fit.x, point)
    fit.minimize(no_hessian=True)
    assert fit.status == 0
    with h5py.File(path) as h:
        assert h.attrs["reason"] == "converged"
        np.testing.assert_array_equal(h["x"][...], fit.x)


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("powers", [(30, 15), (32, 10), (36, 10)])
@pytest.mark.parametrize("precision", ["native", "float64"])
def test_parallel_bounds_with_a_tangent_score(sign, powers, precision, monkeypatch):
    # The represented inputs are exact binary numbers. Adding any amount
    # of t cannot affect the normal multipliers, since both rows annihilate t.
    from rabbit_jax.constraints import active_faces

    if precision == "float64":
        monkeypatch.setattr("rabbit_jax.constraints._FACE_DTYPE", np.float64)
    separation, offset = powers
    a = np.array([1., 2., 3.])
    t = np.array([-1., -1., 1.])
    rows = np.stack((a, a + 2.**(-separation) * np.array([-1., 1., 0.])))
    tangent = sign * 2.**(-offset) * t
    lo, hi = np.zeros(2), np.full(2, np.inf)
    for mu in ([1., 1.], [4096., 1.], [1., 4096.]):
        g = rows.T @ mu + tangent
        fit = face_held_covariance(g, np.eye(3), lo, rows, lower=lo, upper=hi)
        assert len(fit["active"]) == 2
        np.testing.assert_allclose([face["multiplier"] for face in fit["active"]],
                                   mu, rtol=0., atol=2.e-4)
        assert fit["edm_tangent"] == pytest.approx(.5 * (tangent @ tangent), rel=1.e-8)
        np.testing.assert_allclose(fit["cov_held"], np.outer(t, t) / (t @ t), atol=1.e-10)
    g = rows.T @ [16., -1.] + tangent
    active, _, _ = active_faces(g, lo, rows, lo, hi, np.arange(3), 1.e-5)
    np.testing.assert_array_equal(active, [0])


@pytest.mark.parametrize("precision", ["native", "float64"])
def test_normal_basis_cancellation(precision, monkeypatch):
    from rabbit_jax import constraints

    if precision == "float64":
        monkeypatch.setattr(constraints, "_FACE_DTYPE", np.float64)
    # Whichever pair is summed first, one of the combinations loses
    # the middle term with a plain binary64 dot product.
    small = 2.**-72
    rotation = np.array([[1., small, -1.], [1., -1., small], [small, 1., -1.]])
    rows = np.tile([1., -2., 4., -8.], (3, 1))
    np.testing.assert_array_equal(constraints._face_product(rotation, rows), small * rows)


@pytest.mark.parametrize("precision", ["native", "float64"])
def test_three_nearly_parallel_bounds(precision, monkeypatch):
    from rabbit_jax import constraints

    if precision == "float64":
        monkeypatch.setattr(constraints, "_FACE_DTYPE", np.float64)
    # Dyadic rows with a common tangent (1, 1, 1, 1). Each independent
    # constraint has a known multiplier even at a displaced point.
    a = np.array([-5., 4., 4., -3.])
    delta = 2.**-34
    rows = np.stack((a, a + delta * np.array([-4., -2., -5., 11.]),
                     a + delta * np.array([0., -3., 2., 1.])))
    rows *= np.array([1.25, 1.875, .375])[:, None]
    mu = np.array([2., -3., 1.])
    lo, hi = [0., -np.inf, 0.], [np.inf, 0., np.inf]
    for sign in [-1., 1.]:
        g = rows.T @ mu + sign * 2.**-10
        active, measured, _ = constraints.active_faces(
            g, np.zeros(3), rows, lo, hi, np.arange(4), 1.e-5)
        np.testing.assert_array_equal(active, np.arange(3))
        np.testing.assert_allclose(measured, mu, rtol=0., atol=1.e-4)


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("separation, power", [(0, 55), (26, 25), (30, 22), (36, 16)])
def test_independent_bound_units(which, separation, power):
    from rabbit_jax.constraints import active_faces, held_directions_in_group

    # Changing the units of one inequality does not enlarge the tangent.
    a, v, t = np.array([[1., 2., 3.], [-1., 1., 0.], [-1., -1., 1.]])
    rows = np.stack((a, a + 2.**-separation * v))
    scale = np.ones(2)
    scale[which] = 2.**-power
    scaled = rows * scale[:, None]
    lo, hi = np.zeros(2), np.full(2, np.inf)
    assert np.linalg.matrix_rank(scaled) == 1
    tangent = 2.**-11 * t
    mu = np.array([2., 1.])
    grad = rows.T @ mu + tangent
    recorded = []

    def constraint_hessian(weights):
        recorded.append(weights * scale)
        return np.diag([0., 0., (weights * scale)[1]])

    fit = face_held_covariance(grad, np.diag([1., 3., 8.]), lo, scaled,
                               lower=lo, upper=hi, constraint_hessian=constraint_hessian)
    np.testing.assert_array_equal(fit["jacobian_active"], scaled)
    np.testing.assert_allclose(recorded[0], mu, rtol=1.e-6)
    np.testing.assert_allclose([x["multiplier"] for x in fit["active"]], mu / scale, rtol=1.e-6)
    np.testing.assert_allclose(fit["cov_held"], np.outer(t, t) / 11., atol=1.e-8)
    assert fit["edm_tangent"] == pytest.approx(.5 * (t @ tangent)**2 / 11., rel=1.e-6)
    basis = held_directions_in_group(scaled, np.arange(3), np.arange(3))
    assert basis.shape == (3, 2)
    # A negative multiplier still removes the corresponding lower bound.
    active, *_ = active_faces(rows.T @ [3., -1.] + tangent, lo, scaled, lo, hi,
                              np.arange(3), 1.e-5)
    np.testing.assert_array_equal(active, [0])


def test_three_bound_release_in_different_units():
    from rabbit_jax.constraints import held_directions_in_group

    rows = np.array([[1., 1., 0., 0.], [0., 1., 1., 0.], [0., 0., 1., 1.]])
    mu = np.array([1., 2., 3.])
    g = rows.T @ mu
    d = np.diag([2., 1., 3., 4.])

    def calculate(a):
        return face_held_covariance(g, d, np.zeros(3), a, lower=np.zeros(3),
                                    upper=np.full(3, np.inf))

    reference = calculate(rows)
    scaled = rows * np.array([2.**-60, 1., 2.**40])[:, None]
    changed = calculate(scaled)
    held = held_directions_in_group(scaled, np.arange(4), [0, 1])
    np.testing.assert_allclose(held @ held.T, np.full((2, 2), .5), atol=1.e-12)
    for field in ("cov_held", "release_dnll_joint"):
        np.testing.assert_allclose(changed[field], reference[field], atol=1.e-12)
    np.testing.assert_allclose([x["release_dnll"] for x in changed["active"]],
                               [x["release_dnll"] for x in reference["active"]], rtol=1.e-11)


def test_dependent_rows_keep_minimum_norm_multipliers():
    from rabbit_jax.constraints import active_faces

    row = np.array([1., -1., 2.])
    factors = np.array([1., 2.**-12, 8.])
    a = factors[:, None] * row
    zeros = np.zeros(3)
    active, mu, _ = active_faces(row, zeros, a, zeros, zeros, np.arange(3), 1.e-5)
    np.testing.assert_array_equal(active, np.arange(3))
    np.testing.assert_allclose(mu, factors / (factors @ factors), atol=1.e-14)


def test_release_of_scaled_linear_combination():
    # Every pair spans the same plane. Dropping the last row should
    # free no direction even though the other two are nearly parallel.
    a = np.array([1., 2., 3.])
    v = np.array([-1., 1., 0.])
    rows = np.stack((a, a + 2.**-30 * v, v)) * np.array([2.**-8, 2.**8, 1.])[:, None]
    fit = face_held_covariance(np.array([1., -2., .75]), np.eye(3), np.zeros(3), rows,
                               lower=np.zeros(3), upper=np.zeros(3))
    assert [v["release_dnll"] for v in fit["active"]] == [0., 0., 0.]
    assert fit["release_dnll_joint"] > 0.


@pytest.mark.parametrize("precision", ["native", "float64"])
@pytest.mark.parametrize("orientation", [1., -1.])
def test_weak_bound_with_unit_tangent_step(orientation, precision, monkeypatch):
    from rabbit_jax.constraints import active_faces

    if precision == "float64":
        monkeypatch.setattr("rabbit_jax.constraints._FACE_DTYPE", np.float64)
    # The binary rows annihilate tangent exactly. With unit curvature
    # this adds 0.5 to the EDM without changing either multiplier.
    a = np.array([1., 1., 2., 0.])
    tangent = np.array([-.5, -.5, .5, .5])
    lo, hi = np.zeros(2), np.full(2, np.inf)
    if orientation < 0:
        lo[1], hi[1] = -np.inf, 0.
    for power in (20, 22, 24):
        b = a + 2.**-power * np.array([-1., 1., 0., 0.])
        rows = np.stack([a, orientation*b])
        np.testing.assert_array_equal(rows @ tangent, np.zeros(2))
        for sign in (-1., 1.):
            for weak in (1., 2.**-6, -2.**-6):
                mu = np.array([1., orientation*weak])
                score = rows.T @ mu + sign*tangent
                live, weights, _ = active_faces(score, np.zeros(2), rows, lo, hi,
                                                np.arange(4), 1.e-5)
                if weak > 0.:
                    np.testing.assert_array_equal(live, [0, 1])
                    np.testing.assert_allclose(weights, mu, rtol=0., atol=1.e-7)
                else:
                    np.testing.assert_array_equal(live, [0])


@pytest.mark.parametrize("same", [False, True])
def test_group_uses_complement_in_same_units(same):
    from rabbit_jax.constraints import held_directions_in_group

    # Distinct coordinates outside the group let both of its parameters
    # move. Sharing the same outside coordinate fixes their difference.
    rows = np.eye(2, 4)
    rows[0, 2] = rows[1, 2 if same else 3] = 1.
    scaled = rows * np.array([1., 2.**-60])[:, None]
    held = held_directions_in_group(scaled, np.arange(4), [0, 1])
    assert held.shape == (2, int(same))
    expected = .5 * np.array([[1., -1.], [-1., 1.]]) if same else np.zeros((2, 2))
    np.testing.assert_allclose(held @ held.T, expected, atol=1.e-14)


def test_single_release_retains_two_independent_bounds_in_different_units():
    rows = np.array([[1., 0., 0., 0.], [1., 1., 0., 0.], [0., 1., 1., 0.]])
    scaled = rows * np.array([2.**36, 2.**-60, 1.])[:, None]
    g = rows.T @ [3., 5., 7.] + [0., 0., 0., .25]
    fit = face_held_covariance(g, np.diag([1., 2., 3., 4.]), np.zeros(3), scaled,
                               lower=np.zeros(3), upper=np.full(3, np.inf))
    # The individual free directions are (1,-1,1), (0,1,-1) and
    # (0,0,1) on the first three axes. The fourth is always free.
    np.testing.assert_allclose([v["release_dnll"] for v in fit["active"]],
                               [.5*9/6, .5*25/5, .5*49/3], rtol=1.e-12)


@pytest.mark.parametrize("precision", ["native", "float64"])
def test_wide_face_product_matches_accurate_sum(precision, monkeypatch):
    from math import fsum
    from rabbit_jax import constraints

    if precision == "float64":
        monkeypatch.setattr(constraints, "_FACE_DTYPE", np.float64)
    # The last row forces a third level of rounding error. The first
    # two leading terms are too large to see any of the next ones.
    rng = np.random.default_rng(370)
    a = rng.integers(-2**20, 2**20, (7, 1031)).astype(float)
    a = np.ldexp(a, rng.integers(-160, 161, a.shape))
    a[:, 0] = [2.**140, 2.**70, 1., 2.**-70, -2.**140, -2.**70, -1.]
    w = np.vstack((rng.integers(-128, 129, (5, 7)), np.ones(7)))
    expected = np.array([[fsum(r * col) for col in a.T] for r in w])
    assert expected[-1, 0] == 2.**-70
    np.testing.assert_array_equal(constraints._face_product(w, a), expected)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("power", [-80, 0, 60])
def test_constraint_solver_preserves_row_units(warm, power):
    from rabbit_jax.constraints import solve_trust_constr

    # x >= 0 binds with multiplier 1. The other bound, y >= 0, is slack.
    unit = 2.**power
    rows = np.array([[unit, 0., 0.], [0., 1./unit, 0.]])
    constraint = LinearConstraint(rows, lower=[0., 0.], names=["x", "y", "z"])
    result = solve_trust_constr(
        lambda v: .5 * ((v[0]+1.)**2 + 4.*(v[1]-.5)**2),
        np.array([.5, .1, 3.]), [constraint], parms=["x", "y", "z"],
        floating_mask=[True, True, False], warm_start=warm)
    assert result["success"]
    np.testing.assert_allclose(result["x"], [0., .5, 3.], atol=1.e-5)
    np.testing.assert_array_equal(result["constraint_jacobian"], rows)
    np.testing.assert_array_equal(result["constraint_values"], rows @ result["x"])
    assert result["multipliers"][0]*unit == pytest.approx(-1., abs=1.e-5)
    pf = result["postfit"]
    np.testing.assert_allclose(pf["cov_held"], np.diag([0., .25, 0.]), atol=1.e-12)
    assert len(pf["active"]) == 1
    assert pf["active"][0]["multiplier"]*unit == pytest.approx(1., abs=1.e-5)
    assert pf["active"][0]["release_dnll"] == pytest.approx(.5, abs=1.e-5)
    assert pf["edm_tangent"] < 1.e-10


def test_constraint_distance_uses_released_width_or_absolute_override():
    # Both rows are the same absolute distance from their bounds.
    # Their released widths differ by a factor of 100.
    def check(tol):
        return face_held_covariance(
            np.ones(2), np.diag([1.e-4, 1.]), np.full(2, 1.e-4), np.eye(2),
            lower=np.zeros(2), upper=np.full(2, np.inf), active_tol=tol)

    np.testing.assert_array_equal(check(None)["cov_held"], np.diag([0., 1.]))
    np.testing.assert_array_equal(check(1.e-5)["cov_held"], np.diag([1.e4, 1.]))
    np.testing.assert_array_equal(check(1.e-3)["cov_held"], np.zeros((2, 2)))


def test_constraint_units_on_reload(tmp_path, monkeypatch):
    writer = TensorWriter()
    writer.add_channel([SimpleAxis(name="bin", size=2)])
    writer.add_data(np.array([200., 100.]), "ch0")
    names = ["s0", "s1"]
    for name, rate in zip(names, 100.*np.eye(2)):
        writer.add_process(rate, name, signal=True)
    card = str(writer.write(tmp_path))

    class Limits:
        @staticmethod
        def parse_args(indata):
            # The first rate is capped at 1. The second is well below 2.
            return LinearConstraint(np.diag([2.**60, 2.**-60]), upper=[2.**60, 2.**-59],
                                    names=names, indata=indata)

    monkeypatch.setitem(helpers.BASELINE_CONSTRAINTS, "Limits", Limits)
    cli = _load_rabbit_fit_module()

    def run(label, *flags):
        dest = tmp_path / label
        assert cli.main([card, "-o", str(dest), "-t", "0", "--unblind", ".*",
                         "--allowNegativeParam", "--noBinByBinStat", "--covMode", "observed",
                         "--minimizerMethod", "trust-constr", "--constraints", "Limits", *flags]) == 0
        path = dest / "fitresults.hdf5"
        with h5py.File(path) as h:
            result = io_tools.get_fitresult(h)
            assert result["status"] == 0
            np.testing.assert_allclose(result["parms"].get().values(), [1., 1.], atol=1.e-6)
            if "--noHessian" not in flags:
                assert result["covstatus"] == 3
                np.testing.assert_allclose(result["cov"].get().values(), np.diag([0., .01]), atol=1.e-7)
        return str(path)

    run("direct")
    saved = run("first", "--noHessian", "--noEDM")
    run("second", "--noFit", "--externalPostfit", saved)


@pytest.mark.parametrize("power", [-80, 60])
def test_curved_constraint_units_after_preconditioning(power):
    from rabbit.preconditioner import Preconditioner
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    unit = 2.**power
    start = np.array([.5, .8])
    pc = Preconditioner.from_hessian(np.diag([1., 3.]), start, [[0, 1]])
    limit = NonlinearConstraint(lambda x: unit*(x[0]-.5*(x[1]-.5)**2), lower=0.)
    result = solve_trust_constr(
        lambda x: .5*((x[0]+1.)**2+3.*(x[1]-.5)**2), start, [limit], preconditioner=pc)
    assert result["success"]
    np.testing.assert_allclose(result["x"], [0., .5], atol=1.e-5)
    assert result["multipliers"][0]*unit == pytest.approx(-1., abs=1.e-5)
    pf = result["postfit"]
    assert pf["active"][0]["multiplier"]*unit == pytest.approx(1., abs=1.e-5)
    # The bound contributes one unit to the tangential curvature of three.
    np.testing.assert_allclose(pf["cov_held"], np.diag([0., .25]), atol=1.e-6)


@pytest.mark.parametrize("power", [-80, 60])
def test_activity_with_no_released_covariance(power):
    unit = 2.**power
    args = (np.array([1., 0.]), np.diag([-1., 4.]), np.array([3.e-6*unit]),
            np.array([[unit, 0.]]))
    bounds = ([0.], [np.inf], ["row"])
    for extra in [(np.zeros((2, 2)), *bounds, None, None),
                  (*bounds, None, None, None, None)]:
        result = face_held_covariance(*args, *extra)
        assert result["cov_released"] is None
        np.testing.assert_array_equal(result["cov_held"], np.diag([0., .25]))
    with pytest.raises(ValueError):
        face_held_covariance(*args, *bounds, active_tol=0.)


@pytest.mark.parametrize("value", ["-1", "inf", "nan"])
def test_invalid_active_tolerance(value, capsys):
    from rabbit_jax.constraints import solve_trust_constr

    with pytest.raises(SystemExit) as exc:
        _load_rabbit_fit_module().main(["missing.hdf5", "--constraintActiveTol", value])
    assert exc.value.code == 2
    assert "--constraintActiveTol must be finite and nonnegative" in capsys.readouterr().err
    with pytest.raises(ValueError, match="active_tol"):
        solve_trust_constr(lambda v: v[0]**2, np.ones(1), [], active_tol=float(value))


@pytest.mark.parametrize("power", [-80, 0, 60])
@pytest.mark.parametrize("case", ["quadratic", "quartic", "physical", "frozen"])
def test_initial_zero_jacobian_does_not_remove_constraints(power, case):
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    unit = 2.**power
    kw = dict(parms=["x", "y"], floating_mask=[True, False])
    start = np.array([0., 2.])
    loss = lambda v: .5*(v[0]-2.)**2
    if case == "frozen":
        lim = LinearConstraint({"y": unit}, upper=unit)
        with pytest.raises(ValueError, match="frozen"):
            solve_trust_constr(loss, start, [lim], **kw)
        return
    if case == "physical":
        lim = LinearConstraint({"x": unit}, upper=unit)
        kw["to_physical"] = lambda v: v**2
    else:
        exponent = 2 if case == "quadratic" else 4
        lim = NonlinearConstraint(lambda v: unit*v[0]**exponent, upper=unit)
    # The initial derivative vanishes, but the minimum is on the boundary.
    result = solve_trust_constr(loss, start, [lim], **kw)
    assert result["success"]
    assert abs(result["x"][0]-1.) < 1.e-5
    assert result["x"][1] == 2.
    assert result["constraint_values"][0]/unit <= 1.+1.e-9
    assert len(result["postfit"]["active"]) == 1
    np.testing.assert_array_equal(result["postfit"]["cov_held"], np.zeros((2, 2)))


def test_fixed_rows_and_coupled_coordinate_map():
    from rabbit_jax.constraints import Bounds, CompositeConstraint, NonlinearConstraint, solve_trust_constr

    loss = lambda v: .5*(v[0]-2.)**2
    opts = dict(floating_mask=[True, False], parms=["x", "y"])
    fixed = CompositeConstraint([
        Bounds(names=["y"], lower=2.),
        NonlinearConstraint(lambda v: v[0]**2, indices=[1], upper=4.),
    ])
    # The mixed linear constraint contains both floating and frozen rows.
    linear = LinearConstraint(np.eye(2), upper=[1., 2.])
    out = solve_trust_constr(loss, [0., 2.], [fixed, linear], **opts)
    assert out["success"] and abs(out["x"][0]-1.) < 1.e-5
    assert out["multipliers"].shape == (4,)
    np.testing.assert_array_equal(out["multipliers"][[0, 1, 3]], 0.)

    # The second physical coordinate depends on the first optimizer
    # coordinate, even though the second optimizer coordinate is frozen.
    cap = Bounds(names=["y"], upper=3.)
    out = solve_trust_constr(loss, [0., 2.], [cap], **opts,
                             to_physical=lambda v: v.at[1].add(v[0]**2))
    assert out["success"] and abs(out["x"][0]-1.) < 1.e-5


def test_unknown_constraint_with_zero_derivative_stays_live():
    from rabbit_jax.constraints import build_nonlinear_constraints

    def evaluate(v):
        return v**2, np.diag(2.*v)

    rows, info = build_nonlinear_constraints(
        evaluate, None, np.zeros(2), [-np.inf]*2, [1.]*2, ["x", "y"])
    assert info["live"].all()
    np.testing.assert_array_equal(rows[0].fun(np.ones(2)), [1., 1.])
    with pytest.raises(ValueError, match="fixed constraint rows"):
        build_nonlinear_constraints(
            evaluate, None, np.ones(2), [-np.inf]*2, [1.]*2, ["x", "y"],
            fixed_rows=[True, False])


def test_frozen_row_with_distant_opposite_bound():
    from rabbit_jax.constraints import solve_trust_constr

    unit = 2.**-80
    lim = LinearConstraint({"y": unit}, lower=0., upper=1.)
    with pytest.raises(ValueError, match="frozen"):
        solve_trust_constr(lambda x: x[0]**2, [0., -1.], [lim],
                           parms=["x", "y"], floating_mask=[True, False])


@pytest.mark.parametrize("power", [-80, 0, 60])
@pytest.mark.parametrize("matrix", [False, True])
def test_infeasible_external_point_cannot_pass_as_a_minimum(tmp_path, monkeypatch, matrix, power):
    writer = TensorWriter()
    writer.add_channel([SimpleAxis(name="bin", size=2)])
    writer.add_data(np.array([200., 100.]), "ch0")
    for name, rate in zip(["sig", "bg"], 100.*np.eye(2)):
        writer.add_process(rate, name, signal=True)
    card = str(writer.write(tmp_path))
    unit = 2.**power

    class Cap:
        @staticmethod
        def parse_args(indata):
            return LinearConstraint({"sig": unit}, upper=unit, indata=indata)

    monkeypatch.setitem(helpers.BASELINE_CONSTRAINTS, "Cap", Cap)
    cli = _load_rabbit_fit_module()
    args = [card, "-t", "0", "--unblind", ".*", "--allowNegativeParam",
            "--noBinByBinStat", "--constraints", "Cap", "--minimizerMethod", "trust-constr"]
    # Exact minimum in the absence of the cap. The score and EDM are zero.
    source = tmp_path / "unconstrained.h5"
    with h5py.File(source, "w") as f:
        f["parms"] = [b"sig", b"bg"]
        f["x"] = [2., 1.]
        f.attrs["reason"] = "converged"
        if matrix:
            f["cov"] = np.diag([.02, .01])
    args += ["--externalPostfit", str(source)]
    with pytest.raises(ValueError, match="violates.*hard constraint"):
        cli.main([*args, "-o", str(tmp_path / "skipped"), "--noFit"])
    with pytest.raises(ValueError, match="violates.*hard constraint"):
        cli.main([*args, "-o", str(tmp_path / "fast"), "--noFit", "--noHessian",
                  "--noChi2", "--constraintActiveTol", "1e100"])
    # The same parameters are allowed to seed a real fit.
    assert cli.main([*args, "-o", str(tmp_path / "refit")]) == 0
    with h5py.File(tmp_path / "refit" / "fitresults.hdf5") as h:
        result = io_tools.get_fitresult(h)
        assert result["status"] == 0
        np.testing.assert_allclose(result["parms"].get().values(), [1., 1.], atol=1.e-6)


def test_external_feasibility_in_physical_coordinates():
    from rabbit_jax.fitter import JaxFitter, _default_options
    from rabbit_jax.param_models import Mu
    from tests.test_loo_parity import _card

    data = _card(2)
    # The fitted variable is squared to give the physical signal rate.
    unit = 2.**-80
    limit = LinearConstraint({"sig": unit}, upper=4.*unit)
    fit = JaxFitter(data, Mu(data, allowNegativeParam=False), _default_options(
        minimizerMethod="trust-constr", allowNegativeParam=False), constraints=[limit])
    sig = fit._parm_to_idx["sig"]
    fit.x[sig] = 2. + 1.e-12
    fit._check_saved_constraint_point()
    fit.x[sig] = 2.1
    with pytest.raises(ValueError, match="violates.*hard constraint"):
        fit._check_saved_constraint_point()
    fit.frozen_mask[:] = True
    with pytest.raises(ValueError, match="violates.*hard constraint"):
        fit._check_saved_constraint_point()
    fit.x[sig] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fit._check_saved_constraint_point()


@pytest.mark.parametrize("power", [60, 95])
@pytest.mark.parametrize("extra", [False, True])
def test_dependent_rows_do_not_hide_an_independent_bound(power, extra):
    from rabbit_jax.constraints import held_directions_in_group

    # Repeating a constraint changes how the multiplier is distributed,
    # but the small independent row must continue to hold a direction.
    unit = 2.**-power
    a, b = np.array([[1., 1., 0.], [0., 1., 1.]])
    rows = np.array([a, 2.*a, unit*b])
    score = 5.*a+3.*b
    expected_cov = np.outer([1., -1., 1.], [1., -1., 1.])/3.
    if extra:
        rows, score = rows[:, :2], score[:2]
        expected_cov = np.zeros((2, 2))

    post = face_held_covariance(score, np.eye(len(score)), np.zeros(3), rows,
                                lower=np.zeros(3), upper=np.zeros(3))
    np.testing.assert_allclose(post["cov_held"], expected_cov, atol=1.e-14)
    mu = [row["multiplier"] for row in post["active"]]
    np.testing.assert_allclose(mu, [1., 2., 3./unit], rtol=1.e-12)
    gains = [row["release_dnll"] for row in post["active"]]
    np.testing.assert_allclose(gains, [0., 0., 2.25 if extra else 6.75], rtol=1.e-12)
    assert post["edm_tangent"] < 1.e-22
    held = held_directions_in_group(rows, np.arange(len(score)), [0])
    assert held.shape == (1, int(extra))


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1], [1, 2, 0]])
def test_mixed_dependent_minimum_norm_in_original_units(order):
    from rabbit_jax.constraints import active_faces

    unit = 2.**-80
    # mu_x + unit * mu_xy = 1 and unit * (mu_y + mu_xy) = 1.
    # The minimum of ||mu||^2 has unit * mu_xy = (1+unit**2)/(2+unit**2).
    rows = np.array([[1., 0.], [0., unit], [unit, unit]])[order]
    active, mu, _ = active_faces(np.ones(2), np.zeros(3), rows, np.zeros(3),
                                 np.full(3, np.inf), np.arange(2), 0.)
    np.testing.assert_array_equal(active, np.arange(3))
    np.testing.assert_allclose(mu, np.array([.5, .5/unit, .5/unit])[order], rtol=1.e-12)
    np.testing.assert_allclose(rows.T @ mu, np.ones(2), atol=1.e-13)


@pytest.mark.parametrize("delta, warning", [(0., False), (2.**-38, True), (.25, False)])
def test_roundoff_in_almost_redundant_equalities(caplog, delta, warning):
    from rabbit_jax.constraints import active_faces

    rows = np.array([[1., 1.], [1., 1. + delta]])
    rows[1] *= 2.**-60
    active_faces(np.ones(2), np.zeros(2), rows, np.zeros(2), np.zeros(2),
                 np.arange(2), 0.)
    assert ("Check input precision" in caplog.text) == warning


@pytest.mark.parametrize("precision", ["native", "float64"])
def test_tangent_projection_between_refinement_thresholds(monkeypatch, precision):
    from rabbit_jax.constraints import face_tangent_basis

    if precision == "float64":
        monkeypatch.setattr("rabbit_jax.constraints._FACE_DTYPE", np.float64)
    # The two rows span a and b regardless of their separation.
    # Test the projector independently of the multiplier calculation.
    a = np.array([1., 1., 2., 0.])
    b = np.array([-1., 1., 0., 0.])
    expected = np.eye(4) - np.outer(a, a)/6. - np.outer(b, b)/2.
    for power in (20, 22, 24):
        rows = np.stack([a, a + 2.**-power * b])
        z = face_tangent_basis(rows)
        np.testing.assert_allclose(z @ z.T, expected, rtol=0., atol=1.e-12)


@pytest.mark.parametrize("scale", [1., 2., -3.])
def test_redundant_constraint_does_not_remove_group_impact(scale):
    from rabbit_jax.constraints import face_held_group_impact, held_directions_in_group

    # Repeating x + y = 0 leaves x free to move when y can compensate.
    # The only direction that is fixed within (x, z) alone is z.
    a = np.array([[1., 1., 0.], [scale, scale, 0.], [0., 0., 1.]])
    cov = .5 * np.outer([1., -1., 0.], [1., -1., 0.])
    idx = np.arange(3)
    for group in ([0], [0, 2]):
        delta = face_held_group_impact(cov, cov[1], group, a, idx)
        np.testing.assert_allclose(delta, [np.sqrt(.5)], atol=1.e-14)
        held = held_directions_in_group(a, idx, group)
        assert held.shape == (len(group), len(group) - 1)
        np.testing.assert_allclose(held @ held.T, np.diag([0., 1.][:len(group)]),
                                   atol=1.e-14)
    # The same relation without the independent bound must give the
    # same impact, including when both duplicate rows have equal units.
    delta = face_held_group_impact(cov[:2, :2], cov[1, :2], [0], a[:2, :2], idx[:2])
    np.testing.assert_allclose(delta, [np.sqrt(.5)], atol=1.e-14)


def test_group_projection_with_different_units_and_many_parameters(monkeypatch):
    import scipy.linalg
    from rabbit_jax.constraints import held_directions_in_group

    # The rows agree beyond the group. Only their difference is fixed
    # within it. The full matrix already has rank two in the input units.
    original = scipy.linalg.svd
    null_space = scipy.linalg.null_space

    def checked_null_space(block, *args, **kwargs):
        # scipy.linalg.null_space forms a full left singular basis.
        assert block.shape[0] <= 1024
        return null_space(block, *args, **kwargs)

    def checked(block, *args, **kwargs):
        if block.shape[0] > 1024:
            assert not kwargs.get("full_matrices", True)
        return original(block, *args, **kwargs)

    monkeypatch.setattr(scipy.linalg, "svd", checked)
    monkeypatch.setattr(scipy.linalg, "null_space", checked_null_space)
    expected = .5 * np.outer([0., 1., -1.], [0., 1., -1.])
    for count in (4, 4096):
        rows = np.ones((2, count))
        rows[0, 1] = rows[1, 2] = -1.
        idx = np.arange(count)
        for power in (12, -12):
            a = np.ldexp(rows, np.array([power, -power])[:, None])
            assert np.linalg.matrix_rank(a) == 2
            held = held_directions_in_group(a, idx, [0, 1, 2])
            assert held.shape == (3, 1)
            np.testing.assert_allclose(held @ held.T, expected, atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("amplitude", [1., 2.])
@pytest.mark.parametrize("angle", [1.e-3, 1.e-6, 1.e-8, 2.**-40])
def test_mixed_units_pivot_by_strength(rotated, amplitude, angle):
    from rabbit_jax.constraints import active_faces

    q = np.linalg.qr(np.random.default_rng(42).normal(size=(4, 4)))[0] if rotated else np.eye(4)
    a, b, c, tangent = q.T
    unit = 2.**-60
    rows = np.array([amplitude*a, amplitude*(a + angle*b), b, unit*c])
    score = a + b + c + .25*tangent
    # With the multiplier v on the second row the others must be
    # (1/amplitude - v, 1 - amplitude*angle*v, 1/unit). Minimize their
    # squared norm plus v**2, independently of the fitter's basis.
    v = (1./amplitude + amplitude*angle)/(2. + (amplitude*angle)**2)
    expected = np.array([1./amplitude - v, v, 1. - amplitude*angle*v, 1./unit])
    for order in ([0, 1, 2, 3], [0, 2, 1, 3], [3, 1, 0, 2]):
        for bound in (0., np.inf):
            active, mu, _ = active_faces(score, np.zeros(4), rows[order], np.zeros(4),
                                         np.full(4, bound), np.arange(4), 0.)
            np.testing.assert_array_equal(active, np.arange(4))
            np.testing.assert_allclose(mu, expected[order], rtol=1.e-11)
            np.testing.assert_allclose(rows[order].T @ mu, a+b+c, atol=1.e-12, rtol=0.)
    post = face_held_covariance(score, np.eye(4), np.zeros(4), rows,
                                lower=np.zeros(4), upper=np.zeros(4))
    assert post["edm_tangent"] == pytest.approx(.5*.25**2, abs=1.e-12)


def test_mixed_units_retain_collective_singular_direction():
    from rabbit_jax.constraints import active_faces

    # Each of the two residuals is below the singular-value cutoff.
    # Together their norm is above it.
    delta = .85 * np.finfo(float).eps * 3. * np.sqrt(3.)/2.
    large = 2.**60
    rows = np.array([[large, 0.], [.5, delta], [.5, -delta]])
    score = np.array([1., 2.*delta])
    for order in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
        active, mu, _ = active_faces(score, np.zeros(3), rows[order], np.zeros(3),
                                     np.zeros(3), np.arange(2), 0.)
        np.testing.assert_array_equal(active, np.arange(3))
        np.testing.assert_allclose(mu, np.array([1./large, 1., -1.])[order], rtol=1.e-12)
        np.testing.assert_allclose(rows[order].T @ mu, score, rtol=1.e-12)


@pytest.mark.parametrize("angle", [1.e-3, 1.e-6, 2.**-40])
def test_mixed_units_small_difference_of_large_normals(angle):
    from rabbit_jax.constraints import active_faces

    # The stored separation of the first two normals is amplified by
    # their units. Use that difference before projecting, independently
    # of any direction chosen by the fitter.
    q = np.linalg.qr(np.random.default_rng(43).normal(size=(4, 4)))[0]
    a, b, c, tangent = q.T
    scale, unit = 2.**16, 2.**-100
    rows = np.array([scale*a, scale*(a+angle*b), b, unit*c])
    diff = rows[1] - rows[0]
    alpha, beta = 1. + diff @ a / scale, diff @ b
    v = (alpha/scale + beta) / (1. + alpha**2 + beta**2)
    expected = np.array([1./scale - alpha*v, v, 1. - beta*v, 1./unit])
    score = a+b+c+.25*tangent
    for order in ([0, 1, 2, 3], [3, 2, 1, 0]):
        _, mu, _ = active_faces(score, np.zeros(4), rows[order], np.zeros(4),
                                np.zeros(4), np.arange(4), 0.)
        error = (mu - expected[order]) * np.array([scale, scale, 1., unit])[order]
        np.testing.assert_allclose(error, 0., atol=1.e-10)


@pytest.mark.parametrize("precision", ["native", "float64"])
def test_wide_product_keeps_first_correction(precision, monkeypatch):
    """The running total loses the middle row even without a second rounding loss."""
    from rabbit_jax import constraints

    if precision == "float64":
        monkeypatch.setattr(constraints, "_FACE_DTYPE", np.float64)
    small = np.arange(-64., 64.)
    ones = np.ones_like(small)
    weights = np.array([[2.**64, 1., -2.**64]])
    rows = np.stack([ones, small, ones])
    # Each middle entry fits in the first correction term. The second
    # correction is exact, so none of the columns needs the fsum fallback.
    np.testing.assert_array_equal(constraints._face_product(weights, rows)[0], small)


@pytest.mark.parametrize("weak,strong", [(3., 6.), (2.75, 4.25)])
def test_dependent_pivots_ignore_discarded_singular_direction(weak, strong):
    from itertools import permutations
    from rabbit_jax.constraints import active_faces

    # The scaled rows have singular values proportional to 1, 1,
    # strong*eps and weak*eps. The cutoff is 4*eps. The first pair
    # has a large separation in the discarded direction in input units.
    a, b = np.finfo(float).eps * np.array([weak, strong])
    large = 2.**20
    rows = np.array([[large, 0., 0., large*a], [large, 0., 0., -large*a],
                     [0., 1., b, 0.], [0., 1., -b, 0.]])
    score = np.array([1., 1., 2.*b, 0.])
    # The equal first pair shares the x force. The other two
    # multipliers have sum 1 and difference 2 in the retained space.
    expected = np.array([.5/large, .5/large, 1.5, -.5])
    z = np.zeros(4)
    for order in permutations(range(4)):
        idx = list(order)
        active, mu, _ = active_faces(score, z, rows[idx], z, z, np.arange(4), 0.)
        np.testing.assert_array_equal(active, np.arange(4))
        np.testing.assert_allclose(mu, expected[idx], rtol=1.e-11, atol=0.)


@pytest.mark.parametrize("power", [-80, 0, 60])
@pytest.mark.parametrize("kind", ["linear", "mixed", "nonlinear"])
def test_frozen_equality_cancellation(tmp_path, monkeypatch, power, kind):
    """Reload, then refit a fitted value represented in binary64."""
    from rabbit_jax.constraints import NonlinearConstraint

    unit = 2.**power
    names = ["p", "q", "r", "t"]
    writer = TensorWriter()
    writer.add_channel([SimpleAxis(name="bin", size=4)])
    writer.add_data(np.array([10., 20., 30., 100.]), "ch0")
    for name, rate in zip(names, 100.*np.eye(4)):
        writer.add_process(rate, name, signal=True)
    card = str(writer.write(tmp_path))

    class Equality:
        @staticmethod
        def parse_args(indata):
            if kind == "nonlinear":
                return NonlinearConstraint(lambda v: unit*(v[0]+v[1]-v[2]), names=names[:3],
                                           lower=0., upper=0., indata=indata)
            if kind == "mixed":
                return LinearConstraint([[unit, unit, -unit, 0.], [0., 0., 0., 1.]], names=names,
                                        lower=[0., .5], upper=[0., 2.], indata=indata)
            return LinearConstraint(dict(p=unit, q=unit, r=-unit), lower=0., upper=0., indata=indata)

    monkeypatch.setitem(helpers.BASELINE_CONSTRAINTS, "Equality", Equality)
    cli = _load_rabbit_fit_module()
    args = [card, "-t", "0", "--unblind", ".*", "--allowNegativeParam", "--noBinByBinStat",
            "--covMode", "observed", "--minimizerMethod", "trust-constr", "--constraints", "Equality",
            "--freezeParameters", "p", "q", "r"]
    for invalid in (False, True):
        suffix = "invalid" if invalid else "valid"
        source = tmp_path / (suffix + ".h5")
        with h5py.File(source, "w") as h:
            h["parms"] = np.asarray(names, dtype="S")
            h["x"] = [.1, .2, .3 + 1.e-8*invalid, 1.]
            h.attrs["reason"] = "converged"
            h["frozen_mask"] = [True, True, True, False]
        for how in ("reload", "refit"):
            dest = tmp_path / (suffix + how)
            argv = [*args, "--externalPostfit", str(source), "-o", str(dest)]
            if how == "reload":
                argv += ["--noFit"]
            if invalid:
                with pytest.raises(ValueError, match="violates.*hard constraint|VIOLATED"):
                    cli.main(argv)
                continue
            assert cli.main(argv) == 0
            with h5py.File(dest / "fitresults.hdf5") as h:
                result = io_tools.get_fitresult(h)
                assert result["status"] == 0 and result["covstatus"] == 3
                np.testing.assert_allclose(result["parms"].get().values(), [.1, .2, .3, 1.], atol=1.e-8)
                np.testing.assert_allclose(result["cov"].get().values(), np.diag([0., 0., 0., .01]), atol=1.e-9)


@pytest.mark.parametrize("power", [-80, 0, 60])
def test_frozen_equality_before_and_after_scaling(power):
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    unit = 2.**power
    opts = dict(floating_mask=[False, False, False, True], parms=["p", "q", "r", "t"])
    loss = lambda v: .5*(v[3]-.75)**2
    fixed = LinearConstraint(dict(p=unit, q=unit, r=-unit), upper=0., lower=0.)
    # No list of parameter dependencies. Keep both rows live.
    mixed = NonlinearConstraint(lambda v: (unit*(v[0]+v[1]-v[2]), v[3]),
                                lower=[0., .25], upper=[0., 2.])
    assert 0. < .1 + .2 - .3 < 1.e-16
    for constraint in (fixed, mixed):
        out = solve_trust_constr(loss, [.1, .2, .3, .5], [constraint], **opts)
        assert out["success"]
        assert out["x"][3] == pytest.approx(.75, abs=1.e-6)
    # Neither a distant upper endpoint nor a large unrelated parameter
    # sets the tolerance for a lower bound at zero.
    bound = LinearConstraint({"p": unit}, lower=0., upper=1.e30)
    with pytest.raises(ValueError, match="VIOLATED"):
        solve_trust_constr(loss, [-1.e-17, 1.e15, 1.e15, 1.], [bound], **opts)


@pytest.mark.parametrize("kind", ["log", "exp"])
@pytest.mark.parametrize("power", [-80, 0, 60])
@pytest.mark.parametrize("mode", ["cold", "warm", "precondition"])
def test_shrinking_constraint_slope(kind, power, mode):
    import jax.numpy as jnp
    from rabbit.preconditioner import Preconditioner
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    unit = 2.**power
    if kind == "log":
        start, bound = 1.e-6, 1.
        limit = NonlinearConstraint(lambda x: -unit*jnp.log(x[0]), upper=0.)
        multiplier = 2.
    else:
        start, bound = -20., np.log(2.)
        limit = NonlinearConstraint(lambda x: unit*jnp.exp(-x[0]), upper=.5*unit)
        multiplier = 2.*(1.+bound)
    best = np.array([bound])
    pc = (Preconditioner.from_hessian(np.array([[4.]]), np.array([start]), [[0]])
          if mode == "precondition" else None)

    def solve(cap):
        points = []
        result = solve_trust_constr(
            lambda x: .5*(x[0]+1.)**2, [start], [limit], maxiter=cap,
            on_iterate=points.append, warm_start=mode == "warm", preconditioner=pc)
        assert result["nit"] == len(points) == len(result["loss_history"]) <= cap
        return result

    out = solve(500)
    assert out["success"]
    assert out["constr_violation"]/unit <= 1.e-8
    np.testing.assert_allclose(out["x"], best, rtol=0., atol=1.e-5)
    np.testing.assert_allclose(out["multipliers"]*unit, [multiplier], rtol=2.e-5)
    np.testing.assert_array_equal(out["postfit"]["cov_held"], [[0.]])
    # Restarting from a better row scale cannot buy more iterations.
    assert not solve(3)["success"]


def test_unscaled_feasibility_at_solver_exit(monkeypatch):
    import scipy.optimize
    from rabbit_jax.constraints import solve_trust_constr

    minimize = scipy.optimize.minimize

    def stopped(*args, **kwargs):
        res = minimize(*args, **kwargs)
        res.success = True
        res.status = 1
        res.message = "accepted by optimizer"
        return res

    monkeypatch.setattr(scipy.optimize, "minimize", stopped)
    for unit in (2.**-80, 1., 2.**60):
        bound = LinearConstraint({"x": unit}, lower=unit)
        out = solve_trust_constr(lambda x: x[0]**2, [0.], [bound], parms=["x"],
                                 maxiter=1, compute_postfit=False)
        assert not out["success"]
        assert out["status"] == 4 and "constraint" in out["message"]
        assert out["constr_violation"] == unit


@pytest.mark.parametrize("n,chisq", [(1, False), (1, True), (9, False)])
@pytest.mark.parametrize("pull", [.05, .25, .5, -.05])
def test_narrow_inequality_cli(tmp_path, monkeypatch, n, chisq, pull):
    # The first yield measures its scale to ~4e-3, 1e-3 or 4e-5.
    rates = np.full(n, 100.)
    rates[0] = 5.e4 if chisq else (5.e5 if n == 1 else 5.e8)
    width = 1./np.sqrt(rates[0])
    limit = 1.+2.*width
    counts = rates.copy()
    counts[0] = rates[0]*(limit+pull*width)
    writer = TensorWriter()
    writer.add_channel([SimpleAxis(name="bin", size=n)])
    writer.add_data(counts, "ch0", variances=rates)
    for i, values in enumerate(np.diag(rates)):
        writer.add_process(values, f"s{i}", signal=True)
    card = str(writer.write(tmp_path))

    class Cap:
        @staticmethod
        def parse_args(indata):
            return LinearConstraint({"s0": 1.}, upper=limit, indata=indata)

    monkeypatch.setitem(helpers.BASELINE_CONSTRAINTS, "Cap", Cap)
    cli = _load_rabbit_fit_module()
    common = [card, "-t", "0", "--unblind", ".*", "--allowNegativeParam",
              "--noBinByBinStat", "--covMode", "observed", "--constraints", "Cap",
              "--minimizerMethod", "trust-constr"]
    if chisq:
        common += ["--chisqFit", "--chisqVariance", "data"]

    def run(label, *flags):
        dest = tmp_path / label
        assert cli.main([*common, *flags, "-o", str(dest)]) == 0
        path = dest / "fitresults.hdf5"
        with h5py.File(path) as h:
            result = io_tools.get_fitresult(h)
            assert result["status"] == 0
            if "--noHessian" not in flags:
                # A fully pinned matrix has no positive marginal. The
                # CLI marks that matrix non-reusable on subsequent loads.
                assert result["covstatus"] == (0 if n == 1 and pull > 0. else 3)
                expected = np.diag((rates if chisq else counts)/rates**2)
                if pull > 0.:
                    expected[0, 0] = 0.
                np.testing.assert_allclose(result["cov"].get().values(), expected, rtol=1.e-6, atol=1.e-15)
                assert 0. <= result["edmval"] < 5.e-9
            estimate = result["parms"].get().values()[0]
            assert abs(estimate - min(limit, counts[0]/rates[0])) < width * 1.e-5
        return str(path)

    run("direct")
    saved = run("first", "--noHessian", "--noEDM")
    run("second", "--noFit", "--externalPostfit", saved)


@pytest.mark.parametrize("mode", ["cold", "warm", "precondition"])
@pytest.mark.parametrize("pull", [-.05, .05])
def test_narrow_inequality_with_correlation(mode, pull):
    from rabbit.preconditioner import Preconditioner
    from rabbit_jax.constraints import solve_trust_constr

    width, rho = 4.4e-5, .92
    unit = 2.**-80
    # In coordinates b = A (x - reference), constrain b[0] <= 0.
    # Conditioning b[1] on that bound changes its location and variance.
    A = np.array([[1./width, .5], [0., 1.]])
    reference = np.array([1., 0.])
    centre = np.array([pull, .25])
    cov = np.array([[1., rho], [rho, 1.]])
    precision = np.linalg.inv(cov)
    start = np.array([1.-width, .1, 3.])
    bound = LinearConstraint({"x": unit, "y": .5*width*unit}, upper=unit)

    def loss(x):
        residual = A@(x[:2]-reference) - centre
        return .5*residual@precision@residual

    H = np.eye(3)
    H[:2, :2] = A.T@precision@A
    pc = Preconditioner.from_hessian(H, start, [[0, 1]]) if mode == "precondition" else None
    points = []
    out = solve_trust_constr(loss, start, [bound], parms=["x", "y", "frozen"],
                             floating_mask=[True, True, False], warm_start=mode == "warm",
                             preconditioner=pc, on_iterate=points.append)
    assert out["success"] and all(x[2] == 3. for x in points)
    assert out["nit"] == len(points)
    post = out["postfit"]
    expected = centre - max(pull, 0.)*cov[:, 0]
    expected_cov = cov - np.outer(cov[:, 0], cov[0]) if pull > 0. else cov
    np.testing.assert_allclose(A@(out["x"][:2]-reference), expected, rtol=0., atol=1.e-5)
    np.testing.assert_allclose(A@post["cov_held"][:2, :2]@A.T, expected_cov, atol=1.e-10)
    assert bool(post["active"]) == (pull > 0.) and post["edm_tangent"] <= 5.e-9


@pytest.mark.parametrize("cap", [1, 2, 100])
def test_narrow_inequality_refinement_budget(monkeypatch, cap):
    import jax
    import scipy.optimize
    from rabbit_jax.constraints import solve_trust_constr

    minimize = scipy.optimize.minimize
    calls = []

    def stop_first(*args, **kwargs):
        opts = kwargs["options"]
        calls.append(opts["maxiter"])
        if len(calls) > 1:
            return minimize(*args, **kwargs)
        # Model an interior stop with a large residual force on the slack.
        kwargs["options"] = dict(opts, maxiter=1)
        res = minimize(*args, **kwargs)
        res.success = True
        res.status = 1
        res.v[0][:] = -100.
        return res

    monkeypatch.setattr(scipy.optimize, "minimize", stop_first)
    monkeypatch.setattr(jax, "hessian", lambda *a, **k: pytest.fail("unexpected dense Hessian"))
    out = solve_trust_constr(lambda x: .5*(1.e3*x[0]+.1)**2, [.001],
                             [LinearConstraint({"x": 1.}, lower=0.)], parms=["x"],
                             compute_postfit=False, maxiter=cap)
    assert calls == ([cap] if cap == 1 else [cap, cap-1])
    assert out["nit"] <= cap
    assert out["hess"] is None and "postfit" not in out
    assert out["success"] == (cap == 100)
    if out["success"]:
        assert 0. <= out["x"][0] <= 1.e-8


def test_narrow_inequality_refinement_row_units():
    from types import SimpleNamespace
    from rabbit_jax.constraints import _barrier_refinement

    # A binding equality, two opposite inequalities, a dropped row,
    # and a slack inequality. The first three multipliers are large.
    live = np.array([True, True, True, False, True])
    for unit in (2.**-80, 1., 2.**60):
        lower = np.array([0., 0., -np.inf, 0., 0.])
        upper = np.array([0., np.inf, 0., 0., np.inf])
        result = SimpleNamespace(constr=[unit*np.array([1.e-11, .25, -.01, 1.])],
                                 v=[np.array([1.e20, -1., 1., 1.e-13])/unit],
                                 jac=[unit*np.eye(4)])
        args = (result, unit*lower, unit*upper, live)
        np.testing.assert_allclose(_barrier_refinement(*args), [1., .5, .1, 1.])
        result.v[0][1:3] = 0.
        assert _barrier_refinement(*args) is None
        result.v[0][1] = np.nan
        with pytest.raises(ValueError, match="Non-finite"):
            _barrier_refinement(*args)


@pytest.mark.parametrize("power", [-80, 0, 60])
@pytest.mark.parametrize("mode", ["refit", "reload"])
def test_frozen_equality_in_shifted_coordinates(power, mode):
    """Cancellation occurs in physical coordinates even at a zero internal point."""
    from types import SimpleNamespace

    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr
    from rabbit_jax.fitter import JaxFitter

    unit = 2.**power
    names = ["p", "q", "r", "t"]
    frozen = np.array([True, True, True, False])
    equality = LinearConstraint(dict(p=unit, q=unit, r=-unit), lower=0., upper=0.)
    point = np.zeros(4)
    fit = SimpleNamespace(x=point, frozen_mask=frozen, parms=names, constraints=[equality])
    for error in (0., 1.e-8):
        offsets = jnp.array([.1, .2, .3+error, 0.])
        fit._to_physical_x = lambda x: x+offsets

        def solve():
            return solve_trust_constr(
                lambda x: .5*(x[3]-.25)**2, point, [equality], parms=names,
                floating_mask=~frozen, to_physical=fit._to_physical_x, coordinatewise=True)

        if mode == "reload":
            if error:
                with pytest.raises(ValueError, match="violates a hard constraint"):
                    JaxFitter._check_saved_constraint_point(fit)
            else:
                JaxFitter._check_saved_constraint_point(fit)
        elif error:
            with pytest.raises(ValueError, match="VIOLATED"):
                solve()
        else:
            out = solve()
            assert out["success"]
            np.testing.assert_allclose(out["x"], [0., 0., 0., .25], atol=1.e-10)


@pytest.mark.parametrize("kind,start", [
    ("exp", -.5), ("exp", -4.), ("exp", -16.), ("cube", .05), ("tanh", -8.)])
@pytest.mark.parametrize("mode,power", [("cold", 0), ("warm", -80), ("precondition", 60)])
def test_growing_slope_crosses_into_interior(kind, start, mode, power):
    import jax.numpy as jnp
    from rabbit.preconditioner import Preconditioner
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    # All three inequalities have the form x >= boundary.
    # Starting outside should not trap the fit at the boundary
    # when the minimum is in the interior.
    unit = 2.**power
    function, lower, boundary = {
        "exp": (jnp.exp, 1., 0.),
        "cube": (lambda x: x**3, 1., 1.),
        "tanh": (jnp.tanh, 0., 0.),
    }[kind]
    bound = NonlinearConstraint(lambda x: unit*function(x[0]), lower=unit*lower)
    initial = np.array([start, 3.])
    pc = (Preconditioner.from_hessian(np.diag([4., 1.]), initial, [[0]])
          if mode == "precondition" else None)
    target = boundary + 1.

    def solve(cap):
        points = []
        out = solve_trust_constr(
            lambda x: .5*(x[0]-target)**2, initial, [bound],
            warm_start=mode == "warm", maxiter=cap, preconditioner=pc,
            floating_mask=[True, False], on_iterate=points.append)
        assert len(points) == len(out["loss_history"]) == out["nit"] <= cap
        assert all(p[1] == 3. for p in points)
        return out

    out = solve(200)
    assert out["success"] and out["constr_violation"] == 0.
    np.testing.assert_allclose(out["x"], [target, 3.], atol=1.e-6, rtol=0.)
    assert not out["postfit"]["active"] and out["postfit"]["edm_tangent"] < 5.e-9
    np.testing.assert_array_equal(out["postfit"]["cov_held"], np.diag([1., 0.]))
    if start <= -4.:
        assert not solve(2)["success"]


@pytest.mark.parametrize("power", [-80, 0, 60])
@pytest.mark.parametrize("root", [.1, .01])
def test_growing_slope_at_offset_equality(power, root):
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    # Initially the derivative vanishes. Scaling by the large offset
    # alone would make the final feasibility check fail in physical units.
    unit = 2.**power
    end = unit*(1.e4 + root**2)
    constraint = NonlinearConstraint(lambda x: unit*(1.e4 + x[0]**2), lower=end, upper=end)
    out = solve_trust_constr(lambda x: .5*((x[0]-2.)**2 + (x[1]-.3)**2),
                             np.zeros(2), [constraint], maxiter=500)
    assert out["success"] and out["constr_violation"]/unit < 1.e-9
    np.testing.assert_allclose(out["x"], [root, .3], rtol=0., atol=1.e-8)
    np.testing.assert_allclose(out["postfit"]["cov_held"], np.diag([0., 1.]), atol=1.e-14)


def _stall_barrier(monkeypatch, multiplier):
    """Emulate an xtol stop with residual barrier forces, in both solves."""
    import scipy.optimize

    minimize = scipy.optimize.minimize

    def stopped(*args, **kwargs):
        kwargs["options"] = dict(kwargs["options"], maxiter=1)
        res = minimize(*args, **kwargs)
        res.status, res.success = 2, True
        res.v[0][:] = multiplier
        return res

    monkeypatch.setattr(scipy.optimize, "minimize", stopped)


@pytest.mark.parametrize("unit,side", [(2.**-80, -1.), (2.**60, 1.)])
@pytest.mark.parametrize("binding,gap", [(True, 5.e-4), (True, .018), (False, 5.e-4)])
@pytest.mark.parametrize("dense", [True, False])
def test_stalled_cap_newton_step(monkeypatch, unit, side, binding, gap, dense):
    """The last interior point can be close in fit units but miss the active face."""
    import jax
    from rabbit_jax.constraints import solve_trust_constr

    width = 4.4e-5
    target = 1. + side*width*(.1 if binding else -.1)
    best = 1. if binding else target
    start = [best-side*gap*width, .2003, 3.]
    _stall_barrier(monkeypatch, side*.1/width)
    if not dense:
        monkeypatch.setattr(jax, "hessian", lambda *a, **k: pytest.fail("unexpected dense Hessian"))

    def loss(x):
        return .5*((x[0]-target)/width)**2 + .5*(x[1]-.2+.4*(x[0]-best)/width)**2

    bounds = {"lower": unit} if side < 0. else {"upper": unit}
    points = []
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"rate": unit}, **bounds)],
        parms=["rate", "nuisance", "frozen"], floating_mask=[True, True, False],
        on_iterate=points.append, compute_postfit=dense, maxiter=3)
    assert result["success"]
    assert result["nit"] == len(result["loss_history"]) == len(points) == 3
    np.testing.assert_allclose(result["x"], [best, .2, 3.], rtol=0., atol=1.e-9)
    np.testing.assert_array_equal(points[-1], result["x"])
    v = result["multipliers"][0] * unit * width
    assert v == pytest.approx(side*.1 if binding else 0., abs=1.e-9)
    assert result["optimality"] < 1.e-6
    if dense:
        pf = result["postfit"]
        assert pf["edm_tangent"] < 5.e-9 and bool(pf["active"]) == binding
        assert pf["cov_held"][0, 0] == pytest.approx(0. if binding else width**2)
    else:
        assert result["hess"] is None and "postfit" not in result


@pytest.mark.parametrize("dense,force,shift,ok", [
    (True, 2.e-6, 0., True), (True, 2.e-6, .05, False),
    (False, 2.e-6, 0., True), (False, 2.e-5, 0., True), (False, 2.e-5, .05, False)])
def test_residual_barrier_force(monkeypatch, dense, force, shift, ok):
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, force)
    box = LinearConstraint(np.eye(2), upper=[1., 1.], names=["x", "y"])
    result = solve_trust_constr(lambda x: .5*((x[0]-shift)**2+x[1]**2),
                                [0., 0.], [box], parms=["x", "y"], compute_postfit=dense)
    assert result["success"] == ok
    assert result["nit"] == 2
    if dense:
        assert result["postfit"]["edm_tangent"] == pytest.approx(.5*shift**2)
    else:
        assert result["hess"] is None


@pytest.mark.parametrize("fail", ["limit", "cg", "loss", "gradient"])
def test_stalled_cap_refuses_unverified_step(fail, monkeypatch):
    import jax.numpy as jnp
    import scipy.sparse.linalg
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, 1.)
    if fail == "cg":
        monkeypatch.setattr(scipy.sparse.linalg, "cg", lambda op, rhs, **kw: (rhs, 1))

    def loss(x):
        # A trial ending at zero must be checked with the actual
        # function, even if the local quadratic predicts a minimum.
        base = .5*((x[0]-1.)**2 + x[1]**2)
        if fail == "loss":
            return base + jnp.where(x[0] == 0., 1., 0.)
        if fail == "gradient":
            return base + jnp.where(x[0] == 0., 2.*x[0], 0.)
        return base

    start = [-.125, .125]
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"x": 1.}, upper=0.)],
        parms=["x", "y"], maxiter=2 if fail == "limit" else 3)
    assert not result["success"] and result["nit"] == 2
    np.testing.assert_array_equal(result["x"], start)


@pytest.mark.parametrize("mode", ["cold", "warm", "precondition"])
@pytest.mark.parametrize("unit,side", [(2.**-80, -1.), (1., 1.), (2.**60, 1.)])
@pytest.mark.parametrize("gap", [1.e-9, 1.e-5])
def test_release_interior_minimum(mode, unit, side, gap):
    from rabbit.preconditioner import Preconditioner
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    x0 = np.array([1.-side*gap, .3, 7.])
    mean = 1.-side*.5
    kw = {"upper": unit} if side > 0. else {"lower": unit}
    bound = NonlinearConstraint(lambda x: unit*x[0], **kw)
    pc = None
    if mode == "precondition":
        H = np.array([[1., .3, 0.], [.3, 1., 0.], [0., 0., 1.]])
        pc = Preconditioner.from_hessian(H, x0, [[0, 1]])

    def loss(x):
        return .5*(x[0]-mean)**2 + .5*(x[1]-1.)**2 + .3*(x[0]-mean)*(x[1]-1.)

    points = []
    answer = solve_trust_constr(loss, x0, [bound], maxiter=50, on_iterate=points.append,
                                preconditioner=pc, warm_start=mode == "warm",
                                floating_mask=[True, True, False])
    assert answer["success"] and not answer["postfit"]["active"]
    np.testing.assert_allclose(answer["x"], [mean, 1., 7.], rtol=0., atol=1.e-7)
    assert answer["postfit"]["edm_tangent"] < 5.e-9
    assert answer["nit"] == len(points) <= 50
    assert all(x[2] == 7. for x in points)


@pytest.mark.parametrize("side", [1., -1.])
@pytest.mark.parametrize("events,ratio", [(1.e4, .2), (3.e7, .02)])
def test_scan_releases_background_bound(tmp_path, monkeypatch, side, events, ratio):
    """The scan starts at the constrained best fit for each signal value."""
    from scipy.optimize import brentq

    signal = np.array([.25*events, 0.])
    background = np.array([events, ratio*events])
    data = signal + background
    logk = np.log(1.05)
    cap = -.5 / np.sqrt(1. + logk**2*background[1])
    writer = TensorWriter()
    writer.add_channel([SimpleAxis(name="bin", size=2)])
    writer.add_process(signal, "sig", signal=True)
    writer.add_process(background, "bkg")
    writer.add_norm_systematic("scale", "bkg", "ch0", 1.05)
    writer.add_data(data, "ch0")
    card = writer.write(tmp_path, "scan")

    class Cap:
        @staticmethod
        def parse_args(indata):
            kw = {"upper": cap} if side > 0. else {"lower": -cap}
            return LinearConstraint({"scale": side}, indata=indata, **kw)

    monkeypatch.setitem(helpers.BASELINE_CONSTRAINTS, "Cap", Cap)
    cli = _load_rabbit_fit_module()
    assert cli.main([str(card), "-t", "0", "--unblind", ".*", "--allowNegativeParam",
                     "--noBinByBinStat", "--noChi2", "--minimizerMethod", "trust-constr",
                     "--constraints", "Cap", "--scan", "sig", "--scanPoints", "8",
                     "--scanRange", "4", "-o", str(tmp_path)]) == 0

    def profile(mu):
        def score(theta):
            b = background*np.exp(logk*theta)
            return theta + logk*(b @ (1. - data/(mu*signal + b)))

        # At fixed signal the remaining one-dimensional Poisson
        # likelihood is minimized either at the cap or at its root.
        theta = cap if score(cap) <= 0. else brentq(score, -5., cap)
        frac = (mu*signal + background*np.exp(logk*theta) - data)/data
        return theta, 2.*data @ (frac - np.log1p(frac)) + theta**2

    with h5py.File(tmp_path / "fitresults.hdf5") as handle:
        result = io_tools.get_fitresult(handle)
        assert result["status"] == 0
        scan = result["scans"]["sig"]
        best = (data[0] - background[0]*np.exp(logk*cap))/signal[0]
        assert scan["grid"][4] == pytest.approx(best, abs=1.e-7)
        t, q = np.array([profile(mu) for mu in scan["grid"]]).T
        assert t[0] == cap and t[-1] < cap
        # Evaluate the oracle with log1p. The CLI subtracts absolute
        # log likelihoods, which can lose a few ulps at large counts.
        atol = max(1.e-7, 64*np.spacing(events))
        np.testing.assert_allclose(scan["delta_2nll"], q - profile(best)[1], atol=atol, rtol=0.)
        assert np.all((0. <= np.asarray(scan["edms"])) & (np.asarray(scan["edms"]) < 5.e-9))


@pytest.mark.parametrize("width", [10., 1.e4])
@pytest.mark.parametrize("dense", [False, True])
def test_release_with_a_small_wrong_sign(width, dense):
    """A small multiplier can hide a large displacement along a flat direction."""
    from rabbit_jax.constraints import solve_trust_constr

    centre = 1. - .005*width

    def loss(x):
        a, b = (x[0]-centre)/width, x[1]
        return .5*a*a + .6*a*b + .5*b*b

    answer = solve_trust_constr(
        loss, [1.-2.e-4, .3], [LinearConstraint({"x": 1.}, upper=1.)],
        parms=["x", "y"], maxiter=500, compute_postfit=dense)
    assert answer["success"]
    assert abs(answer["x"][0]-centre) < 1.e-4*width
    assert abs(answer["x"][1]) < 1.e-4
    if dense:
        assert answer["postfit"]["edm_tangent"] < 5.e-9
    else:
        assert answer["hess"] is None


@pytest.mark.parametrize("case", ["budget", "stuck", "slack"])
def test_stale_multiplier_release_budget(case, monkeypatch):
    from rabbit_jax.constraints import solve_trust_constr

    # Force a wrong-sign multiplier at a tiny slack, or well inside
    # the bound where the sign of a small multiplier can be noise.
    _stall_barrier(monkeypatch, -2.e-6)
    start = [1.-1.e-9 if case != "slack" else .5]
    points = []
    answer = solve_trust_constr(
        lambda x: .5*(x[0]-.5)**2, start, [LinearConstraint({"x": 1.}, upper=1.)],
        parms=["x"], compute_postfit=False, maxiter=1 if case == "budget" else 8,
        on_iterate=points.append)
    assert answer["success"] == (case == "slack")
    assert answer["nit"] == len(points) == (2 if case == "stuck" else 1)
    if case != "slack":
        assert "multiplier sign" in answer["message"]


@pytest.mark.parametrize("start", [0., 1.e-12, 1.e-9, 1.e-6])
@pytest.mark.parametrize("power", [-80, 0, 60])
def test_near_circle_row_units(start, power):
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    unit = 2.**power
    origin = (1.+start) * np.array([np.cos(2.), np.sin(2.)])
    mean = np.array([2., 1.])
    circle = NonlinearConstraint(lambda x: unit*(x @ x - 1.), lower=0., upper=0.)
    result = solve_trust_constr(lambda x: .5*((x-mean) @ (x-mean)), origin,
                                [circle], maxiter=32)
    assert result["success"] and result["nit"] <= 32
    np.testing.assert_allclose(result["x"], mean/np.linalg.norm(mean), atol=1.e-7)
    assert result["postfit"]["edm_tangent"] < 5.e-9


@pytest.mark.parametrize("other, mean, start", [
    ("log", [1.2, -1.77, 1.7], [0., 1., .01]),
    ("cube", [-.93, -1.38, 1.7], [1., 0., .01]),
])
def test_circle_units_after_other_slope_changes(other, mean, start):
    import jax.numpy as jnp
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    mean = np.array(mean)
    circle = NonlinearConstraint(lambda x: 1000.*(x[0]**2 + x[1]**2 - 1.), lower=0., upper=0.)
    fn = (lambda x: -jnp.log(x[2])) if other == "log" else (lambda x: 1.-x[2]**3)
    row = NonlinearConstraint(fn, upper=0.)
    result = solve_trust_constr(lambda x: .5*jnp.sum((x-mean)**2), start,
                                [circle, row], maxiter=100)
    assert result["success"]
    target = mean.copy()
    target[:2] /= np.linalg.norm(mean[:2])
    np.testing.assert_allclose(result["x"], target, atol=1.e-6)
    assert result["postfit"]["edm_tangent"] < 5.e-9


@pytest.mark.parametrize("start", [.01, .02, .03, .04, .05])
def test_moderate_log_start_with_preconditioning(start):
    import jax.numpy as jnp
    from rabbit.preconditioner import Preconditioner
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    x = np.array([start])
    pc = Preconditioner.from_hessian(np.array([[4.]]), x, [[0]])
    row = NonlinearConstraint(lambda p: -jnp.log(p[0]), upper=0.)
    result = solve_trust_constr(lambda p: .5*(p[0]+1.)**2, x, [row],
                                preconditioner=pc, maxiter=100)
    assert result["success"]
    assert result["x"][0] == pytest.approx(1., abs=1.e-6)
    assert result["multipliers"][0] == pytest.approx(2., rel=1.e-5)


@pytest.mark.parametrize("power", [-80, 0, 60])
def test_row_unit_probe_skips_roundoff_and_respects_fixed_columns(power):
    from rabbit_jax.constraints import _solver_row_units

    scale = 2.**power
    point = np.array([.3, -4.])
    values = np.array([0., 1., 1.e-16, .2, .2, .2])*scale
    jac = np.array([[1., 0.], [1., 0.], [1., 0.], [1., 0.], [1., 0.], [0., 0.]])*scale
    visits = []

    def evaluate(trial):
        visits.append(trial.copy())
        assert trial[1] == point[1]
        return np.array([0., 0., 1.e-16, .125, np.nan, .2])*scale

    units = _solver_row_units(values, jac, np.full(len(jac), -np.inf), np.zeros(len(jac)),
                              point, evaluate)
    # Neither a satisfied row, a large residual nor a zero gradient
    # requires a probe. A nonfinite trial keeps the conservative scale.
    assert len(visits) == 3
    np.testing.assert_array_equal(units, [scale, scale, scale, .125*scale, .125*scale, 1.])
    np.testing.assert_array_equal(point, [.3, -4.])


@pytest.mark.parametrize("side", [1., -1.])
@pytest.mark.parametrize("dense", [True, False])
@pytest.mark.parametrize("budget", [3, 4])
def test_tangent_step_after_reaching_cap(monkeypatch, side, dense, budget):
    """A Poisson log-rate has residual score 5e-5 on the first Newton step."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, side)
    bounds = {"upper": 0.} if side > 0. else {"lower": 0.}

    def loss(x):
        return .5*(x[0] - side)**2 + 1.e6*(jnp.expm1(x[1])-x[1])

    start = [-side*1.e-4, 1.e-5, 3.]
    points = []
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"rate": 1.}, **bounds)],
        parms=["rate", "lognorm", "fixed"], floating_mask=[True, True, False],
        on_iterate=points.append, compute_postfit=dense, maxiter=budget)
    assert result["nit"] == len(points) == len(result["loss_history"]) <= budget
    assert all(p[2] == 3. for p in points)
    if budget == 3:
        assert not result["success"] and result["nit"] == 2
        np.testing.assert_array_equal(result["x"], start)
        return
    assert result["success"] and result["nit"] == 4
    assert points[-2][0] == points[-1][0] == 0.
    assert points[-2][1] == pytest.approx(5.e-11, abs=1.e-15)
    np.testing.assert_allclose(result["x"], [0., 0., 3.], rtol=0., atol=1.e-15)
    np.testing.assert_array_equal(points[-1], result["x"])
    assert result["multipliers"][0] == pytest.approx(side)
    assert result["optimality"] < 1.e-6
    if dense:
        assert result["postfit"]["edm_tangent"] < 5.e-9
        assert result["postfit"]["cov_held"][1, 1] == pytest.approx(1.e-6)
    else:
        assert result["hess"] is None and "postfit" not in result


@pytest.mark.parametrize("power,side", [(-80, -1.), (0, 1.), (60, -1.)])
@pytest.mark.parametrize("width", [1., 4.4e-5, 1.e-6])
@pytest.mark.parametrize("shift", [.011, -.011])
@pytest.mark.parametrize("dense", [True, False])
def test_tilted_cap_after_barrier_stop(monkeypatch, power, side, width, shift, dense):
    """The gradient along the normal predicts the wrong face in both cases."""
    from rabbit_jax.constraints import solve_trust_constr

    q = side*np.array([.6, .8, 0.])
    t = np.array([-.8, .6, 0.])
    centre = np.array([1., -.375, 3.])
    rho = .8
    unit = 2.**power
    coeff = side*q*unit
    endpoint = float(coeff @ centre)
    bounds = {"upper": endpoint} if side > 0. else {"lower": endpoint}
    row = LinearConstraint({"x": coeff[0], "y": coeff[1]}, **bounds)
    _stall_barrier(monkeypatch, side*.1/width)

    def loss(x):
        d = (x-centre)/width
        u = d @ q - shift
        return .5*(u*u + (d @ t + rho*u)**2)

    start = centre + width*(-.001*q + np.sign(shift)*.05*t)
    goal = centre + width*(rho*shift*t if shift > 0. else shift*q)
    points = []
    res = solve_trust_constr(loss, start, [row], parms=["x", "y", "frozen"],
                             maxiter=4, on_iterate=points.append,
                             floating_mask=[True, True, False], compute_postfit=dense)
    assert res["success"] and res["nit"] == len(points) == len(res["loss_history"]) <= 4
    np.testing.assert_allclose(res["x"], goal, atol=1.e-8*width, rtol=0.)
    assert all(p[2] == 3. for p in points)
    assert res["multipliers"][0]*unit*width == pytest.approx(side*max(shift, 0.), abs=1.e-8)
    if dense:
        assert bool(res["postfit"]["active"]) == (shift > 0.)
        assert res["postfit"]["edm_tangent"] < 1.e-16
    else:
        assert res["hess"] is None and "postfit" not in res


@pytest.mark.parametrize("case", ["cross", "short", "turn", "width", "gain", "curvature",
                                  "residual", "total", "budget"])
def test_local_trial_rollback(monkeypatch, case):
    """Refuse a bad trial without publishing its parameters or callback."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    _stall_barrier(monkeypatch, 1.)
    offset = .875 if case == "width" else .125
    start = np.array([-offset, 0. if case == "total" else offset])
    target = -.0625 if case == "cross" else 1.

    def bound(x):
        y = (x[0]+offset)/offset
        if case == "cross":  # the free step crosses a curved upper bound
            return x[0] + y*y
        if case == "short":  # same endpoint slope, misses the intended face
            return x[0] - 1.e-10*(3.*y*y-2.*y*y*y)
        if case == "turn":   # hits the bound, but its slope changed
            return x[0] + x[0]*y*y
        return x[0]

    def loss(x):
        base = .5*((x[0]-target)**2 + x[1]**2)
        if case == "gain":  # actual decrease is less than half the prediction
            return base + jnp.where(x[0] == 0., .1, 0.)
        if case == "total":
            # The two tangent displacements are .75 and .375. Each
            # step fits within one width but their sum does not.
            return (.5*(x[0]-target)**2 + .25*(x[1]-1.125)**2
                    - jnp.minimum(x[1]-.75, 0.)**3/9.)
        if case == "residual":
            return .5*(x[0]-target)**2 + 16.*(jnp.expm1(x[1]) - x[1])
        if case == "curvature":
            return -base
        return base

    points = []
    res = solve_trust_constr(loss, start, [NonlinearConstraint(bound, upper=0.)],
                             maxiter=2 if case == "budget" else 4,
                             compute_postfit=False, on_iterate=points.append)
    assert not res["success"] and res["nit"] == len(points) == len(res["loss_history"]) == 2
    np.testing.assert_array_equal(res["x"], start)
    np.testing.assert_array_equal(points, [start, start])


def test_stalled_cap_only_positive_on_tangent(monkeypatch):
    """A restricted minimum does not require positive curvature off the face."""
    from rabbit_jax.constraints import solve_trust_constr

    # The free Hessian has eigenvalues -1 and 3. Minimizing over y gives
    # .5 - x - 1.5*x**2, decreasing everywhere on [-.25, 0].
    _stall_barrier(monkeypatch, 1.)
    fit = solve_trust_constr(
        lambda x: .5*((x[0]-1.)**2 + x[1]**2) + 2.*x[0]*x[1],
        [-.0625, 0.], [LinearConstraint({"x": 1.}, lower=-.25, upper=0.)],
        parms=["x", "y"], maxiter=4, compute_postfit=False)
    assert fit["success"]
    np.testing.assert_allclose(fit["x"], [0., 0.], atol=1.e-13)
    assert fit["multipliers"][0] == pytest.approx(1.)


def test_stalled_cap_checks_multiplier_times_slack(monkeypatch):
    """A roundoff-size gap can still be significant in objective units."""
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    _stall_barrier(monkeypatch, 1.e6)
    gap = 2.**-23
    start = [1.-gap]

    def shifted(x):
        y = (x[0] - start[0])/gap
        return x[0] - 1.e-13*(3.*y*y - 2.*y*y*y)

    fit = solve_trust_constr(lambda x: .5*(x[0]-1.)**2 - 1.e6*(x[0]-1.), start,
                             [NonlinearConstraint(shifted, upper=1.)],
                             maxiter=4, compute_postfit=False)
    assert not fit["success"] and fit["nit"] == 2
    np.testing.assert_array_equal(fit["x"], start)


@pytest.mark.parametrize("side,power", [(1., -80), (-1., 0), (1., 60)])
@pytest.mark.parametrize("n,width,gap,shift", [(300, 1., 6.e-4, 1.), (1000, 1., .003, .1),
                                             (1, 1.e4, 5.e-6, 1.), (1, 1.e6, 1.e-9, .1)])
def test_release_wide_or_summed_row(n, width, gap, shift, side, power):
    """A small projected gradient need not locate the free minimum."""
    import jax.numpy as jnp
    from rabbit.preconditioner import Preconditioner
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    unit = 2.**power
    start = np.full(n, -side*gap*width/n)
    target = np.full(n, -side*shift*width/np.sqrt(n))
    bounds = {"upper": 0.} if side > 0. else {"lower": 0.}
    row = NonlinearConstraint(lambda x: unit*jnp.sum(x), **bounds)
    pc = Preconditioner.from_hessian(np.eye(n)/width**2, start, [[0]]) if n == 1 else None
    visits = []
    res = solve_trust_constr(
        lambda x: .5*jnp.sum(((x-target)/width)**2), start, [row], maxiter=64,
        compute_postfit=False, preconditioner=pc, on_iterate=visits.append)
    assert res["success"] and res["nit"] == len(visits) <= 64
    assert res["hess"] is None
    assert np.linalg.norm((res["x"]-target)/width) < 1.e-6
    assert res["constraint_values"][0] / (unit*width) == pytest.approx(-side*shift*np.sqrt(n))


@pytest.mark.parametrize("edm,steps,ok", [(2.e-11, 1, True), (.99e-6, 1, True),
                                         (1.01e-6, 2, True), (.99e-5, 2, True),
                                         (1.01e-5, 2, False)])
def test_inactive_multiplier_distance(monkeypatch, edm, steps, ok):
    """Check the physical distance before and after a simulated restart."""
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, -2.e-6)
    start = [1.-1.e-8, .3, 8.]
    mean = start[0] - np.sqrt(2.*edm)
    res = solve_trust_constr(
        lambda x: .5*((x[0]-mean)**2 + (x[1]-.3)**2 + x[2]**2), start,
        [LinearConstraint({"x": 1.}, upper=1.)], parms=["x","y","fixed"],
        floating_mask=[True, True, False], compute_postfit=False, maxiter=4)
    assert res["success"] == ok
    assert res["nit"] == len(res["loss_history"]) == steps
    np.testing.assert_array_equal(res["x"], start)


@pytest.mark.parametrize("case", ["status", "nan", "residual", "negative"])
def test_unconfirmed_release_distance_rejects(monkeypatch, case):
    from rabbit_jax.constraints import solve_trust_constr
    import scipy.sparse.linalg

    _stall_barrier(monkeypatch, -2.e-6)
    start = [1.-1.e-9]
    mean = start[0] - 1.e-5

    def solve(operator, rhs, **kwargs):
        assert kwargs["maxiter"] == 510
        if case == "nan":
            return np.full_like(rhs, np.nan), 0
        if case == "residual":
            return .99*rhs, 0
        return rhs, 1

    monkeypatch.setattr(scipy.sparse.linalg, "cg", solve)
    sign = -1. if case == "negative" else 1.
    res = solve_trust_constr(
        lambda x: .5*sign*(x[0]-mean)**2, start, [LinearConstraint({"x": 1.}, upper=1.)],
        parms=["x"], compute_postfit=False, maxiter=4)
    assert not res["success"] and res["nit"] == 2
    assert "multiplier sign" in res["message"]


@pytest.mark.parametrize("n,width,seed,dense", [
    (50, .1, 0, True), (50, .1, 0, False),
    (10, .001, 1, False), (50, .001, 0, False), (200, .001, 3, False)])
def test_independent_positive_rates(n, width, seed, dense):
    """Every signal strength at the free Poisson minimum is positive."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import BoundsConstraint, solve_trust_constr

    rng = np.random.default_rng(seed)
    target = rng.uniform(.2, 2., n)
    sigma = width*10.**rng.uniform(-1., 1., n)
    row = BoundsConstraint(indices=np.arange(n), lower=np.zeros(n))

    def loss(x):
        return jnp.sum((x-target-target*jnp.log(x/target)) * (target/sigma**2))

    res = solve_trust_constr(loss, np.ones(n), [row], compute_postfit=dense, maxiter=500)
    assert res["success"] and np.linalg.norm((res["x"]-target)/sigma) < 1.e-4
    if dense:
        assert not res["postfit"]["active"] and res["postfit"]["edm_tangent"] < 5.e-9
    else:
        assert res["hess"] is None


@pytest.mark.parametrize("edm,valid", [(.99e-5, True), (1.01e-5, False)])
@pytest.mark.parametrize("precondition", [False, True])
def test_release_distance_retains_equality(monkeypatch, edm, valid, precondition):
    """Drop the inactive force but keep the multiplier of the fixed equality."""
    import jax
    from rabbit.preconditioner import Preconditioner
    from rabbit_jax.constraints import solve_trust_constr

    monkeypatch.setattr(jax, "hessian", lambda *a, **k: pytest.fail("unexpected dense Hessian"))
    start = np.array([0., 0., 4.])
    center = np.sqrt(2.*edm)
    pc = (Preconditioner.from_hessian(np.diag([4., 1., 1.]), start, [[0]])
          if precondition else None)
    # The second parameter has gradient -0.5 at the equality. The
    # third parameter is frozen despite its large unconstrained score.
    _stall_barrier(monkeypatch, [2., .5])
    row = LinearConstraint(np.eye(2), lower=[-np.inf, 0.], upper=[.01, 0.], names=["x", "y"])
    result = solve_trust_constr(
        lambda x: .5*((x[0]+center)**2 + (x[1]-.5)**2 + x[2]**2), start, [row],
        parms=["x", "y", "z"], floating_mask=[True, True, False],
        preconditioner=pc, compute_postfit=False, maxiter=8)
    assert result["success"] == valid
    assert result["nit"] == 2 and result["hess"] is None
    np.testing.assert_array_equal(result["x"], start)
    if not valid:
        assert "Unresolved inequality" in result["message"]


@pytest.mark.parametrize("case", ["stop", "nonfinite", "residual", "negative"])
def test_unconfirmed_barrier_distance_rejects(monkeypatch, case):
    import scipy.sparse.linalg
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, 2.e-5)

    def solve(H, r, **kwargs):
        if case == "stop":
            return r, 1
        if case == "nonfinite":
            return np.full_like(r, np.nan), 0
        return .98*r, 0

    monkeypatch.setattr(scipy.sparse.linalg, "cg", solve)
    sign = -1. if case == "negative" else 1.
    box = LinearConstraint(np.eye(2), upper=[1., 1.], names=["x", "y"])
    answer = solve_trust_constr(
        lambda x: .5*(sign*(x[0]-.001)**2+x[1]**2),
        [0., 0.], [box], parms=["x", "y"], compute_postfit=False)
    assert not answer["success"] and answer["nit"] == 2
    assert "Unresolved inequality" in answer["message"]


def test_restart_checks_steep_row_in_new_coordinates(monkeypatch):
    """The restart must repeat the trial and limit the normalized slope."""
    from types import SimpleNamespace
    import jax.numpy as jnp
    import scipy.optimize
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    # Walk a log row from x=1/2 to x=2^-40. The local Newton
    # extrapolation still misses zero by far more than 10 percent.
    # Derivative units would leave a slope of 1. Scaling by the
    # value alone would leave a slope above 10^10.
    slopes = []
    start = np.array([.5])
    stopped = np.array([2.**-40])
    minimize = scipy.optimize.minimize

    def solve(fun, x, **kw):
        constraint = kw["constraints"][0]
        slopes.append(float(constraint.jac(x)[0, 0]))
        if len(slopes) == 1:
            for nit, point in enumerate((start, stopped), 1):
                state = SimpleNamespace(fun=0., nit=nit, constr_violation=1.,
                                        jac=[constraint.jac(point)])
                assert bool(kw["callback"](point, state)) == (nit == 2)
            return SimpleNamespace(x=stopped, nit=2, success=False)
        np.testing.assert_array_equal(x, stopped)
        assert kw["options"]["maxiter"] == 1
        return minimize(fun, x, **kw)

    monkeypatch.setattr(scipy.optimize, "minimize", solve)
    row = NonlinearConstraint(lambda x: -jnp.log(x[0]), upper=0.)
    result = solve_trust_constr(lambda x: .5*(x[0]-2.)**2, start, [row],
                                maxiter=3, compute_postfit=False)
    assert slopes == [-4., -2.**16]
    assert not result["success"] and result["nit"] == 3


@pytest.mark.parametrize("case", [
    "inside", "budget", "cross", "combined", "loss", "gradient", "wide", "small",
    "wide_first", "wide_budget", "wide_second",
])
def test_second_polish_in_interior(monkeypatch, case):
    """Commit both free steps together only after checking the full correction."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, 1.)

    # Starting at -3/8, the first Newton step reaches -1/8 and
    # the second reaches the minimum at -1/16. With scale eight,
    # the individual step costs pass but the combined one is too large.
    scale = 2.**15 if case == "wide" else 1.
    if case.startswith("wide_"):
        # The first residual is only 6e-8, but the remaining distance
        # is .0625**2 / 2. A single free step is insufficient.
        scale = 2.**20

    def loss(x):
        x = x / scale
        val = .5*(x[0]+.0625)**2 - jnp.minimum(x[0]+.125, 0.)**3/3.
        if case == "combined":
            return 8.*val
        if case == "loss":
            return val + jnp.where(x[0] > -.1, 1., 0.)
        if case == "gradient":
            return val + jnp.where(x[0] > -.1, x[0]+.0625, 0.)
        if case in ("wide", "wide_second", "small"):
            # Both residual scores are below 1e-6. On a wide parameter
            # the remaining decrease .012**2/2 is still material.
            slope = .012 if case.startswith("wide") else 1.e-9
            return val + jnp.where(x[0] > -.1, slope*(x[0]+.0625), 0.)
        return val

    start = [-.375*scale]
    points = []
    bound = -.09375 if case == "cross" else 0.
    result = solve_trust_constr(loss, start, [LinearConstraint({"x": 1.}, upper=bound)],
                                parms=["x"], compute_postfit=False,
                                maxiter=3 if case in ("budget", "wide_budget") else 4, on_iterate=points.append)
    assert result["nit"] == len(points) == len(result["loss_history"])
    if case in ("inside", "small", "wide_first"):
        assert result["success"] and result["nit"] == 4
        np.testing.assert_array_equal(points, [start, start, [-.125*scale], [-.0625*scale]])
        np.testing.assert_array_equal(result["x"], [-.0625*scale])
        assert result["multipliers"][0] == 0.
        assert result["optimality"] == (1.e-9 if case == "small" else 0.)
    else:
        assert not result["success"] and result["nit"] == 2
        np.testing.assert_array_equal(result["x"], start)
        np.testing.assert_array_equal(points, [start, start])


def test_three_newton_solves_at_bound(monkeypatch):
    """A free prediction must leave enough products for both tangent steps."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    # A binding upper limit and 42 independent cubic nuisance terms.
    # Each solve takes about 54 CG iterations. The first tangent step
    # alone leaves a gradient above the post-correction tolerance.
    scale = np.geomspace(1., 10., 42)
    start = np.r_[-.001, .1/np.sqrt(len(scale))/scale]

    def loss(x):
        y = scale*x[1:]
        return .5*(x[0]-.4)**2 + jnp.sum(y*y*(.5 + .03*y))

    _stall_barrier(monkeypatch, .4)
    points = []
    res = solve_trust_constr(
        loss, start, [LinearConstraint({"x": 1.}, upper=0.)],
        parms=["x"] + [f"n{i}" for i in range(len(scale))],
        compute_postfit=False, maxiter=4, on_iterate=points.append)
    assert res["success"] and res["nit"] == len(points) == 4
    assert res["hess"] is None
    assert points[-2][0] == res["x"][0] == 0.
    assert np.linalg.norm(scale**2 * points[-2][1:]) > 1.e-6
    np.testing.assert_allclose(res["x"], 0., atol=1.e-9)
    assert res["multipliers"][0] == pytest.approx(.4)


@pytest.mark.parametrize("power", [-80, 0, 60])
@pytest.mark.parametrize("side", [-1., 1.])
def test_binding_step_at_origin(monkeypatch, power, side):
    """The closest point on the tilted face is the origin."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    row = np.array([-9., -4., -3.])
    q = row/np.linalg.norm(row)
    t = np.r_[-q[1], q[0], 0.]
    start = .03*t/np.linalg.norm(t) - .085*side*q
    unit = 2.**power
    names = ["x", "y", "z"]
    bounds = {"upper": 0.} if side > 0. else {"lower": 0.}
    cap = LinearConstraint(row[None]*unit, names=names, **bounds)
    _stall_barrier(monkeypatch, side*.4*8./np.linalg.norm(row))
    res = solve_trust_constr(lambda x: .5*jnp.sum((x-.4*side*q)**2),
                             start, [cap], parms=names, maxiter=4, compute_postfit=False)
    assert res["success"] and res["nit"] == 3
    np.testing.assert_allclose(res["x"], 0., atol=1.e-15)
    assert res["multipliers"][0]*unit*np.linalg.norm(row) == pytest.approx(.4*side)


@pytest.mark.parametrize("end,width,offset", [
    (1., 1., 1.e-10), (0., 1., 1.e-14), (0., 2.**34, 3.e-8)])
def test_binding_slack_must_be_roundoff(monkeypatch, end, width, offset):
    """Same endpoint derivatives, but a real gap exceeds one of the slack limits."""
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    start = end - width/8.

    def constraint(x):
        y = (x[0]-start)*8./width
        return x[0] - offset*(3.*y*y-2.*y*y*y)

    _stall_barrier(monkeypatch, .4/width)
    res = solve_trust_constr(lambda x: .5*((x[0]-end)/width-.4)**2,
                             [start], [NonlinearConstraint(constraint, upper=end)],
                             maxiter=4, compute_postfit=False)
    assert not res["success"] and res["nit"] == 2
    np.testing.assert_array_equal(res["x"], [start])


def test_failed_prediction_requires_positive_normal_curvature(monkeypatch):
    """The tangent can hide negative curvature of the normal shift."""
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, .4)
    # The free solve encounters negative curvature. Moving both
    # coordinates to zero would reduce the loss with positive total
    # curvature, but the normal prediction alone has negative curvature.
    start = [-.125, .25]
    res = solve_trust_constr(lambda x: .5*(x[1]**2-x[0]**2) - .4*x[0],
                             start, [LinearConstraint({"x": 1.}, upper=0.)],
                             parms=["x", "y"], maxiter=4, compute_postfit=False)
    assert not res["success"] and res["nit"] == 2
    np.testing.assert_array_equal(res["x"], start)


@pytest.mark.parametrize("relative,small,ok", [
    (0., True, True), (.1, True, False), (-5.e-7, False, False), (5.e-7, False, False)])
def test_negligible_step_needs_independent_distance_checks(monkeypatch, relative, small, ok):
    """Isolate the residual check and both estimates of the squared distance."""
    import scipy.sparse.linalg as la
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, .4)
    cg = la.cg
    count = 0
    # At a step -a*y, the estimates are a*H*y**2 and a**2*H*y**2.
    # For either sign of a-1, choose y to straddle 1e-16 while
    # satisfying the equation to better than 1e-6.
    a = 1. + relative
    y = 5.e-13 if small else 1.e-12/a**.75

    def approximate(op, rhs, **kwargs):
        nonlocal count
        if kwargs["rtol"] != 1.e-9:
            return cg(op, rhs, **kwargs)
        count += 1
        if count == 1:
            return np.array([.25, y]), 0
        return np.array([0., -a*y]), 0

    monkeypatch.setattr(la, "cg", approximate)
    start = [-.5, 0.]
    res = solve_trust_constr(lambda x: .5*((x[0]+.25)**2 + 1.e8*x[1]**2),
                             start, [LinearConstraint({"x": 1.}, upper=0.)],
                             parms=["x", "y"], maxiter=4, compute_postfit=False)
    assert count == 2 and bool(res["success"]) == ok
    assert res["nit"] == 2 + int(ok)
    np.testing.assert_array_equal(res["x"], [-.25, y] if ok else start)


def test_second_tangent_projection(monkeypatch):
    """The normal force must not limit accuracy along a tilted face."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, .4)
    q = np.array([1., 2.])/np.sqrt(5.)
    centre = np.array([.5, .5])
    target = centre + .4*q
    start = centre - .001*q + 1.e-9*np.array([-q[1], q[0]])
    cap = LinearConstraint({"x": 1., "y": 2.}, upper=1.5)
    res = solve_trust_constr(lambda x: .5*jnp.sum((x-target)**2),
                             start, [cap], parms=["x", "y"], maxiter=4, compute_postfit=False)
    assert res["success"]
    np.testing.assert_allclose(res["x"], centre, atol=1.e-14, rtol=0.)


@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("n,edm,ok", [(280, .99e-5, True), (280, 1.01e-5, False),
                                   (520, 1.e-9, False)])
def test_correlated_release_distance(monkeypatch, gap, n, edm, ok):
    """A chain with a score at its free end needs n CG iterations."""
    import jax.numpy as jnp
    import scipy.optimize
    from rabbit_jax.constraints import BoundsConstraint, solve_trust_constr

    # The independent differences x[i]-x[i+1], with x[n]=0, all
    # shift by -force at the minimum. Its gain is n*force**2/2.
    force = np.sqrt(2.*edm/n)

    def loss(x):
        return .5*(jnp.sum((x[1:]-x[:-1])**2) + x[-1]**2) + force*x[0]

    # Simulate either a wrong-sign stop or a remaining gap after
    # refinement. Keep the HVP counts from the two SciPy calls.
    _stall_barrier(monkeypatch, [2. if gap else -2.e-6, 0.])
    minimize = scipy.optimize.minimize
    products = []

    def record(*args, **kwargs):
        result = minimize(*args, **kwargs)
        products.append(result.nhev)
        return result

    monkeypatch.setattr(scipy.optimize, "minimize", record)
    bounds = BoundsConstraint(indices=[0, 1], upper=[.01 if gap else 1.e-8, 1.])
    result = solve_trust_constr(loss, np.zeros(n), [bounds], maxiter=4, compute_postfit=False)
    assert result["success"] == ok
    assert result["nit"] == len(products) == 2
    assert result["hess"] is None
    np.testing.assert_array_equal(result["x"], np.zeros(n))
    # The wrong-sign check runs twice. The gap check runs only after
    # refinement. A timed-out solve skips the final residual product.
    cost = n + 2 if n < 510 else 511
    assert result["nhev"] == sum(products) + (1 if gap else 2)*cost


@pytest.mark.parametrize("case,ok", [
    ("near", True), ("far", False), ("first_timeout", False),
    ("second_timeout", False), ("residual", False), ("budget", True)])
def test_mixed_gap_release_distance(monkeypatch, case, ok):
    """A small force on a second slack bound can dominate the distance."""
    import jax.numpy as jnp
    import scipy.sparse.linalg
    from rabbit_jax.constraints import BoundsConstraint, solve_trust_constr

    # Only the first gap exceeds 1e-5. The second has gap times
    # multiplier 6e-6 but the spurious force alone costs 1.8e-5.
    # The equality force must survive both checks.
    _stall_barrier(monkeypatch, [2., .006, .5])
    bounds = BoundsConstraint(indices=[0, 1, 2], lower=[-np.inf, -np.inf, 0.],
                              upper=[.01, .001, 0.])
    edm = (1.01 if case == "far" else .99)*1.e-5
    center = np.sqrt(2.*edm)

    # Count actual products, including a long first solve, and check
    # the second solve still gets its full iteration budget.
    cg = scipy.sparse.linalg.cg
    limits = []

    def solve(operator, rhs, **kw):
        limits.append(kw["maxiter"])
        if len(limits) == 1:
            if case == "first_timeout":
                return rhs, 1
            if case == "budget":
                for _ in range(507):
                    operator @ rhs
        elif case == "second_timeout":
            return rhs, 1
        x, info = cg(operator, rhs, **kw)
        if case == "residual" and len(limits) == 2:
            x *= .99
        return x, info

    monkeypatch.setattr(scipy.sparse.linalg, "cg", solve)

    def loss(x):
        return .5*jnp.sum((x + jnp.array([center, 0., -.5]))**2)

    result = solve_trust_constr(loss, np.zeros(3), [bounds], compute_postfit=False, maxiter=4)
    assert result["success"] == ok
    assert result["nit"] == 2 and result["hess"] is None
    np.testing.assert_array_equal(result["x"], np.zeros(3))
    np.testing.assert_array_equal(result["multipliers"], [2., .006, .5])
    assert limits == ([510] if case == "first_timeout" else [510, 510])
    if not ok:
        assert "Unresolved inequality" in result["message"]


def test_correlated_release_distance_toeplitz(monkeypatch):
    """The fit stops at its minimum. One inactive bound has a wrong sign of rounding size."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, -2.e-6)
    n = 300
    H = .95**np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    start = np.linspace(.5, 1.5, n)
    mean = start - 1.e-6*np.cos(np.arange(n))
    res = solve_trust_constr(
        lambda x: .5*(x-mean)@jnp.asarray(H)@(x-mean), start,
        [LinearConstraint({"p0": 1.}, upper=start[0]+1.e-8)],
        parms=["p%d" % i for i in range(n)], compute_postfit=False, maxiter=4)
    assert res["success"] and res["nit"] == 1
    np.testing.assert_array_equal(res["x"], start)


@pytest.mark.parametrize("side,power", [(-1., -80), (-1., 0), (1., 60)])
@pytest.mark.parametrize("dense", [False, True])
def test_warm_release_narrow_poisson(side, power, dense):
    """A broad restart at a near-stationary point can overflow the Poisson loss."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr, scipy_supports_slack_override

    if not scipy_supports_slack_override()[0]:
        pytest.skip("SciPy has no warm-start slack override")
    width = 1.e-6
    centre = -side*width*1.e-4

    def loss(x):
        t = ((x[0]-centre)/width + .8*x[1])/10.
        return 100.*(jnp.expm1(t)-t) + .5*x[1]**2

    bound = LinearConstraint({"x": side*2.**power}, upper=0.)
    points = []
    result = solve_trust_constr(
        loss, [0., .3, 2.], [bound], parms=["x", "y", "frozen"],
        floating_mask=[True, True, False], maxiter=500, warm_start=True,
        compute_postfit=dense, on_iterate=points.append)
    assert result["success"] and result["nit"] == len(points)
    assert result["warm_start_legs"][-1] == "release-newton"
    assert all(p[2] == 2. for p in points)
    np.testing.assert_array_equal(result["x"], points[-1])
    np.testing.assert_allclose(result["x"][:2]/[width, 1.], [centre/width, 0.], atol=1.e-8, rtol=0.)
    assert result["multipliers"][0] == result["constr_violation"] == 0.
    assert result["optimality"] == pytest.approx(np.max(np.abs(result["grad"])), rel=1.e-12, abs=0.)
    if dense:
        assert not result["postfit"]["active"] and result["postfit"]["edm_tangent"] < 1.e-16
    else:
        assert result["hess"] is None and "postfit" not in result


def test_warm_release_keeps_opposite_bound(monkeypatch):
    """A prediction beyond the other endpoint still needs the full release leg."""
    import scipy.optimize
    from rabbit_jax.constraints import solve_trust_constr, scipy_supports_slack_override

    if not scipy_supports_slack_override()[0]:
        pytest.skip("SciPy has no warm-start slack override")
    minimize = scipy.optimize.minimize
    starts = []

    def stalled_once(fun, start, **kwargs):
        starts.append(start.copy())
        if len(starts) == 1:
            kwargs["options"] = dict(kwargs["options"], maxiter=1)
            result = minimize(fun, start, **kwargs)
            result.status, result.success = 2, True
            return result
        return minimize(fun, start, **kwargs)

    monkeypatch.setattr(scipy.optimize, "minimize", stalled_once)
    bound = LinearConstraint({"x": 1.}, lower=0., upper=.25)
    result = solve_trust_constr(lambda x: .5*(x[0]-.4)**2, [0.], [bound], parms=["x"],
                                warm_start=True, max_release_rounds=0, maxiter=300,
                                compute_postfit=False)
    assert result["success"] and result["warm_start_legs"] == ["warm", "release"]
    np.testing.assert_array_equal(starts[:2], [[0.], [0.]])
    assert result["x"][0] == pytest.approx(.25, abs=1.e-6)
    assert result["multipliers"][0] == pytest.approx(.15, abs=1.e-6)


@pytest.mark.parametrize("edm,ok", [(.99e-5, True), (1.01e-5, False)])
def test_two_correlated_release_checks(monkeypatch, edm, ok):
    """Each distance check needs more than half of a single CG budget."""
    import jax.numpy as jnp
    import scipy.optimize
    import scipy.sparse.linalg
    from rabbit_jax.constraints import BoundsConstraint, solve_trust_constr

    n = 280
    force = np.sqrt(2.*edm/n)

    def loss(x):
        # The chain has exact unconstrained decrease n*force**2/2.
        # The independent last coordinate is already at its minimum.
        return .5*(jnp.sum((x[1:n]-x[:n-1])**2) + x[n-1]**2 + x[n]**2) + force*x[0]

    _stall_barrier(monkeypatch, [2., .006])
    minimize, cg = scipy.optimize.minimize, scipy.sparse.linalg.cg
    work, steps = [], []

    def record(*args, **kwargs):
        out = minimize(*args, **kwargs)
        work.append(out.nhev)
        return out

    def solve(op, rhs, **kwargs):
        steps.append(0)

        def count(x):
            steps[-1] += 1

        return cg(op, rhs, callback=count, **kwargs)

    monkeypatch.setattr(scipy.optimize, "minimize", record)
    monkeypatch.setattr(scipy.sparse.linalg, "cg", solve)
    # Dropping only the first force leaves a spurious .006**2/2.
    bound = BoundsConstraint(indices=[0, n], upper=[.01, .001])
    x = np.zeros(n+1)
    result = solve_trust_constr(loss, x, [bound], maxiter=4, compute_postfit=False)
    assert result["success"] == ok
    assert len(steps) == 2 and all(256 < k < 510 for k in steps)
    assert result["nhev"] == sum(work) + sum(steps) + 4
    assert result["nit"] == len(work) == 2
    np.testing.assert_array_equal(result["x"], x)


@pytest.mark.parametrize("side", [-1., 1.])
@pytest.mark.parametrize("budget,slope", [(3, 0.), (4, 0.), (4, .012), (4, 1.e-9)])
def test_wide_tangent_at_bound(monkeypatch, side, budget, slope):
    """The score along a binding face can be tiny while its loss gap is large."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, side)
    bounds = {"upper": 0.} if side > 0. else {"lower": 0.}
    scale = 2.**20

    def loss(x):
        t = x[1] / scale
        gap = .5*(t+.0625)**2 - jnp.minimum(t+.125, 0.)**3/3.
        return .5*(x[0] - side)**2 + gap + jnp.where(t > -.1, slope*(t+.0625), 0.)

    start = [-side*.125, -.375*scale, 3.]
    points = []
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"rate": 1.}, **bounds)],
        parms=["rate", "wide", "fixed"], floating_mask=[True, True, False],
        on_iterate=points.append, compute_postfit=False, maxiter=budget)
    assert result["nit"] == len(points) == len(result["loss_history"])
    if budget == 3 or slope > .01:
        assert not result["success"] and result["nit"] == 2
        np.testing.assert_array_equal(points, [start, start])
        np.testing.assert_array_equal(result["x"], start)
    else:
        assert result["success"] and result["nit"] == 4
        np.testing.assert_allclose(points[-2:], [[0., -.125*scale, 3.], [0., -.0625*scale, 3.]])
        np.testing.assert_array_equal(points[-1], result["x"])
        assert result["multipliers"][0] == pytest.approx(side)
        assert result["hess"] is None and "postfit" not in result


@pytest.mark.parametrize("failure", ["timeout", "residual"])
def test_verify_tangent_endpoint(monkeypatch, failure):
    """A bad fourth solve must not turn a small score into an accepted endpoint."""
    import jax.numpy as jnp
    import scipy.sparse.linalg as la
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, 1.)
    cg, calls = la.cg, 0

    def inaccurate(op, rhs, **kwargs):
        nonlocal calls
        result = cg(op, rhs, **kwargs)
        if kwargs.get("rtol") == 1.e-9:
            calls += 1
            if calls == 4:
                step, status = result
                assert not status and np.any(step)
                return (step, 1) if failure == "timeout" else (.5 * step, 0)
        return result

    monkeypatch.setattr(la, "cg", inaccurate)
    scale = 2.**20

    def loss(x):
        t = x[1] / scale
        gap = .5*(t+.0625)**2 - jnp.minimum(t+.125, 0.)**3/3.
        return .5*(x[0]-1.)**2 + gap + jnp.where(t > -.1, 1.e-9*(t+.0625), 0.)

    start = [-.125, -.375*scale]
    points = []
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"r": 1.}, upper=0.)], parms=["r", "p"],
        maxiter=4, compute_postfit=False, on_iterate=points.append)
    assert calls == 4
    assert not result["success"] and result["nit"] == len(result["loss_history"]) == 2
    np.testing.assert_array_equal(result["x"], start)
    np.testing.assert_array_equal(points, [start, start])


@pytest.mark.parametrize("n", [2, 3, 8])
@pytest.mark.parametrize("signs", [False, True])
def test_tangent_of_common_force(monkeypatch, n, signs):
    """An exact force along a sum of rates leaves no distance along the face."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    row = (-1.)**np.arange(n) if signs else np.ones(n)
    names = [f"x{i}" for i in range(n)]
    bound = LinearConstraint(dict(zip(names, row)), upper=0.)
    _stall_barrier(monkeypatch, .25)
    result = solve_trust_constr(
        lambda x: .5*jnp.sum((x-.25*row)**2),
        -.03*row, [bound], parms=names, compute_postfit=False, maxiter=4)
    assert result["success"] and result["nit"] == 3
    np.testing.assert_allclose(result["x"], np.zeros(n), atol=1.e-15)
    assert result["multipliers"][0] == pytest.approx(.25)


@pytest.mark.parametrize("budget", [3, 4])
def test_tangent_below_normal_roundoff(monkeypatch, budget):
    """A small score on a wide rate still matters beside a much larger normal force."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, .25)
    scale = 2.**52

    def loss(x):
        t = x[2] / scale
        return (.5*jnp.sum((x[:2]-.25)**2) + .5*(t+.0625)**2
                - jnp.minimum(t+.125, 0.)**3/3.)

    start = [-.03, -.03, -.375*scale]
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"a": 1., "b": 1.}, upper=0.)],
        parms=["a", "b", "w"], maxiter=budget, compute_postfit=False)
    if budget == 3:
        assert not result["success"] and result["nit"] == 2
        np.testing.assert_array_equal(result["x"], start)
    else:
        assert result["success"] and result["nit"] == 4
        np.testing.assert_allclose(result["x"] / [1., 1., scale], [0., 0., -.0625], atol=1.e-14)


@pytest.mark.parametrize("side", [-1., 1.])
@pytest.mark.parametrize("start,cubic,rise,steps", [
    (-.01, 5.e-4, 0., 4), (-.01, 5.e-4, 2.e-9, 4),
    (-.01, 5.e-4, 9.e-6, 4), (-.01, 5.e-4, 1.1e-5, 2),
    (-1.e-4, 2., 8.e-9, 2),
])
def test_roundoff_in_second_free_step(monkeypatch, side, start, cubic, rise, steps):
    """A narrow fit needs a second step even when its loss change is below roundoff."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, side)
    width = 1.e-3
    bound = LinearConstraint({"x": 1.}, **({"upper": .5*width} if side > 0. else {"lower": -.5*width}))

    def loss(x):
        t = side*x[0]/width
        # Model the last few bits of a high-count likelihood near its
        # minimum. The offset leaves the derivatives unchanged.
        return .5*t*t + cubic/3.*t**3 + jnp.where(jnp.abs(t) < 1.e-9, rise, 0.)

    initial = [side*start*width]
    points = []
    result = solve_trust_constr(loss, initial, [bound], parms=["x"], maxiter=4,
                                compute_postfit=False, on_iterate=points.append)
    # The last start already passes the independent distance check
    # after rollback. It must still reject a net loss increase.
    assert result["success"] == (steps == 4 or abs(start) < .001)
    assert result["nit"] == len(points) == len(result["loss_history"]) == steps
    if steps == 4:
        assert abs(result["x"][0]/width) < 1.e-12
        assert abs(points[-2][0]/width) > 1.e-8
        assert loss(points[-1]) <= loss(initial)
        assert (loss(points[-1]) > loss(points[-2])) == (rise > 0.)
        assert result["multipliers"][0] == 0.
    else:
        np.testing.assert_array_equal(result["x"], initial)
        np.testing.assert_array_equal(points, [initial, initial])


@pytest.mark.parametrize("bind", [False, True])
@pytest.mark.parametrize("endpoint", [1, 2])
@pytest.mark.parametrize("remaining", [.99e-5, 1.01e-5])
def test_small_score_polish_distance(monkeypatch, bind, endpoint, remaining):
    """After either trial, compare the remaining decrease in loss units."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, 1.)
    scale = 2.**20
    slope = np.sqrt(2.*remaining)

    def loss(x):
        t = x[-1]/scale
        base = .5*(t+.0625)**2 - jnp.minimum(t+.125, 0.)**3/3.
        # The first step lands at -1/8. Without a slope change,
        # the second reaches -1/16. At the chosen endpoint the added
        # linear term leaves the specified decrease and unit curvature.
        if endpoint == 1:
            base += jnp.where(t > -.25, (.0625+slope)*(t+.125), 0.)
        else:
            base += jnp.where(t > -.1, slope*(t+.0625), 0.)
        return base + (.5*(x[0]-1.)**2 if bind else 0.)

    start = ([-.125] if bind else []) + [-.375*scale]
    names = ["x", "y"] if bind else ["x"]
    points = []
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"x": 1.}, upper=0.)], parms=names,
        maxiter=2+endpoint, on_iterate=points.append, compute_postfit=False)
    assert result["nit"] == len(points) == len(result["loss_history"])
    if remaining < 1.e-5:
        assert result["success"] and len(points) == 2+endpoint
        assert result["x"][-1]/scale == pytest.approx(-.125 if endpoint == 1 else -.0625)
        assert result["optimality"] == pytest.approx(slope/scale, abs=1.e-15)
    else:
        assert not result["success"]
        np.testing.assert_array_equal(result["x"], start)
        np.testing.assert_array_equal(points, [start, start])


@pytest.mark.parametrize("n", [76, 96])
def test_long_correction_at_bound(monkeypatch, n):
    """A single Newton equation can need more than 64 products."""
    import jax.numpy as jnp
    import scipy.sparse.linalg as la
    from rabbit_jax.constraints import solve_trust_constr

    scale = np.geomspace(1., 13., n)
    start = np.r_[-.001, .1/np.sqrt(n)/scale]

    def loss(x):
        y = scale*x[1:]
        return .5*(x[0]-.4)**2 + jnp.sum(y*y*(.5 + .03*y))

    _stall_barrier(monkeypatch, .4)
    cg, steps = la.cg, []

    def solve(op, rhs, **kwargs):
        if kwargs.get("rtol") != 1.e-9:
            return cg(op, rhs, **kwargs)
        steps.append(0)

        def count(v):
            steps[-1] += 1

        return cg(op, rhs, callback=count, **kwargs)

    monkeypatch.setattr(la, "cg", solve)
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"x": 1.}, upper=0.)],
        parms=["x"] + [f"n{i}" for i in range(n)],
        compute_postfit=False, maxiter=4)
    assert result["success"] and result["nit"] == 4
    assert len(steps) == 4 and 64 < max(steps) <= 128
    np.testing.assert_allclose(result["x"], 0., atol=1.e-9)
    assert result["multipliers"][0] == pytest.approx(.4)


def test_polish_product_ceiling(monkeypatch):
    """Spend each linear solve's allowance. Count the five extra products."""
    import jax.numpy as jnp
    import scipy.optimize
    import scipy.sparse.linalg as la
    from rabbit_jax.constraints import solve_trust_constr

    _stall_barrier(monkeypatch, 1.)
    minimize, cg = scipy.optimize.minimize, la.cg
    work, limits = [], []

    def record(*args, **kwargs):
        result = minimize(*args, **kwargs)
        work.append(result.nhev)
        return result

    def full_cost(op, rhs, **kwargs):
        if kwargs.get("rtol") != 1.e-9:
            return cg(op, rhs, **kwargs)
        limit = kwargs["maxiter"]
        limits.append(limit)
        calls = 0

        def apply(v):
            nonlocal calls
            calls += 1
            return op @ v

        answer, status = cg(la.LinearOperator(op.shape, matvec=apply, dtype=float), rhs, **kwargs)
        assert not status and 0 < calls <= limit
        for _ in range(limit - calls):
            op @ np.array([0., 1.])
        return answer, status

    monkeypatch.setattr(scipy.optimize, "minimize", record)
    monkeypatch.setattr(la, "cg", full_cost)

    def loss(x):
        t = x[1]/2.**20
        gap = .5*(t+.0625)**2 - jnp.minimum(t+.125, 0.)**3/3.
        return .5*(x[0]-1.)**2 + gap + jnp.where(t > -.1, 1.e-9*(t+.0625), 0.)

    result = solve_trust_constr(
        loss, [-.125, -.375*2.**20], [LinearConstraint({"x": 1.}, upper=0.)],
        parms=["x", "y"], compute_postfit=False, maxiter=4)
    assert result["success"] and result["nit"] == 4
    assert limits == [128]*4
    assert result["nhev"] - sum(work) == 517


@pytest.mark.parametrize("power,side,n", [(-80, -1., 3), (0, 1., 3), (60, 1., 7)])
@pytest.mark.parametrize("cubic", [0., .02])
def test_binding_score_with_flat_directions(monkeypatch, power, side, n, cubic):
    """The score along a weighted contrast has no component in the flat subspace."""
    from rabbit_jax.constraints import solve_trust_constr

    a = np.arange(1., n+1)
    b = np.zeros(n)
    b[-2:] = [a[-1], -a[-2]]
    start = -.08*a/(a @ a) + .1*b/(b @ b)
    names = [f"x{i}" for i in range(n)]
    unit = 2.**power
    row = dict(zip(names, side*unit*a))
    bound = LinearConstraint(row, **({"upper": 0.} if side > 0. else {"lower": 0.}))

    def loss(x):
        z = b @ x - .2
        return .5*(a @ x - .3)**2 + .5*z*z + cubic*z**3/3.

    _stall_barrier(monkeypatch, side*.3)
    result = solve_trust_constr(loss, start, [bound], parms=names, compute_postfit=False, maxiter=5)
    assert result["success"]
    assert a @ result["x"] == pytest.approx(0., abs=1.e-12)
    assert b @ result["x"] == pytest.approx(.2, abs=1.e-6)
    assert result["multipliers"][0]*unit == pytest.approx(side*.3)


@pytest.mark.parametrize("side", [-1., 1.])
@pytest.mark.parametrize("coupling", [.25, 1.])
def test_binding_score_below_normal_roundoff(monkeypatch, side, coupling):
    """At the origin the two gradient entries round to the same number."""
    from rabbit_jax.constraints import solve_trust_constr

    def loss(x):
        u = x[0] + x[1]
        t = (x[0] - x[1])/2.**56 + coupling*(u + side*.125)
        return .5*(u-side)**2 + .5*t*t

    # An active endpoint at zero would leave at least .5*(.125/4)**2.
    # Only one Newton step fits. The solver must roll it back.
    start = -side*np.full(2, .0625)
    bound = LinearConstraint({"x": side, "y": side}, upper=0.)
    _stall_barrier(monkeypatch, 1.)
    points = []
    result = solve_trust_constr(
        loss, start, [bound], parms=["x", "y"], maxiter=3,
        compute_postfit=False, on_iterate=lambda x: points.append(x.copy()))
    assert not result["success"] and result["nit"] == 2
    np.testing.assert_array_equal(result["x"], start)
    np.testing.assert_array_equal(points, [start, start])


@pytest.mark.parametrize("mode", [
    "frozen", "reverse", "nonfinite", "inconsistent", "large", "rounded", "bad_opposite",
])
def test_binding_score_derivative_checks(monkeypatch, mode):
    """Probe only floating pairs, cross-check the gradient and limit the work."""
    import jax
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    @jax.custom_vjp
    def identity(x):
        return x

    identity.defvjp(lambda x: (x, None), lambda _, g: (g,))

    def loss(x):
        y = identity(x) if mode == "reverse" else x
        return .5*(jnp.sum(y[:-1]) - 1.)**2 + .5*(y[:-1] @ y[:-1]) + y[-1]

    jit, probes = jax.jit, []

    def record(fn, *args, **kwargs):
        compiled = jit(fn, *args, **kwargs)
        if getattr(fn, "__name__", "") != "derivative_jit":
            return compiled

        def derivative(x, v):
            probes.append(np.asarray(v))
            if mode == "nonfinite":
                return np.nan
            if mode == "inconsistent":
                return 1.e-9
            if mode == "bad_opposite":
                return 1.e-9 if len(probes) == 1 else np.nan
            if mode == "rounded":
                return 1.e-9*v[1]
            return compiled(x, v)

        return derivative

    _stall_barrier(monkeypatch, 1.)
    monkeypatch.setattr(jax, "jit", record)
    n = 65 if mode == "large" else 3
    names = [f"x{i}" for i in range(n+1)]
    bound = LinearConstraint(dict.fromkeys(names, 1.), upper=17.)
    start = np.r_[np.full(n, -.125/n), 17.]
    result = solve_trust_constr(
        loss, start, [bound], parms=names, floating_mask=np.arange(n),
        compute_postfit=False, maxiter=4)
    if mode in ("rounded", "inconsistent", "bad_opposite"):
        assert len(probes) == 2
        np.testing.assert_array_equal(probes[0], -probes[1])
    else:
        assert len(probes) == (2 if mode == "frozen" else 0 if mode == "large" else 1)
    assert all(p[-1] == 0. and p.sum() == 0. and np.count_nonzero(p) == 2 for p in probes)
    if mode in ("inconsistent", "nonfinite", "bad_opposite"):
        assert not result["success"]
        np.testing.assert_array_equal(result["x"], start)
    else:
        assert result["success"]
        np.testing.assert_allclose(result["x"], np.r_[np.zeros(n), 17.], atol=1.e-12)


@pytest.mark.parametrize("power,side", [(-80, -1.), (0, 1.), (60, 1.)])
def test_second_correction_at_origin(monkeypatch, power, side):
    """A second update can round on top of the first step's rounding."""
    from rabbit_jax.constraints import solve_trust_constr

    a, b = np.ones(3), np.array([0., 1., -1.])
    start = -.08*a/(a @ a) - .1*b/(b @ b)
    names = ["x", "y", "z"]
    unit = 2.**power
    bound = LinearConstraint(dict(zip(names, side*unit*a)),
                             **({"upper": 0.} if side > 0. else {"lower": 0.}))

    def loss(x):
        z = b @ x
        return .5*(a @ x - .25)**2 + .5*z*z + .02*z**3/3.

    _stall_barrier(monkeypatch, side*.25)
    points = []
    result = solve_trust_constr(loss, start, [bound], parms=names, maxiter=4,
                               on_iterate=points.append, compute_postfit=False)
    assert result["success"] and result["nit"] == len(points) == 4
    assert abs(b @ points[-2]) > 1.e-6
    assert abs(b @ points[-1]) < 1.e-9
    assert abs(a @ result["x"]) < 1.e-15
    assert result["multipliers"][0]*unit == pytest.approx(side*.25)


@pytest.mark.parametrize("side", [-1., 1.])
@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("budget", [1, 2])
def test_warm_step_limit_inside_bound(monkeypatch, budget, dense, side):
    """A stalled warm solve can return the wrong sign far from an endpoint."""
    from rabbit_jax.constraints import solve_trust_constr, scipy_supports_slack_override

    if not scipy_supports_slack_override()[0]:
        pytest.skip("SciPy has no warm-start slack override")
    _stall_barrier(monkeypatch, -side*.01)
    bound = LinearConstraint({"x": 1.}, **({"upper": .1} if side > 0. else {"lower": -.1}))
    start = [side*.01]
    points = []
    result = solve_trust_constr(
        lambda x: .5*x[0]**2, start, [bound], parms=["x"], maxiter=budget,
        warm_start=True, on_iterate=points.append, compute_postfit=dense)
    assert result["nit"] == len(points) == budget
    if budget == 1:
        assert not result["success"] and "multiplier sign" in result["message"]
        np.testing.assert_array_equal(result["x"], start)
    else:
        assert result["success"] and result["warm_start_legs"] == ["warm", "release-newton"]
        np.testing.assert_allclose(result["x"], 0., atol=1.e-14)
        assert result["multipliers"][0] == 0.


@pytest.mark.parametrize("rise", [0., 2.e-9])
def test_warm_step_limit_release_never_increases_loss(monkeypatch, rise):
    """Both Newton steps must reduce the loss on a warm release."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr, scipy_supports_slack_override

    if not scipy_supports_slack_override()[0]:
        pytest.skip("SciPy has no warm-start slack override")
    _stall_barrier(monkeypatch, 10.)

    def loss(x):
        t = x[0]/.001
        return .5*t*t + 5.e-4/3.*t**3 + jnp.where(jnp.abs(t) < 1.e-9, rise, 0.)

    start = [-1.e-5]
    points = []
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"x": 1.}, lower=-.0005)], parms=["x"],
        maxiter=3, warm_start=True, on_iterate=points.append, compute_postfit=False)
    if rise:
        assert not result["success"] and result["nit"] == 2
        np.testing.assert_array_equal(points, [start, start])
        np.testing.assert_array_equal(result["x"], start)
    else:
        assert result["success"] and result["nit"] == 3
        assert result["warm_start_legs"] == ["warm", "release-newton"]
        assert abs(points[-2][0]) > 1.e-11
        assert abs(result["x"][0]) < 1.e-15

@pytest.mark.parametrize("budget", [1, 2])
def test_warm_step_limit_expected_sign(monkeypatch, budget):
    """A small multiplier with the expected sign can still hide an interior solution."""
    from rabbit_jax.constraints import solve_trust_constr, scipy_supports_slack_override

    if not scipy_supports_slack_override()[0]:
        pytest.skip("SciPy has no warm-start slack override")
    _stall_barrier(monkeypatch, 1.e-9)
    points = []
    start = [.01]
    result = solve_trust_constr(
        lambda x: .5*x[0]**2, start, [LinearConstraint({"x": 1.}, upper=.1)],
        parms=["x"], warm_start=True, maxiter=budget, compute_postfit=False,
        on_iterate=points.append)
    assert result["nit"] == len(points) == budget
    if budget == 1:
        assert not result["success"] and "interior decrease" in result["message"]
        np.testing.assert_array_equal(points, [start])
        np.testing.assert_array_equal(result["x"], start)
    else:
        assert result["success"] and result["warm_start_legs"] == ["warm", "release-newton"]
        np.testing.assert_allclose(result["x"], 0., atol=1.e-14)


@pytest.mark.parametrize("side", [-1., 1.])
@pytest.mark.parametrize("edm,fault", [
    (.99e-5, None), (1.01e-5, None), (.99e-5, "negative"),
    (.99e-5, "nonfinite"), (.99e-5, "residual"),
])
def test_contrast_curvature_at_bound(monkeypatch, side, edm, fault):
    """Even the product at the endpoint can lose the entire contrast."""
    import jax
    from rabbit_jax.constraints import solve_trust_constr

    distance = 4.*np.sqrt(2.*edm)
    start = np.array([-side*distance/2., 13., -side*distance/2.])

    def loss(x):
        u = x[0] + x[2]
        t = (x[0] - x[2])/2.**56 + .25*(u + side*distance)
        return .5*(u-side)**2 + .5*t*t + (x[1]-13.)**2

    jit, probes = jax.jit, []

    def record(fn, *args, **kwargs):
        compiled = jit(fn, *args, **kwargs)
        if getattr(fn, "__name__", "") != "mixed_derivative":
            return compiled

        def measure(at, d, v):
            assert d[1] == v[1] == 0.
            probes.append(np.asarray(v))
            product = compiled(at, d, v)
            if len(probes) == 1 and fault == "negative":
                return -product
            if len(probes) == 2:
                if fault == "nonfinite":
                    return np.nan
                if fault == "residual":
                    return .99*product
            return product

        return measure

    monkeypatch.setattr(jax, "jit", record)
    _stall_barrier(monkeypatch, 1.)
    bound = LinearConstraint({"x": side, "y": side}, upper=0.)
    points = []
    result = solve_trust_constr(
        loss, start, [bound], parms=["x", "frozen", "y"], maxiter=3,
        floating_mask=[True, False, True], compute_postfit=False,
        on_iterate=points.append)
    assert result["success"] == (fault is None and edm < 1.e-5)
    assert len(probes) == (1 if fault == "negative" else 2)
    assert result["nit"] == len(points)
    if result["success"]:
        assert result["nit"] == 3
        assert result["x"][1] == 13.
        assert float(loss(result["x"]))-.5 == pytest.approx(edm, abs=1.e-14)
    else:
        np.testing.assert_array_equal(points, [start, start])
        np.testing.assert_array_equal(result["x"], start)


@pytest.mark.parametrize("weight", [1., -.6])
@pytest.mark.parametrize("count", [1.e5, 1.e7])
def test_endpoint_of_summed_poisson_loss(monkeypatch, weight, count):
    """The normal force can be tiny compared with the individual bin scores."""
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    row = np.array([1., weight])
    optimum = np.array([-weight, 1.]) * .025
    # Identical rates within a pair and opposite fluctuations give
    # the analytic solution. Only the linear normal force remains.
    bins = np.linspace(-1., 1., 100)
    design = np.tile(np.column_stack([.025 + bins*.004, .035*bins]), (2, 1))
    data = count + np.repeat([1., -1.], 100)*np.sqrt(count)
    start = optimum - np.array([.2, .05])/np.sqrt(count)

    def loss(x):
        mu = count*jnp.exp(design @ (x-optimum))
        return jnp.sum(mu-data-data*jnp.log(mu/data)) - .25*(row @ x)

    _stall_barrier(monkeypatch, .25)
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"x": 1., "y": weight}, upper=row @ optimum)],
        parms=["x", "y"], maxiter=4, compute_postfit=False)
    assert result["success"]
    dx = result["x"] - optimum
    assert abs(row @ dx) < 1.e-12
    assert .5*count*np.linalg.norm(design @ dx)**2 < 1.e-5


@pytest.mark.parametrize("budget", [3, 4])
def test_binding_contrast_with_third_parameter(monkeypatch, budget):
    """A pair in the bound leaves the unrelated wide parameter free."""
    from rabbit_jax.constraints import solve_trust_constr

    def loss(x):
        u = x[0] + x[1]
        z = x[2]/2.**20 + .5*(u+.125)**2
        return .5*((u-1.)**2 + (x[0]-x[1])**2 + z*z)

    # The first step reaches the bound with a zero x-y derivative,
    # but the z derivative of 2**-27 still hides a 2**-15 decrease.
    start = np.array([-.0625, -.0625, 0.])
    _stall_barrier(monkeypatch, 1.)
    result = solve_trust_constr(
        loss, start, [LinearConstraint({"x": 1., "y": 1.}, upper=0.)],
        parms=["x", "y", "z"], maxiter=budget, compute_postfit=False)
    assert result["success"] == (budget == 4)
    if budget == 3:
        assert result["nit"] == 2
        np.testing.assert_array_equal(result["x"], start)
    else:
        assert result["nit"] == 4
        np.testing.assert_allclose(result["x"], [0., 0., -8192.], atol=1.e-12, rtol=1.e-12)


@pytest.mark.parametrize("power", [-80, 0, 60])
@pytest.mark.parametrize("side", [-1., 1.])
def test_binding_near_fixed_offset(monkeypatch, power, side):
    """An exact linear bound through zero can have a nonzero endpoint."""
    from rabbit_jax.constraints import solve_trust_constr

    unit = 2.**power
    anchor = side*1024.
    # The sum rounds up in magnitude. Subtracting this rounded sum
    # in the Newton step lands one representable value past the bound.
    start = side*(.125 + 5.*2.**-45)
    bounds = {"lower" if side > 0. else "upper": unit*anchor}
    bound = LinearConstraint({"x": unit, "fixed": unit}, **bounds)
    _stall_barrier(monkeypatch, -side*.4)
    result = solve_trust_constr(
        lambda x: .5*(x[0] + side*.4)**2, [start, anchor], [bound],
        parms=["x", "fixed"], floating_mask=np.array([0]),
        compute_postfit=False, maxiter=4)
    assert result["success"] and result["nit"] == 3
    assert result["x"][1] == anchor
    assert abs(result["x"][0]) <= np.spacing(1024.)
    assert result["multipliers"][0]*unit == pytest.approx(-side*.4)


@pytest.mark.parametrize("end,gap", [(1024., 3.e-12), (2.**26, 2.**-26)])
def test_fixed_offset_slack_limits(monkeypatch, end, gap):
    """A real gap can exceed either offset roundoff or the slope cap."""
    from rabbit_jax.constraints import NonlinearConstraint, solve_trust_constr

    def constraint(x):
        y = 1. - 8.*x[0]
        return x[0] + x[1] + gap*(3.*y*y - 2.*y*y*y)

    start = [.125, end]
    _stall_barrier(monkeypatch, -.4)
    result = solve_trust_constr(
        lambda x: .5*(x[0] + .4)**2, start, [NonlinearConstraint(constraint, lower=end)],
        floating_mask=np.array([0]), compute_postfit=False, maxiter=4)
    assert not result["success"] and result["nit"] == 2
    np.testing.assert_array_equal(result["x"], start)


@pytest.mark.parametrize("readings,success", [
    ([1., -.96875, -1.], True),
    ([1., -.96875, -.96875, .96875], True),
    ([1., -.96875, -(1.+2.**-48)], True),
    ([1., -.96875] + [-.96875, 1.]*3 + [-.96875, .96875], True),
    ([0.]*62 + [1., -.96875] + [-.96875, 1.]*3 + [-.96875, .96875], True),
    ([1., -.96875] + [-.96875, 1.]*4, False),
    ([1., -.96875] + [-(1.+2.**-46), 1.]*4, False),
    ([1., -.96875] + [-.5, .5]*4, False),
    ([1., -.96875, np.nan], False),
    ([1., -.96875, -.96875, np.inf], False),
    ([1., -.96875, 1.], False),
    ([1., -.96875, -32.], False),
    ([1., -32.], False),
    ([1., 0.], False),
])
def test_sparse_endpoint_repeats(monkeypatch, readings, success):
    """Different scatter orders can give different sums at the same endpoint."""
    import jax
    import jax.numpy as jnp
    from rabbit_jax.constraints import solve_trust_constr

    def loss(x):
        return .5*(jnp.sum(x[:-1]) - 1.)**2 + .5*(x[:-1] @ x[:-1]) + x[-1]

    jit, probes = jax.jit, []

    def record(fn, *args, **kwargs):
        if getattr(fn, "__name__", "") != "derivative_jit":
            return jit(fn, *args, **kwargs)

        def derivative(x, v):
            probes.append((np.asarray(x), np.asarray(v)))
            return readings[len(probes)-1]*2.**-34

        return derivative

    _stall_barrier(monkeypatch, 1.)
    monkeypatch.setattr(jax, "jit", record)
    n = 64 if len(readings) == 72 else 3
    names = [f"x{i}" for i in range(n)] + ["fixed"]
    start = np.r_[np.full(n, -.125/n), 17.]
    result = solve_trust_constr(
        loss, start, [LinearConstraint(dict.fromkeys(names, 1.), upper=17.)],
        parms=names, floating_mask=np.arange(n), compute_postfit=False, maxiter=4)
    assert len(probes) == len(readings)
    assert result["nfev"] == result["njev"] == 4 + len(readings)
    # The 64-term row reaches the last pair after 62 clean probes.
    tail = probes[62:] if n == 64 else probes
    point, direction = tail[0]
    for x, v in probes:
        np.testing.assert_array_equal(x, point)
        assert v[-1] == 0. and v.sum() == 0. and np.count_nonzero(v) == 2
    np.testing.assert_array_equal(tail[1][1], -direction)
    for i, (_, v) in enumerate(tail[2:]):
        np.testing.assert_array_equal(v, direction if i%2 else -direction)
    assert result["success"] == success
    if success:
        np.testing.assert_allclose(result["x"], np.r_[np.zeros(n), 17.], atol=1.e-12)
    else:
        np.testing.assert_array_equal(result["x"], start)


@pytest.mark.parametrize("power,side", [(-80, -1.), (0, 1.), (60, 1.)])
def test_second_correction_with_frozen_offset(monkeypatch, power, side):
    """The endpoint still contains the fixed term on the second tangent step."""
    from rabbit_jax.constraints import solve_trust_constr

    names = ["x", "offset", "y"]
    anchor = -1024.
    start = [-.125 - 5.*2.**-45, anchor, -.1]
    unit = 2.**power
    bounds = {"lower" if side < 0. else "upper": side*unit*anchor}
    bound = LinearConstraint(dict.fromkeys(names[:2], side*unit), **bounds)

    def loss(x):
        y = x[2]
        return .5*(x[0]-.25)**2 + .5*y*y + .02*y**3/3.

    _stall_barrier(monkeypatch, side*.25)
    points = []
    result = solve_trust_constr(
        loss, start, [bound], parms=names, floating_mask=np.array([0, 2]),
        maxiter=4, on_iterate=points.append, compute_postfit=False)
    assert result["success"] and result["nit"] == len(points) == 4
    assert all(x[1] == anchor for x in points)
    assert abs(points[-2][2]) > 1.e-6
    assert abs(points[-1][2]) < 1.e-9
    assert abs(result["x"][0]) <= np.spacing(abs(anchor))
    assert result["multipliers"][0]*unit == pytest.approx(side*.25)


@pytest.mark.parametrize("side", [-1., 1.])
@pytest.mark.parametrize("precondition", [False, True])
@pytest.mark.parametrize("edm,budget,success", [
    (.99e-5, 2, True), (1.01e-5, 2, False), (1.01e-5, 3, True),
])
def test_wrong_sign_after_refinement(monkeypatch, side, precondition, edm, budget, success):
    """A multiplier can reverse on refinement and point to an infinite bound."""
    import scipy.optimize
    from rabbit.preconditioner import Preconditioner
    from rabbit_jax.constraints import solve_trust_constr

    minimize = scipy.optimize.minimize
    slopes = []

    def stalled(*args, **kwargs):
        kwargs["options"] = dict(kwargs["options"], maxiter=1)
        result = minimize(*args, **kwargs)
        result.status, result.success = 2, True
        slopes.append(result.jac[0][0, 0])
        result.v[0][0] = 64. if len(slopes) == 1 else -1.
        return result

    monkeypatch.setattr(scipy.optimize, "minimize", stalled)
    start = np.array([0.])
    pc = Preconditioner.from_hessian(np.array([[4.]]), start, [[0]]) if precondition else None
    target = -side*np.sqrt(2.*edm)
    points = []
    fit = solve_trust_constr(
        lambda x: .5*(x[0]-target)**2, start, [LinearConstraint({"x": side}, upper=.1)],
        parms=["x"], preconditioner=pc, compute_postfit=False, maxiter=budget,
        on_iterate=points.append)
    assert len(slopes) == 2 and abs(slopes[1]) < abs(slopes[0])/4.
    assert fit["success"] == success
    assert fit["nit"] == len(points) == budget
    np.testing.assert_allclose(fit["x"], [target if budget == 3 else 0.], atol=1.e-15)
    if not success:
        assert fit["status"] == 0 and "multiplier sign" in fit["message"]


@pytest.mark.parametrize("power", [-80, 0, 60])
@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("decrease,ok", [(.99e-5, True), (1.01e-5, False)])
def test_total_barrier_distance(monkeypatch, power, large, decrease, ok):
    """Two inequalities can jointly hide more loss than either one alone."""
    import jax.numpy as jnp
    import scipy.sparse.linalg
    from rabbit_jax.constraints import solve_trust_constr

    # The first coordinate has an interior minimum. The second has
    # its minimum at the upper bound, with an exact loss difference
    # of .5*slack*(1+slack). The third is held by an equality.
    slack = 2.4e-6 if large else 1.3e-5
    gain = .5*slack*(1.+slack)
    shift = np.sqrt(2.*(decrease-gain))
    first_gap = 1.6e-5 if large else 8.5e-6
    second_gap = slack*(.5+slack)
    assert (first_gap > 1.e-5) == large
    assert 0. < second_gap < 1.e-5 < first_gap + second_gap
    assert decrease-gain < 1.e-5
    _stall_barrier(monkeypatch, [first_gap/.1, .5+slack, .5])
    unit = 2.**power
    bounds = LinearConstraint(np.diag([unit, 1./unit, 1.]),
                              lower=[-np.inf, -np.inf, 0.], upper=[unit*.1, 0., 0.],
                              names=["x", "y", "held"])
    start = [0., -slack, 0.]
    cg = scipy.sparse.linalg.cg
    calls = []

    def solve(operator, rhs, **kw):
        calls.append(kw["maxiter"])
        return cg(operator, rhs, **kw)

    monkeypatch.setattr(scipy.sparse.linalg, "cg", solve)
    result = solve_trust_constr(
        lambda x: .5*jnp.sum((x + jnp.array([shift, -.5, -.5]))**2),
        start, [bounds], parms=["x", "y", "held"], maxiter=4, compute_postfit=False)
    assert result["success"] == ok
    assert result["nit"] == 2 and result["hess"] is None
    np.testing.assert_array_equal(result["x"], start)
    assert calls == ([510] if ok else [510, 510])
    if not ok:
        assert result["status"] == 0 and "Unresolved inequality" in result["message"]


@pytest.mark.parametrize("case,ok,solves", [
    ("missing", False, 2), ("both", False, 1), ("tied", True, 1), ("small", True, 0),
])
def test_total_barrier_distance_selection(monkeypatch, case, ok, solves):
    """Drop missing endpoints, release tied maxima, and skip small totals."""
    import jax.numpy as jnp
    import scipy.optimize
    import scipy.sparse.linalg
    from rabbit_jax.constraints import BoundsConstraint, solve_trust_constr

    minimize = scipy.optimize.minimize
    cg = scipy.sparse.linalg.cg
    weight = {"small": 4.e-5, "both": 2.e-4}.get(case, 6.e-5)
    reverse = case in ("missing", "both")
    shift = .005 if reverse else .001
    rhs = []
    calls = []

    def stalled(*args, **kwargs):
        kwargs["options"] = dict(kwargs["options"], maxiter=1)
        result = minimize(*args, **kwargs)
        result.status, result.success = 2, True
        # After refinement a wrong sign may cancel the first component
        # of the gradient while the other inequality keeps a finite gap.
        result.v[0][:] = weight
        if calls and reverse:
            result.v[0][0] = -shift
        calls.append(result.v[0].copy())
        return result

    def solve(operator, residual, **kw):
        rhs.append(residual.copy())
        return cg(operator, residual, **kw)

    monkeypatch.setattr(scipy.optimize, "minimize", stalled)
    monkeypatch.setattr(scipy.sparse.linalg, "cg", solve)
    bounds = BoundsConstraint(indices=[0, 1], lower=[-np.inf]*2, upper=[.1]*2)
    result = solve_trust_constr(
        lambda x: .5*jnp.sum((x + jnp.array([shift, 0.]))**2),
        np.zeros(2), [bounds], compute_postfit=False, maxiter=4)
    assert result["success"] == ok
    assert result["nit"] == len(calls) == 2
    assert len(rhs) == solves
    if case in ("tied", "both"):
        np.testing.assert_array_equal(rhs[0], [shift, 0.])
    elif case == "missing":
        np.testing.assert_array_equal(rhs[0], [shift, weight])
        np.testing.assert_array_equal(rhs[1], [shift, 0.])


@pytest.mark.parametrize("power", [-80, 0, 60])
@pytest.mark.parametrize("case", ["several", "individual", "binding", "tied", "far", "ratio", "exact"])
def test_many_slack_bounds_with_one_active(monkeypatch, power, case):
    """Keep a real force while removing several spurious forces together."""
    import jax.numpy as jnp
    import scipy.sparse.linalg
    from rabbit_jax.constraints import BoundsConstraint, solve_trust_constr

    # Four interior coordinates. At unit slack their force times slack
    # adds to 18e-6. Removing just the largest leaves 12e-6. Removing
    # the active force as well costs at least .125 in the free problem.
    s = 1.e-6*np.array([3., 4., 5., 6.])
    if case == "individual":
        s[-1] = 16.e-6
    if case == "tied":
        s[:] = 4.e-6
    slack = 1.38e-5 if case == "binding" else 1.e-9
    end = np.r_[0., np.ones(4)]
    if case == "ratio":
        # Force alone would keep the last coordinate ahead of the
        # third. Its larger slack makes that a poor choice.
        s[0], end[1], end[4] = 8.e-6, .5, 1.5
    if case == "exact":
        slack = 0.
        s[:] = 2.5e-6
        assert s.sum() == 1.e-5
    center = 2.*s
    if case == "far":
        center[0] = .005
    excess = .5*slack*(1.+slack) + .5*(center @ center)
    assert (excess < 1.e-5) == (case != "far")
    _stall_barrier(monkeypatch, np.r_[.5, s])
    names = list("abcde")
    if power:
        units = 2.**np.array([power, -power, 0, power, -power])
        box = LinearConstraint(np.diag(units), lower=[-np.inf]*5, upper=units*end, names=names)
    else:
        box = BoundsConstraint(indices=np.arange(5), lower=[-np.inf]*5, upper=end)
    cg = scipy.sparse.linalg.cg
    rhs = []

    def solve(op, residual, **kw):
        rhs.append(residual.copy())
        assert kw["maxiter"] == 510
        return cg(op, residual, **kw)

    monkeypatch.setattr(scipy.sparse.linalg, "cg", solve)
    x0 = np.r_[-slack, np.zeros(4)]
    result = solve_trust_constr(
        lambda x: .5*(x[0]-.5)**2 + .5*jnp.sum((x[1:]-center)**2),
        x0, [box], parms=names, maxiter=4, compute_postfit=False)
    assert result["success"] == (case != "far")
    assert result["nit"] == 2 and result["hess"] is None
    np.testing.assert_array_equal(result["x"], x0)
    assert len(rhs) == (2 if case == "far" else 1)
    # Keep the strongest forces relative to their slack only while
    # the retained total is below the limit. Release ties together.
    keep = {"several": [3], "individual": [1, 2], "far": [3], "ratio": [0, 2]}.get(case, [])
    expected = -center
    expected[keep] += s[keep]
    np.testing.assert_allclose(rhs[0][1:], expected, rtol=1.e-12, atol=0.)
    if case == "far":
        assert "Unresolved inequality" in result["message"]
