"""A zero gradient alone cannot establish a postfit minimum."""
import numpy as np
import pytest

from rabbit_jax.fitter import CurvatureError, JaxFitter, _default_options
from rabbit_jax.param_models import Mu
from tests.test_loo_parity import _card


def _with_curvature(value, grad=0.):
    card = _card(2)
    fit = JaxFitter(card, Mu(card), _default_options(covMode="observed"))
    fit.loss_val_grad_hess = lambda: (
        0., np.array([0., grad]), np.diag([2., value]))
    return fit


@pytest.mark.parametrize("value", [0., -1., np.inf, np.nan])
def test_invalid_curvature_fails_closed(value):
    fit = _with_curvature(value)
    with pytest.raises(CurvatureError):
        fit.compute_postfit_covariances()
    assert fit.status != 0 and fit.cov_curv is None


def test_only_floating_parameters_enter_postfit_checks():
    fit = _with_curvature(-1.)
    fit.freeze_params("tilt")
    edm, _, cov, _ = fit.compute_postfit_covariances()
    np.testing.assert_allclose(cov, np.diag([0.5, 0.]))
    assert edm == 0.


def test_nonfinite_gradient_is_not_a_minimum():
    with pytest.raises(CurvatureError, match="gradient"):
        _with_curvature(1., np.nan).compute_postfit_covariances()


def test_zero_signal_profile_with_flat_nuisance_preserves_main_fit():
    card = _card(2)
    card.logk = card.logk.at[:, 1, 0].set(0.)  # only signal depends on the unconstrained tilt
    card.constraintweights = np.zeros(1)
    fit = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(noBinByBinStat=True))
    fit.set_nobs(card.norm.sum(axis=1))
    fit.minimize()
    assert fit.status == 0
    # Use a unit scan scale to place the endpoint exactly at zero.
    fit.cov = fit.cov.copy()
    fit.cov[0, 0] = 1.
    before = (fit.x.copy(), fit.cov.copy(), fit.cov_curv.copy(), fit.bread.copy(), fit.edmval)
    result = fit.significance("sig")
    data = card.norm.sum(axis=1)
    null = card.norm[:, 1]
    expected = 2 * np.sum(null - data + data * np.log(data / null))
    np.testing.assert_allclose(result["q0"], expected, rtol=1.e-10)
    grid, q, edm = fit.nll_scan("sig", scan_range=fit.x[0], n_points=3)
    assert grid[0] == 0. and np.isnan(edm[0])
    np.testing.assert_allclose(q[0], expected, rtol=1.e-10)
    assert np.isfinite(q).all() and np.isfinite(edm[1:]).all()
    for value, original in zip((fit.x, fit.cov, fit.cov_curv, fit.bread, fit.edmval), before):
        np.testing.assert_array_equal(value, original)
    assert not fit._has_frozen and not fit.frozen_mask.any() and fit.status == 0


def test_profile_exception_restores_beta_and_snapshot(monkeypatch):
    card = _card(2)
    fit = JaxFitter(card, Mu(card), _default_options(snapshotFile="global.h5"))
    fit._profile_beta()
    saved = fit.bbstat.beta
    def crash(**kwargs):
        assert fit.snapshot_file is None and fit.frozen_mask[0]
        fit.bbstat.beta = None
        raise RuntimeError("failed point")
    monkeypatch.setattr(fit, "minimize", crash)
    with pytest.raises(RuntimeError, match="failed point"):
        fit.nll_scan("sig")
    assert fit.bbstat.beta is saved
    assert fit.snapshot_file == "global.h5" and not fit._has_frozen


def test_failed_significance_profile_restores_nominal_state(monkeypatch):
    from rabbit_jax.fitter import ProfileFitError

    card = _card(2)
    fit = JaxFitter(card, Mu(card), _default_options(snapshotFile="nominal.h5"))
    fit._profile_beta()
    state = (fit.x, fit.cov, fit.bbstat.beta, fit.frozen_mask, fit.minimizer_result)

    def stop(**kwargs):
        assert fit.snapshot_file is None and fit.frozen_mask[0]
        fit.status = 1
        fit.cov = fit.bbstat.beta = None

    monkeypatch.setattr(fit, "minimize", stop)
    with pytest.raises(ProfileFitError, match="conditional fit"):
        fit.significance("sig")
    assert fit.status == 0 and fit.snapshot_file == "nominal.h5"
    after = (fit.x, fit.cov, fit.bbstat.beta, fit.frozen_mask, fit.minimizer_result)
    assert all(left is right for left, right in zip(state, after))
    fit.status = 1
    with pytest.raises(ProfileFitError, match="nominal fit"):
        fit.significance("sig")


def test_matrix_free_stationarity(monkeypatch, caplog):
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    # One more floating parameter than the budget for the spectral check.
    n = 1025
    weights = np.geomspace(1., 1.e3, n)
    mask = np.zeros(n + 1, dtype=bool)
    mask[0] = True
    grad = np.full(n + 1, 1.e-4)
    grad[0] = np.nan
    calls = []

    def hvp(direction):
        assert direction[0] == 0.
        calls.append(1)
        return np.r_[np.nan, weights * direction[1:]]

    fit = SimpleNamespace(npar=n + 1, frozen_mask=mask, loss_hessp=hvp,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., grad))
    assert .5 * np.sum(grad[1:]**2 / weights) < 1.e-5
    assert _stationary(fit, None)
    assert 64 < len(calls) <= 513
    grad[1:] = 1.
    assert not _stationary(fit, None)
    grad[1:] = 0.
    grad[1] = 1.e-4
    for bad in (np.nan, 0., -1.):
        weights[0] = bad
        assert not _stationary(fit, None)
    assert "invalid curvature" in caplog.text
    weights[0] = 1.
    # This step solves the system exactly. Reject the nonzero CG status
    # independently of the residual and EDM checks.
    monkeypatch.setattr("scipy.sparse.linalg.cg",
                        lambda op, g, **kw: (g.copy(), kw["maxiter"]))
    assert not _stationary(fit, None)
    assert "CG status 512" in caplog.text
    assert "--minimizerMethod trust-exact" in caplog.text
    assert "RABBIT_SCIPY_TRUST_EXACT=1" in caplog.text
    assert "without preconditioning" in caplog.text
    assert "postfit Hessian enabled" not in caplog.text
    caplog.clear()
    monkeypatch.setattr("scipy.sparse.linalg.cg", lambda op, g, **kw: (np.full_like(g, np.nan), 0))
    assert not _stationary(fit, None)
    assert "non-finite step" in caplog.text
    assert "CG status 0" not in caplog.text
    monkeypatch.setattr("scipy.sparse.linalg.cg", lambda op, g, **kw: (np.zeros_like(g), 0))
    assert not _stationary(fit, None)
    assert "failed the residual test" in caplog.text


def test_precision_limited_conditional_refit(monkeypatch):
    from types import SimpleNamespace
    from rabbit_jax.fitter import ProfileFitError

    card = _card(2)
    fit = JaxFitter(card, Mu(card), _default_options(noBinByBinStat=True))
    # Exercise the optimizer-stop policy independently of SciPy's stop messages.
    result = SimpleNamespace(success=False, fun=1., jac=np.array([.01]),
                             hess=np.array([[1.e8]]), nit=1)
    monkeypatch.setattr(fit, "_minimize_unconstrained_leg", lambda *a, **kw: result)
    monkeypatch.setattr(fit, "loss_val_grad", lambda: (1., np.array([1., .01])))
    assert np.isfinite(fit.profiled_nll_at_poi("sig", 0.))
    fit.options.minimizerMaxiter = 1
    with pytest.raises(ProfileFitError, match="conditional"):
        fit.profiled_nll_at_poi("sig", 0.)
    # Invalid trust-region trials can have an infinite loss and a zero Jacobian.
    result.fun, result.jac[:] = np.inf, 0.
    with pytest.raises(ProfileFitError, match="conditional"):
        fit.profiled_nll_at_poi("sig", 0.)


@pytest.mark.parametrize("n", [64, 124, 512, 513, 604, 1024])
def test_stationarity_for_mixed_curvature_scales(n):
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    # The condition number is large enough that CG can need more than
    # two products per parameter. Both the optimum and its distance are known.
    diagonal = np.geomspace(1., 1.e6, n)
    gradient = np.full(n, 1.e-4)
    frozen = np.zeros(n + 1, dtype=bool)
    frozen[2] = True
    calls = []

    def hvp(direction):
        assert direction[2] == 0.
        calls.append(1)
        return np.insert(diagonal * direction[~frozen], 2, np.nan)

    fit = SimpleNamespace(npar=n + 1, frozen_mask=frozen, loss_hessp=hvp,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., np.insert(gradient, 2, np.nan)))
    assert .5 * np.sum(gradient**2 / diagonal) < 1.e-5
    assert _stationary(fit, None)
    assert len(calls) <= n
    gradient[0] = .01
    assert not _stationary(fit, None)


def test_stationarity_checks_flat_and_invalid_hvp_directions():
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    grad = np.array([1.e-4, 0.])
    weights = np.array([1., 0.])

    def hvp(p):
        return np.multiply(weights, p, out=np.zeros_like(p), where=p != 0.)

    fit = SimpleNamespace(npar=2, frozen_mask=np.zeros(2, bool), loss_hessp=hvp,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., grad))
    assert _stationary(fit, None)
    grad[1] = 1.e-4
    assert not _stationary(fit, None)
    grad[1] = 0.
    # The score does not probe this direction, but it can hide a saddle.
    for bad in (-1., np.nan, np.inf):
        weights[1] = bad
        assert not _stationary(fit, None)


def test_stationarity_no_floating_parameters():
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    fit = SimpleNamespace(npar=2, frozen_mask=np.ones(2, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., np.full(2, np.nan)))
    assert _stationary(fit, None)
    assert _stationary(fit, np.empty((0, 0)))
    fit.minimizer_result.fun = np.nan
    assert not _stationary(fit, None)


@pytest.mark.parametrize("folds, direct", [(2, True), (2, False), (4, True)])
def test_stationarity_block_in_fit_coordinates(folds, direct):
    data = _card(folds)
    options = _default_options(mcStatDebias="kfold", noDirectHessian=not direct)
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), options)
    fit.set_nobs(data.data_obs)
    fit.x[:] = [.91, .3]
    assert fit._can_use_linearized_hvp() == (folds == 2 and direct)

    def check():
        active = np.flatnonzero(~fit.frozen_mask)
        reference = np.column_stack([fit.loss_hessp(np.eye(fit.npar)[i])[active]
                                     for i in active])
        np.testing.assert_allclose(fit._stationarity_block(active), reference,
                                   rtol=1.e-11, atol=1.e-11)

    check()
    with fit._ordinary_likelihood():
        check()
    with fit._profile_state("sig"):
        check()
    fit.x[1] += .22
    check()


def test_stationarity_blocks_exclude_frozen_and_preserve_state(monkeypatch):
    from types import SimpleNamespace
    from rabbit.inputdata import FitInputData
    from rabbit_jax.saturated_projection import _stationary

    n = 513
    rng = np.random.default_rng(478)
    b = np.full(111, 1.e6)
    slopes = rng.normal(size=(len(b), n)) * np.geomspace(1.e-4, .05, n)
    data = FitInputData.from_arrays(
        procs=["sig", "bkg"], signals=["sig"], systs=[f"w{i:03d}" for i in range(n)],
        data_obs=b, norm=np.column_stack([.05*b, b]),
        logk=np.stack([np.zeros_like(slopes), slopes], axis=1),
        sumw2=np.zeros((len(b), 2)))
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), _default_options(noBinByBinStat=True))
    fit.set_nobs(b)
    with fit._profile_state("sig"):
        fit.x[:] = 0.
        fit.minimizer_result = SimpleNamespace(fun=1.)
        old_x, old_cov = fit.x.copy(), fit.cov.copy()
        active = np.arange(1, n+1)
        expected = np.eye(n) + slopes.T @ (b[:, None]*slopes)
        np.testing.assert_allclose(fit._stationarity_block(active), expected, rtol=1.e-10, atol=1.e-8)
        monkeypatch.setattr(fit, "loss_hessp", lambda *a: pytest.fail("scalar HVP"))
        monkeypatch.setattr(fit, "compute_postfit_covariances", lambda *a: pytest.fail("postfit"))
        assert _stationary(fit, None)
        np.testing.assert_array_equal(fit.x, old_x)
        np.testing.assert_array_equal(fit.cov, old_cov)
        fit.x[1] = .1
        assert not _stationary(fit, None)

def test_stationarity_block_retries_and_callback_fallback(monkeypatch):
    data = _card(2)
    fit = JaxFitter(data, Mu(data), _default_options(noDirectHessian=True))
    fit.set_nobs(data.data_obs)
    active = np.array([1, 0])
    block = fit._stationarity_block(active)
    original = fit._jit_hessp_chunk
    batches = []

    def limited(x, p, *args):
        batches.append(len(p))
        if len(p) > 1:
            raise RuntimeError("RESOURCE_EXHAUSTED")
        return original(x, p, *args)

    monkeypatch.setattr(fit, "_jit_hessp_chunk", limited)
    monkeypatch.setattr(fit, "_choose_hvp_chunk_size", lambda *a, **kw: 2)
    np.testing.assert_allclose(fit._stationarity_block(active), block, rtol=1.e-12)
    assert batches == [2, 1, 1]
    for field in ("external_terms", "unbinned_terms", "_regularizers", "regularizer"):
        with monkeypatch.context() as m:
            m.setattr(fit, field, [object()])
            assert fit._stationarity_block(active) is None


@pytest.mark.parametrize("n", [1025, 6920])
def test_matrix_free_retry_checks_original_distance(n, monkeypatch):
    """The retry must agree with an independent solve in the original units."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary
    import scipy.sparse.linalg as spla

    weights = np.geomspace(1., 1.e8, n)
    g = np.random.default_rng(11).normal(size=n)
    g *= np.sqrt(.99e-5 / (.5 * np.sum(g*g / weights)))
    calls = []
    starts = []
    original = spla.cg

    def checked(op, score, **kwargs):
        starts.append(kwargs)
        result = original(op, score, **kwargs)
        if len(starts) == 1:
            assert result[1] == 512
        return result

    policy = np.geterr()

    def product(v):
        assert v[0] == 0.
        assert np.geterr() == policy
        calls.append(1)
        return np.r_[np.nan, weights * v[1:]]

    fit = SimpleNamespace(npar=n+1, frozen_mask=np.arange(n+1) == 0,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., np.r_[np.nan, g]), loss_hessp=product)
    monkeypatch.setattr(spla, "cg", checked)
    saved_rng = np.random.get_state()
    assert _stationary(fit, None)
    assert 512 < len(calls) <= 1586
    assert len(starts) == 2 and starts[1]["maxiter"] == 1024
    assert starts[1]["M"].shape == (n, n)
    for before, after in zip(saved_rng, np.random.get_state(), strict=True):
        np.testing.assert_array_equal(before, after)
    g *= np.sqrt(1.01/.99)
    assert .5 * np.sum(g*g / weights) > 1.e-5
    assert not _stationary(fit, None)


@pytest.mark.parametrize("cause", ["negative", "nan", "residual", "stop", "bad_step", "breakdown"])
def test_matrix_free_retry_failure(cause, monkeypatch):
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    g = np.full(n, 1.e-5)
    calls = []

    def product(v):
        if cause == "negative":
            return -v
        if cause == "nan":
            return np.full_like(v, np.nan)
        return v

    def solve(op, score, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            if cause == "bad_step":
                return np.full(n, np.inf), kwargs["maxiter"]
            if cause == "breakdown":
                return np.zeros(n), -1
            return np.zeros(n), kwargs["maxiter"]
        assert len(calls) == 2 and "M" in kwargs
        if cause == "stop":
            return g, kwargs["maxiter"]  # A correct step with a failed solver status.
        return 2.*g, 0  # Tiny distance, failed residual.

    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool), loss_hessp=product,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., g))
    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    assert not _stationary(fit, None)
    assert len(calls) == (2 if cause in ("residual", "stop") else 1)


def test_stationarity_with_directional_regularizer():
    """A regularizer may have a valid single HVP without a batching rule."""
    from types import SimpleNamespace

    import jax
    import jax.numpy as jnp
    from rabbit.inputdata import FitInputData
    from rabbit_jax.saturated_projection import _stationary

    @jax.custom_jvp
    def penalty_gradient(x):
        return x

    @penalty_gradient.defjvp
    def gradient_jvp(primals, tangents):
        x, = primals
        v, = tangents
        # Stand-in for an external routine that acts on one direction.
        hv = jax.pure_callback(np.copy, jax.ShapeDtypeStruct(v.shape, v.dtype), v)
        return x, hv

    @jax.custom_jvp
    def penalty(x):
        return .5 * (x @ x)

    @penalty.defjvp
    def penalty_jvp(primals, tangents):
        x, = primals
        v, = tangents
        return penalty(x), penalty_gradient(x) @ v

    n = 256
    data = FitInputData.from_arrays(
        procs=["sig", "bkg"], signals=["sig"], systs=[f"w{i:03d}" for i in range(n)],
        data_obs=np.array([100.]), norm=np.array([[10., 100.]]),
        logk=np.zeros((1, 2, n)), sumw2=np.zeros((1, 2)))
    options = _default_options(noDirectHessian=True, noBinByBinStat=True)
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), options, regularizer=penalty)
    fit.set_nobs(data.data_obs)
    with fit._profile_state("sig"):
        fit.x[:] = 0.
        fit.minimizer_result = SimpleNamespace(fun=1.)
        direction = np.r_[0., np.ones(n)]
        np.testing.assert_allclose(fit.loss_hessp(direction), 2. * direction)
        assert _stationary(fit, None)
        fit.x[1] = .1
        assert not _stationary(fit, None)


@pytest.mark.parametrize("composite", [False, True])
def test_stationarity_with_external_parameter_model(tmp_path, monkeypatch, composite):
    """Exercise an external second derivative defined only for one direction."""
    import sys
    from types import ModuleType, SimpleNamespace

    import h5py
    import jax

    from rabbit import io_tools
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from rabbit_jax.param_models import CompositeParamModel, Ones
    from tests.test_david_report_fixes import _load_rabbit_fit_module

    @jax.custom_jvp
    def slope(p):
        return p

    @slope.defjvp
    def slope_jvp(primals, tangents):
        p, = primals
        v, = tangents
        return p, jax.pure_callback(np.copy, jax.ShapeDtypeStruct(v.shape, v.dtype), v)

    @jax.custom_jvp
    def rate(p):
        return .5 * (1. + p*p)

    @rate.defjvp
    def rate_jvp(primals, tangents):
        p, = primals
        v, = tangents
        return rate(p), slope(p)*v

    class ExternalRate(Mu):
        @classmethod
        def parse_args(cls, indata, **kwargs):
            model = cls(indata, **kwargs)
            model.is_linear = False
            if composite:
                return CompositeParamModel([Ones(indata), CompositeParamModel([model])])
            return model

        def compute(self, param, full=False):
            return super().compute(rate(param), full)

    plugin = ModuleType("stationarity_plugin")
    plugin.ExternalRate = ExternalRate
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    writer = TensorWriter()
    writer.add_channel([SimpleAxis(name="bin", size=1)], "obs")
    writer.add_process(np.array([100.]), "sig", "obs", signal=True)
    for i in range(255):
        writer.add_systematic(np.array([100.01]), f"s{i:03d}", "sig", "obs")
    writer.add_data(np.array([100.]), "obs")
    card = str(writer.write(tmp_path))

    # Control only the optimizer stop. Use the real score, products and
    # distance check on both sides of the convergence threshold.
    def stopped(self, *args, **kwargs):
        assert self.npar == 256
        self.x[0] = point
        value, gradient = self.loss_val_grad()
        assert np.linalg.norm(gradient) > 1.e-6
        assert np.isfinite(self.loss_hessp(np.ones(self.npar))).all()
        return SimpleNamespace(success=False, fun=value, jac=gradient, nit=1, x=self.x.copy())

    monkeypatch.setattr(JaxFitter, "_minimize_unconstrained_leg", stopped)
    cli = _load_rabbit_fit_module()
    for point, expected in [(1.000001, 0), (1.1, 1)]:
        target = tmp_path / str(expected)
        assert cli.main([card, "-t", "0", "--unblind", ".*", "-o", str(target),
                         "--paramModel", "stationarity_plugin.ExternalRate",
                         "--allowNegativeParam", "--minimizerMethod", "trust-krylov",
                         "--noBinByBinStat", "--noDirectHessian", "--noHessian", "--noChi2"]) == 0
        with h5py.File(target / "fitresults.hdf5") as h:
            result = io_tools.get_fitresult(h)
            assert result["status"] == expected
            assert result["covstatus"] == 0
            assert "cov" not in result


def test_builtin_composite_keeps_batched_stationarity():
    from rabbit_jax.fitter import _can_batch_stationarity
    from rabbit_jax.param_models import CompositeParamModel, Ones

    data = _card(2)
    assert _can_batch_stationarity(
        CompositeParamModel([CompositeParamModel([Mu(data)]), Ones(data)]))


@pytest.mark.parametrize("n", [1025, 6920])
@pytest.mark.parametrize("fraction", [.99, 1.01])
def test_weak_coordinate_stationarity(n, fraction):
    """A tiny raw score can still move the distance across the EDM cutoff."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    weights = np.ones(n)
    weights[[0, -1]] = [1.e8, 1.e-8]
    score = np.zeros(n)
    score[[0, -1]] = np.sqrt(2.e-5 * fraction * weights[[0, -1]] * [.94, .06])
    edm = .5 * score @ (score / weights)
    assert .5 * score[0]**2 / weights[0] < 1.e-5
    assert abs(score[-1]) < 1.e-7 * abs(score[0])
    calls = []

    def product(v):
        calls.append(1)
        return weights * v

    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=product)
    assert _stationary(fit, None) == (edm < 1.e-5)
    assert len(calls) <= 1586


def test_weak_coordinate_retry_checks_scaled_residual(monkeypatch):
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    weights = np.ones(n)
    weights[[0, -1]] = [1.e8, 1.e-8]
    score = np.zeros(n)
    score[[0, -1]] = [40., 3.e-7]
    calls = []

    def solve(op, rhs, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            x = np.zeros_like(rhs)
            x[0] = rhs[0] / weights[0]
            return x, 0
        # A solver reporting success without resolving the weak
        # component still passes the original norm test.
        assert kwargs["maxiter"] == 256
        assert rhs[-1] == score[-1] and rhs[0] == 0.
        assert 0. < kwargs["atol"] < abs(score[-1])
        return np.zeros_like(rhs), 0

    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=lambda v: weights*v)
    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    assert not _stationary(fit, None)
    assert len(calls) == 2


@pytest.mark.parametrize("n", [1025, 6920])
@pytest.mark.parametrize("curvature", [-1., 0., 1., np.nan])
@pytest.mark.parametrize("zero_score", [False, True])
def test_matrix_free_orthogonal_mode(n, curvature, zero_score, caplog):
    """The CG subspace alone sees only the positive diagonal block."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    # A zero or negative eigenvalue along (1, -1) in the first two
    # coordinates is invisible to a score in the last coordinate.
    weights = np.geomspace(1., 1.e6, n)
    weights[:2] = 1.
    gradient = np.zeros(n)
    if not zero_score:
        gradient[-1] = 1.
    calls = 0
    policy = np.geterr()

    def product(v):
        nonlocal calls
        calls += 1
        assert np.geterr() == policy and v[0] == 0.
        p = weights * v[1:]
        if v[1] != v[2]:
            p[:2] += .5 * (curvature - 1.) * (v[1] - v[2]) * np.array([1., -1.])
        return np.r_[np.nan, p]

    fit = SimpleNamespace(npar=n + 1, frozen_mask=np.arange(n + 1) == 0,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., np.r_[np.nan, gradient]), loss_hessp=product)
    assert _stationary(fit, None) == (curvature >= 0.)
    assert calls <= 13
    if curvature < 0.:
        assert "negative curvature" in caplog.text


def test_matrix_free_zero_hessian():
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., np.zeros(n)), loss_hessp=np.zeros_like)
    assert _stationary(fit, None)


def test_matrix_free_screen_respects_product_limit(monkeypatch, caplog):
    """Even an accurate last-iteration correction needs a curvature check."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    score = np.zeros(n)
    score[-1] = 1.e-4
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        # Coupling keeps the scaled operator from reducing to an identity.
        result = v.copy()
        result[:2] += .25 * v[1::-1]
        return result

    def solve(op, rhs, **kwargs):
        if "M" not in kwargs:
            for _ in range(kwargs["maxiter"]):
                _ = op @ rhs
            return np.zeros(n), kwargs["maxiter"]
        # Reserve just one product after the explicit residual check.
        for _ in range(kwargs["maxiter"] - 1):
            _ = op @ rhs
        return rhs.copy(), 0

    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool), loss_hessp=product,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score))
    assert not _stationary(fit, None)
    assert calls == 1586
    assert "product limit" in caplog.text


@pytest.mark.parametrize("edm", [6.e-19, .99e-5, 1.01e-5])
def test_matrix_free_unit_priors_and_strong_directions(edm):
    """An accurate first solve can leave a tiny score entry unresolved."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    # Each block contributes one measured direction and unit curvature
    # on its orthogonal complement. The first coordinate has almost no
    # score of its own. Check the distance analytically in this basis.
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(64, 16))
    rows /= np.linalg.norm(rows, axis=1)[:, None]
    strength = np.tile(np.geomspace(1., 1.e7, 16), 4)
    score = rng.normal(size=1025)
    score[0] = 1.e-18
    proj = np.sum(rows * score[:-1].reshape(rows.shape), axis=1)
    rest = score[:-1].reshape(rows.shape) - proj[:, None] * rows
    distance = .5 * (np.sum(rest**2) + np.sum(proj**2 / (1.+strength)) + score[-1]**2)
    score *= np.sqrt(edm / distance)
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        u = np.sum(rows * v[:-1].reshape(rows.shape), axis=1)
        result = v.copy()
        result[:-1] += ((strength * u)[:, None] * rows).ravel()
        return result

    fit = SimpleNamespace(npar=len(score), frozen_mask=np.zeros(len(score), bool),
                          loss_val_grad=lambda: (1., score), loss_hessp=product,
                          minimizer_result=SimpleNamespace(fun=1.))
    assert _stationary(fit, None) == (edm < 1.e-5)
    # The first solve converges in under 100 products. Allow the row
    # probes and curvature screen but no futile 1,024-iteration retry.
    assert calls < 256


def test_matrix_free_iteration_limit_uses_full_score(monkeypatch):
    """A small residual at the first iteration cap still needs solver success."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    score = np.full(1025, 1.e-6)
    attempts = []

    def solve(op, rhs, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            return (1. - 3.e-7)*rhs, kwargs["maxiter"]
        assert kwargs["atol"] == pytest.approx(1.e-7 * np.linalg.norm(score), abs=0.)
        return rhs.copy(), 0

    fit = SimpleNamespace(npar=len(score), frozen_mask=np.zeros(len(score), bool),
                          loss_val_grad=lambda: (1., score), loss_hessp=lambda v: v,
                          minimizer_result=SimpleNamespace(fun=1.))
    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    assert _stationary(fit, None)
    assert len(attempts) == 2


@pytest.mark.parametrize("n", [1025, 6920])
@pytest.mark.parametrize("exceptional", [-1., 0., 1.])
def test_matrix_free_saddle_among_strong_modes(n, exceptional):
    """Diagonal scaling can spread the repeated unit-prior eigenvalue."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    rng = np.random.default_rng(17)
    directions = np.linalg.qr(rng.normal(size=(n-1, 25)), mode="reduced")[0]
    update = np.r_[np.geomspace(10., 1.e6, 24), exceptional - 1.]
    score = np.zeros(n)
    score[-1] = .001
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        out = v.copy()
        out[:-1] += directions @ (update * (directions.T @ v[:-1]))
        return out

    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          loss_val_grad=lambda: (1., score), loss_hessp=product,
                          minimizer_result=SimpleNamespace(fun=1.))
    assert _stationary(fit, None) == (exceptional >= 0.)
    assert calls <= 2 + 44  # One CG step, its residual and the two searches.


def test_two_curvature_searches_respect_remaining_budget():
    """The extra search must fit after the original scaled check."""
    from rabbit_jax.saturated_projection import _negative_curvature

    diagonal = np.linspace(1., 4., 1025)
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        return diagonal * v

    scales = np.ones_like(diagonal)
    assert not _negative_curvature(product, len(scales), scales, remaining=8)
    assert calls == 8
    calls = 0
    assert not _negative_curvature(product, len(scales), scales, remaining=44)
    assert calls == 8 + 32


@pytest.mark.parametrize("confirm", [True, False])
def test_ritz_direction_is_rechecked_in_fit_coordinates(confirm):
    """A candidate negative mode needs a separate, unscaled product."""
    from rabbit_jax.saturated_projection import _negative_ritz

    scale = np.array([.5, .25])
    probes = []

    def product(v):
        probes.append(v.copy())
        if len(probes) == 2 and not confirm:
            return v
        return -v / scale**2

    negative, used, _ = _negative_ritz(product, np.random.default_rng(1), 2, scale, 8)
    assert negative == confirm and used == 1
    assert len(probes) == 2
    assert np.linalg.norm(probes[-1] / scale) == pytest.approx(1.)
    np.testing.assert_allclose(np.abs(probes[0]), np.abs(probes[-1]), rtol=1.e-14)


@pytest.mark.parametrize("edm", [6.e-19, .99e-5, 1.01e-5])
@pytest.mark.parametrize("model", ["priors", "weak"])
def test_matrix_free_residual_correction(edm, model):
    """Check both a low-rank update to unit priors and many weak directions."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    if model == "priors":
        rng = np.random.default_rng(1)
        rows = rng.normal(size=(12, n))*np.geomspace(.1, 1.e3, 12)[:, None]
        rows *= (rng.random(size=rows.shape) < .1)*np.geomspace(.01, 1., n)
        # Choose the exact Newton displacement first, then form H z.
        z = rng.normal(size=n)
        score = z + rows.T @ (rows @ z)
        score *= np.sqrt(edm/(.5 * score @ z))
    else:
        weights = np.r_[1.e8, np.geomspace(1.e-8, .1, n-1)]
        # The leading coordinate contributes 94% of the exact distance.
        score = np.sqrt(2.*edm*weights*np.r_[.94, np.full(n-1, .06/(n-1))])

    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        return v + rows.T @ (rows @ v) if model == "priors" else weights*v

    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool), loss_hessp=product,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score))
    assert _stationary(fit, None) == (edm < 1.e-5)
    assert calls <= 1586


@pytest.mark.parametrize("retry", ["converged", "breakdown", "nan", "inaccurate", "exhausted"])
def test_matrix_free_correction_budget(monkeypatch, retry):
    """Only a finite iteration-limit stop allows an unscaled restart."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    weights = np.ones(1025)
    weights[[0, -1]] = [1.e8, 1.e-8]
    score = np.zeros_like(weights)
    score[[0, -1]] = [40., 1.e-7]
    calls = []

    def solve(op, rhs, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            step = np.zeros_like(rhs)
            step[0] = rhs[0] / weights[0]
            return step, 0
        np.testing.assert_array_equal(rhs, np.r_[np.zeros(1024), score[-1]])
        if len(calls) == 2:
            assert kwargs["maxiter"] == 256 and "M" in kwargs
            step = np.full_like(rhs, np.nan if retry == "nan" else 1.)
            return step, -1 if retry == "breakdown" else 256
        assert kwargs["maxiter"] == 768 and kwargs.get("M") is None
        assert kwargs.get("x0") is None and kwargs["atol"] == calls[1]["atol"]
        step = np.zeros_like(rhs) if retry == "inaccurate" else rhs / weights
        return step, 768 if retry == "exhausted" else 0

    fit = SimpleNamespace(npar=len(weights), frozen_mask=np.zeros(len(weights), bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=lambda v: weights*v)
    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    assert _stationary(fit, None) == (retry == "converged")
    assert len(calls) == (2 if retry in ("nan", "breakdown") else 3)


@pytest.mark.parametrize("n", [1025, 6920])
@pytest.mark.parametrize("edm", [.99e-5, 1.01e-5])
def test_matrix_free_weak_difference(n, edm):
    """Both score entries look resolved, but their difference carries 30% of EDM."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    high, low = 1.e6, 1.e-9
    common = np.sqrt(.7 * edm * high)
    difference = np.sqrt(.3 * edm * low)
    score = np.zeros(n)
    score[:2] = [common + difference, common - difference]
    assert difference < 1.e-7 * common
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        u = .5 * high * (v[0] + v[1])
        w = .5 * low * (v[0] - v[1])
        out = v.copy()
        out[:2] = [u + w, u - w]
        return out

    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool), loss_hessp=product,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score))
    assert _stationary(fit, None) == (edm < 1.e-5)
    assert calls <= 1586


@pytest.mark.parametrize("outcome", ["partial", "large", "nan", "zero", "breakdown"])
def test_matrix_free_distance_lower_bound(monkeypatch, outcome):
    """A partial direction needs an explicit product and no arbitrary normalization."""
    from rabbit_jax.saturated_projection import _residual_distance_ok

    class Product:
        calls = 0

        def __matmul__(self, v):
            self.calls += 1
            return np.array([1., 1.e-16])*v

    calls = []

    def solve(op, rhs, **kwargs):
        calls.append(kwargs["maxiter"])
        size = {"large": 1.e260, "nan": np.nan, "zero": 0.}.get(outcome, 1.)
        return np.array([0., size]), -1 if outcome == "breakdown" else kwargs["maxiter"]

    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    op = Product()
    step = np.array([.004, 0.])
    residual = np.array([0., 3.e-11])
    score = step + residual
    # The first direction gives 8e-6. The second gives another 4.5e-6.
    assert _residual_distance_ok(op, score, step, residual, 8.e-6, 45, 1.e-5)
    assert not calls and not op.calls
    assert not _residual_distance_ok(op, score, step, residual, 8.e-6, 46, 1.e-5)
    assert calls == [1]
    assert op.calls == int(outcome in ("partial", "large"))
    assert _residual_distance_ok(op, score, step, residual, 8.e-6, 46, 2.e-5) == (
        outcome in ("partial", "large"))


@pytest.mark.parametrize("middle", [0., 2.**-25])
@pytest.mark.parametrize("weak", [0., 2.**-31])
def test_matrix_free_hidden_score_in_residual(middle, weak):
    """An intermediate mode can hide a weak score even on the second solve."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    # Orthonormal columns. The first CG step resolves the common mode.
    # In its residual, the weak score can be about 1.6% of the norm.
    basis = .5 * np.array([[1., 1., 1., 1.], [1., 1., -1., -1.],
                           [1., -1., 1., -1.], [1., -1., -1., 1.]])
    spectrum = np.array([2.**16, 2.**10, 2.**-40, 1.])
    modes = 2. * np.array([.5703125, middle, weak, 0.])
    exact = .5 * np.sum(modes**2 / spectrum)
    assert (exact > 1.e-5) == bool(weak)
    score = np.zeros(1025)
    score[:4] = basis @ modes

    def product(v):
        result = v.copy()
        result[:4] = basis @ (spectrum * (basis.T @ v[:4]))
        return result

    fit = SimpleNamespace(npar=len(score), frozen_mask=np.zeros(len(score), bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=product)
    assert _stationary(fit, None) == (exact < 1.e-5)


@pytest.mark.parametrize("edm", [1.e-7, .99e-5, 1.01e-5])
@pytest.mark.parametrize("density", [.2, 1.])
def test_matrix_free_coupled_priors(density, edm):
    """Sixty measured combinations with unit priors and one weak contrast."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    rng = np.random.default_rng(7)
    rows = rng.normal(size=(60, n)) * np.geomspace(.1, 1.e3, 60)[:, None]
    rows *= (rng.random(rows.shape) < density)*np.geomspace(.01, 1., n)
    weak = np.zeros(n)
    weak[[1, 30]] = [1., -1.]
    weak /= np.linalg.norm(weak)

    def project(x):
        return x - weak*(weak @ x)

    def hessian(x):
        y = project(x)
        return project(y + rows.T @ (rows @ y)) + 1.e-6*weak*(weak @ x)

    # Construct a score with exactly 30% of its distance in the weak mode.
    z = project(rng.normal(size=n))
    score = hessian(z)
    score *= np.sqrt(.7*edm/(.5*(z @ score)))
    score += np.sqrt(.6*edm*1.e-6)*weak
    calls = 0

    def product(x):
        nonlocal calls
        calls += 1
        return hessian(x)

    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool), loss_hessp=product,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score))
    assert _stationary(fit, None) == (edm < 1.e-5)
    assert calls <= 1586


@pytest.mark.parametrize("converged,spare,width,limits", [
    (False, 0, 256, [766]), (True, 81, 0, [256, 768]), (True, 82, 80, [256, 768]),
    (True, 400, 256, [256, 768])])
def test_matrix_free_orthogonal_retry_budget(monkeypatch, converged, spare, width, limits):
    """A GMRES cycle without progress restarts from zero within the same total budget."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _retry_scaled_cg

    n = 1025
    g = np.ones(n)
    r = g * 1.e-4
    # The all-ones rank-one update makes the first two signed probes differ.
    H = LinearOperator((n, n), matvec=lambda v: v + v.sum(), dtype=float)
    cycles = []
    starts = []

    def cycle(op, rhs, **kw):
        np.testing.assert_array_equal(rhs, r)
        assert op is H and kw.get("x0") is None and kw["maxiter"] == 1
        assert kw["restart"] == width and kw["rtol"] == 1.e-7
        target = 5.e-9*np.linalg.norm(g)
        assert kw["atol"] == pytest.approx(target, abs=0.)
        cycles.append(1)
        return -rhs, 1

    def solve(op, rhs, **kw):
        np.testing.assert_array_equal(rhs, r)
        assert op is H and kw.get("x0") is None
        assert ("M" in kw) == (not starts)
        starts.append(kw["maxiter"])
        if len(starts) < len(limits):
            return -rhs, starts[-1]
        return rhs/(1.+n), 0

    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    delta, status, _ = _retry_scaled_cg(H, r, g, converged=converged, spare=spare)
    assert not status and len(cycles) == int(width != 0) and starts == limits
    np.testing.assert_allclose(H @ delta, r, rtol=1.e-13)


@pytest.mark.parametrize("failure", ["breakdown", "nan", "inaccurate", "wrong_distance"])
def test_matrix_free_orthogonal_retry_failure(monkeypatch, failure):
    """No GMRES candidate bypasses the original residual and EDM checks."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    score = np.ones(n) * (.01 if failure == "wrong_distance" else 1.e-5)
    cycles = []

    def solve(op, rhs, **kw):
        assert "M" not in kw and kw["maxiter"] == 512
        return np.zeros_like(rhs), 512

    def cycle(op, rhs, **kw):
        cycles.append(1)
        step = rhs / (n + 1.)
        if failure == "nan":
            return step * np.nan, 1
        if failure == "inaccurate":
            return step * 1.01, 0
        return step, -1 if failure == "breakdown" else 0

    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=lambda v: v + v.sum())
    assert not _stationary(fit, None)
    assert len(cycles) == 1


def test_residual_search_starts_below_initial_norm(monkeypatch):
    """Rounding the trigger back to score units must not cause a zero-step stop."""
    from rabbit_jax.saturated_projection import _residual_distance_ok

    def solve(op, rhs, **kw):
        assert kw["atol"] < np.linalg.norm(rhs)
        return rhs.copy(), 0

    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    score = np.array([1., 0.])
    floor = np.finfo(float).eps**(2./3.)
    for length in (floor/np.sqrt(.37), 1.01*floor/np.sqrt(.37)):
        residual = np.array([0., length])
        assert _residual_distance_ok(np.eye(2), score, score-residual, residual, .5, 128, .5/.37)


@pytest.mark.parametrize("n,spread,width", [(1025, True, 0), (16384, False, 127),
                                            (26000, False, 0)])
def test_matrix_free_cycle_scale_and_memory(monkeypatch, n, spread, width):
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _retry_scaled_cg

    s = np.geomspace(1.e-6, 1.e6, n) if spread else np.ones(n)
    H = LinearOperator((n, n), matvec=lambda v: s*(s*v + (s @ v)), dtype=float)
    cycles = []
    starts = []

    def cycle(op, rhs, **kw):
        cycles.append(kw["restart"])
        assert (kw["restart"]+1)*rhs.nbytes <= 16 << 20
        return rhs, 1

    def solve(op, rhs, **kw):
        starts.append(kw["maxiter"])
        return rhs, kw["maxiter"]

    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    _retry_scaled_cg(H, s, s, converged=False)
    assert cycles == ([width] if width else [])
    assert starts == [1024 - (width + 2 if width else 0)]


def test_matrix_free_cycle_respects_scaled_residual(monkeypatch):
    """A small raw residual can become large after diagonal scaling."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _retry_scaled_cg

    n = 1025
    s = np.geomspace(1.e-6, 1., n)
    H = LinearOperator((n, n), matvec=lambda v: s*(s*v + (s @ v)), dtype=float)
    g = np.zeros(n)
    g[-1] = 1.
    r = np.zeros(n)
    r[0] = 1.e-7
    targets = []

    def cycle(op, rhs, **kw):
        targets.append(kw["atol"])
        return rhs, -1

    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    _, status, scale = _retry_scaled_cg(H, r, g, converged=True, spare=300)
    assert status == -1
    expected = 1.e-6 * np.linalg.norm(scale*g)/scale.max()
    assert expected < .02 * np.linalg.norm(r)
    assert targets == pytest.approx([expected], abs=0.)


def test_weak_search_threshold_and_curvature(monkeypatch):
    """Weight the residual by the distance and recheck the direction."""
    from rabbit_jax.saturated_projection import _residual_distance_ok

    calls = []

    def solve(op, rhs, **kwargs):
        calls.append(kwargs["atol"])
        return np.array([0., 1.]), 0

    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    floor = np.finfo(float).eps**(2./3.)
    score = np.array([1., 0.])
    residual = np.array([0., 4.*floor])
    step = score - residual
    # Both calls have the same score and step. With weights 1/8
    # and 1/2 only the second should trigger the residual search.
    assert _residual_distance_ok(np.eye(2), score, step, residual, .5, 64, 32.)
    assert not calls
    assert _residual_distance_ok(np.eye(2), score, step, residual, .5, 64, 2.)
    assert calls == [2.*floor]
    for curvature in (-1., 0., np.inf):
        assert not _residual_distance_ok(np.diag([1., curvature]), score, step,
                                         residual, .5, 64, 2.)


@pytest.mark.parametrize("converged", [False, True])
def test_diagonal_correction_skips_orthogonal_cycle(monkeypatch, converged):
    """A retry on independent parameters stays on preconditioned CG."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _retry_scaled_cg

    n = 1025
    diagonal = np.linspace(.5, 2., n)
    H = LinearOperator((n, n), matvec=lambda v: diagonal*v, dtype=float)
    rhs = np.ones(n)
    monkeypatch.setattr("scipy.sparse.linalg.gmres",
                        lambda *a, **k: pytest.fail("cycle on a diagonal Hessian"))
    step, status, _ = _retry_scaled_cg(H, rhs, rhs, converged=converged, spare=320)
    assert status == 0
    np.testing.assert_allclose(step, rhs/diagonal, rtol=1.e-12)


@pytest.mark.parametrize("modes,weak", [(0, 2.e-11), (64, 1.e-9), (80, 2.e-10)])
@pytest.mark.parametrize("extra", [.4e-6, .6e-6])
def test_residual_repeated_spectrum(modes, weak, extra):
    """The unresolved component contributes the known remaining decrease."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    n = 1025
    curvature = np.ones(n)
    step = np.zeros(n)
    step[0] = 1.9e-5
    curvature[0] = 1./step[0]
    residual = np.zeros(n)
    residual[1] = weak
    curvature[1] = weak**2/(2.*extra)
    residual[2] = 2.e-7
    if modes:
        curvature[3:3+modes] = np.geomspace(2., 1.e8, modes)
        residual[3:3+modes] = 1.e-8
    gradient = curvature*step + residual
    edm = .5*(step @ gradient)
    exact = .5*(gradient @ (gradient/curvature))
    assert exact == pytest.approx(edm+extra, abs=3.e-14)
    history = []

    def product(direction):
        history.append(1)
        return curvature*direction

    operator = LinearOperator((n, n), matvec=product, dtype=float)
    assert _residual_distance_ok(operator, gradient, step, residual, edm, 600, 1.e-5) == (exact < 1.e-5)
    assert len(history) <= 600-44


@pytest.mark.parametrize("n,left,width", [(1025, 126, 0), (1025, 127, 80),
                                         (1025, 1500, 256), (16384, 600, 127),
                                         (26000, 600, 0)])
def test_residual_orthogonal_budget(n, left, width, monkeypatch):
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    calls = []
    r = np.zeros(n)
    r[0] = 1.e-8
    step = np.zeros(n)
    step[1] = .004

    def cycle(op, rhs, **kw):
        calls.append(kw["restart"])
        assert kw["maxiter"] == 1 and kw["rtol"] == 0.
        assert kw["atol"] <= 1.e-6*np.linalg.norm(rhs)
        assert (kw["restart"]+1)*rhs.nbytes <= 16 << 20
        assert kw["restart"]+2+1+44 <= left
        return rhs.copy(), 1

    def solve(op, rhs, **kw):
        calls.append(0)
        assert kw["maxiter"] == min(1024, left - 45)
        return rhs.copy(), 0

    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    product = LinearOperator((n, n), matvec=lambda v: v.copy(), dtype=float)
    assert _residual_distance_ok(product, step+r, step, r, 8.e-6, left, 1.e-5)
    assert calls == [width]


@pytest.mark.parametrize("left,cycles,ok", [(385, [256], True), (386, [256, 80], False)])
def test_residual_second_cycle_uses_line_minimum(monkeypatch, left, cycles, ok):
    """Each partial direction alone adds 1.5e-6 to a decrease of 8e-6."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    n = 1025
    step, residual = np.zeros(n), np.zeros(n)
    step[0] = .004
    residual[1:3] = 3.e-10
    diagonal = np.ones(n)
    diagonal[1:3] = 3.e-14
    calls = []
    products = []

    def mv(v):
        products.append(1)
        return diagonal*v

    def cycle(op, rhs, **kw):
        calls.append(kw["restart"])
        assert kw["maxiter"] == 1
        for _ in range(kw["restart"] + 2):
            op @ rhs
        expected = residual.copy()
        if len(calls) == 2:
            expected[1] = 0.
        np.testing.assert_allclose(rhs, expected, atol=1.e-24)
        d = np.zeros(n)
        d[len(calls)] = -7.
        return d, 1

    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    operator = LinearOperator((n, n), matvec=mv, dtype=float)
    assert _residual_distance_ok(operator, step+residual, step, residual, 8.e-6, left, 1.e-5) == ok
    assert calls == cycles and len(products) == sum(width+3 for width in cycles)
    assert len(products) + 44 <= left
    np.testing.assert_array_equal(residual[1:3], [3.e-10, 3.e-10])


@pytest.mark.parametrize("case", ["scaled", "scaled_stop", "continue", "slow",
                                  "no_gain", "weak", "stopped"])
def test_cycle_correction_uses_true_residual(monkeypatch, case):
    """Compare the correction with the exact inverse of a rank-one update."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _retry_scaled_cg, _scaled_residual_ok

    n = 1025
    s = np.ones(n)
    s[0] = 1.e-5
    H = LinearOperator((n, n), matvec=lambda v: s*(s*v + s@v), dtype=float)

    def inverse(b):
        y = b/s
        return (y - y.sum()/(n+1))/s

    g = np.zeros(n)
    g[-1] = 1.
    r = 1.e-4*g
    weak = case == "weak"
    if weak:
        r[-1], r[0] = 0., 1.e-7
    error = 2.e-7*g
    if case.startswith("scaled"):
        # A small original residual can hide a weak component.
        error[-1], error[0] = 0., 1.e-9
    if case == "slow":
        r[-1] = 2.e-6
    if case == "no_gain":
        r[-1], error[-1] = 1.e-6, 8.e-7
    if weak:
        error[-1] = 1.e-9
    initial = r.copy()
    rhs_seen = []

    def cycle(operator, rhs, **kw):
        np.testing.assert_array_equal(rhs, initial)
        return inverse(rhs-error), int(case != "scaled")

    def solve(operator, rhs, **kw):
        rhs_seen.append(rhs)
        assert kw.get("x0") is None
        assert kw["atol"] == pytest.approx(1.e-7*np.linalg.norm(initial if weak else g), abs=0.)
        if case == "stopped":
            return inverse(rhs), kw["maxiter"]
        return inverse(rhs), 0

    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    monkeypatch.setattr("scipy.sparse.linalg.cg", solve)
    delta, status, scale = _retry_scaled_cg(H, r, g, converged=weak, spare=400)
    assert _scaled_residual_ok(scale, g, error) == (not case.startswith("scaled"))
    assert len(rhs_seen) == 1
    expected = error if case in ("continue", "stopped") else initial
    np.testing.assert_allclose(rhs_seen[0], expected, atol=1.e-14)
    np.testing.assert_array_equal(r, initial)
    assert status == (766 if case == "stopped" else 0)
    np.testing.assert_allclose(H @ delta, initial, atol=1.e-14)


@pytest.mark.parametrize("extra", [1.9e-6, 2.1e-6])
def test_mixed_residual_directions(extra):
    """Four weak orthogonal components sit under twelve much larger ones."""
    from scipy.linalg import hadamard
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    # The exact rotation uses only binary fractions. Evaluate the gain
    # in this basis without forming a cancellation-prone dense matrix.
    n = 1025
    rotation = hadamard(16)*.25
    curvature = np.r_[np.geomspace(1.e-9, 1.e-4, 4), np.geomspace(.1, 1.e12, 12)]
    components = np.random.default_rng(4).normal(size=16)
    components[:4] *= np.sqrt(curvature[:4])
    components[4:] *= 1.e-5
    components *= np.sqrt(2.*extra/(components @ (components/curvature)))
    step = np.zeros(n)
    step[-1] = .004
    residual = np.zeros(n)
    residual[:16] = rotation.T @ components
    score = step + residual
    projected = rotation @ score[:16]
    exact = 8.e-6 + .5*(projected @ (projected/curvature))
    assert exact == pytest.approx(8.e-6+extra, abs=1.e-15)
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        out = v.copy()
        out[:16] = rotation.T @ (curvature*(rotation @ v[:16]))
        return out

    op = LinearOperator((n, n), matvec=product, dtype=float)
    before = residual.copy()
    assert _residual_distance_ok(op, score, step, residual, 8.e-6, 1500, 1.e-5) == (exact < 1.e-5)
    np.testing.assert_array_equal(residual, before)
    assert calls <= 1025


@pytest.mark.parametrize("left,ok", [(165, True), (166, False)])
def test_short_residual_cycles_share_products(monkeypatch, left, ok):
    """Only the fourth independent direction puts the gain over the limit."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    n = 1025
    step, residual = np.zeros(n), np.zeros(n)
    step[0] = .004
    residual[1:5] = 3.e-10
    diagonal = np.ones(n)
    diagonal[1:5] = (3.e-10)**2/(2.*.51e-6)
    cycles = []
    products = []

    def product(v):
        products.append(1)
        return diagonal*v

    def cycle(op, rhs, **kw):
        cycles.append(kw["restart"])
        k = len(cycles)
        assert k <= 4
        np.testing.assert_allclose(rhs[1:k], 0., atol=1.e-22)
        for _ in range(12):
            op @ rhs
        # Reintroduce directions from all previous line minima.
        direction = np.zeros(n)
        direction[1:k] = 10.
        direction[k] = -1.
        return direction, 1

    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    op = LinearOperator((n, n), matvec=product, dtype=float)
    assert _residual_distance_ok(op, step+residual, step, residual, 8.e-6, left, 1.e-5) == ok
    assert len(cycles) == (3 if ok else 4)
    assert 13*len(cycles) == len(products) <= left-44


@pytest.mark.parametrize("n,left,expected", [
    (1025, 727, [256, 256, 162]),
    (1025, 728, [256, 256, 80, 80]),
    (16384, 1500, list(range(127, 103, -2))),
])
def test_residual_cycle_storage_and_work(monkeypatch, n, left, expected):
    """Retained vectors share the basis budget. Count short and full cycles."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    widths = []
    products = 0
    residual = np.zeros(n)
    residual[1:15] = 1.e-9
    step = np.zeros(n)
    step[0] = .004

    def cycle(op, rhs, **kw):
        k = len(widths)
        width = kw["restart"]
        widths.append(width)
        assert (width + 1 + 2*k)*rhs.nbytes <= 16 << 20
        for _ in range(width+2 if n == 1025 else 1):
            op @ rhs
        d = np.zeros(n)
        d[k+1] = 1.
        return d, 1

    def product(v):
        nonlocal products
        products += 1
        return v.copy()

    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    op = LinearOperator((n, n), matvec=product, dtype=float)
    assert _residual_distance_ok(op, step+residual, step, residual, 8.e-6, left, 1.e-5)
    assert widths == expected
    assert products == (left-44 if n == 1025 else 24)


def test_residual_cycle_counts_every_product(monkeypatch):
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    def cycle(op, rhs, **kw):
        for _ in range(83):
            op @ rhs
        pytest.fail("unused curvature products borrowed by residual cycle")

    n = 1025
    residual = np.full(n, 1.e-9)
    step = np.zeros(n)
    op = LinearOperator((n, n), matvec=lambda v: v.copy(), dtype=float)
    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    with pytest.raises(np.linalg.LinAlgError, match="product limit"):
        _residual_distance_ok(op, residual, step, residual, 8.e-6, 127, 1.e-5)


@pytest.mark.parametrize("rank,spread,inactive", [
    (3, 0, False), (10, 4, False), (60, 0, False), (60, 4, False),
    (10, 4, True), (60, 0, True), (60, 4, True),
])
@pytest.mark.parametrize("exceptional", [-1.e-5, 0., 1.])
def test_saddle_in_different_prior_units(rank, spread, exceptional, inactive):
    """A diagonal change of coordinates leaves the inertia unchanged."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    rng = np.random.default_rng(17)
    q = np.linalg.qr(rng.normal(size=(n-1, rank+1)), mode="reduced")[0]
    d = 10.**rng.uniform(-spread, spread, n-1)
    if inactive:
        # Keep the specified spectrum on the remaining coordinates.
        d[0] = 0.
        q[0] = 0.
        q[1:] = np.linalg.qr(q[1:], mode="reduced")[0]
    update = np.r_[np.geomspace(10., 1.e8, rank), exceptional - 1.]
    score = np.zeros(n)
    score[-1] = .001
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        z = d*v[:-1]
        out = v.copy()
        out[:-1] = d*(z + q @ (update * (q.T @ z)))
        return out

    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=product)
    assert _stationary(fit, None) == (exceptional >= 0.)
    assert calls <= 2 + 253


@pytest.mark.parametrize("cancel", [False, True])
def test_weak_ritz_recheck(cancel):
    """Resolve a small negative mode only if its independent sum is reliable."""
    from rabbit_jax.saturated_projection import _negative_ritz

    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        # Eigenvalues 1 and -1e-10. In the third product a spurious
        # large orthogonal term leaves almost complete cancellation.
        y = v - .5*(1.+1.e-10)*v.sum()
        if cancel and calls == 3:
            y += np.array([v[1], -v[0]])
        return y

    found, used, _ = _negative_ritz(product, np.random.default_rng(7), 2, 1., 2)
    assert calls == 3 and used == 2
    assert found == (not cancel)


@pytest.mark.parametrize("n,left,weak,used,free,expected", [
    (1025, 252, True, 32, 0, 0), (8192, 253, True, 32, 0, 64),
    (8193, 253, True, 32, 0, 0), (1025, 253, False, 32, 0, 0),
    (1025, 253, True, 31, 0, 0), (1025, 253, True, 32, 3, 64),
    (1025, 255, True, 32, 3, 66), (1025, 261, True, 32, 3, 67),
    (8192, 300, True, 32, 12, 72), (1025, 300, True, 32, 0, 64),
])
def test_prior_search_limits(monkeypatch, n, left, weak, used, free, expected):
    from rabbit_jax import saturated_projection as sp

    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        return v

    def search(f, rng, size, scale, steps, confirm=None):
        for _ in range(steps+1):
            f(np.ones(size))
        return steps >= 64, used if steps == 32 else steps, weak

    def probe(f, size, scale):
        for _ in range(2*72):
            f(scale)
        return np.ones(size), free

    monkeypatch.setattr(sp, "_negative_ritz", search)
    monkeypatch.setattr(sp, "_prior_scale", probe)
    assert sp._negative_curvature(product, n, None, left) == bool(expected)
    assert calls == (44 + 144 + expected + 1 if expected else 44)
    assert calls <= left


@pytest.mark.parametrize("rank,calls", [(0, 24), (5, 48), (30, 96), (60, 144), (100, 72)])
@pytest.mark.parametrize("inactive", [False, True])
def test_cross_block_prior_scale(rank, calls, inactive):
    from rabbit_jax.saturated_projection import _prior_scale

    n = 1025
    rng = np.random.default_rng(9)
    u = rng.normal(size=(n, rank))/np.sqrt(n)
    d = 10.**rng.uniform(-2., 2., n)
    samples = 0
    if inactive:
        d[0] = 0.

    def product(v):
        nonlocal samples
        samples += 1
        z = d*v
        return d*(z + u @ (u.T @ z))

    initial = np.ones(n)
    initial[0] = .75
    original = initial.copy()
    result = _prior_scale(product, n, initial)
    assert samples == calls
    np.testing.assert_array_equal(initial, original)
    if rank in (0, 100):
        assert result is None
    else:
        scale, count = result
        assert count == 0
        if inactive:
            assert scale[0] == initial[0]
        np.testing.assert_allclose((scale*d)[d != 0.], 1., rtol=1.e-9)


@pytest.mark.parametrize("noise,leak,ok", [
    (1.e-14, 0., True), (1.e-14, 1.e-14, True),
    (1.e-11, 1.e-14, False), (1.e-14, 1.e-10, False),
    (1.e-14, 1.e-11, True), (1.e-11, 0., False)])
def test_projected_null_direction_needs_both_checks(monkeypatch, noise, leak, ok):
    """A projected direction can have only a trace of a measured component."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    n = 1025
    step, residual = np.zeros(n), np.zeros(n)
    step[0] = .004
    residual[1:4] = [1.e-8, noise, 1.e-9]
    calls = []

    def product(x, label="strict"):
        calls.append(label)
        y = x.copy()
        y[2] = 0.
        y[3] *= 1.e-6
        return y

    def direction(operator, rhs, **kwargs):
        d = np.zeros_like(step)
        if rhs[1]:
            d[1] = 1.
            return d, 1
        # The first component below is removed by projection.
        d[1:4] = [1., 1., leak]
        return d, 0

    monkeypatch.setattr("scipy.sparse.linalg.gmres", direction)
    op = LinearOperator((n, n), matvec=product, dtype=float)
    before = residual.copy()
    assert _residual_distance_ok(
        op, step+residual, step, residual, 8.e-6, 1400, 1.e-5,
        projected_product=lambda v: product(v, "projected")) == ok
    assert calls == ["strict", "projected"]
    np.testing.assert_array_equal(residual, before)


@pytest.mark.parametrize("edm,noise,ok", [
    (1.e-9, 1.e-12, True), (1.e-9, 1.e-7, False), (1.01e-5, 0., False)])
def test_indistinguishable_free_rates(edm, noise, ok):
    """Identical effects for the first two free parameters give an exact null mode."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    bins = np.arange(n)
    rows = np.arange(1, 31)[:, None]
    scale = np.sqrt(np.geomspace(1., 1.e4, 30))[:, None]
    effects = scale*np.cos(rows*(bins+.5)*np.pi/n)
    effects[:, :2] = scale
    prior = np.ones(n)
    prior[:2] = 0.
    null = np.zeros(n)
    null[:2] = np.array([1., -1.])/np.sqrt(2.)
    z = np.cos(1.7*bins)
    z[::2] *= .1
    z -= null*(null @ z)
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        return effects.T @ (effects @ v) + prior*v

    score = product(z)
    score *= np.sqrt(edm/(.5*z @ score))
    score -= null*(null @ score)
    score += noise*np.linalg.norm(score)*null
    calls = 0
    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=product)
    assert _stationary(fit, None) == ok
    assert calls <= 1586


@pytest.mark.parametrize("model", ["normalization", "quadratic", "outside"])
def test_flat_curve_weak_curvature(model):
    """A free rate times free group scales has a curved set of equivalent points."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n, y, score = 1025, 1.e7, 1.e-4
    group = np.arange(8) % 2
    k = .003 * np.cos(np.outer(np.arange(1, 9), np.arange(n) + .5) * (np.pi / n))
    design = np.column_stack((np.ones(8), np.eye(2)[group], k))
    gradient = score * design.sum(axis=0)
    diagonal = np.r_[-8*score, -4*score, -4*score, np.ones(n)]
    start = np.r_[np.ones(3), np.zeros(n), 17.]
    trials = []

    def image(v):
        return y * (design.T @ (design @ v)) + diagonal * v

    def loss(x):
        assert x[-1] == start[-1]
        trials.append(x)
        if model == "outside":
            return np.inf
        if model == "quadratic":
            d = (x - start)[:-1]
            return d @ (gradient + .5 * image(d))
        theta = x[3:-1]
        t = np.log(x[0] * x[1:3][group]) + k @ theta
        return y * (np.expm1(t) - t).sum() + score * t.sum() + .5 * (theta @ theta)

    # Identical score and Hessian. Only the quadratic has a downhill
    # direction at a scale comparable with the distance tolerance.
    fit = SimpleNamespace(
        x=start.copy(), npar=len(start), minimizer_result=SimpleNamespace(fun=0.),
        frozen_mask=np.arange(len(start)) == len(start)-1,
        loss_val_grad=lambda: (0., np.r_[gradient, 0.]),
        loss_hessp=lambda v: np.r_[image(v[:-1]), 0.], loss_val=loss,
    )
    assert bool(_stationary(fit, None)) == (model != "quadratic")
    np.testing.assert_array_equal(fit.x, start)
    assert 1 <= len(trials) <= 6
    if model != "quadratic":
        np.testing.assert_allclose(trials[0]-start, start-trials[1], atol=3.e-16)


def test_exact_flat_ritz_roundoff(monkeypatch):
    """A few ulps in the projected zero eigenvalue should never trigger a probe."""
    from rabbit_jax.saturated_projection import _negative_ritz

    diagonal = np.array([1., 0.])
    eigh = np.linalg.eigh
    calls = 0

    def rounded(block):
        eig, vectors = eigh(block)
        assert abs(eig[0]) < 8. * np.finfo(float).eps
        eig[0] = -4. * np.finfo(float).eps
        return eig, vectors

    def product(v):
        nonlocal calls
        calls += 1
        return diagonal * v

    monkeypatch.setattr(np.linalg, "eigh", rounded)
    found, used, _ = _negative_ritz(product, np.random.default_rng(7), 2, 1., 2)
    assert not found and used == calls == 2


@pytest.mark.parametrize("ratio,drop,accepted", [
    (1.e-4, 0., False), (1.e-10, 4.9e-6, True), (1.e-10, 5.1e-6, False),
])
def test_weak_loss_threshold(ratio, drop, accepted):
    """Strong negative directions still fail even if the loss probe would not."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    together = np.r_[1., 1., np.zeros(n-2)]

    def image(v):
        return v - .5 * (1. + ratio) * (v[0] + v[1]) * together

    trials = []

    def loss(x):
        trials.append(x.copy())
        return np.nan if x[0] > 0. else 10. - drop

    fit = SimpleNamespace(
        x=np.zeros(n), npar=n, frozen_mask=np.zeros(n, dtype=bool),
        minimizer_result=SimpleNamespace(fun=-1.), loss_val_grad=lambda: (10., np.zeros(n)),
        loss_hessp=image, loss_val=loss,
    )
    assert bool(_stationary(fit, None)) == accepted
    if ratio > 1.e-8:
        assert not trials
    else:
        assert any(x[0] < 0. for x in trials)
        for x in trials:
            np.testing.assert_allclose(x @ image(x), -2.e-5, rtol=1.e-5)


@pytest.mark.parametrize("free,spread,rank,power", [(1, 2, 10, 8), (3, 4, 10, 8), (3, 0, 60, 6)])
def test_measured_coordinates_without_priors(free, spread, rank, power):
    """A zero diagonal prior can give a large response to a model probe."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _prior_scale, _stationary

    n = 1025
    rng = np.random.default_rng(17)
    basis = np.linalg.qr(rng.normal(size=(n-1, rank+1)), mode="reduced")[0]
    units = 10.**rng.uniform(-spread, spread, n-1)
    prior = np.ones(n-1)
    prior[:free] = 0.
    score = np.zeros(n)
    score[-1] = .001
    strengths = np.r_[np.geomspace(10., 10.**power, rank), 0.]
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        u = units*v[:-1]
        out = v.copy()
        out[:-1] = units*(prior*u + basis @ (strengths*(basis.T @ u)))
        return out

    initial = np.r_[1./units, 1.]
    scale, count = _prior_scale(product, n, initial)
    assert count == free
    assert calls == (48 if rank == 10 else 144)
    np.testing.assert_array_equal(scale[:free], initial[:free])
    np.testing.assert_allclose(scale[free:], initial[free:], rtol=1.e-6)

    def objective(v):
        u = units*v[:-1]
        coeff = basis.T @ u
        return 1. + score @ v + .5*(v[-1]**2 + u @ (prior*u) + coeff @ (strengths*coeff))

    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          x=np.zeros(n), loss_val=objective,
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=product)
    calls = 0
    assert _stationary(fit, None)
    assert calls <= 255 + free
    # The last column sees no positive update and prior curvature
    # at most one. Subtracting two makes this direction negative.
    strengths[-1] = -2.
    witness = np.r_[basis[:, -1]/units, 0.]
    assert witness @ product(witness) < -.99
    calls = 0
    assert not _stationary(fit, None)
    assert calls <= 255 + free

    # Put the exceptional mode entirely in the coordinates with
    # priors. It is orthogonal to all measured positive updates.
    basis[:free, -1] = 0.
    basis[free:, -1] = np.linalg.qr(basis[free:], mode="reduced")[0][:, -1]
    for curvature in (0., -1.e-5):
        strengths[-1] = curvature - 1.
        calls = 0
        assert _stationary(fit, None) == (curvature == 0.)
        assert calls <= 255 + free


def test_null_first_direction_still_requires_curvature(monkeypatch):
    """Neither the first line check nor a solver product can use the projected exception."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    n = 1025
    residual = np.zeros(n)
    residual[1:3] = [1.e-8, 1.e-14]
    step = np.zeros(n)
    step[0] = .004
    null = np.zeros(n)
    null[2] = 1.

    def direction(operator, rhs, **kwargs):
        return null.copy(), 0

    def forbidden(v):
        pytest.fail("projected product used for the first direction")

    monkeypatch.setattr("scipy.sparse.linalg.gmres", direction)
    op = LinearOperator((n, n), matvec=lambda v: v - null*(null @ v), dtype=float)
    assert not _residual_distance_ok(op, step+residual, step, residual, 8.e-6,
                                     1400, 1.e-5, projected_product=forbidden)


@pytest.mark.parametrize("with_loss", [False, True])
def test_weak_mode_with_internal_frozen_parameter(with_loss):
    """Probe a weak direction across a frozen coordinate, or reject without a loss."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1026
    start = np.zeros(n)
    start[1] = 17.
    together = np.r_[1., 0., 1., np.zeros(n-3)]
    trials = []

    def product(v):
        assert v[1] == 0.
        return v - .5*(1. + 1.e-10)*(v[0]+v[2])*together

    def loss(x):
        assert x[1] == 17.
        d = x - start
        assert abs(d[0]) > 1.
        np.testing.assert_allclose(d[0], d[2], rtol=1.e-6)
        np.testing.assert_allclose(d @ product(d), -2.e-5, rtol=1.e-5)
        trials.append(d)
        return 1.

    fit = SimpleNamespace(
        npar=n, frozen_mask=np.arange(n) == 1, x=start.copy(),
        minimizer_result=SimpleNamespace(fun=1.), loss_val_grad=lambda: (1., np.zeros(n)),
        loss_hessp=product,
    )
    if with_loss:
        fit.loss_val = loss
    assert bool(_stationary(fit, None)) == with_loss
    np.testing.assert_array_equal(fit.x, start)
    if with_loss:
        assert len(trials) >= 2
        np.testing.assert_array_equal(trials[0], -trials[1])


@pytest.mark.parametrize("left,rank", [(1250, 30), (1126, 60)])
@pytest.mark.parametrize("curvature", [-1.e-5, 0., 1.])
@pytest.mark.parametrize("with_loss", [False, True])
def test_saddle_during_long_residual_search(monkeypatch, left, rank, curvature, with_loss):
    """A long residual solve must leave room to test unequal prior units."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    rng = np.random.default_rng(17)
    q = np.linalg.qr(rng.normal(size=(n-8, rank+1)), mode="reduced")[0]
    d = 10.**rng.uniform(-4., 4., n-8)
    update = np.r_[np.geomspace(10., 1.e8, rank), curvature - 1.]
    calls, widths = 0, []
    score = np.zeros(n)
    score[-8:] = .001

    def product(v):
        nonlocal calls
        calls += 1
        z = d*v[:-8]
        result = v.copy()
        result[:-8] = d*(z + q @ (update * (q.T @ z)))
        return result

    def primary(op, rhs, **kwargs):
        # The primary check also charges its own residual product.
        for _ in range(1586-left-1):
            op @ rhs
        return (1.-8.e-8)*rhs, 0

    def cycle(op, rhs, **kwargs):
        # Partial solves successively resolve independent unit modes.
        for _ in range(kwargs["restart"]+2):
            op @ rhs
        delta = np.zeros_like(rhs)
        j = -1-len(widths)
        delta[j] = rhs[j]
        widths.append(kwargs["restart"])
        return delta, 1

    monkeypatch.setattr("scipy.sparse.linalg.cg", primary)
    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=product)
    losses = []

    def loss(x):
        z = d*x[:-8]
        weights = q.T @ z
        quadratic = z @ z + weights @ (update*weights) + x[-8:] @ x[-8:]
        losses.append(1. + score @ x + .5*quadratic)
        return losses[-1]

    if with_loss:
        fit.x = np.zeros(n)
        fit.loss_val = loss
    assert _stationary(fit, None) == (curvature >= 0.)
    if with_loss:
        assert len(losses) <= 6 and np.all(fit.x == 0.)
        if curvature < 0.:
            assert losses and min(losses) <= 1. - 5.e-6
    if curvature >= 0.:
        assert widths[:2] == [256, 256]
    assert calls <= 1803


@pytest.mark.parametrize("n,left,allowance", [
    (1025, 43, 43), (1025, 44, 261), (8192, 45, 261),
    (8193, 45, 45), (1025, 260, 261), (1025, 300, 300),
])
def test_late_prior_screen_budget(monkeypatch, n, left, allowance):
    """Only the curvature check can use extra products, after the distance check."""
    from types import SimpleNamespace
    import rabbit_jax.saturated_projection as projection

    score = np.zeros(n)
    score[-1] = .001
    history = []
    calls = 0

    def product(x):
        nonlocal calls
        calls += 1
        return x

    def first(op, rhs, **kw):
        for _ in range(512):
            op @ rhs
        return .9*rhs, 512

    def correction(op, residual, gradient, *, converged, spare):
        assert not converged
        for _ in range(1586-left-514):
            op @ residual
        return residual, 0, np.ones(n)

    def distance(op, gradient, step, residual, edm, remaining, threshold, **kw):
        history.append("distance")
        assert remaining == left == 1586-calls
        return True

    def screen(multiply, size, scale, remaining, confirm):
        history.append("curvature")
        assert size == n and remaining == allowance
        for _ in range(remaining):
            multiply(score)
        return False

    monkeypatch.setattr("scipy.sparse.linalg.cg", first)
    monkeypatch.setattr(projection, "_retry_scaled_cg", correction)
    monkeypatch.setattr(projection, "_negative_curvature", screen)
    monkeypatch.setattr(projection, "_residual_distance_ok", distance)
    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=product)
    assert projection._stationary(fit, None)
    assert history == ["distance", "curvature"]
    assert calls == 1586-left+allowance <= 1803


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("gain,spare,fault,ok", [
    (1.95e-6, True, "", True), (2.5e-6, True, "", False),
    (2.5e-6, False, "", True), (1.95e-6, True, "nonfinite", False),
    (1.95e-6, True, "negative", False), (1.95e-6, True, "zero", False),
])
def test_last_residual_pair(monkeypatch, sign, gain, spare, fault, ok):
    """One normal component can hide a significant two-rate contrast."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    n = 1025
    pair, normal, step = np.zeros((3, n))
    pair[[17, 811]] = [1., sign]
    normal[[17, 811]] = [1., -sign]
    step[0] = .004
    weak = 2.**-30
    residual = np.sqrt(weak*gain)*pair
    original = residual.copy()
    counted = []

    def product(v):
        counted.append("regular")
        return v + (.5*(weak-1.)*(pair @ v))*pair

    def check(v):
        counted.append("pair")
        np.testing.assert_array_equal(v, pair)
        if fault == "nonfinite":
            return np.full(n, np.nan)
        if fault == "negative":
            return -v
        if fault == "zero":
            return np.zeros(n)
        return weak*v

    def cycle(op, rhs, **kw):
        assert kw["restart"] == 81
        for _ in range(83-int(spare)):
            op @ rhs
        # Normal leakage contributes four times the true pair curvature.
        # This line earns gain/5. The exact pair then earns 16*gain/25.
        return pair + 2.**-14 * normal, 1

    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    op = LinearOperator((n, n), matvec=product, dtype=float)
    assert _residual_distance_ok(op, step+residual, step, residual, 8.e-6, 128,
                                 1.e-5, projected_product=check) == ok
    assert counted == ["regular"]*(84-int(spare)) + ["pair"]*int(spare)
    np.testing.assert_array_equal(original, residual)


@pytest.mark.parametrize("left,third", [(827, .5), (828, 1.)])
@pytest.mark.parametrize("hidden,expected", [
    (1.95e-6, True), (2.05e-6, False),
])
def test_several_weak_residual_directions(monkeypatch, left, third, hidden, expected):
    """Six orthogonal contrasts put the distance just below or above 1.e-5."""
    from types import SimpleNamespace
    import rabbit_jax.saturated_projection as projection

    n = 1025
    step = np.zeros(n)
    step[0] = .004
    contrasts = np.zeros((6, n))
    for i, contrast in enumerate(contrasts):
        contrast[1+3*i:4+3*i] = [1., -1., third]
    weak = 2.**-40
    residual = contrasts.sum(axis=0)*np.sqrt(2.*weak*hidden / (6.*(2. + third**2)))
    residual[-1] = 1.e-10
    gradient = step + residual
    original = gradient.copy()
    assert np.linalg.norm(residual) < 1.e-6*np.linalg.norm(step)
    widths = []
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        image = v.copy()
        image[1:19] *= weak
        return image

    def primary(op, rhs, **kw):
        for _ in range(512):
            op @ rhs
        return step, 512

    def retry(op, rhs, g, **kw):
        for _ in range(1586-left-514):
            op @ rhs
        return np.zeros_like(g), 0, np.ones(n)

    def partial(op, rhs, **kw):
        i = len(widths)
        widths.append(kw["restart"])
        for _ in range(kw["restart"] + 2):
            op @ rhs
        return contrasts[i], 1

    def screen(multiply, size, scale, remaining, confirm):
        assert remaining == 261
        for _ in range(remaining):
            multiply(step)
        return False

    monkeypatch.setattr("scipy.sparse.linalg.cg", primary)
    monkeypatch.setattr(projection, "_retry_scaled_cg", retry)
    monkeypatch.setattr("scipy.sparse.linalg.gmres", partial)
    monkeypatch.setattr(projection, "_negative_curvature", screen)
    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., gradient), loss_hessp=product)
    assert projection._stationary(fit, None) == expected
    # With one spare product (827), all three entries are at least
    # half the peak. The two-rate check must stay off.
    middle = 129 if left == 827 else 130
    assert widths == [256, 256, middle, middle, 256, 256]
    assert calls == 2321 - int(left == 827) - (0 if expected else 261)
    np.testing.assert_array_equal(original, gradient)


@pytest.mark.parametrize("mode", ["extend", "small", "quiet", "short", "storage"])
def test_residual_extension_requires_unresolved_score(monkeypatch, mode):
    """Extend only a material correction with space and a remaining score."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    n = 24300 if mode == "storage" else 1025
    left = 562 if mode == "short" else 727
    step = np.zeros(n)
    step[0] = .004
    weak = 2.**-40
    residual = np.zeros(n)
    # After three partial directions compare 9e-12 and 12e-12
    # against one millionth of the distance threshold.
    gain = {"small": 3.e-12, "short": 6.e-12}.get(mode, 4.e-12)
    residual[1:4] = np.sqrt(2.*gain*weak)
    residual[4] = 5.e-14 if mode == "quiet" else 1.e-10
    widths = []
    grants = []

    def product(v):
        image = v.copy()
        image[1:4] *= weak
        return image

    def cycle(op, rhs, **kw):
        widths.append(kw["restart"])
        for _ in range(1 if mode == "storage" else kw["restart"] + 2):
            op @ rhs
        d = np.zeros(n)
        d[len(widths)] = 1.
        return d, int(len(widths) < 4)

    def extend():
        grants.append(len(widths))
        return 518

    monkeypatch.setattr("scipy.sparse.linalg.gmres", cycle)
    op = LinearOperator((n, n), matvec=product, dtype=float)
    assert _residual_distance_ok(op, step+residual, step, residual, 8.e-6, left, 1.e-5,
                                 extend=extend)
    assert grants == ([3] if mode == "extend" else [])
    if mode == "storage":
        assert widths == [85, 83, 81]
    elif mode == "short":
        assert widths == [256, 256]
    else:
        assert widths == [256, 256, 162] + ([256] if mode == "extend" else [])


@pytest.mark.parametrize("flat_score,expected", [(0., True), (1.e-10, False)])
def test_extended_search_reaches_flat_direction(monkeypatch, flat_score, expected):
    """A partial solve after the extension can find a null direction."""
    from scipy.sparse.linalg import LinearOperator
    from rabbit_jax.saturated_projection import _residual_distance_ok

    step = np.zeros(1025)
    step[0] = .004
    residual = np.zeros_like(step)
    weak = 2.**-40
    residual[1:4] = np.sqrt(8.e-12*weak)
    residual[4:6] = [flat_score, 1.e-10]
    original = residual.copy()
    calls = []

    def product(v):
        y = v.copy()
        y[1:4] *= weak
        y[4] = 0.
        return y

    def strict(v):
        y = product(v)
        assert v @ y > 0.
        return y

    def partial(op, rhs, **kw):
        calls.append(kw["restart"])
        for _ in range(kw["restart"] + 2):
            op @ rhs
        direction = np.zeros_like(rhs)
        direction[len(calls)] = 1.
        return direction, 1

    monkeypatch.setattr("scipy.sparse.linalg.gmres", partial)
    op = LinearOperator((len(step),)*2, matvec=strict, dtype=float)
    ok = _residual_distance_ok(op, step+residual, step, residual, 8.e-6, 727, 1.e-5,
                               projected_product=product, extend=lambda: 518)
    assert ok == expected
    assert calls == [256, 256, 162, 256]
    np.testing.assert_array_equal(residual, original)


@pytest.mark.parametrize("extra,spare,negative,ok", [
    (1.95e-6, 83, False, True), (2.05e-6, 83, False, False),
    (2.05e-6, 82, False, True), (1.95e-6, 83, True, False),
    (1.95e-6, 260, False, True), (2.05e-6, 260, False, False),
])
@pytest.mark.parametrize("duplicate", [False, True])
def test_unused_curvature_products(monkeypatch, extra, spare, negative, ok, duplicate):
    """Only a sixth direction can reveal the last part of the decrease."""
    from types import SimpleNamespace
    import rabbit_jax.saturated_projection as projection

    # H = L D L.T has six independent columns. The last parameter
    # is unused or duplicates the sixth one. The optimum is unchanged.
    n = 1025
    factor = np.eye(7, 6)
    factor[1:6] += np.eye(5, 6)*.25  # keep the two-rate shortcut off
    if duplicate:
        factor[6] = factor[5]
    diagonal = np.exp2(np.arange(6) - 44.)
    step, residual = np.zeros((2, n))
    step[0] = .004
    residual[1:8] = factor @ np.sqrt(2.*extra*diagonal/6.)
    score = step + residual
    original = score.copy()
    assert np.linalg.norm(residual) < 1.e-6 * np.linalg.norm(step)
    widths = []
    screens = []
    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        out = v.copy()
        out[1:8] = factor @ (diagonal * (factor.T @ v[1:8]))
        return out

    def primary(op, rhs, **kw):
        for _ in range(512):
            op @ rhs
        return step, 512

    def retry(op, rhs, gradient, **kw):
        # Leave exactly three partial cycles before the extension.
        for _ in range(1586-727-514):
            op @ rhs
        return np.zeros_like(gradient), 0, np.ones(n)

    def partial(op, rhs, **kw):
        i = len(widths)
        widths.append(kw["restart"])
        # All previous searches see the original operator. Only the
        # last cycle deflates the first five column contributions.
        assert bool(screens) == (i == 5)
        first = 5 if i == 5 else 0
        probe = np.zeros(n)
        probe[1:8] = [1., -1., 4., 1., .5, 2., -1.]
        columns = factor[:, first:]
        expected = columns @ (diagonal[first:] * (columns.T @ probe[1:8]))
        np.testing.assert_array_equal((op @ probe)[1:8], expected)
        # Leave one product after the extension. It must be combined
        # with the unused curvature allowance, even at the 80 cutoff.
        for _ in range(kw["restart"] + 1 - int(i == 4)):
            op @ rhs
        direction = np.zeros(n)
        direction[i+1] = 1.
        return direction, 1

    def screen(multiply, size, scale, remaining, confirm):
        screens.append((len(widths), remaining))
        for _ in range(remaining-spare):
            multiply(step)
        return negative

    monkeypatch.setattr("scipy.sparse.linalg.cg", primary)
    monkeypatch.setattr(projection, "_retry_scaled_cg", retry)
    monkeypatch.setattr("scipy.sparse.linalg.gmres", partial)
    monkeypatch.setattr(projection, "_negative_curvature", screen)
    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=product)
    assert projection._stationary(fit, None) == ok
    assert screens == [(5, 262)]
    last = spare >= 83 and not negative
    assert widths == [256, 256, 162, 256, 256] + ([min(256, spare-3)] if last else [])
    assert calls == 2321 - spare + (min(259, spare) if last else 0)
    np.testing.assert_array_equal(original, score)


@pytest.mark.parametrize("rank,power", [(72, 6), (128, 4)])
@pytest.mark.parametrize("curvature", [-2., -1.e-5, 0., 1.])
def test_many_measured_directions(rank, power, curvature):
    """The score misses the exceptional direction even for a true saddle."""
    from types import SimpleNamespace
    from rabbit_jax.saturated_projection import _stationary

    n = 1025
    rng = np.random.default_rng(623)
    q = np.linalg.qr(rng.normal(size=(n-1, rank+1)), mode="reduced")[0]
    weights = np.r_[np.geomspace(10., 10.**power, rank), curvature-1.]
    score = np.zeros(n)
    score[-1] = .001
    calls = losses = 0

    def product(v):
        nonlocal calls
        calls += 1
        out = v.copy()
        out[:-1] += q @ (weights * (q.T @ v[:-1]))
        return out

    def loss(x):
        nonlocal losses
        losses += 1
        coeff = q.T @ x[:-1]
        return 1. + x @ score + .5*(x @ x + (weights * coeff) @ coeff)

    fit = SimpleNamespace(npar=n, frozen_mask=np.zeros(n, bool), x=np.zeros(n),
                          minimizer_result=SimpleNamespace(fun=1.),
                          loss_val_grad=lambda: (1., score), loss_hessp=product, loss_val=loss)
    witness = np.r_[q[:, -1], 0.]
    np.testing.assert_allclose(loss(witness), 1. + .5*curvature, rtol=0., atol=1.e-10)
    losses = 0
    assert _stationary(fit, None) == (curvature >= 0.)
    assert calls <= 2 + 261  # One CG iteration and one residual product.
    assert losses <= 6
    if curvature == -1.e-5 and power == 6:
        assert losses
    np.testing.assert_array_equal(fit.x, np.zeros(n))


@pytest.mark.parametrize("n,available,probes,width", [
    (1025, 519, 0, 0), (1025, 519, 72, 0), (8193, 520, 0, 0),
    (1025, 520, 0, 144), (8192, 520, 24, 144), (8192, 520, 72, 144),
    (8192, 520, 144, 72), (8192, 1300, 144, 72),
])
def test_long_common_budget(monkeypatch, n, available, probes, width):
    """Protect all 259 products of the final residual cycle, including its check."""
    from rabbit_jax import saturated_projection as sp

    calls = 0
    scale = np.linspace(.25, 1., n)

    # Compute both sign probes for the largest cases.
    initial = scale if n < 8192 else None

    def product(v):
        nonlocal calls
        calls += 1
        return v / scale**2

    def first(f, rng, size, units, steps, confirm):
        for _ in range(steps+1):
            f(scale)
        return False, steps, probes > 0

    def estimate(f, size, units):
        assert probes > 0
        for _ in range(probes):
            f(scale)
        return None

    def extended(f, rng, size, units, steps, confirm):
        assert steps == width and width > 0 and units == .25
        assert size == n and confirm is callback
        for _ in range(steps+1):
            f(scale)
        return True

    def callback(direction, curvature):
        pytest.fail("unexpected confirmation in stub")

    monkeypatch.setattr(sp, "_negative_ritz", first)
    monkeypatch.setattr(sp, "_prior_scale", estimate)
    monkeypatch.setattr(sp, "_long_common_ritz", extended)
    assert sp._negative_curvature(product, n, initial, available, callback) == bool(width)
    assert calls == (44 if initial is None else 42) + probes + (width+1 if width else 0)
    assert calls <= 261 and available - calls >= 259


@pytest.mark.parametrize("mode", ["strong", "weak", "uphill", "roundoff", "nonfinite"])
def test_long_common_confirmation(mode):
    """Repeat the original-coordinate curvature and weak-mode loss checks."""
    from rabbit_jax.saturated_projection import _long_common_ritz

    calls = confirmations = 0
    n = 160
    diagonal = np.linspace(.5, 1., n)
    diagonal[-1] = -1. if mode == "strong" else -1.e-9

    def product(v):
        nonlocal calls
        calls += 1
        result = diagonal * v
        if mode == "nonfinite" and calls == 73:
            result[-1] = np.inf
        if mode == "roundoff" and calls == 97:
            return v
        return result

    def confirm(direction, curvature):
        nonlocal confirmations
        confirmations += 1
        np.testing.assert_allclose(curvature, direction @ (diagonal*direction), rtol=1.e-12)
        return mode == "weak"

    args = (product, np.random.default_rng(3), n, .5, 96, confirm)
    if mode == "nonfinite":
        with np.errstate(invalid="ignore"), pytest.raises(np.linalg.LinAlgError):
            _long_common_ritz(*args)
        assert calls == 73
    else:
        assert bool(_long_common_ritz(*args)) == (mode in ("strong", "weak"))
        assert calls == 97
    assert confirmations == int(mode in ("weak", "uphill"))


@pytest.mark.parametrize("sign", [-1., 1.])
def test_long_common_invariant_subspace(sign):
    """A single Krylov direction can already span the sampled space."""
    from rabbit_jax.saturated_projection import _long_common_ritz

    calls = 0

    def product(v):
        nonlocal calls
        calls += 1
        return sign*v

    assert bool(_long_common_ritz(product, np.random.default_rng(1), 1025, .5, 144, None)) == (sign < 0.)
    assert calls == 1 + int(sign < 0.)
