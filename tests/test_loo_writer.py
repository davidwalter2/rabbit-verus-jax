"""Standalone checks for the Verus-generated delete-one writer and kernels."""
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.tensorwriter import TensorWriter
from rabbit_jax import _verified_kernels as vk
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.io_and_aux import SimpleAxis
from rabbit_jax.loo import bound_deviations, replica_nominals
from rabbit_jax.param_models import Mu


class Axes(tuple):
    @property
    def name(self):
        return tuple(axis.name for axis in self)


class Sample:
    def __init__(self, axes, values, variances=None):
        self.axes = Axes(axes)
        self._values = np.asarray(values, dtype=float)
        self._variances = np.abs(self._values) if variances is None else variances

    def values(self, flow=False):
        return self._values

    def variances(self, flow=False):
        return self._variances


@pytest.mark.parametrize("kind", ["normal", "log_normal"])
@pytest.mark.parametrize("sparse", [False, True])
def test_write_read_split(tmp_path, sparse, kind):
    x = SimpleAxis(name="pt", size=2)
    f = SimpleAxis(name="split", size=4)
    writer = TensorWriter(sparse=sparse, systematic_type=kind)
    writer.add_channel([x], "ch0")
    # A separate process with no folds must have zero split variance.
    writer.add_process(Sample([x], [40, 52]), "background")
    nominal = np.array([[30, 20], [25, 40], [51, 35], [20, 30]], dtype=float)
    varied = nominal + np.array([[5, 1], [3, 2], [2, 3], [1, 4]])
    writer.add_process(Sample([x, f], nominal.T), "signal", signal=True, fold_axis="split")
    writer.add_systematic(Sample([x, f], varied.T), "shape", "signal", "ch0", fold_axis=-1)
    writer.add_data(np.array([172, 186]), "ch0")
    card = FitInputData(writer.write(tmp_path))
    assert card.mcstat_fold_k == 4 and card.mcstat_fold_logk == "leave_one_out"
    assert card.mcstat_fold_variation_policy == "shared_per_bin"
    opts = _default_options(mcStatDebias="kfold", noBinByBinStat=True, allowNegativeParam=True)
    fitter = JaxFitter(card, Mu(card, allowNegativeParam=True), opts)
    if sparse:
        assert fitter._sumw2_folds_j.shape == (4, card.norm.nnz)
        np.testing.assert_array_equal(fitter._sumw2_folds_j[:, card.norm.indices[:, 1] == 1], 0)
    else:
        np.testing.assert_array_equal(fitter._sumw2_folds_j[:, :, 1], 0)
    got = fitter._compute_fold_yields_jax(jnp.array([1.2, 1.]), fitter._model_tensors())
    expected = []
    for omit in range(3, -1, -1):
        n = np.delete(nominal, omit, 0).sum(0)
        y = np.delete(varied, omit, 0).sum(0)
        predicted = 1.2 * y if kind == "log_normal" else 1.2 * n + (y - n)
        expected.append(predicted * 4 / 3 + [40, 52])
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=1e-13)
    with h5py.File(tmp_path / "rabbit_input.hdf5") as h:
        assert ("hlogk_folds_delta" if sparse else "hlogk_folds") in h
        assert list(h["hsystgroups"]) == [b"shape"]


def test_zero_variance_and_negative_folds_share_full_response(tmp_path):
    x = SimpleAxis(name="pt", size=3)
    f = SimpleAxis(name="f", size=2)
    w = TensorWriter()
    w.add_channel([x], "ch0")
    nom = np.array([[-1., 10., 12.], [5., 20., 1.]])
    up = np.array([[1., 21., 12.], [7., 12., 14.]])
    w.add_process(Sample([f, x], nom), "sig", fold_axis=0, variances=[6., 0., 13.])
    w.add_systematic(Sample([f, x], up), "eff", "sig", "ch0", fold_axis=0, groups=[])
    w.add_data([4., 30., 13.], "ch0")
    data = FitInputData(w.write(tmp_path))
    assert len(data.systgroups) == 0
    np.testing.assert_array_equal(data.norm_folds[:, :, 0], [[2,15,12], [2,15,1]])
    np.testing.assert_array_equal(data.sumw2_folds[:, :, 0], [[0,0,12], [0,0,1]])
    np.testing.assert_allclose(data.logk_folds, np.repeat(data.logk[None], 2, axis=0))


def test_invalid_booking_and_empty_poisson_replica(tmp_path):
    x, f = SimpleAxis(name="pt", size=1), SimpleAxis(name="f", size=2)
    w = TensorWriter()
    w.add_channel([x], "ch0")
    with pytest.raises(ValueError, match="Invalid MC-stat fold"):
        w.add_process(Sample([f, x], [[1.], [np.inf]]), "sig", fold_axis=0)
    w.add_process(Sample([f, x], [[1.], [0.]]), "sig", fold_axis=0, signal=True)
    with pytest.raises(ValueError, match="same number"):
        w.add_process(Sample([SimpleAxis(size=3), x], [[1.], [2.], [3.]]), "b", fold_axis=0)
    w.add_data([0.], "ch0")
    card = FitInputData(w.write(tmp_path))
    fit = JaxFitter(card, Mu(card), _default_options(mcStatDebias="kfold", noBinByBinStat=True))
    with pytest.raises(RuntimeError, match="empty MC-stat replica"):
        fit.set_nobs([1.])
    np.testing.assert_array_equal(fit.nobs_np, [0.])


@pytest.mark.parametrize("k", [2, 3, 4, 8, 11])
def test_delete_one_pair_identity(k):
    folds = np.arange(k, dtype=float) + 0.5
    replicas = replica_nominals(jnp.asarray(folds))
    full = folds.sum()
    np.testing.assert_allclose(vk.mcstat_loo_combine(full, replicas.sum(), k), full)
    pairs = sum(x*y for i, x in enumerate(folds) for j, y in enumerate(folds) if i != j)
    np.testing.assert_allclose(vk.mcstat_loo_combine(full**2, (replicas**2).sum(), k), k*pairs/(k-1))
    folds[0] = 1e25
    assert replica_nominals(jnp.asarray(folds))[-1] == pytest.approx(folds[1:].sum()*k/(k-1))


@pytest.mark.parametrize("form", ["tanh", "taper"])
def test_joint_bound_continuation(form):
    def bounded(x):
        return bound_deviations(x, 0.5, form)
    x = jnp.array([0.2, -0.6, 0.1, 0.4])
    s = np.sqrt(0.75 * np.sum((np.asarray(x)/0.5)**2))
    expected = x * (np.tanh(s)/s if form == "tanh" else 1/(1+s*s))
    np.testing.assert_allclose(jax.jit(bounded)(x), expected)
    for scale in (0.0, 1e-12, 1e-4):
        assert np.isfinite(jax.hessian(lambda y: bounded(y).sum())(x*scale)).all()
    np.testing.assert_array_equal(jax.jacfwd(bounded)(0*x), np.eye(4))


@pytest.mark.parametrize("sparse", [False, True])
def test_additive_strength_at_default_with_shared_asymmetry(tmp_path, sparse):
    x, f = SimpleAxis(name="x", size=1), SimpleAxis(name="f", size=4)
    w = TensorWriter(sparse=sparse, systematic_type="normal")
    w.add_channel([x], "ch0")
    w.add_process(Sample([f, x], [[10.], [20.], [30.], [40.]]),
                  "s", signal=True, fold_axis="f")
    w.add_systematic(Sample([f, x], [[11.], [22.], [33.], [44.]]),
                     "a", "s", "ch0", fold_axis="f")
    # A separate, shared asymmetric nuisance uses both parts of mthetaalpha.
    w.add_systematic([[106.], [97.]], "b", "s", "ch0", symmetrize=None)
    w.add_data([400.], "ch0")
    card = FitInputData(w.write(tmp_path))
    assert not card.symmetric_tensor
    fit = JaxFitter(card, Mu(card, expectSignal=[("s", 4.)]),
                    _default_options(mcStatDebias="kfold", noBinByBinStat=True))
    # The running strength is 9, the physical default is 4, and both
    # additive shifts use that default, including inside each replica.
    point = jnp.array([3., 1., 1.])
    np.testing.assert_allclose(fit.expected_yield(point), [900. + 4.*16])
    pred = fit._compute_fold_yields_jax(point, fit._model_tensors())
    retained = np.array([60., 70., 80., 90.]) * 4 / 3
    np.testing.assert_allclose(pred[:, 0], 9.*retained + 4.*(retained*0.1 + 6.))


def test_ordinary_zero_nominal_and_variation_cutoff(tmp_path):
    w = TensorWriter()
    w.add_channel([SimpleAxis(name="x", size=2)], "ch0")
    w.add_process([0., 5.], "s", signal=True)
    w.add_systematic(np.array([1., 0.]), "shape", "s", "ch0")
    w.add_data([0., 6.], "ch0")
    card = FitInputData(w.write(tmp_path))
    np.testing.assert_array_equal(card.systgroups, [b"shape"])
    np.testing.assert_array_equal(card.systgroupidxs[0], [0])
    np.testing.assert_allclose(card.logk[:,0,0], [0., np.log(1e-3)])


@pytest.mark.parametrize("mode,scale", [("linear", 1.), ("quadratic", np.sqrt(3.))])
@pytest.mark.parametrize("sparse", [False, True])
def test_advertised_pair_modes_preserve_fold_responses(tmp_path, mode, scale, sparse):
    # A caller checks this attribute before passing fold-resolved histograms.
    w = TensorWriter(sparse=sparse)
    assert mode in w.fold_symmetrize_modes
    x = SimpleAxis(name="pt", size=1)
    f = SimpleAxis(name="fold", size=4)
    w.add_channel([x], "ch0")
    nominal = np.array([30., 40., 35., 45.])
    up = nominal + [2., 3., 1., 7.]
    down = nominal - [1., 4., 2., 3.]

    def sample(a):
        return Sample([f, x], a[:, None])

    w.add_process(sample(nominal), "signal", fold_axis=0)
    w.add_systematic([sample(up), sample(down)], "pdf", "signal", "ch0",
                     fold_axis=0, symmetrize=mode)
    w.add_data([150.], "ch0")
    card = FitInputData(w.write(tmp_path))

    def responses(n, u, d):
        return np.stack((np.log(u / d) / 2, scale * np.log(u * d / n**2) / 2), axis=-1)

    n, u, d = (a.sum() - a[::-1] for a in (nominal, up, down))
    expected = responses(n, u, d)
    if sparse:
        expected -= responses(nominal.sum(), up.sum(), down.sum())
        actual = card.logk_folds_delta
    else:
        actual = card.logk_folds
    np.testing.assert_allclose(actual.reshape(4, 2), expected, atol=1e-14, rtol=1e-13)
