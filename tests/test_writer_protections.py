"""Check writer protection policies before and after fold serialization."""
import h5py
import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit.tensorwriter import TensorWriter
from rabbit_jax.io_and_aux import SimpleAxis
from tests.test_loo_writer import Sample


@pytest.mark.parametrize("kind", ["normal", "log_normal"])
@pytest.mark.parametrize("sparse", [False, True])
def test_threshold_is_strict_and_process_specific(tmp_path, kind, sparse):
    w = TensorWriter(sparse=sparse, systematic_type=kind, zero_syst_low_neff=1.,
                     zero_syst_low_neff_procs=["TopVV"], allow_negative_expectation=True)
    w.add_channel([SimpleAxis(name="x", size=5)], "ch0")
    nom = np.array([2.89980229e-7, 2.0, 3.0, 1., -1.])
    var = np.array([.000314923722, 4., 0., 2., 2.])
    for name in ("TopVV", "Z"):
        w.add_process(nom, name, variances=var)
        w.add_systematic(2*nom, "shape", name, "ch0")
    w.add_data(np.ones(5), "ch0")
    path = w.write(tmp_path)
    card = FitInputData(path)
    logk = np.asarray(card.logk.to_dense() if sparse else card.logk).reshape(5, 2)
    expected = nom.copy() if kind == "normal" else np.full(5, np.log(2.))
    np.testing.assert_allclose(logk[:, 1], expected)
    expected[[0,3]] = 0
    np.testing.assert_allclose(logk[:, 0], expected)
    np.testing.assert_allclose(card.sumw2[:,0], var)
    np.testing.assert_allclose(np.asarray(card.norm.to_dense() if sparse else card.norm)[:,0], nom)
    np.testing.assert_array_equal(card.data_obs, np.ones(5))


@pytest.mark.parametrize("sparse", [False, True])
def test_threshold_and_clip_cover_shape_norm_and_replicas(tmp_path, sparse):
    x = SimpleAxis(name="x", size=2)
    f = SimpleAxis(name="fold", size=2)
    w = TensorWriter(sparse=sparse, zero_syst_low_neff=1., mcstat_fold_min_kstat=0.,
                     clip_syst_variations=2.)
    w.add_channel([x], "ch0")
    y = np.array([[.01, 8.], [.02, 12.]])
    w.add_process(Sample([f,x], y, np.ones_like(y)), "q", fold_axis="fold")
    w.add_systematic(Sample([f,x], y*np.array([[5.,.01],[3.,40.]])), "shape", "q", "ch0",
                     fold_axis=0)
    w.add_norm_systematic("lumi", "q", "ch0", 20.)
    w.add_data(np.ones(2), "ch0")
    path = w.write(tmp_path)
    with h5py.File(path) as h:
        names = list(h["hsysts"])
        s = names.index(b"shape")
        if sparse:
            delta = h["hlogk_folds_delta"][...].reshape(2,2)
            full = np.asarray(FitInputData(path).logk.to_dense()).reshape(2,2)
            replicas = full[None,:,s] + delta
        else:
            full = h["hlogk"][...].reshape(2,2)
            replicas = h["hlogk_folds"][...].reshape(2,2,2)[:,:,s]
        np.testing.assert_allclose(full, [[0.,0.], [np.log(2.),np.log(2.)]])
        np.testing.assert_allclose(replicas, [[0.,-np.log(2.)], [0., np.log(2.)]])


def test_clip_precedes_symmetrization_and_low_neff_zeros_both_components(tmp_path):
    w = TensorWriter(zero_syst_low_neff=1., clip_syst_variations=4.)
    w.add_channel([SimpleAxis(name="x", size=2)], "ch0")
    w.add_process([1.,5.], "p", variances=[4.,1.])
    w.add_data([1.,5.], "ch0")
    w.add_systematic([np.array([100.,100.]), np.array([.5,2.5])], "asym", "p", "ch0", symmetrize=None)
    card = FitInputData(w.write(tmp_path))
    np.testing.assert_allclose(card.logk[0], 0.)
    np.testing.assert_allclose(card.logk[1,0,:,0], np.log(2.)*np.array([1.5, .5]))
    np.testing.assert_allclose(w.get_logk(np.array([-1.,.1]), np.ones(2)), -np.log(4.))
    np.testing.assert_allclose(w.get_logk(np.array([50.]), np.ones(1), systematic_type="normal"), [49.])


@pytest.mark.parametrize("kw", ["zero_syst_low_neff", "clip_syst_variations"])
@pytest.mark.parametrize("bad", [-1., np.nan, np.inf])
def test_bad_threshold(kw, bad):
    with pytest.raises(ValueError, match=kw):
        TensorWriter(**{kw:bad})


def test_threshold_has_real_indicator_and_zero_tangent():
    import jax
    import jax.numpy as jnp
    from rabbit_jax import _verified_kernels as vk
    values = jnp.array([0., 0.5, 1., 2.], dtype=jnp.float64)
    variance = jnp.array([0., 1., 1., 2.], dtype=jnp.float64)
    f = lambda x, v: vk.tensor_writer_low_neff(x, v, 1.)
    mask = f(values, variance)
    assert jnp.issubdtype(mask.dtype, jnp.floating)
    np.testing.assert_array_equal(mask, [0., 1., 0., 0.])
    for derivative in jax.grad(lambda x, v: f(x, v).sum(), (0, 1))(values, variance):
        np.testing.assert_array_equal(derivative, np.zeros(4))
