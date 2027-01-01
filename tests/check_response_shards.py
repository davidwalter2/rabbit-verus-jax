"""Single-host sharded response and exact derivative parity."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from rabbit_jax import response_shards as shards


def test_choice():
    for n, ids in [(0, None), (2, [0, 0]), (1, [-1]), (2, [0]), (1, [len(jax.local_devices())])]:
        with pytest.raises(ValueError, match="--.*Devices|--devices"):
            shards.devices(SimpleNamespace(nDevices=n, devices=ids))


@pytest.mark.parametrize("folds,dense", [(1, False), (3, False), (2, True), (8, False)])
def test_apply(folds, dense, monkeypatch, tmp_path):
    rng = np.random.default_rng(12)
    n, p, width = 103, 3, 9
    response = np.zeros((folds, n, p, width))
    response[..., 1, 0] = 1.
    response[:, ::2, 1, 3] = 2.
    response[:, ::2, 2, :4] = rng.normal(size=(folds, (n + 1) // 2, 4))
    response[:, ::7, 0, 6] = 3.
    response[-1, -1, 0, 8] = 1.5
    response[:, 1::17, 2, 4] = -.4
    x = rng.normal(size=width)
    vec = rng.normal(size=folds * n * p)
    mesh = shards.make_mesh(SimpleNamespace(nDevices=2, devices=[1, 0]),
                            sparse=False, nbins=n, response=True)
    monkeypatch.setattr(shards, "SIZE", 19)
    src = response
    if folds == 8:
        import h5py
        from rabbit_jax import fold_input
        monkeypatch.setattr(fold_input, "_TILE_BYTES", 1000)
        with h5py.File(tmp_path / "folds.h5", "w") as file:
            src = fold_input.read(file.create_dataset("d", data=response), response.shape, "compact")
    buffers, plan, _ = shards.distribute(mesh, src, n_folds=folds, nbins=n,
                                         nproc=p, k_dim=width, dense=dense)
    for leaf in jax.tree_util.tree_leaves(buffers):
        assert len(leaf.addressable_shards) == 2
        assert not leaf.is_fully_replicated
    cb = 9
    take, ptr = shards.materializer(plan, cb)
    take = jax.jit(take)
    for d in range(2):
        part = jax.tree_util.tree_map(lambda a: np.asarray(a)[d], buffers)
        local = response[:, d::2]
        for i, pieces in enumerate(np.asarray(ptr)[d]):
            start = i * cb
            count = min(cb, plan.local.nbins - start)
            for j, (p0, cnt) in enumerate(pieces):
                args = (part, jnp.int32(start + j * plan.local.nbins),
                        jnp.int32(count), jnp.asarray(p0), jnp.asarray(cnt))
                expected = np.zeros((cb, p, width))
                src = local[j, start:start + count]
                expected[:len(src)] = src
                np.testing.assert_array_equal(take(*args), expected)
    mat = response.reshape(-1, width)
    expected = mat @ x
    np.testing.assert_allclose(plan.forward(buffers, x).ravel(), expected, atol=2.e-13)
    np.testing.assert_allclose(plan.transpose(buffers, vec), vec @ mat, atol=1.e-11)
    def loss(point, b):
        y = plan.forward(b, point)
        return .5 * jnp.sum(y*y)
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(x, buffers), expected @ mat, atol=1.e-11)
    np.testing.assert_allclose(jax.jit(jax.hessian(loss))(x, buffers), mat.T @ mat, atol=1.e-11)

from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu
from tests.test_loo_parity import _card


@pytest.mark.parametrize("k,dense,fast", [(0, True, True), (2, False, True), (2, False, False),
                                           (3, False, True), (8, False, False)])
def test_fitter(k, dense, fast):
    c = _card(k or 2)
    def make(n):
        return JaxFitter(c, Mu(c, allowNegativeParam=True), _default_options(
            nDevices=n, devices=[1, 0] if n > 1 else None, mcStatDebias="kfold" if k else "none",
            forceBinDgemm=True, disableHybridLogk=dense, noDirectHessian=not fast))
    ref = make(1)
    alt = make(2)
    assert "response_devices" not in ref.execution_config
    x = np.array([1.12, .051])
    def evaluate(fit):
        v, g = fit.loss_val_grad(x)
        return [v, g, fit.loss_hess(x), fit.fisher_curvature(x),
                fit.loss_hessp(x, x), fit.expected_yield(x)]
    for a, b in zip(evaluate(ref), evaluate(alt)):
        np.testing.assert_allclose(a, b, rtol=1.e-10, atol=1.e-10)
    assert alt.execution_config['response_devices'] == [str(jax.local_devices()[i]) for i in (1, 0)]
    if fast:
        assert any(key[0] == "observed" for key in alt._direct_loo_kernels)
    if k:
        np.testing.assert_allclose(ref.mcstat_meat(x=x), alt.mcstat_meat(x=x),
                                   rtol=1.e-10, atol=1.e-10)
    if k == 2:
        alt.minimize()
        ref.minimize()
        np.testing.assert_allclose(ref.x, alt.x, atol=1.e-6)
        np.testing.assert_allclose(ref.cov, alt.cov, atol=1.e-6)


@pytest.mark.parametrize("dense", [False, True])
def test_masked_tail(dense):
    from rabbit.inputdata import FitInputData
    norm = np.array([[10., 3.], [12., 1.], [13., 2.], [3., 4.]])
    c = FitInputData.from_arrays(
        procs=["sig", "bkg"], signals=["sig"], data_obs=np.array([15., 10., 14.]),
        norm=norm, sumw2=norm, systs=["tilt", "scale"], symmetric_tensor=False,
        logk=np.arange(32).reshape(4, 2, 2, 2) / 200.)
    def make(n):
        return JaxFitter(c, Mu(c, allowNegativeParam=True), _default_options(
            nDevices=n, forceBinDgemm=True, disableHybridLogk=dense))
    x = np.array([1.12, .05, -.06])
    ref, alt = make(1), make(2)
    assert alt._tail_plan.nbins == 1
    def evaluate(fit):
        f = lambda x: fit.expected_yield(x, full=True)
        return [f(x), jax.jacfwd(f)(x), fit.loss_val_grad(x)[1], fit.loss_hess(x)]
    for a, b in zip(evaluate(ref), evaluate(alt)):
        np.testing.assert_allclose(a, b, rtol=1.e-10, atol=1.e-10)


def test_cli(tmp_path):
    from rabbit.tensorwriter import TensorWriter
    from rabbit_jax.io_and_aux import SimpleAxis
    from tests.test_blind_lifecycle import run, values
    w = TensorWriter()
    w.add_channel([SimpleAxis(name="x", size=3)])
    w.add_data(np.array([20., 31., 45.]), "ch0")
    w.add_process(np.array([15., 24., 36.]), "signal", signal=True, variances=np.ones(3))
    w.add_process(np.array([5., 6., 7.]), "bkg", signal=False, variances=np.ones(3))
    w.add_norm_systematic("norm", "bkg", "ch0", 1.05)
    card = w.write(tmp_path)
    opts = ("-t", "0", "--unblind", ".*", "--minimizerMethod", "tf-trust-exact")
    single = values(run(card, tmp_path / "single", *opts, "--devices", "1"))
    multi = values(run(card, tmp_path / "multi", *opts, "--nDevices", "2", "--devices", "1", "2"))
    np.testing.assert_allclose(single, multi, atol=1.e-7)


@pytest.mark.parametrize("kind", ["normal", "log_normal"])
def test_regularized_joint_block(kind, monkeypatch):
    from tests import test_direct_regularizers as base
    from rabbit_jax import direct_loo
    ref = base._make(4, kind, True, True)
    monkeypatch.setattr(base, "_default_options", lambda **kw: _default_options(nDevices=2, **kw))
    alt = base._make(4, kind, True, True)
    x = jnp.asarray(ref.x)
    monkeypatch.setattr(direct_loo, "_CHUNK_BYTES", 64)
    for mode in ("observed", "fisher", "meat", "split", "fisher_full"):
        a = direct_loo.assemble(ref, x, mode)
        b = direct_loo.assemble(alt, x, mode)
        assert a is not None and b is not None
        np.testing.assert_allclose(a, b, rtol=1.e-10, atol=1.e-9)


@pytest.mark.parametrize("indices", [[2], [1, 2], [2, 1]])
def test_selected_only(indices):
    options = _default_options(nDevices=len(indices), devices=indices, mcStatDebias="kfold",
                               forceBinDgemm=True)
    chosen = shards.devices(options)
    before = jax.config.jax_default_device
    previous = {id(a) for a in jax.live_arrays()}
    with shards.placement(options):
        assert jax.config.jax_default_device == chosen[0]
        card = _card(2)
        fit = JaxFitter(card, Mu(card, allowNegativeParam=True), options)
        point = np.array([1.04, .08])
        h = fit.loss_hess(point, return_jax=True)
        assert h.devices() <= set(chosen)
        for buf in jax.tree_util.tree_leaves(fit._current_args()):
            if isinstance(buf, jax.Array):
                assert buf.devices() <= set(chosen)
        chol = jax.jit(jnp.linalg.cholesky)(jnp.asarray(np.asarray(h)))
        assert chol.devices() == {chosen[0]}
        fit.minimize()
        for a in jax.live_arrays():
            if id(a) not in previous:
                assert a.devices() <= set(chosen)
    assert jax.config.jax_default_device is before
    with pytest.raises(ValueError, match="placement"):
        JaxFitter(card, Mu(card), options)
    ref = JaxFitter(card, Mu(card, allowNegativeParam=True), _default_options(mcStatDebias="kfold"))
    np.testing.assert_allclose(h, ref.loss_hess(point), atol=1.e-10)
    ref.minimize()
    np.testing.assert_allclose(fit.x, ref.x, atol=1.e-6)
    np.testing.assert_allclose(fit.cov, ref.cov, atol=1.e-6)


def test_tightest_selected_memory(monkeypatch):
    import subprocess
    probes = []
    def excluded():
        pytest.fail("queried excluded device")
    fake = [SimpleNamespace(memory_stats=excluded),
            SimpleNamespace(memory_stats=lambda: dict(bytes_limit=4 << 30, bytes_in_use=1 << 30)),
            SimpleNamespace(memory_stats=lambda: None)]
    monkeypatch.setattr(jax, "local_devices", lambda: fake)
    def query(command, **kwargs):
        probes.append(command[1])
        return b"2048\n"
    monkeypatch.setattr(subprocess, "check_output", query)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,GPU-abcdef")
    opts = SimpleNamespace(nDevices=2, devices=[1, 2])
    assert shards.free_memory(shards.devices(opts)) == 2 << 30
    assert probes == ["--id=GPU-abcdef"]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert shards.free_memory(shards.devices(SimpleNamespace(nDevices=1, devices=[2]))) == 2 << 30
    assert probes[-1] == "--id=2"
    fake[2].memory_stats = lambda: dict(bytes_limit=10 << 30, bytes_in_use=2 << 30)
    assert shards.free_memory(shards.devices(opts)) == 3 << 30
