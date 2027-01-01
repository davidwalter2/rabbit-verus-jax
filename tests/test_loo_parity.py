"""Dense, nonlinear leave-one-out checks against independent Rabbit results.

The reference is the TensorFlow implementation at 180879f. In its TensorWriter,
give the signal and its mirrored up template a fold axis and add the background
and its variation without folds. Use unit signal event weights and background
variance 0.7 times its yield. Evaluate loss_val_grad_hess, mcstat_split_meat,
fisher_curvature and cov_twohalf_sandwich with the options in the test below.
No external fixtures or TensorFlow installation are needed for this test.
"""

import numpy as np
import pytest

from rabbit.inputdata import FitInputData
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.param_models import Mu


def _card(k):
    """Four Poisson bins, one folded signal, one shared background and one tilt."""
    r, b = np.arange(k)[:, None], np.arange(4)
    sig = 80.0 + (13 * r + 5 * b + r * b) % 37
    up = sig + (11 * r + 9 * b) % 19 - 9 + 6 * (b - 1)
    bg = np.array([121.0, 151.0, 131.0, 111.0])
    bg_shift = np.log(1.0 - 0.08 * np.array([-1.0, -0.5, 0.5, 1.0]))
    data = bg + k * np.array([99.0, 101.0, 90.0, 103.0])
    total = sig.sum(0)
    full = np.log(up.sum(0) / total)
    card = FitInputData.from_arrays(
        procs=["sig", "bkg"],
        signals=["sig"],
        systs=["tilt"],
        data_obs=data,
        norm=np.column_stack([total, bg]),
        logk=np.column_stack([full, bg_shift])[..., None],
        sumw2=np.column_stack([total, 0.7 * bg]),
    )
    # The background contributes to every profile but has no split variance.
    card.norm_folds = np.stack([sig, np.broadcast_to(bg / k, sig.shape)], axis=-1)
    card.sumw2_folds = np.stack([sig, np.zeros_like(sig)], axis=-1)
    # Replica r omits fold k - 1 - r. Calculate its slope using the other events.
    slope = np.log((up.sum(0) - up[::-1]) / (total - sig[::-1]))
    card.logk_folds = np.stack([slope, np.broadcast_to(bg_shift, slope.shape)], axis=-1)[..., None]
    card.mcstat_fold_k = k
    card.mcstat_fold_logk = "leave_one_out"
    card.mcstat_fold_variation_policy = "shared_per_bin"
    return card


# Matrices store the upper triangle (mu-mu, mu-tilt, tilt-tilt).
_REFERENCE = {
    2: {
        "loss_grad": (1.436075103824632, 10.99647765028109, 2.190559022098529),
        "observed": (218.9900886907431, 4.969570431926066, 1.266847441522705),
        "fisher": (227.9643375443273, 4.134484135749086, 1.202625979976883),
        "split_meat": (0.1437346334714664, 0.1617433743129718, 0.2294816573941838),
        "observed_meat": (218.5056308851683, 5.442335303913896, 2.028484018192459),
        "fisher_meat": (228.5426138395426, 4.410478607410847, 1.992982817462558),
        "observed_cov": (0.005201763497324129, -0.03035660517873206, 1.422048677923407),
        "fisher_cov": (0.004853926177031738, -0.02618359883414557, 1.500641842368389),
    },
    4: {
        "loss_grad": (1.858596146255637, 28.93622314898471, 3.421677926421166),
        "observed": (523.3378145852184, 10.7807868458025, 2.514859071755698),
        "fisher": (552.2734797715093, 10.20237836225482, 2.452271851319308),
        "split_meat": (0.02613267879037044, 0.03456052040771473, 0.07882635631255863),
        "observed_meat": (522.7274867651008, 10.90871479577181, 3.16864713766468),
        "fisher_meat": (553.1360267818028, 10.59507389746881, 3.122678126015077),
        "observed_cov": (0.002141177102383852, -0.01140802945945943, 0.5594705735370703),
        "fisher_cov": (0.001996837617645422, -0.01022439602351124, 0.5697780808323031),
    },
    8: {
        "loss_grad": (5.013207658521207, 73.82602674249182, 6.750887652882781),
        "observed": (1148.860651320821, 36.61813019169279, 7.003474722787004),
        "fisher": (1236.724546833161, 37.5066515079227, 7.092891616181994),
        "split_meat": (0.02748046923553592, 0.01203491610883788, 0.04728441618372439),
        "observed_meat": (1148.957817033936, 36.64308557169619, 7.79884608024553),
        "fisher_meat": (1237.356045301775, 37.89324629191653, 7.817230443464535),
        "observed_cov": (0.001068038261647889, -0.006200806246116074, 0.1946469547150494),
        "fisher_cov": (0.0009786050146567379, -0.005642343007505548, 0.1876926580599334),
    },
}


def _assert_matrix(matrix, triangle):
    a, b, c = triangle
    np.testing.assert_allclose(matrix, [[a, b], [b, c]], rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("k,tagged", [(2, False), (2, True), (4, True), (8, True)])
def test_partial_split_gamma_lite(k, tagged, caplog):
    card = _card(k)
    if not tagged:
        card.mcstat_fold_logk = None
    fit = JaxFitter(
        card,
        Mu(card, allowNegativeParam=True),
        _default_options(
            mcStatDebias="kfold",
            mcStatDebiasCov="sandwich",
            binByBinStatMode="lite",
            binByBinStatType="gamma",
            allowNegativeParam=True,
        ),
    )
    if not tagged:
        assert "Untagged two-fold MC-stat" in caplog.text
    fit.set_nobs(card.data_obs)
    fit.x = np.array([1.07, 0.65])
    ref = _REFERENCE[k]
    value, grad, hess = fit.loss_val_grad_hess()
    np.testing.assert_allclose([value, *grad], ref["loss_grad"], rtol=1e-10, atol=1e-10)
    _assert_matrix(hess, ref["observed"])
    _assert_matrix(fit.mcstat_split_meat(), ref["split_meat"])
    for mode in ("observed", "fisher"):
        _, bread, _, reported = fit.compute_postfit_covariances(mode)
        _assert_matrix(bread, ref[mode])
        _assert_matrix(fit.mcstat_meat(mode), ref[f"{mode}_meat"])
        _assert_matrix(reported, ref[f"{mode}_cov"])


def test_delete_one_sharing_is_reported(caplog):
    import logging
    card = _card(4)
    expected = np.sqrt(3.) * np.max(np.abs(card.logk_folds - card.logk))
    with caplog.at_level(logging.INFO):
        fit = JaxFitter(card, Mu(card), _default_options(
            mcStatDebias="kfold", mcStatFoldMaxDeviation=1e-6, mcStatFoldMinKstat=0,
        ))
    n = np.count_nonzero(fit.mcstat_fold_shared_templates)
    assert n == 4
    assert f"{n} noisy templates shared, maximum scaled deviation {expected:.6g}" in caplog.text


@pytest.mark.parametrize("bound,maxdev", [(0., 0.), (.04, .15), (.5, .001)])
@pytest.mark.parametrize("debiased", [True, False])
def test_twofold_dgemm_fisher_uses_full_jacobian(bound, maxdev, debiased, monkeypatch):
    data = _card(2)
    # Force the derivative of the sum of replicas to differ from the
    # full derivative, including in one completely shared process.
    data.logk_folds[0, :, 0, 0] += .10
    fit = JaxFitter(data, Mu(data, allowNegativeParam=True), _default_options(
        mcStatDebias="kfold", binByBinStatMode="lite", binByBinStatType="gamma",
        mcStatFoldMinKstat=0., mcStatFoldMaxDeviation=maxdev, mcStatFoldBound=bound,
        forceBinDgemm=True,
    ))
    fit.set_nobs(data.data_obs)
    x = np.array([1.25, .38])
    assert fit._can_use_bin_dgemm(use_kfold=debiased)
    dgemm = fit.fisher_curvature(x, debiased=debiased)
    assert fit._jit_bin_dgemm_fisher_kernels
    monkeypatch.setattr(fit, "_can_use_linearized_hvp", lambda: False)
    exact = fit.fisher_curvature(x, debiased=debiased)
    np.testing.assert_allclose(dgemm, exact, atol=1.e-10, rtol=1.e-10)
