"""Physical-bin alignment across smooth ABCD control regions."""
from types import SimpleNamespace

import numpy as np
import pytest

from rabbit_jax.io_and_aux import SimpleAxis
from rabbit_jax.param_models import SmoothABCD, SmoothExtendedABCD


def _model(extended=True, change=None):
    regions = ["A", "B", "C", "D"] + (["Ax", "Bx"] if extended else [])
    channels = {}
    for index, region in enumerate(regions):
        axes = [SimpleAxis.regular(2, -2., 2., name="eta"),
                SimpleAxis.regular(3, 0., 3., name="q"),
                SimpleAxis.regular(4, 20., 60., name="pt")]
        if index == len(regions) - 1:
            if change == "permute":
                axes = [axes[2], axes[1], axes[0]]
            if change == "edges":
                axes[0] = SimpleAxis.regular(2, -2., 1.9, name="eta")
            if change == "smooth":
                axes[2] = SimpleAxis.regular(4, 22., 59., name="pt")
            if change == "name":
                axes[1] = SimpleAxis.regular(3, 0., 3., name="y")
            if change == "duplicate":
                axes[1] = SimpleAxis.regular(3, 0., 3., name="eta")
        channels[region] = dict(axes=axes, start=index*24, stop=(index+1)*24, masked=False)
    n = len(regions)*24
    data = SimpleNamespace(channel_info=channels, procs=np.array([b"Fake"]), dtype=np.float64,
                           nbins=n, nbinsfull=n, norm=np.ones((n, 1)), nproc=1)
    cls = SmoothExtendedABCD if extended else SmoothABCD
    return cls(data, "pt", "Fake", *({k: {}} for k in regions), order=1)


@pytest.mark.parametrize("extended", [False, True])
@pytest.mark.parametrize("change,match", [("name", "outer axes"), ("edges", "different binning"),
    ("duplicate", "duplicate axis"), ("smooth", "different bin edges")])
def test_reject_mismatched_regions(extended, change, match):
    with pytest.raises(ValueError, match=match):
        _model(extended, change)


@pytest.mark.parametrize("extended", [False, True])
def test_reordered_control_uses_same_physical_cells(extended):
    aligned = _model(extended)
    permuted = _model(extended, "permute")
    np.testing.assert_array_equal(aligned.params, permuted.params)
    p = np.linspace(-.1, .15, aligned.nparams)
    a = np.asarray(aligned.compute(p)).reshape(-1)
    b = np.asarray(permuted.compute(p)).reshape(-1)
    np.testing.assert_allclose(a[:-24], b[:-24])
    np.testing.assert_allclose(a[-24:].reshape(2, 3, 4), b[-24:].reshape(4, 3, 2).transpose(2, 1, 0))
