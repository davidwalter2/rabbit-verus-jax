"""Compare a narrow delta-kernel tail through both fitters on one shared file.

In the JAX checkout, run python3 -m tests.check_delta_form jax DIR.
In a clean TensorFlow environment run python3 PATH/check_delta_form.py tf DIR.
"""

from pathlib import Path
import sys

import numpy as np


def evaluate(backend, path):
    if backend == "jax":
        from tests.test_cf_delta_form import configured, tail_card
        from rabbit.inputdata import FitInputData
        card = tail_card(path)
        (path / "card_path.txt").write_text(str(Path(card).resolve()))
        fit = configured(FitInputData(card))
        assert fit.unbinned_terms[0][0].corr_form == "residual"
        values = fit.loss_val_grad_hess(np.array([1., 0.]))
    else:
        from rabbit import fitter, inputdata
        from rabbit.param_models import helpers
        from tests.mcstat_helpers import _driver
        card = (path / "card_path.txt").read_text().strip()
        opts = _driver().make_parser().parse_args(
            [card, "-t", "0", "--paramModel", "UnbinnedParams", "--unblind", ".*"])
        data = inputdata.FitInputData(card, None)
        model = helpers.load_models(opts.paramModel, data, **vars(opts))
        fit = fitter.Fitter(data, model, opts, do_blinding=False)
        fit.defaultassign()
        fit.set_nobs(data.data_obs)
        assert data.unbinned_terms[0].corr_form == "residual"
        fit.x.assign(np.array([1., 0.]))
        values = fit.loss_val_grad_hess()
    assert list(np.asarray(fit.parms).astype(str)) == ["width", "alpha"]
    results = {k:np.asarray(x) for k,x in zip(["value","gradient","hessian"], values, strict=True)}
    assert all(np.isfinite(a).all() for a in results.values())
    if backend == "jax":
        np.savez(path / "jax.npz", **results)
    else:
        with np.load(path / "jax.npz") as ref:
            for key, array in results.items():
                print(key, "max abs delta", np.max(np.abs(array - ref[key])))
                np.testing.assert_allclose(array, ref[key], rtol=2.e-8, atol=2.e-7)


if __name__ == "__main__":
    evaluate(sys.argv[1], Path(sys.argv[2]))
