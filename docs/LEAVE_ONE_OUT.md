# Delete-one MC-stat fits

Use `--mcStatDebias kfold` on cards written with the current Rabbit fold convention. The writer records `mcstat_fold_logk=leave_one_out` and `mcstat_fold_variation_policy=shared_per_bin`. Dense and sparse cards can use an observed-bin model with shared and split processes. The sparse storage format allows symmetric split variations alongside shared asymmetric variations.

## Creating a card

Pass `fold_axis="mcfold"` to `TensorWriter.add_process` with a histogram carrying that extra axis. Supply the same axis to `add_systematic` for a split variation. Fold assignment must be independent of the fitted observables. All contributions from one generated event belong in the same fold. Omit the argument for unsplit processes and shared variations. The WRemnants driver supplies those arguments with `setupRabbit.py --mcStatFolds 8` on suitable inputs.

The writer derives the full template and each retained sample from the histograms. A process without folds contributes its nominal yield divided by the fold count and zero split variance in every fold. A zero-variance bin or an inadmissible negative fold also loses its split variance. If one replica has too little effective MC or an undefined multiplicative response, all replicas for that bin and process share the variation. The writer streams the output by replica. It still needs memory for the booked responses, the ordinary card and the current replica.

## Calculation

For k folds, replica r omits fold k − 1 − r and rescales the remaining events by k/(k − 1). Each replica profiles its own bin-by-bin statistics using the full-sample effective event count. The objective is k times the full contribution minus (k − 1)/k times the sum of replica contributions. Parameter priors enter once. The moving-variance correction accounts only for split MC. The Fisher calculation uses the actual full prediction, including nonlinear nuisance responses. Covariance includes the variation over random splits.

The Verus source defines the arithmetic kernels and proves structural properties of their expression trees. The weight identities in `verus/src/proofs.rs` apply in exact arithmetic. The Python booking, array indexing, JAX compilation, floating-point results and statistical model are checked numerically. They are outside the scope of those proofs.

## Compatibility and limitations

* Untagged cards with two folds use delete-one. With more folds, dense and sparse cards also use delete-one when all systematic responses are shared (neither `hlogk_folds` nor `hlogk_folds_delta` is present). Refit these cards if an earlier version pooled the folds into two groups.
* For untagged cards with more than two folds, the reader warns if it cannot identify the estimator of a saved fit. This includes older files without an input stamp. A copy may have come from a different card. Use the saved point as a starting value for a new fit if the original settings are unknown.
* With more than two folds, untagged split responses describe the individual folds. Dense cards in this format retain the legacy two-group estimator. Sparse cards with these responses are rejected. Regenerate the card with the current writer to use delete-one.
* The fitter uses automatic differentiation for delete-one curvature and for additive variations. The existing optimized two-group Hessian path cannot describe these models. Check memory before running a large fit. Sparse nominal and variance folds expand to bin-by-process arrays, while the split systematic response stays compact.
* Sparse split variations must be symmetric. Absorbing nuisance or MC variance into the data covariance is unsupported by this writer.
* For numerical checks run `python -m pytest tests/test_loo*.py tests/test_fold_card_layout.py` after `bash verus/build.sh --check`. The parity tests contain synthetic reference results from the TensorFlow implementation at `180879f`. Rebuild generated kernels with `bash verus/build.sh --out` after changing their Rust builders.
