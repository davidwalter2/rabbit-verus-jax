# rabbit-verus-jax

See [Delete-one MC-stat fits](docs/LEAVE_ONE_OUT.md) for folded card production, estimator selection and validation.

A standalone, TensorFlow-free drop-in replacement for [`WMass/rabbit`](https://github.com/WMass/rabbit) built around **one** engine: **a Verus-verified array-expression IR that generates the FP64 JAX kernels the fitter executes.**

```
verus/src/{ir,proofs,kernels}.rs   ──▶  Verus + Z3 (226 verified, 0 errors)
                 │
                 ▼  (frozen 1-to-1 AST printer: verus/src/emit_jax.rs)
  rabbit_jax/_verified_kernels.py  ──▶  AUTO-GENERATED (CI-checked byte-for-byte)
                 │
                 ▼
  rabbit_jax/ + rabbit/ + bin/     ──▶  Single FP64 JAX engine (CPU/GPU, zero TF)
```

---

## Architecture

All core statistical formulas live in one verified source of truth:

1. **Verus proves the Rabbit math (`verus/src/`):** All 27 core statistical kernels — `RabbitHalf` $C^2$ hinge morphing, dense/sparse log-normal & normal template morphing, cancellation-free Baker–Cousins Poisson NLL, chi-square & covariance NLLs, Gaussian nuisance constraints, the NaN-free double-where quadratic solver, all 10 closed-form Barlow–Beeston profiles (`lite`/`full` × `gamma`/`normal-multiplicative`/`normal-additive` × `poisson`/`chisq`), Barlow–Beeston `lbeta` constraints, and global impacts — are constructed in a typed SSA IR verified in Verus (`226 verified, 0 errors`).
2. **A small, frozen emitter generates JAX (`verus/src/emit_jax.rs`):** A ~180-line pretty-printer with zero physics formulas prints each verified IR node 1-to-1 to FP64 JAX primitives (`rabbit_jax/_verified_kernels.py`).
3. **CI prevents drift (`--check`):** Running `bash verus/build.sh rabbit_jax/_verified_kernels.py --check` fails if `_verified_kernels.py` differs from the Verus-verified IR output by even one byte.
4. **JAX / XLA runs the fit:** JAX provides FP64 JIT compilation, exact forward-over-reverse Hessian-vector products (`jax.jvp(jax.grad(...))`), `jax.vmap` batching, and CPU/GPU execution with zero TensorFlow dependency.

---

## Quick Start

```bash
git clone https://github.com/JasonMoho/rabbit-verus-jax.git
cd rabbit-verus-jax
pip install -e .        # requires numpy, scipy, h5py, jax
# or: source setup.sh   # puts bin/ on PATH and repo root on PYTHONPATH
```

For single-host dense and hybrid response cards, `--nDevices 2 --devices 1 2`
shards the observed responses across visible devices 1 and 2. Dense solves use
device 1. Indices follow JAX visibility after `CUDA_VISIBLE_DEVICES` filtering.
To keep the CUDA driver from initializing other GPUs on shared nodes, set
`CUDA_VISIBLE_DEVICES` before starting Python. From Python, use
`with rabbit_jax.response_shards.placement(options):` around input and model
construction, fitting, and diagnostics when selecting a device subset.

The fit selection in `-t` also applies to named `--pseudoData` columns.
For a column `uncorr`, the default `-t -1` uses the Asimov prediction and
writes `results_asimov_uncorr`. Use `-t 0` to fit that column's observations
and write `results_uncorr`. As in stock Rabbit, the observed fit uses the
normal blinding settings. Positive counts write `results_toy1_uncorr`,
`results_toy2_uncorr` and so on. Unnamed toys keep their zero-based JAX keys.
Request each of `-1`, `0` and a positive count at most once. For example,
`-t 0 -1 2` runs the observed fit, the Asimov fit and two toys for each
selected column. The output key contains only that column's name.

For `--chisqFit`, an Asimov fit uses the expected bin yields as variances.
With `--chisqVariance mc` it uses the MC variances. The stored observation
variances apply to the observed fit with `--chisqVariance data`.

For Poisson fits with full gamma bin-by-bin statistics, every observed bin
needs a nonnegative total rate, even when its count is zero. For example,
if only negative yields contribute and their gamma centres require positive
weights, no finite profile exists. The profile returns NaN. On a non-finite
postfit curvature failure the fitter reports the first affected full-sample
bin indices in the flattened observed array, starting at zero.

For folded fits, postfit histogram errors propagate the full-sample
bin-by-bin statistical uncertainty once. At fixed parameters, independent
data and MC with variances `D` and `V` give a conditional prediction
variance `D V / (D + V)` in the Gaussian limit. A masked bin without data
retains its prior variance. Repartitioning the MC cannot shrink either
uncertainty. This differs deliberately from TensorFlow Rabbit at
`180879f1`. There the auxiliary shift only enters the full-sample term
of the jackknife, multiplying its curvature by the fold count. Propagating
that inverse curvature alone understates the conditional contribution to
postfit covariance and affects histogram impacts. The parameter fit,
its covariance and likelihood scans are separate.

For the saturated test, use `mcstat_gof_pvalue` from a folded fit.
The ordinary χ² survival function can give a different probability.
The automatic mode of stock `rabbit_plot_hists.py` reads the saved
calibration via `postfit_profile` or the explicit saturated statistic
when the reduced likelihood includes unbinned terms or the output
keeps bin-by-bin parameters fixed. For old JAX files without this flag,
read the stored probability directly or regenerate the file.

A `--noFit --externalPostfit` replay can display the original saturated
statistic and calibration without another fit. This requires a complete
JAX result with an input stamp, the same dataset key, matching fit
options, parameter selection and reduced likelihood. The input path,
inode, size and modification time must match. You can change histogram
outputs, including projections and composite mappings. The label refers
to the entire sample. Each projection keeps its own mapping statistic.
Snapshots, transfers and older unstamped files omit this label.

With ordinary `--covMode sandwich`, the profiled histogram χ² for a
regularized fit or an external likelihood term uses the inverse fit
curvature to propagate changes in the inputs. Reloading a saved sandwich
covariance for this calculation requires access to the Hessian.

For postfit histogram χ² with MC-stat de-biasing, two matrices have
different roles. The inverse of the chosen curvature (observed or Fisher)
propagates fluctuations of the data and auxiliary measurements through the
fit. The reported sandwich covariance describes the parameter spread.
The fitter takes the positive part of the reported covariance minus the
propagated covariance in parameter space and maps this estimate of extra
simulation noise to each histogram. TensorFlow Rabbit at `180879f1`
also uses the sandwich matrix for the response. This can raise or lower
the histogram χ² even in a linear Gaussian fit. This difference leaves
the minimum, reported parameter covariance and saturated test unchanged.

The mixed derivatives are evaluated in batches once per output dataset
with eligible mappings. When a saved file identifies its covariance
settings, reuse the original `--covMode`, `--mcStatDebias` and active
`--mcStatDebiasCov` for postfit responses. An ordinary `--noFit` reload
inherits a saved Fisher covariance when `--covMode` is omitted.
Request sandwich and de-biased modes explicitly. A fresh fit can use
different settings. A parameter-only result or new checkpoint records
the original `--mcStatDebias` setting. Keep it when recovering a
covariance with `--noFit`. You can choose a new `--covMode` for the
same minimum. Keep the recorded flag even if the input had no folds
and `kfold` was inactive. Refit to change the MC correction. Check the original
command for older checkpoints and parameter-only copies. Older Rabbit
and JAX files made with `--noFit` may record only the copy command.
A transfer of predictions with `--noFit --saveHists --noChi2`
can still use a saved covariance directly and preserves its settings.

Results record the MC fold count and the choice of delete-one or
two-group jackknife. Refit when either changes before computing a
profile or fit response. Older JAX fits on the same identifiable
untagged input with more than two folds used two groups. For files
without estimator information or a matching input stamp, check the
original fit configuration before reusing the result.

A frozen parameter retains its prior width in the prefit parameter table.
It sets the central yield but contributes no variation to predicted
yields, including prefit errors, covariance and impacts.

Keep the same frozen parameters as in the original fit. Refit after
freezing or releasing a parameter before requesting a scan, significance,
asymmetric impacts, a saturated projection or a new covariance at a
saved point. New JAX parameter snapshots record the frozen set even
without a covariance. A central-value transfer with `--noFit --noHessian`
retains the saved selection for overlapping parameters. Older snapshots
without this information require you to check the selection yourself.
To fix an additional parameter at its saved value, pass the file with
`--externalPostfit` and the new freeze selection without `--noFit`.
The fitter then minimizes over the remaining parameters.

A zero saved variance
cannot represent a newly floating parameter in a fit without hard
constraints. The fitter recovers inverse curvature at the saved point. A partial covariance may
cover a scan target yet be incomplete for a histogram. If required rows
or curvature are unavailable, the program warns and omits the affected
histogram χ². A parameter-only snapshot with `--noFit` needs both Hessian
and EDM calculations enabled to recover its covariance. An incomplete
matrix is omitted from the saved output. Covariance-based impacts require
a complete covariance.

Use the same `--freezeParameters` selection when reusing a minimum.
Literal names take precedence, and other patterns match full names.
The result metadata records the resolved names. For stock Rabbit files
the reader recognizes frozen nuisance rows by the original freeze
patterns and the isolated prefit variance. It treats those parameters as
fixed. Changing the freeze selection requires a refit before a scan or
significance test.

When transferring a saved fit to a different observable with
`--noFit --externalPostfit`, the cards may have different parameters.
Histogram errors, covariance and variations use the saved covariance for
the common parameters and independent prefit variances for new floating
parameters. New frozen parameters stay fixed with zero variance. A missing
floating parameter without a prior contributes no uncertainty by default.
The program warns about this and lists up to eight affected names. Check
the priors before interpreting the errors. The transfer requires some
overlap and compatible freeze settings on the common parameters. The mixed matrix is never exported as a complete postfit
covariance or used for postfit histogram χ².

When using `--noFit --externalPostfit`,
leave Hessians enabled to recover the split into data and bin-by-bin
contributions, including the extra MC-stat term for de-biased fits. This works with or without a scan.
Use `--noChi2` to omit these tests.

For de-biased fits and ordinary fits with `--covMode sandwich`,
`--globalImpacts`, `--gaussianGlobalImpacts`, `--computeHistImpacts`
and `--computeHistGaussianImpacts` use inverse curvature to propagate
the input shifts. The reported sandwich covariance still sets parameter
uncertainties. The Gaussian impact groups describe individual input
sources and need not add in quadrature to that total. A saved sandwich
fit needs curvature information for these impacts. Use the original
curvature mode and leave Hessian calculations enabled.

With `--noPostfitProfileBB`, postfit histograms use the fitted parameters
and the bin-by-bin auxiliary centres, including after a reload. Traditional
parameter impacts (`--doImpacts`) use the same centres in the fixed-beta
Hessian that separates data and MC statistics. Every replica uses those
same centres. With profiling enabled, each replica holds its own conditional
optimum in this Hessian. The fit itself keeps its normal profiling.

For these fixed-beta histograms, the likelihood-based `binByBinStat`
group describes only the direct shift of the yields. The response through
the fitted parameters contributes to the remaining `stat` group. Use
`--computeHistGaussianImpacts` to propagate both effects of shifts in
the MC auxiliary observations. Here the port includes the direct yield
shift that stock Rabbit 180879f1 omits from the Gaussian group.

For a new fit, `--noHessian` disables postfit uncertainties and
covariance-dependent impacts. In ordinary profiled fits without constraints,
regularizers, external or unbinned terms, `--saveHists` still computes the
histogram χ² directly from the fitted scores. Use `--saveHists --noChi2`
for central histograms alone. In a second pass with `--externalPostfit FILE --noFit`,
a complete stored covariance can supply error bars. Leave Hessian
evaluation enabled for the full set of diagnostics. When the fit skips
the covariance, the saved parameter variances are NaN. For an ordinary
profiled score test, a parameter-only snapshot of the minimum also works
with `--noHessian` or `--noEDM`. Use the same model, observations and
frozen parameters. The test checks the score at the supplied point.
Incomplete transfers and changes to the recorded freeze selection do
not qualify for this exception.

The CLI writes NaN for the estimated distance to the minimum (`edmval`)
when it skips that check. This includes `--noHessian`, `--noEDM`, prefit
output and reuse of a saved point without a new evaluation. The centre
of each scan uses that same value. Other points retain their own EDM
when evaluated. Check the fit status before interpreting a minimum.

On high-statistics samples the optimizer can reach machine precision
while the absolute gradient is still large. With `--noHessian`, a fit
that stops this way checks the remaining distance using the optimizer's
curvature or a bounded number of Hessian-vector products. With
`--noEDM` and a covariance calculation it can reuse the distance already
computed there. The fallback requires a finite, nonnegative EDM below
0.00001. It keeps the reported EDM unavailable and respects an explicit
iteration limit. Unconstrained asymmetric impact refits under
`--noHessian` or `--noEDM` use the same bounded check on a precision
stop. A failed refit still gives a warning and a NaN shift.

For a precision stop without optimizer curvature, including a conditional
significance fit, the check evaluates the observed curvature for up to
1,024 floating parameters. From 256 parameters it batches the
Hessian-vector products for supported built-in models. The check uses
one direction at a time for external parameter models, including those
inside composite models, so callbacks need no batching rule for the
check. The temporary block occupies
at most 8 MiB, plus work space for the products and eigensolver. This
check does not compute a covariance. Above 1,024 floating parameters it
tries up to 512 conjugate-gradient iterations. Reaching that limit
with a finite step triggers a second solve for the correction with a
tolerance relative to the full score. A converged first solve can also
leave at least half of a small score component unresolved. In that
case Rabbit checks the residual in scaled coordinates and only solves
for a correction if the scaled check fails. This protects weakly
measured directions while retaining accurate solutions in models
with unit priors and a few strongly measured directions.

Scaling takes 48 products from a fixed sequence independent of toy
generation. For a diagonal Hessian the first two products multiplied
by their respective probe signs are identical. If their difference
exceeds half the larger norm, Rabbit can try one GMRES cycle in the
original coordinates. This can resolve a few strongly measured
combinations without changing the repeated curvature of unit priors.
The cycle uses up to 256 directions, with a 16 MiB limit on its basis
vectors. Rabbit skips the cycle if fewer than 80 directions fit.
When the initial solve converged, the target also accounts for the
largest diagonal scale. The result must pass the same distance and residual
checks as any other correction.

Even when GMRES reports convergence, a candidate with a small raw
residual can fail the scaled check. Rabbit then tries preconditioned
conjugate gradients from the original residual. If both the first CG
solve and GMRES reach their limits, Rabbit can keep a finite partial
correction as a starting point for the CG retry. This requires the
scaled check to pass and the residual norm to fall below 2% of its
value before GMRES. The CG target stays fixed and Rabbit checks the
combined step in both coordinate systems.

After all 512 initial iterations, the correction gets 1,024 products
including the GMRES allowance (one per
direction plus two for residuals). For a geometric standard deviation
of the diagonal scales above eight, Rabbit instead reserves the full
1,024 iterations for diagonally preconditioned conjugate gradients.
When the first solve converged with a weak component, GMRES can only
use products left over from the initial 512. That preserves the full
budget for 256 preconditioned iterations followed, on a finite
iteration-limit stop, by up to 768 iterations from zero without
preconditioning.
Whenever Rabbit estimates row scales the relative residual must be
at most 0.000001 in both original and scaled coordinates.
The distance always uses the original coordinates.

A small residual in each parameter can still hide a weak combination
such as the difference between two tightly correlated rates. For an
otherwise acceptable iterative solve, Rabbit searches the residual
for a direction that could lower the objective. It reserves 44 products
for the first two curvature checks and one to measure the direction
independently.
If 80 or more directions fit, it runs a GMRES cycle with at most
256 directions and a 16 MiB basis. Orthogonalizing the directions
keeps a weak component visible among strongly measured combinations.
The cycle targets the smaller of one millionth of the residual norm
and the distance-weighted floor used to start the search. After an
incomplete cycle Rabbit updates the residual at the minimum along
the verified direction. It projects new directions away from earlier
ones using their Hessian products and measures each gain independently.
When two free rates have the same effect, projection can leave only
their difference. Dividing by its nearly zero curvature can turn
roundoff in the score into a spurious decrease. After at least one
line minimum, Rabbit stops this extra search if both conditions hold
for the projected direction `d`, its fresh product `Hd` and the
remaining score `r`. With `u = eps**(2/3)` for double precision,
`|d · Hd| <= u ||d|| ||Hd||` and
`|d · r| sqrt(EDM / 1e-5) <= u ||d|| ||gradient||`.
This leaves the primary solver and the independent negative-curvature
checks in force.

The gains count toward the same threshold. After two partial cycles
Rabbit can divide the remaining work between two more. Short cycles
can leave room for further attempts, up to 12 cycles in total. The
saved directions and products share the 16 MiB basis limit. A small
admixture of a strongly measured rate can hide a weak difference of
two rates. If there is no space for another cycle and exactly two
entries of the last direction have at least half its peak magnitude,
Rabbit can spend one unused product on that signed pair with equal
magnitudes. It checks the gain against the updated residual, without
projecting this pair onto the earlier directions. The initial search
uses at most 1,025 products including the independent checks.

A short restart can run out of directions before it resolves another
weak combination. After at least three partial cycles, if neither
a further cycle nor the signed pair fits, Rabbit can grant a single
extension. The gains must sum to more than one millionth of the
distance threshold and the remaining score must still pass the
trigger for searching. The extension allows 518 products, enough
for two full cycles. It retains the earlier line minima, the overall
12-cycle limit, the 80-direction minimum and the 16 MiB basis limit.
If a material decrease still leaves an unresolved score after the
extension, Rabbit runs the curvature screens before spending any
remaining products on one last cycle. This cycle needs at least
83 products, including the independent check. Within GMRES it
subtracts `Hp (Hp · v) / (p · Hp)` from `Hv` for each saved
direction `p`, so strongly measured components need less work.
The gain still uses a fresh product with the original Hessian.
With less space or fewer products at the start, Rabbit uses at most
1,024 conjugate gradient
iterations targeting the same floor or half the residual norm,
whichever is smaller.

Even a partial direction can rule out the point if moving along it
would give a total quadratic decrease of at least `1e-5`. The search
can miss directions below the trigger or outside its budget. It never
changes the fitted point or substitutes a new step into the primary
distance or residual checks.

Before accepting a small distance, the matrix-free check searches for
negative curvature independently of the score. It first explores up to
eight directions after row scaling. If it uses all eight and the budget
permits, a second search explores up to 32 directions with one common
scale. This preserves the repeated curvature of independent unit priors
when a few combinations are strongly measured. Together these two
searches use at most 44 products. When both run to their limits and
the last product has norm below 1/32 of the largest absolute Ritz
value in the second search, Rabbit can also look for unequal prior
scales. It probes each half of the parameters and combines responses
that nearly cancel on the opposite half. For a diagonal plus low-rank
Hessian, this can reveal the diagonal part. Each coordinate keeps its
earlier scale if the estimated prior response is at most 64 times
machine epsilon times the largest probe response on that row. This
avoids amplifying cancellation noise on measured parameters without
a prior and keeps unused parameters harmless.

This optional search requires at most 8,192 floating parameters.
It uses up to 72 probes per half, 64 search directions and a final
confirmation. A row with a nonzero
response and no resolved prior can split another eigenvalue from
the repeated unit curvature. When the budget permits, Rabbit allows
one additional direction per such row, up to eight more. The three
curvature searches together use at most 261 products.

With many measured directions, 32 common-scale steps can end before
a negative mode becomes visible. The last product can still be large,
or the half-probes can fail to isolate the priors. In either case, if
both searches reached their limits and at least 520 products were
available when the curvature checks began, Rabbit can use a longer
common-scale search instead of the prior-scaled search. The same
8,192-parameter limit applies. This keeps 259 products available
for the final residual cycle. The longer search has at most 144
directions, reduced as needed to fit the half-probes and confirmation
within the 261 products. It stores two blocks of at most 72 vectors
each and computes the projected matrix as it goes. Each block uses
at most 4.5 MiB.

Every candidate needs a negative projected eigenvalue and an independent
negative curvature measurement in fit coordinates, both beyond eight
machine epsilons times the largest absolute projected eigenvalue. A
negative measurement smaller in magnitude than `1e-8` of that scale
must also exceed `1e-8` times the sum of the absolute terms in its
dot product. When either negative value is within the dense relative
tolerance of `1e-8`, Rabbit also tests the actual loss on both sides
of the point. It uses a step with predicted quadratic decrease `1e-5`
and rejects for this weak mode only if a finite loss falls by at least
`5e-6`. This allows a small remaining score along a curved family of
equivalent normalizations. The three searches together use at most six
trial loss evaluations. Running out of products during a check rejects
the point.
The solves, initial residual checks and first two curvature searches
share a limit of 1,586 Hessian-vector products. If at least 44 remain
after the distance checks, the optional third search can use up to
217 additional products. The overall ceiling is 1,803 without the
residual extension and 2,321 with it. The curvature screens take
priority over the last residual cycle. If that cycle is possible,
it uses only the products left after those screens. With fewer than 44 remaining, Rabbit keeps the
original eight-direction screen within the original budget.
These searches can miss a saddle
outside the sampled directions. If the iterative solve is inconclusive
and a dense Hessian fits in memory, retry with
`--minimizerMethod trust-exact` and omit
`--precondition`. On a GPU, also set `RABBIT_SCIPY_TRUST_EXACT=1` in the
environment. This selects the SciPy optimizer that returns its final
curvature in the fit coordinates.

Before using `--noFit --externalPostfit` with hard constraints, the
fitter checks the saved point against the current bounds, including
when a saved covariance is present. A zero gradient alone cannot
certify feasibility. If the point violates a bound, omit `--noFit` to
start a new fit there. `--constraintActiveTol` controls covariance
classification only and cannot waive this check.

When `--noFit` recalculates the EDM, it checks the distance to the
minimum in the local quadratic approximation. For ordinary fits with
score projection the limit is 0.01 standard deviations. For fits using
the residual covariance, including MC-corrected fits and models with
external terms, the limit is 0.0001. A residual with a small variance
can magnify a shift along a fitted direction. This check also applies
when writing a result for later reuse without plotting it immediately.
A larger distance or an invalid EDM sets `status=1`
and `covstatus=0`, warns and omits the profiled histogram χ². The CLI
skips postfit histogram χ², the saturated goodness of fit and
`--computeSaturatedProjectionTests` whenever the nominal fit has
nonzero status. Parameters, predicted histograms and prefit tests
remain available for diagnosis.
Refit interrupted runs or incomplete snapshots before using their postfit
statistics. Reloading a complete covariance alone does not check that
the original fit converged on this dataset.

New optimizer snapshots record `converged` only after the fit passes
its final convergence check. A `periodic` checkpoint records an iterate
while the optimizer is running. Use it or a `warm_start`, `unchecked` or
`stopped` checkpoint to restart the fit. Copying any of these checkpoints
with `--noFit` without checking the EDM retains a nonzero status. Only
`converged` and legacy snapshots with no label pass this label check.
This protects restarts from stock failures such as `minimizer-failed`
and `signal-SIGTERM`. Older snapshots could be labeled `converged` after
reaching the iteration limit.

For hard constraints, `trust-constr` writes the final point to
`--snapshotFile` and saves intermediate points when `--snapshotInterval`
is positive (in hours). The file contains the fitter's parameter values
after undoing any preconditioning, including the original frozen values.
If the fit requests a dense postfit Hessian, the solver saves the final
point as `unchecked` before building that matrix. This gives you a
restart point even if the curvature calculation fails. A completed fit
replaces the checkpoint with its final status. A profile scan leaves
this file intact.

With `--prefitOnly`, the fitter omits parameter impacts and keeps
requested prefit histogram impacts. Scans and significances need a
postfit point. The CLI omits significance if the nominal fit failed.
If a fit at zero signal fails, it omits only that signal's significance
and logs a warning. The Python API raises `ProfileFitError` for failed
fits in `significance` and failed refits in `profiled_nll_at_poi`.

The one-dimensional `--scan` output includes `nll_scan_<parameter>` for
`rabbit_plot_likelihood_scan.py`. Its `scan` axis stores the grid coordinates
as strings and its values are signed differences in negative log likelihood.
The CLI includes the fitted minimum and rounds even point counts up to the
next odd number. For MC-stat corrections with a non-curvature covariance,
`nll_scan_unadjusted_<parameter>` also keeps the original profile. The JAX
`scans` dictionary and `JaxFitter.nll_scan` retain the nonnegative twice-NLL
statistic. The Python method returns the exact point count requested.
Use a positive `--scanPoints` count and a finite positive `--scanRange`.
The scan needs a postfit variance for each requested parameter. To reuse
saved variances with `--noHessian`, supply `--noFit --externalPostfit FILE`.
Adjusted MC-stat scans still require the curvature calculation.

With `--mcStatDebias kfold` the reader stores dense fold responses and
sparse fold differences of
4 GiB or more in lossless host blocks by default. It reads the HDF5 dataset
once, then decodes small ranges during protection and hybrid packing.
The reader uses LZ4 when available and falls back to zlib. Host memory still
depends on the compressed data, full-sample response and packed buffers.
Use `--foldReadMode dense` for the original array layout or
`--foldReadMode compact` to use blocks for smaller cards. Python callers
get NumPy arrays by default and can opt in via
`FitInputData(path, fold_read_mode="auto")`. For sparse cards the packer
keeps only observed cells with separate fold responses. Their support is
unchanged on disk. With a positive `--mcStatFoldMaxDeviation` the CLI caches
FP64 lengths of wide sparse response rows during compression, up to 64 MiB.
Python callers can request the same optimization with `cache_fold_norms=True`.
Both read modes use FP64 for the decision, including on float32 input.
Legacy multi-group cards keep their existing layout.

Run your existing `rabbit` commands or Python imports unchanged:

```bash
rabbit_text2hdf5.py datacard.txt -o out/
rabbit_fit.py out/datacard.hdf5 -t 0 -1 --doImpacts --globalImpacts --unblind -o out/
```

```python
from rabbit import fitter, inputdata, io_tools
from rabbit.param_models.helpers import load_model
```

`rabbit_fit.py` writes the standard `fitresults*.hdf5` layout consumable by upstream print/plot scripts and `rabbit.io_tools.get_fitresult`.

---

## External / Non-JAX Parameter Models & User Constraints

Custom `ParamModel`s and `Constraints` subclasses can be loaded directly from the CLI by dotted import path (`--paramModel mypkg.models.MyModel ...`, `--constraints mypkg.cons.MyConstraint ...`).

When wrapping an external or non-JAX forward model (e.g. a NumPy, C++, or external library evaluator) inside a `ParamModel`:

1. **Use `jax.pure_callback` under `@jax.custom_jvp` — not `@jax.custom_vjp`.** Trust-region solvers (`trust-krylov`, `trust-ncg`, `trust-constr`) compute Hessian-vector products via forward-over-reverse autodiff (`jax.jvp(jax.grad(...))`). JAX cannot differentiate forward-mode (`jvp`) through a `custom_vjp` rule.
2. **Set `vmap_method="sequential"` on `jax.pure_callback`** (or override `compute_batched`) so batched evaluations (`compute_batched` via `jax.vmap`) work without raising a `vmap` error.
3. **Keep the primal differentiable in `defjvp`:** call `val = ext_fn(p)` for the primal output and guard a first-order Jacobian callback with `jax.lax.stop_gradient(p)` (yielding exact gradients and Gauss-Newton HVPs; use a nested `custom_jvp` on the Jacobian if exact second-order external curvature is required).

```python
import jax
import jax.numpy as jnp

@jax.custom_jvp
def external_rates(p):
    out_spec = jax.ShapeDtypeStruct((nbins, nproc), jnp.float64)
    return jax.pure_callback(host_eval_rates, out_spec, p, vmap_method="sequential")

@external_rates.defjvp
def _external_rates_jvp(primals, tangents):
    (p,), (t,) = primals, tangents
    val = external_rates(p)
    jac_spec = jax.ShapeDtypeStruct((nbins, nproc, p.shape[0]), jnp.float64)
    jac = jax.pure_callback(
        host_eval_jac, jac_spec, jax.lax.stop_gradient(p), vmap_method="sequential"
    )
    return val, jnp.einsum("bpk,k->bp", jac, t)
```

The constrained solver rescales each row by a power of two from its
derivatives in floating parameters. For a violated row whose
value and nearest bound are both smaller in magnitude than that unit,
the solver checks one linear step towards the bound. If the remaining
difference exceeds both 10% of the original violation and an allowance
for roundoff, it reduces the unit to keep the violation visible. It does
the same for a nonfinite trial value. The probe uses only floating
coordinates and never replaces the current point. This avoids taking
tiny steps along an almost satisfied curved equality. The same rule
applies at startup and at each rescaling. While the point is infeasible and
on the first step back into the allowed region, the solver checks for
slopes that rise or fall by a factor of 16 or more. It can restart with
local row scales up to eight times within the same iteration budget.
On a warm start, a violated inequality keeps SciPy's initial slack so
the fit can move into the interior. Units stay fixed within each SciPy
call. The final point has to pass the same feasibility check in the
original units as a saved fit. For rows with zero initial derivative
it considers the value, the nearest nonzero bound
and the size of individual terms before cancellation. Feasibility
checks at frozen and saved points include a roundoff allowance of
`1e-12` times the sum of `|xᵢ ∂c/∂xᵢ|`, including frozen coordinates.
When coordinates differ, the check takes the larger of the sums in
fitter and physical coordinates. An additive offset can make individual
terms nonzero even at a fitted value of zero.
This allows a relation such as `0.1 + 0.2 − 0.3 = 0` without giving
a small constraint an absolute tolerance in unrelated units.
A row such as `x² ≤ 1` stays in the fit at `x = 0`.
Only rows known to be constant in the free parameters can be dropped,
after a feasibility check. The solver uses a small initial
barrier on cold starts so a binding inequality can reach its boundary.
The reported values, derivatives and multipliers stay in the input units.

A profile scan starts each fit at the nominal point. A bound that holds
there can become inactive as the scanned parameter moves. After a
successful solve, Rabbit checks the sign of each multiplier against
the nearer endpoint. A small slack can hide a wrong sign even for a
sum over many parameters or a very wide preconditioned parameter.
With multiplier `v`, gap `s` and derivative row `J` in solver coordinates,
Rabbit checks forces `|v| max|J|` above the gradient tolerance when
multiplying by `s² / (||J||² + s²)` brings them within 32 times that
tolerance. If SciPy stopped on the step-size limit (`xtol`), the
gradient can still exceed the tolerance. In that case Rabbit checks
every wrong-sign force above the gradient tolerance, even farther
inside a bound.

For these rows Rabbit removes their multipliers from the gradient
and estimates the distance to the free solution in objective units
using at most 512 Hessian-vector products per check. A signed probe
scales the conjugate gradient solve, which can take up to 510 iterations
on strongly correlated parameters. An independent product checks the equation
to relative precision `1e-6`. An estimated decrease of at least `1e-6`
or a failed check triggers one restart with fresh slacks, allowing for
the preconditioned row lengths. This uses the remaining iterations and
keeps all constraints. With no budget left, a failed check after the
restart, or a remaining decrease of at least `1e-5` on these rows
after the restart, Rabbit marks the fit unsuccessful.

A barrier refinement can reverse a multiplier so that it points
toward an infinite endpoint. If no finite gap triggers a correction,
Rabbit checks the signs again in the refined coordinates, using the
same `1e-5` distance limit. A failed check requires a verified local
correction within the remaining iterations. Otherwise the fit fails.

On a warm start with one releasing inequality, a full restart with
fresh slacks can move a narrow parameter far from a nearby minimum.
If the warm solve succeeded but the row still needs release after
the usual release steps, Rabbit first tries the local correction
described below. It also tries the correction after a warm `xtol`
stop with a suspect force or an optimality residual above tolerance.
Even a multiplier with the expected sign can hide an interior minimum.
If the fit cannot finish the correction or restart, a feasible trial
that reduces the loss by at least `1e-5` rules out convergence at the
old point. An uncommitted trial consumes no optimizer iteration. It must stay strictly inside the bound and cannot
increase the loss. Otherwise the full release leg still runs.

An interior solution can pass the optimizer's gradient check even when
a bound on a narrow parameter is still several hundredths of a standard
deviation away. If the magnitude of a multiplier times its slack exceeds
`1e-8`, the solver makes one further attempt with tighter barrier and
gradient settings. It scales the variables using the local barrier
curvature, after any requested preconditioning. This uses the remaining
iteration budget and requires no dense Hessian. If a single inequality
still fails the test, the fit can spend one remaining iteration on a
local Newton step to the bound or into the interior. The free Newton
step predicts whether the correction will reach the bound, including
correlations between parameters. If the free solve fails, Rabbit can
still try a step to a bound when the normal has positive curvature
and the predicted minimum in that direction lies beyond the bound.
At a binding bound, the row must keep its derivative. The slack limit
is `1e-12` times the sum of the absolute linear terms in floating
coordinates at the trial point. Near zero, the solver also allows
for cancellation in the step. It uses the larger of that limit and
eight machine epsilons times the larger of that sum at the start
of the step and the absolute value of the selected endpoint. This
accounts for roundoff when a fixed offset remains in both the bound
and the constraint value after the floating terms cancel.
The extra allowance is capped at `1e-8` times the largest absolute
floating derivative. The multiplier times slack cannot exceed
`1e-8` in magnitude.

If the remaining gradient is large, the fit can spend one more
available iteration on a tangent step at a binding bound or a free
step in the interior. The latter must satisfy the bound and bring
the full gradient norm below `1e-6`. A second free step must solve
the Newton equation to relative precision `1e-6` and have both squared
distance estimates at least `1e-16`. After barrier refinement, a tiny
second free step may raise the computed loss by at most `1e-5` to
allow for rounding. In that case the final loss must be no greater
than before the two steps. Warm releases still require each step
to keep or reduce the loss.
The fit checks both steps and the total displacement before
recording either. After each step with a small residual, Rabbit
also checks the Newton equation along the binding face, or in all
floating directions for an interior endpoint, to relative
precision `1e-6` and requires a remaining decrease below `1e-5`.
Even when the gradient is small, the first step may need a second
one if both distance estimates indicate a larger remaining decrease.
Without a spare iteration this correction rolls back. A large residual
score can already correspond to a negligible distance on a narrow
parameter, including in the interior. The solver can keep the first
step if the Newton equation in the remaining directions passes an
independent residual check at `1e-6` relative precision and the
remaining distance is below `1e-8` standard deviations.
If projection nearly cancels a score, Rabbit subtracts a multiple of
the original constraint row and projects again. This preserves small
forces along the face even when the normal force is much larger.
For a binding row involving 2 to 64 floating parameters, the solver
also checks for cancellation at each trial endpoint. When roundoff
in the normal force could affect the tangent equation at its relative
tolerance, it differentiates the loss directly along the face. Pairing
each coefficient with the largest one takes at most 63 directional
derivatives per endpoint before cross-checks. When many bins
contribute to the loss, their rounding errors can exceed the tolerance
based on the much smaller net gradient. On the first disagreement
Rabbit checks the opposite direction and keeps the original projected
score if the two finite slopes agree up to sign. Sparse GPU reductions
can sum bins in a different order on each call. If the two slopes
have opposite signs and their mismatch is within the local CG accuracy
scale (1e-9 times the larger gradient contribution along the pair),
Rabbit can repeat each direction up to four times. One repeat must
confirm an original slope in the opposite direction within 32 machine
epsilons in relative terms. Nonfinite results, sign changes, variation
above the local limit or a failed cross-check reject the correction.
This takes at most 72 directional derivatives per endpoint including
all checks. When just two parameters float
and both enter the bound, a single contrast spans the tangent space.
After a direct score check Rabbit also computes the curvature along that
contrast and checks the resulting Newton step with a second directional
product. This avoids losing the contrast in a much larger normal
response. Larger rows and custom reverse rules without forward
derivatives keep the projected gradient check.
A second tangent step can carry the first step's observed slack plus
roundoff from the second update. Their sum remains subject to the
same slope cap and multiplier check.
Each linear solve can use up to 128 Hessian-vector products. An interior
correction gets at most three solves. A binding correction can use four
for the free prediction, two tangent steps and the endpoint check.
Including the shift and independent checks, each correction attempt
uses at most 517 products. The larger per-solve limit helps when
roundoff makes conjugate gradients revisit directions in correlated
fits. The optimizer iteration limit still applies. A failed
warm attempt still allows refinement after the full release leg.
The fit checks the
step size, feasibility, loss, multiplier sign and gradient at each trial point.
The displacement must be below one local standard deviation. For a
predicted gain or quadratic step cost of at least `1e-5`, the observed
gain must reach at least half of the prediction.

Small errors in a multiplier can leave an apparent gap at a minimum.
After refinement, a fit with a remaining gap must have a nonnegative
tangent EDM below `1e-5`. Without a postfit Hessian, Rabbit checks any
remaining gap above `1e-5` in loss units by dropping the corresponding
multipliers and keeping the other forces, including equalities. The
estimated decrease must be below `1e-5` using the same 512-product
distance check as for a wrong sign. With several gaps, the check adds
the sum of `|multiplier| × slack` for the retained inequalities to the
estimated decrease. If the retained terms still sum to at least
`1e-5`, Rabbit releases further forces in order of increasing
`|multiplier| / slack` in solver row units until the remaining sum
is below the limit. Tied ratios are released together. This keeps
strong forces at nearly binding bounds while discarding small forces
on slack bounds. Forces pointing to missing endpoints are always
released in this multiple-gap check. Other inactive inequalities can
still carry small residual forces. If the measured distance is too
large and another inequality carries a force, Rabbit can check the
distance without any inequality forces. Each check can need the same
long chain of correlated parameters, so each has its own limit of
512 products (1,024 in total). Both keep the equality forces.
A failed solve, an infeasible solution or a budget too small to run
the refinement still fails.

By default, the fit and covariance recovery count a bound as reached
within `1e-5` of its local unconstrained standard deviation. If the
released covariance is unavailable, the tolerance is `1e-5` times
the norm of that row's gradient in floating parameters.
`--constraintActiveTol VALUE` specifies an absolute tolerance in the
original units of every row. For example, `--constraintActiveTol 1e-5`
selects the previous CLI tolerance. Direct calls to
`face_held_covariance` retain their absolute default and accept
`active_tol=None` for the new rule.

When a constraint binds, the gradient can point across the boundary
even at a minimum. The constrained EDM uses the gradient along the
active faces and the inverse Lagrangian curvature in those directions.
Removing the normal force before projection avoids cancellation when
the constraint multipliers are large. This applies to a one-pass fit
and to covariance recovery from saved parameters.

For nearly parallel bounds, the fitter solves for the multipliers
in a rescaled basis and refines them before testing their signs.
The same singular value threshold controls both this refinement and
the tangent basis. This reduces errors in the active set when the
gradient has a component along the bounds. If different units make independent bounds appear
dependent, the fitter retries the rank check after rescaling each row by
a power of two. It uses the new basis if the rank increases, including
when some of the equations repeat. For dependent bounds it minimizes
the norm of the multipliers in the original units. It selects independent
directions within the numerical row space, measuring the size of
each remaining normal in that space with its original input units.
It solves for the multipliers by QR and uses the same rank cutoff
on the scaled rows as the tangent basis.
It also uses the
recovered rank for parameter groups and for releasing one bound at
a time. Repeating a constraint leaves the number of fixed directions
within a parameter group unchanged. For example, two copies of
`x + y = 0` still allow `x` to vary when `y` can compensate.
If nearly dependent equalities gain rank after scaling, the
fitter warns about input precision. Check whether each equality is
intentional. Remove redundant equations at the source, since rounded
copies can describe a different feasible set. Each `release_dnll`
estimates how much the local quadratic loss can fall when one bound
is removed while the others remain held. The fitter rescales independent
combinations of nearly parallel rows to evaluate the covariance along
their intersection. A bound has zero individual gain if removing it
leaves the same rank, even when releasing all bounds has a large effect.

For expensive external callbacks under constrained `trust-constr` fits, you can skip the final dense Hessian and post-fit covariance during minimization with `--noHessian --noEDM` (checking convergence directly from `minimizer_status` / `minimizer_result` in `fitresults.hdf5`), then run a second pass with `--externalPostfit <pass1.hdf5> --noFit` to compute post-fit uncertainties.

---

## Re-Verifying & Regenerating Kernels

You do **not** need Verus or Rust installed just to run fits (the verified `_verified_kernels.py` is committed and CI-checked). If you modify any kernel formula in `verus/src/`, re-verify and regenerate:

```bash
bash verus/build.sh                                      # verifies with Verus & regenerates _verified_kernels.py
bash verus/build.sh rabbit_jax/_verified_kernels.py --check  # checks byte-for-byte identity
```

To check the standalone Lean 4 real-analysis proofs (`152` theorems, `0 sorry`):

```bash
cd proofs && lake build
```

---

## What Is Proved vs. Trusted (TCB)

| Layer | Status | Scope |
| --- | --- | --- |
| `verus/src/{ir,proofs,kernels}.rs` | **Formally verified (Verus + Z3, `226 verified, 0 errors`)** | SSA well-scopedness, static rank/broadcast soundness, AD/NaN-safety guards (`ClippedExp`, `DoubleWhereSqrt`, `SafeLog`, `SafeLog1p`, `SafeDiv`), `RabbitHalf` $C^2$ continuity & antisymmetry, Baker–Cousins 5th-order Taylor sum-of-squares non-negativity, `solve_quad_eq` root & positivity, Barlow–Beeston KKT stationarity, Asimov fixed points, and Schur-complement identities across all 27 kernels. |
| `proofs/` | **Formally verified (Lean 4, `152` theorems, `0 sorry`)** | Continuous real-analysis theorems for the likelihood, morphing, and HVP mathematics. |
| `verus/src/emit_jax.rs` | **Trusted (TCB, ~180 lines)** | Pure 1-to-1 AST-to-JAX syntax pretty-printer containing zero physics formulas. |
| JAX / XLA, SciPy, NumPy, HDF5, CLI orchestration (`rabbit_jax/`, `rabbit/`, `bin/`) | **Trusted runtime & tested 1:1** | Array/autodiff execution, `scipy.optimize` (`trust-exact`/`trust-krylov`/`trust-constr`), HDF5 I/O, `ParamModel`s, MC-stat debiasing, blinding, scans, toys. |

---

## Parity & Verification Evidence

- **58 / 58 (100%)** non-TF-internal upstream `WMass/rabbit` test suites matched live against unmodified TensorFlow `WMass/rabbit@cc42af608d3bc76c75577c41a3d4070c9771b828` (see [`results/parity-report.md`](results/parity-report.md)).
- **12 / 12** dense & sparse likelihood/BB-stat modes verified against the TF reference baseline (`max |Δx| = 0.00e+00`, `max |Δimpact| = 0.00e+00`, `max |ΔNLL| = 1.55e-15`).
- **3 real multi-channel CMS workspaces** (`328`, `375`, `545` systematics): max fitted error difference `1.60e-10`–`3.93e-13`, max grouped-impact difference `1.30e-11`–`4.97e-15` across up to `549` groups, zero TensorFlow imported.
- **Not included:** Custom TensorFlow-internal subclasses (`tf.function` retracing hooks, `tf.SparseTensor` XLA fallbacks).

---

## CPU Performance vs. Upstream TensorFlow `WMass/rabbit`

Measured side-by-side on CPU (4 threads, Intel Xeon Silver 4216, identical HDF5 workspaces, `WMass/rabbit@cc42af6`):

| Benchmark | Upstream TF `rabbit` | `rabbit-verus-jax` | Speedup |
| --- | ---: | ---: | ---: |
| 328 systs (`302` bins), cold CLI + impacts | `55.77 s` | **`15.76 s`** | **`3.54×`** |
| 375 systs (`943` bins), cold CLI + impacts | `51.15 s` | **`14.13 s`** | **`3.62×`** |
| 545 systs (`1,448` bins), cold CLI + impacts | `55.81 s` | **`18.72 s`** | **`2.98×`** |
| 375 systs, cold init + first `minimize()` (no import) | `14.68 s` | **`3.57 s`** | **`4.11×`** |
| 375 systs, warm `minimize()` (scans / toys) | `2.89 s` | **`0.39 s`** | **`7.41×`** |

*(GPU and 5,000+ systematic workspaces have not been benchmarked head-to-head yet.)*

---

## License

Apache License 2.0 (see [`LICENSE`](LICENSE)), matching upstream `WMass/rabbit`.
