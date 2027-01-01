[← Back to Verification Summary](../README.md)

# Other Verified Formulas — `Rabbit (Profile Likelihood Fits)`

> **127 Verus-emitted formulas** (`_verified_kernels.py`). Verus proves structural IR well-formedness and byte-checked code generation; physics correctness and gradients are verified numerically by `verikon`.

**Symbols:** $\eta$: Rapidity evolution exponent · $x_{\mathrm{phys}}$: Constrained physical nuisance parameter · $x_0$: Nominal (prior mean) nuisance value · $w_c$: Constraint weight (inverse prior variance) · $\mu$: Renormalization / factorization scale

## `shared_mu_scale`
*`1 + (r - 1) * mask`.*

$$
f(r, \mathrm{mask}) = 1 + \left(r - 1\right) \cdot \mathrm{mask}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_shared_mu_scale`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mixture_weights`
*`concat([param, 1 - param])`.*

$$
f(\mathrm{param}) = \mathrm{concatenate}\!\left(\left[\mathrm{param},\; 1 - \mathrm{param}\right]\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mixture_weights`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `axis_coord_unit`
*`(centers - x_lo) / max(x_hi - x_lo, 1e-6)`.*

$$
f(\mathrm{centers}, x_{\mathrm{lo}}, x_{\mathrm{hi}}) = \frac{\mathrm{centers} - x_{\mathrm{lo}}}{\max\!\left(x_{\mathrm{hi}} - x_{\mathrm{lo}}, 1e-06\right)}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_axis_coord_unit`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `axis_coord_sym`
*affine map `[x_lo, x_hi] -> [-1, 1]`.*

$$
f(\mathrm{centers}, x_{\mathrm{lo}}, x_{\mathrm{hi}}) = \frac{2 \cdot \left(\mathrm{centers} - x_{\mathrm{lo}}\right)}{x_{\mathrm{hi}} - x_{\mathrm{lo}}} - 1
$$

- **Edge-case / AD guards:** when $x_{\mathrm{hi}} - x_{\mathrm{lo}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_axis_coord_sym`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `axis_exp_eval`
*`exp(clip(ln_ampl + slope * x_m, -500, 500))`.*

$$
f(ln_{\mathrm{ampl}}, \mathrm{slope}, x_{\mathrm{m}}) = \exp\!\left(\operatorname{clip}\!\left(ln_{\mathrm{ampl}} + \mathrm{slope} \cdot x_{\mathrm{m}}, -500, 500\right)\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_axis_exp_eval`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `axis_exp_poly_accum`
*`acc + coeff * basis`.*

$$
f(\mathrm{acc}, \mathrm{coeff}, \mathrm{basis}) = \mathrm{acc} + \mathrm{coeff} \cdot \mathrm{basis}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_axis_exp_poly_accum`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `axis_exp_poly_rate`
*`exp(clip(expo, -500, 500))`.*

$$
f(\mathrm{expo}) = \exp\!\left(\operatorname{clip}\!\left(\mathrm{expo}, -500, 500\right)\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_axis_exp_poly_rate`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `axis_bernstein_eval`
*`softplus(c0)*(1-x) + softplus(c1)*x`.*

$$
f(\mathrm{raw}_{\mathrm{c0}}, \mathrm{raw}_{\mathrm{c1}}, x_{\mathrm{m}}) = \mathrm{softplus}\!\left(\mathrm{raw}_{\mathrm{c0}}\right) \cdot \left(1 - x_{\mathrm{m}}\right) + \mathrm{softplus}\!\left(\mathrm{raw}_{\mathrm{c1}}\right) \cdot x_{\mathrm{m}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_axis_bernstein_eval`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `chebyshev_recurrence_step`
*`2 * x * T_{k-1} - T_{k-2}`.*

$$
f(x_{\mathrm{coord}}, t_{\mathrm{prev1}}, t_{\mathrm{prev2}}) = 2 \cdot x_{\mathrm{coord}} \cdot t_{\mathrm{prev1}} - t_{\mathrm{prev2}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_chebyshev_recurrence_step`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `gram_schmidt_project_step`
*`v - (v·u / safe(u·u)) * u`.*

$$
\begin{aligned}
t_{1} &= \sum \left(u_{\mathrm{vec}}^2\right) \\
f(v_{\mathrm{vec}}, u_{\mathrm{vec}}) &= v_{\mathrm{vec}} - \frac{\sum \left(v_{\mathrm{vec}} \cdot u_{\mathrm{vec}}\right)}{t_{1}} \cdot u_{\mathrm{vec}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gram_schmidt_project_step`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `abcd_predict_d`
*`a * c / where(b == 0, 1e-10, b)`.*

$$
f(a, b, c) = \frac{a \cdot c}{b}
$$

- **Edge-case / AD guards:** when $b = 0$, returns $1e-10$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_abcd_predict_d`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `abcd_mc_factor_d`
*.*

$$
f({m_c}_{\mathrm{a}}, {m_c}_{\mathrm{b}}, {m_c}_{\mathrm{c}}, {m_c}_{\mathrm{d}}) = \frac{{m_c}_{\mathrm{a}} \cdot {m_c}_{\mathrm{c}}}{{m_c}_{\mathrm{b}} \cdot {m_c}_{\mathrm{d}}}
$$

- **Edge-case / AD guards:** when ${m_c}_{\mathrm{b}} = 0$, returns $1$ (AD-safe); when ${m_c}_{\mathrm{d}} = 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_abcd_mc_factor_d`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `extended_abcd_predict_d`
*.*

$$
f(a, b, c, ax, bx) = \frac{c \cdot ax \cdot b^2}{bx \cdot a^2}
$$

- **Edge-case / AD guards:** when $bx = 0$, returns $1e-10$ (AD-safe); when $a = 0$, returns $1e-10$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 5 inputs
- **Navigate:** [`verus/src/kernels.rs::build_extended_abcd_predict_d`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `extended_abcd_mc_factor_d`
*.*

$$
f({m_c}_{\mathrm{a}}, {m_c}_{\mathrm{b}}, {m_c}_{\mathrm{c}}, {m_c}_{\mathrm{d}}, {m_c}_{\mathrm{ax}}, {m_c}_{\mathrm{bx}}) = \frac{{m_c}_{\mathrm{c}} \cdot {m_c}_{\mathrm{ax}} \cdot {m_c}_{\mathrm{b}}^2}{{m_c}_{\mathrm{bx}} \cdot {m_c}_{\mathrm{a}}^2 \cdot {m_c}_{\mathrm{d}}}
$$

- **Edge-case / AD guards:** when ${m_c}_{\mathrm{bx}} = 0$, returns $1$ (AD-safe); when ${m_c}_{\mathrm{a}} = 0$, returns $1$ (AD-safe); when ${m_c}_{\mathrm{d}} = 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 6 inputs
- **Navigate:** [`verus/src/kernels.rs::build_extended_abcd_mc_factor_d`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `smooth_abcd_exp_eval`
*`exp(clip(params_mat @ basis_mat, -500, 500))`.*

$$
f(\mathrm{params}_{\mathrm{mat}}, \mathrm{basis}_{\mathrm{mat}}) = \exp\!\left(\operatorname{clip}\!\left(\mathrm{params}_{\mathrm{mat}} \, \mathrm{basis}_{\mathrm{mat}}, -500, 500\right)\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_smooth_abcd_exp_eval`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_log_normal_q`
*.*

$$
f(\mathrm{norm}_{\mathrm{obs}}, \eta) = \mathrm{norm}_{\mathrm{obs}} \cdot \exp\!\left(\operatorname{clip}\!\left(\eta, -500, 500\right)\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_log_normal_q`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_log_normal_dq`
*.*

$$
f(q, \eta) = \begin{cases} q, & \left(\eta > -500 \land \eta < 500\right) \\ 0, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_log_normal_dq`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_prior_grad`
*.*

$$
f(\mathrm{grad}_{\mathrm{phys}}, x_{\mathrm{phys}}, x_0, w_c) = \mathrm{grad}_{\mathrm{phys}} + w_c \cdot \left(x_{\mathrm{phys}} - x_0\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_prior_grad`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_chain_grad`
*.*

$$
f(\mathrm{phi}_{\mathrm{d1}}, \mathrm{grad}_{\mathrm{phys}}) = \mathrm{phi}_{\mathrm{d1}} \cdot \mathrm{grad}_{\mathrm{phys}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_chain_grad`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_chain_hess`
*.*

$$
f(\mathrm{phi}_{\mathrm{d1}}, \mathrm{hess}_{\mathrm{phys}}) = \mathrm{phi}_{\mathrm{d1}} \cdot \mathrm{hess}_{\mathrm{phys}} \cdot \mathrm{phi}_{\mathrm{d1}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_chain_hess`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_symmetrize`
*`0.5 * (H + H^T)`.*

$$
f(\mathrm{hess}_{\mathrm{mat}}) = \frac{1}{2} \cdot \left(\mathrm{hess}_{\mathrm{mat}} + \mathrm{hess}_{\mathrm{mat}}.\mathrm{T}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_symmetrize`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `continuous_m_penalty_kernel`

$$
f(x_{\mathrm{vec}}, \mathrm{hess}_{\mathrm{m}}) = -\frac{1}{2} \cdot \mathrm{einsum}\!\left(i,ij,j->, x_{\mathrm{vec}}, \mathrm{hess}_{\mathrm{m}}, x_{\mathrm{vec}}\right)
$$

## `mcstat_bb_noise_scale`
*AD-safe noise scale.*

$$
\begin{aligned}
t_{1} &= \left(\left(\mathrm{sumw} \neq 0 \land sumw2 > 0\right) \land \mathrm{betamask} = 0\right) \\
f(\mathrm{norm}_{\mathrm{val}}, \mathrm{sumw}, sumw2, \mathrm{betamask}) &= \begin{cases} \frac{\sqrt{sumw2}}{\mathrm{sumw}} \cdot \mathrm{norm}_{\mathrm{val}}, & t_{1} \\ 0, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $sumw2 \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_bb_noise_scale`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_bb_compensator_log`
*.*

$$
\begin{aligned}
t_{1} &= \frac{\begin{cases} \mathrm{dref} + u_{\mathrm{sq\_sum}}, & \mathrm{vref} > 0 \\ 1, & \text{otherwise} \end{cases}}{\mathrm{vref}} \\
t_{2} &= \left(\mathrm{vref} > 0 \land t_{1} > 0\right) \\
f(u_{\mathrm{sq\_sum}}, \mathrm{dref}, \mathrm{vref}) &= \frac{1}{2} \cdot \sum \left(\begin{cases} \ln\!\left(t_{1}\right), & t_{2} \\ 0, & \text{otherwise} \end{cases}\right)
\end{aligned}
$$

- **Edge-case / AD guards:** when $\mathrm{vref} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_bb_compensator_log`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_bb_compensator_fold`
*.*

$$
f(u_{\mathrm{sq\_sum}}, \mathrm{dref}, \mathrm{vref}) = \frac{1}{2} \cdot \sum \left(\mathrm{dref} \cdot \left(\frac{1}{\mathrm{vref}} - \frac{1}{\mathrm{dref} + u_{\mathrm{sq\_sum}}}\right)\right)
$$

- **Edge-case / AD guards:** when $\mathrm{vref} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_bb_compensator_fold`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `fold_bound_taper`
*`x / (1 + (x/kappa)^2)` bounded in `[-k/2, k/2]`.*

$$
f(x_{\mathrm{dev}}, \mathrm{kappa}) = \begin{cases} \frac{x_{\mathrm{dev}}}{1 + \left(\frac{x_{\mathrm{dev}}}{\mathrm{kappa}}\right)^2}, & \mathrm{kappa} > 0 \\ x_{\mathrm{dev}}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_fold_bound_taper`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `fold_bound_tanh`
*`kappa * tanh(x / kappa)`.*

$$
f(x_{\mathrm{dev}}, \mathrm{kappa}) = \begin{cases} \mathrm{kappa} \cdot \tanh\!\left(\frac{x_{\mathrm{dev}}}{\mathrm{kappa}}\right), & \mathrm{kappa} > 0 \\ x_{\mathrm{dev}}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_fold_bound_tanh`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_jackknife_combine`
*.*

$$
f(l_{\mathrm{full}}, l_{\mathrm{a}}, l_{\mathrm{b}}, w_{\mathrm{full}}, w_{\mathrm{a}}, w_{\mathrm{b}}) = w_{\mathrm{full}} \cdot l_{\mathrm{full}} - w_{\mathrm{a}} \cdot l_{\mathrm{a}} - w_{\mathrm{b}} \cdot l_{\mathrm{b}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 6 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_jackknife_combine`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `kfold_u_stat_diag_weights`
*`where(var_tot > 0, 1 / safe(var_tot), 0)`.*

$$
f(\sigma_{\mathrm{tot}}^2) = \frac{1}{\sigma_{\mathrm{tot}}^2}
$$

- **Edge-case / AD guards:** when $\sigma_{\mathrm{tot}}^2 \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_kfold_u_stat_diag_weights`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_scan_adj_ratio`
*`where(den > 0, num / safe(den), 1.0)`.*

$$
f(\mathrm{num}, \mathrm{den}) = \frac{\mathrm{num}}{\mathrm{den}}
$$

- **Edge-case / AD guards:** when $\mathrm{den} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_scan_adj_ratio`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_debias_sigma`
*`sqrt_safe(max(var_reported - var_curv, 0))`.*

$$
\begin{aligned}
t_{1} &= \max\!\left(\mathrm{var}_{\mathrm{reported}} - \mathrm{var}_{\mathrm{curv}}, 0\right) \\
f(\mathrm{var}_{\mathrm{reported}}, \mathrm{var}_{\mathrm{curv}}) &= \sqrt{t_{1}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_debias_sigma`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `linear_constraint_eval`
*`A @ x + offset`.*

$$
f(a_{\mathrm{mat}}, x_{\mathrm{vec}}, \mathrm{offset}) = a_{\mathrm{mat}} \, x_{\mathrm{vec}} + \mathrm{offset}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_linear_constraint_eval`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `constraint_violation_vec`
*`max(max(lower - c, c - upper), 0)`.*

$$
f(\mathrm{cval}, \mathrm{lower}, \mathrm{upper}) = \max\!\left(\max\!\left(\mathrm{lower} - \mathrm{cval}, \mathrm{cval} - \mathrm{upper}\right), 0\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_constraint_violation_vec`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `constraint_centred_barrier_terms`
*.*

$$
f(\mathrm{side}, \mu, \mathrm{dist}) = \max\!\left(\mathrm{side} \cdot \mu, 0\right) \cdot \max\!\left(\mathrm{dist}, 0\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_constraint_centred_barrier_terms`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `constraint_edm_quad`
*`0.5 * g^T C g`.*

$$
f(\mathrm{grad}_{\mathrm{vec}}, \mathrm{cov}_{\mathrm{mat}}) = \frac{1}{2} \cdot \mathrm{einsum}\!\left(i,ij,j->, \mathrm{grad}_{\mathrm{vec}}, \mathrm{cov}_{\mathrm{mat}}, \mathrm{grad}_{\mathrm{vec}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_constraint_edm_quad`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `constraint_traditional_impacts`
*.*

$$
\begin{aligned}
t_{1} &= \max\!\left(\mathrm{var}_{\mathrm{diag}}, 0\right) \\
t_{2} &= \sqrt{t_{1}} \\
f(\mathrm{cov}_{\mathrm{t}}, \mathrm{var}_{\mathrm{diag}}) &= \frac{\mathrm{cov}_{\mathrm{t}}}{\begin{cases} t_{2}, & t_{2} > 0 \\ 1, & \text{otherwise} \end{cases}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_constraint_traditional_impacts`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `external_quad_nll`
*`0.5 * dx^T H dx + grad · dx`.*

$$
f(dx, \mathrm{hess}_{\mathrm{mat}}, \mathrm{grad}_{\mathrm{vec}}) = \frac{1}{2} \cdot \mathrm{einsum}\!\left(i,ij,j->, dx, \mathrm{hess}_{\mathrm{mat}}, dx\right) + \sum \left(\mathrm{grad}_{\mathrm{vec}} \cdot dx\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_external_quad_nll`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `asymptotic_cls_z`
*CCGV Eq.*

$$
\begin{aligned}
t_{1} &= \max\!\left(q_{\mathrm{asimov}}, 0\right) \\
t_{2} &= \max\!\left(\mathrm{qmu}, 0\right) \\
t_{3} &= \sqrt{t_{1}} \\
t_{4} &= \left(\mathrm{qmu} > q_{\mathrm{asimov}} \land t_{3} > 0\right) \\
f(\mathrm{qmu}, q_{\mathrm{asimov}}) &= \begin{cases} \frac{\mathrm{qmu} + q_{\mathrm{asimov}}}{2 \cdot t_{3}}, & t_{4} \\ \sqrt{t_{2}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{2} \le 0$, returns $0$ (AD-safe); when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_asymptotic_cls_z`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `profile_q_stat`
*`factor * max(2 * (nll - nll_min), 0)`.*

$$
f(\mathrm{nll}, \mathrm{nll}_{\mathrm{min}}, \mathrm{factor}) = \mathrm{factor} \cdot \max\!\left(2 \cdot \left(\mathrm{nll} - \mathrm{nll}_{\mathrm{min}}\right), 0\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_profile_q_stat`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `chi2_fit_response_bb_share`
*.*

$$
f(kb2, \mathrm{curv}) = \begin{cases} 0, & \left(kb2 > 0 \land \mathrm{curv} \le 0\right) \\ \frac{1}{1 + \begin{cases} \frac{kb2}{\mathrm{curv}}, & \left(kb2 > 0 \land \mathrm{curv} > 0\right) \\ 0, & \text{otherwise} \end{cases}}, & \text{otherwise} \end{cases}
$$

- **Edge-case / AD guards:** when $\mathrm{curv} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_chi2_fit_response_bb_share`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `gram_schmidt_center`
*zero-mean centering of a 1D basis vector.*

$$
f(v_{\mathrm{vec}}) = v_{\mathrm{vec}} - \frac{\sum \left(v_{\mathrm{vec}}\right)}{\max\!\left(\sum \left(1\right), 1\right)}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gram_schmidt_center`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `gram_schmidt_rms_norm`
*root-mean-square norm `sqrt(mean(v^2))`.*

$$
\begin{aligned}
t_{1} &= \frac{\sum \left(v_{\mathrm{vec}}^2\right)}{\max\!\left(\sum \left(1\right), 1\right)} \\
f(v_{\mathrm{vec}}) &= \sqrt{t_{1}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gram_schmidt_rms_norm`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `gram_schmidt_normalize_by_rms`
*AD-safe normalization by RMS.*

$$
f(v_{\mathrm{vec}}, \mathrm{rms}_{\mathrm{val}}) = \frac{v_{\mathrm{vec}}}{\mathrm{rms}_{\mathrm{val}}}
$$

- **Edge-case / AD guards:** when $\mathrm{rms}_{\mathrm{val}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gram_schmidt_normalize_by_rms`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `softplus_inv_pos`
*overflow-free inverse softplus for `y > 0`.*

$$
\begin{aligned}
t_{1} &= \left(y_{\mathrm{val}} > 0 \land \neg\left(y_{\mathrm{val}} > 20\right)\right) \\
t_{2} &= \exp\!\left(\operatorname{clip}\!\left(\begin{cases} y_{\mathrm{val}}, & t_{1} \\ 1, & \text{otherwise} \end{cases}, -500, 500\right)\right) - 1 \\
t_{3} &= \left(t_{1} \land t_{2} > 0\right) \\
f(y_{\mathrm{val}}) &= \begin{cases} y_{\mathrm{val}}, & y_{\mathrm{val}} > 20 \\ \begin{cases} \ln\!\left(t_{2}\right), & t_{3} \\ 0, & \text{otherwise} \end{cases}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_softplus_inv_pos`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `positivity_square_map`
*positivity squaring transform `u^2`.*

$$
f(u_{\mathrm{vec}}) = u_{\mathrm{vec}}^2
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_positivity_square_map`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `positivity_square_d1`
*1st derivative `2*u` of positivity squaring map.*

$$
f(u_{\mathrm{vec}}) = 2 \cdot u_{\mathrm{vec}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_positivity_square_d1`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `positivity_sqrt_init`
*AD-safe square-root initialization for `u^2`.*

$$
f(\mathrm{poi}_{\mathrm{val}}) = \sqrt{\mathrm{poi}_{\mathrm{val}}}
$$

- **Edge-case / AD guards:** when $\mathrm{poi}_{\mathrm{val}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_positivity_sqrt_init`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `abcd_apply_yield_corr`
*ABCD MC yield-correction factor product.*

$$
f(d_{\mathrm{pred}}, {m_c}_{\mathrm{fac}}) = d_{\mathrm{pred}} \cdot {m_c}_{\mathrm{fac}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_abcd_apply_yield_corr`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `prior_precision_from_sigma`
*`1 / sigma^2` where `sigma > 0`, else `0`.*

$$
f(\mathrm{sigma}_{\mathrm{vec}}) = \frac{1}{\mathrm{sigma}_{\mathrm{vec}}^2}
$$

- **Edge-case / AD guards:** when $\mathrm{sigma}_{\mathrm{vec}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_prior_precision_from_sigma`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_normal_q`
*additive systematic yield `norm_obs + eta`.*

$$
f(\mathrm{norm}_{\mathrm{obs}}, \eta) = \mathrm{norm}_{\mathrm{obs}} + \eta
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_normal_q`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_asym_combine`
*asymmetric hinge contraction `c0 + c1 * fp`.*

$$
f(c0, c1, fp) = c0 + c1 \cdot fp
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_asym_combine`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_smooth_abcd_omega`
*exact SmoothABCD curvature weight `w*q^2 + g*q`.*

$$
f(w_{\mathrm{val}}, q_{\mathrm{val}}, g_{\mathrm{val}}) = w_{\mathrm{val}} \cdot q_{\mathrm{val}}^2 + g_{\mathrm{val}} \cdot q_{\mathrm{val}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_smooth_abcd_omega`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_fisher_omega`
*Gauss-Newton Fisher weight `w*q^2`.*

$$
f(w_{\mathrm{val}}, q_{\mathrm{val}}) = w_{\mathrm{val}} \cdot q_{\mathrm{val}}^2
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_fisher_omega`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_weighted_jac_2ch`
*2-channel weighted Jacobian `w1*j1 + w2*j2`.*

$$
f(w1, j1, w2, j2) = w1 \cdot j1 + w2 \cdot j2
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_weighted_jac_2ch`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_add_diag_prior`
*`hess_mat + diag(cw)`.*

$$
f(\mathrm{hess}_{\mathrm{mat}}, w_c) = \mathrm{hess}_{\mathrm{mat}} + \mathrm{diag}\!\left(w_c\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_add_diag_prior`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_chain_hess_full`
*.*

$$
f(\mathrm{phi}_{\mathrm{d1}}, \mathrm{phi}_{\mathrm{d2}}, \mathrm{grad}_{\mathrm{phys}}, \mathrm{hess}_{\mathrm{mat}}) = \mathrm{phi}_{\mathrm{d1}} \cdot \mathrm{hess}_{\mathrm{mat}} \cdot \mathrm{phi}_{\mathrm{d1}} + \mathrm{diag}\!\left(\mathrm{phi}_{\mathrm{d2}} \cdot \mathrm{grad}_{\mathrm{phys}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_chain_hess_full`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_hessian_smooth_abcd_alpha_inv`
*zero-guarded log-exponent.*

$$
f(\mathrm{val}_{\mathrm{r}}, \mathrm{neg}_{\mathrm{power}}) = \mathrm{neg}_{\mathrm{power}}
$$

- **Edge-case / AD guards:** when $\mathrm{val}_{\mathrm{r}} = 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_hessian_smooth_abcd_alpha_inv`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_jackknife_w_full`
*`(a + b)^2 / (2 a b)`.*

$$
\begin{aligned}
t_{1} &= 2 \cdot a_{\mathrm{val}} \cdot b_{\mathrm{val}} \\
f(a_{\mathrm{val}}, b_{\mathrm{val}}) &= \frac{\left(a_{\mathrm{val}} + b_{\mathrm{val}}\right)^2}{t_{1}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_jackknife_w_full`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_jackknife_w_half`
*`num / (2 * den)`.*

$$
f(\mathrm{num}_{\mathrm{val}}, \mathrm{den}_{\mathrm{val}}) = \frac{\mathrm{num}_{\mathrm{val}}}{2 \cdot \mathrm{den}_{\mathrm{val}}}
$$

- **Edge-case / AD guards:** when $2 \cdot \mathrm{den}_{\mathrm{val}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_jackknife_w_half`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `fold_bound_stability_limit_kernel`

$$
\begin{aligned}
t_{1} &= \left(k_{\mathrm{val}} > 0 \land b_{\mathrm{val}} > 0\right) \\
f(k_{\mathrm{val}}, b_{\mathrm{val}}, \mathrm{factor}) &= \begin{cases} \mathrm{factor} \cdot \ln\!\left(\frac{k_{\mathrm{val}}}{b_{\mathrm{val}}}\right), & t_{1} \\ 0, & \text{otherwise} \end{cases}
\end{aligned}
$$

## `mcstat_fold_yield_log_normal`
*.*

$$
f(\mathrm{norm}_{\mathrm{val}}, {r_{\mathrm{norm}}}_{\mathrm{val}}, \mathrm{logsnorm}) = {r_{\mathrm{norm}}}_{\mathrm{val}} \cdot \exp\!\left(\operatorname{clip}\!\left(\mathrm{logsnorm}, -500, 500\right)\right) \cdot \mathrm{norm}_{\mathrm{val}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_fold_yield_log_normal`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_fold_yield_normal`
*.*

$$
f(\mathrm{norm}_{\mathrm{val}}, {r_{\mathrm{norm}}}_{\mathrm{val}}, \mathrm{logsnorm}, \mathrm{add}_{\mathrm{scale}}) = \mathrm{norm}_{\mathrm{val}} \cdot {r_{\mathrm{norm}}}_{\mathrm{val}} + \mathrm{add}_{\mathrm{scale}} \cdot \mathrm{logsnorm}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_fold_yield_normal`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `kfold_u_stat_combine`
*`0.5 * (k / (k - 1)) * (q_sum - q_f)`.*

$$
f(q_{\mathrm{sum}}, q_{\mathrm{f}}, k_{\mathrm{val}}) = \frac{1}{2} \cdot \frac{k_{\mathrm{val}}}{k_{\mathrm{val}} - 1} \cdot \left(q_{\mathrm{sum}} - q_{\mathrm{f}}\right)
$$

- **Edge-case / AD guards:** when $k_{\mathrm{val}} - 1 \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_kfold_u_stat_combine`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_split_meat_cov_apply`
*.*

$$
f(v_{\mathrm{val}}, u_{\mathrm{val}}, vu_{\mathrm{val}}, \mathrm{vsum}_{\mathrm{val}}) = v_{\mathrm{val}} \cdot u_{\mathrm{val}} - v_{\mathrm{val}} \cdot \frac{vu_{\mathrm{val}}}{\mathrm{vsum}_{\mathrm{val}}}
$$

- **Edge-case / AD guards:** when $\mathrm{vsum}_{\mathrm{val}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_split_meat_cov_apply`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `sandwich_cov_form`
*symmetrized `A^{-1} B A^{-1}`.*

$$
\begin{aligned}
t_{1} &= \mathrm{ainv}_{\mathrm{mat}} \, \mathrm{meat}_{\mathrm{cov}} \, \mathrm{ainv}_{\mathrm{mat}} \\
f(\mathrm{ainv}_{\mathrm{mat}}, \mathrm{meat}_{\mathrm{cov}}) &= \frac{1}{2} \cdot \left(t_{1} + t_{1}.\mathrm{T}\right)
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_sandwich_cov_form`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_adjusted_d2nll`
*`2 * dnll * factor`.*

$$
f(\mathrm{dnll}, \mathrm{factor}) = 2 \cdot \mathrm{dnll} \cdot \mathrm{factor}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_adjusted_d2nll`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_gof_satterthwaite_c`
*.*

$$
\begin{aligned}
t_{1} &= \mathrm{shrink} \cdot \left(1 + \mathrm{rho}\right) \\
t_{2} &= \sum \left(t_{1}\right) + n_{\mathrm{con}} \\
f(\mathrm{shrink}, \mathrm{rho}, n_{\mathrm{con}}) &= \frac{\sum \left(t_{1}^2\right) + n_{\mathrm{con}}}{t_{2}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{2} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_gof_satterthwaite_c`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_gof_g_var`
*.*

$$
f(\mathrm{shrink}, \mathrm{rho}, a_{\mathrm{val}}, b_{\mathrm{val}}) = \sum \left(\mathrm{shrink}^2 \cdot \left(2 \cdot \mathrm{rho}^2 + \left(1 + \mathrm{rho}\right) \cdot \mathrm{rho} \cdot \frac{\left(a_{\mathrm{val}} - b_{\mathrm{val}}\right)^2}{a_{\mathrm{val}} \cdot b_{\mathrm{val}}}\right)\right)
$$

- **Edge-case / AD guards:** when $a_{\mathrm{val}} \cdot b_{\mathrm{val}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_gof_g_var`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `schur_face_release_curvature`
*.*

$$
f(z_{\mathrm{vec}}, \mathrm{hess}_{\mathrm{mat}}, u_{\mathrm{vec}}, \mathrm{cov}_{\mathrm{t\_mat}}) = \mathrm{einsum}\!\left(i,ij,j->, z_{\mathrm{vec}}, \mathrm{hess}_{\mathrm{mat}}, z_{\mathrm{vec}}\right) - \mathrm{einsum}\!\left(i,ij,j->, u_{\mathrm{vec}}, \mathrm{cov}_{\mathrm{t\_mat}}, u_{\mathrm{vec}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_schur_face_release_curvature`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `quad_ratio_half`
*`0.5 * q^2 / s` where `s > 0`, else `0`.*

$$
f(q_{\mathrm{val}}, s_{\mathrm{val}}) = \frac{\frac{1}{2} \cdot q_{\mathrm{val}}^2}{s_{\mathrm{val}}}
$$

- **Edge-case / AD guards:** when $s_{\mathrm{val}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_quad_ratio_half`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `constraint_release_step_size`
*.*

$$
f(\mathrm{slope}, \mathrm{curv}, j_{\mathrm{dot\_d}}) = \begin{cases} -\frac{\mathrm{slope}}{\mathrm{curv}}, & \mathrm{curv} > 0 \\ \frac{1}{1000 \max\!\left(\left|j_{\mathrm{dot\_d}}\right|, 1e-300\right)}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_constraint_release_step_size`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `grouped_quadrature_impact`
*`sqrt(sum_last(imp^2))`.*

$$
\begin{aligned}
t_{1} &= \sum \left(\mathrm{imp}_{\mathrm{mat}}^2\right) \\
f(\mathrm{imp}_{\mathrm{mat}}) &= \sqrt{t_{1}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_grouped_quadrature_impact`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `quadrature_sum_sigma`
*`sqrt(max(var_a, 0) + max(var_b, 0))`.*

$$
\begin{aligned}
t_{1} &= \max\!\left(\mathrm{var}_{\mathrm{a}}, 0\right) + \max\!\left(\mathrm{var}_{\mathrm{b}}, 0\right) \\
f(\mathrm{var}_{\mathrm{a}}, \mathrm{var}_{\mathrm{b}}) &= \sqrt{t_{1}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_quadrature_sum_sigma`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `group_impact_from_solve`
*`sqrt(max(sum_last(vg * sol), 0))`.*

$$
\begin{aligned}
t_{1} &= \sum \left(vg_{\mathrm{mat}} \cdot \mathrm{sol}_{\mathrm{mat}}\right) \\
f(vg_{\mathrm{mat}}, \mathrm{sol}_{\mathrm{mat}}) &= \sqrt{t_{1}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_group_impact_from_solve`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cov_to_corr_scale`
*`1 / sqrt(var)` where `var > 0`, else `0`.*

$$
f(\mathrm{var}_{\mathrm{vec}}) = \frac{1}{\sqrt{\mathrm{var}_{\mathrm{vec}}}}
$$

- **Edge-case / AD guards:** when $\mathrm{var}_{\mathrm{vec}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cov_to_corr_scale`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cov_scale_symmetric`
*symmetrized `diag(s) C diag(s)`.*

$$
\begin{aligned}
t_{1} &= \mathrm{scale}_{\mathrm{vec}} \cdot \mathrm{cov}_{\mathrm{mat}} \cdot \mathrm{scale}_{\mathrm{vec}} \\
f(\mathrm{cov}_{\mathrm{mat}}, \mathrm{scale}_{\mathrm{vec}}) &= \frac{1}{2} \cdot \left(t_{1} + t_{1}.\mathrm{T}\right)
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cov_scale_symmetric`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `chi2_from_eigenmodes`
*`sum(where(keep, z^2 / lam, 0))`.*

$$
\begin{aligned}
t_{1} &= \left(\mathrm{keep}_{\mathrm{mask}} \neq 0 \land \mathrm{lam}_{\mathrm{vec}} > 0\right) \\
f(z_{\mathrm{vec}}, \mathrm{lam}_{\mathrm{vec}}, \mathrm{keep}_{\mathrm{mask}}) &= \sum \left(\begin{cases} \frac{z_{\mathrm{vec}}^2}{\mathrm{lam}_{\mathrm{vec}}}, & t_{1} \\ 0, & \text{otherwise} \end{cases}\right)
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_chi2_from_eigenmodes`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `chi2_fit_response_bb_share_full`
*multi-process full-BB share.*

$$
f(kb2_{\mathrm{mat}}, \mathrm{curv}_{\mathrm{mat}}) = \begin{cases} 0, & \mathrm{any}\!\left(\left(kb2_{\mathrm{mat}} > 0 \land \mathrm{curv}_{\mathrm{mat}} \le 0\right)\right) \\ \frac{1}{1 + \sum \left(\begin{cases} \frac{kb2_{\mathrm{mat}}}{\mathrm{curv}_{\mathrm{mat}}}, & \left(kb2_{\mathrm{mat}} > 0 \land \mathrm{curv}_{\mathrm{mat}} > 0\right) \\ 0, & \text{otherwise} \end{cases}\right)}, & \text{otherwise} \end{cases}
$$

- **Edge-case / AD guards:** when $\mathrm{curv}_{\mathrm{mat}} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_chi2_fit_response_bb_share_full`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `external_gaussian_combine_prec`
*symmetrized `H_p + H_e`.*

$$
f(\mathrm{hess}_{\mathrm{p}}, \mathrm{hess}_{\mathrm{e}}) = \frac{1}{2} \cdot \left(\mathrm{hess}_{\mathrm{p}} + \mathrm{hess}_{\mathrm{e}} + \left(\mathrm{hess}_{\mathrm{p}} + \mathrm{hess}_{\mathrm{e}}\right).\mathrm{T}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_external_gaussian_combine_prec`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `external_gaussian_combine_rhs`
*`H_p m_p + H_e m_e`.*

$$
f(\mathrm{hess}_{\mathrm{p}}, \mathrm{mean}_{\mathrm{p}}, \mathrm{hess}_{\mathrm{e}}, \mathrm{mean}_{\mathrm{e}}) = \mathrm{hess}_{\mathrm{p}} \, \mathrm{mean}_{\mathrm{p}} + \mathrm{hess}_{\mathrm{e}} \, \mathrm{mean}_{\mathrm{e}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_external_gaussian_combine_rhs`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `edm_dot_half`
*`0.5 * dot(grad_vec, sol_vec)`.*

$$
f(\mathrm{grad}_{\mathrm{vec}}, \mathrm{sol}_{\mathrm{vec}}) = \frac{1}{2} \cdot \sum \left(\mathrm{grad}_{\mathrm{vec}} \cdot \mathrm{sol}_{\mathrm{vec}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_edm_dot_half`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `tensor_writer_logk_log_normal`
*.*

$$
\begin{aligned}
t_{1} &= \frac{\mathrm{syst}_{\mathrm{val}}}{\mathrm{norm}_{\mathrm{val}}} \\
t_{2} &= \left(\mathrm{norm}_{\mathrm{val}} \cdot \mathrm{syst}_{\mathrm{val}} > 0 \land t_{1} > 0\right) \\
f(\mathrm{syst}_{\mathrm{val}}, \mathrm{norm}_{\mathrm{val}}, \mathrm{kfac}, \mathrm{logkepsilon}) &= \begin{cases} \mathrm{kfac} \cdot \ln\!\left(t_{1}\right), & t_{2} \\ \mathrm{logkepsilon}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $\mathrm{norm}_{\mathrm{val}} \cdot \mathrm{syst}_{\mathrm{val}} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_tensor_writer_logk_log_normal`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `tensor_writer_logk_normal`
*`kfac * (syst - norm)`.*

$$
f(\mathrm{syst}_{\mathrm{val}}, \mathrm{norm}_{\mathrm{val}}, \mathrm{kfac}) = \mathrm{kfac} \cdot \left(\mathrm{syst}_{\mathrm{val}} - \mathrm{norm}_{\mathrm{val}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_tensor_writer_logk_normal`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `asym_syst_conservative`
*envelope `where(\|up\| > \|dn\|, up, dn)`.*

$$
f(\mathrm{logkup}, \mathrm{logkdn}) = \begin{cases} \mathrm{logkup}, & \left|\mathrm{logkup}\right| > \left|\mathrm{logkdn}\right| \\ \mathrm{logkdn}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_asym_syst_conservative`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `asym_syst_avg`
*`0.5 * (logkup + logkdn)`.*

$$
f(\mathrm{logkup}, \mathrm{logkdn}) = \frac{1}{2} \cdot \left(\mathrm{logkup} + \mathrm{logkdn}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_asym_syst_avg`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `asym_syst_halfdiff`
*`0.5 * diff_fact * (logkup - logkdn)`.*

$$
f(\mathrm{logkup}, \mathrm{logkdn}, \mathrm{diff}_{\mathrm{fact}}) = \frac{1}{2} \cdot \mathrm{diff}_{\mathrm{fact}} \cdot \left(\mathrm{logkup} - \mathrm{logkdn}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_asym_syst_halfdiff`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `inv_precision_to_var`
*`1 / cw` where `cw > 0`, else `0`.*

$$
f(w_c) = \frac{1}{w_c}
$$

- **Edge-case / AD guards:** when $w_c \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_inv_precision_to_var`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `trust_region_pred_reduction`
*`-(g^T p + 0.5 p^T H p)`.*

$$
f(\mathrm{grad}_{\mathrm{vec}}, \mathrm{step}_{\mathrm{vec}}, \mathrm{hess}_{\mathrm{mat}}) = -\left(\sum \left(\mathrm{grad}_{\mathrm{vec}} \cdot \mathrm{step}_{\mathrm{vec}}\right) + \frac{1}{2} \cdot \mathrm{einsum}\!\left(i,ij,j->, \mathrm{step}_{\mathrm{vec}}, \mathrm{hess}_{\mathrm{mat}}, \mathrm{step}_{\mathrm{vec}}\right)\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_trust_region_pred_reduction`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `trust_region_rho`
*`(f_old - f_new) / pred_red` where `pred_red > 0`.*

$$
f(f_{\mathrm{old}}, f_{\mathrm{new}}, \mathrm{pred}_{\mathrm{red}}) = \frac{f_{\mathrm{old}} - f_{\mathrm{new}}}{\mathrm{pred}_{\mathrm{red}}}
$$

- **Edge-case / AD guards:** when $\mathrm{pred}_{\mathrm{red}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_trust_region_rho`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `trust_region_cauchy_alpha`
*.*

$$
\begin{aligned}
t_{1} &= \sum \left(\mathrm{grad}_{\mathrm{vec}}^2\right) \\
t_{2} &= \sqrt{t_{1}} \\
t_{3} &= \mathrm{einsum}\!\left(i,ij,j->, \mathrm{grad}_{\mathrm{vec}}, \mathrm{hess}_{\mathrm{mat}}, \mathrm{grad}_{\mathrm{vec}}\right) \\
t_{4} &= \frac{tr_{\mathrm{radius}}}{t_{2}} \\
f(\mathrm{grad}_{\mathrm{vec}}, \mathrm{hess}_{\mathrm{mat}}, tr_{\mathrm{radius}}) &= \begin{cases} \min\!\left(\frac{t_{1}}{t_{3}}, t_{4}\right), & t_{3} > 0 \\ t_{4}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe); when $t_{2} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_trust_region_cauchy_alpha`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `trust_region_radius_update`
*.*

$$
f(tr_{\mathrm{radius}}, \mathrm{step}_{\mathrm{norm}}, \mathrm{rho}, \mathrm{max}_{\mathrm{radius}}) = \begin{cases} \frac{1}{4} \cdot tr_{\mathrm{radius}}, & \mathrm{rho} < \frac{1}{4} \\ \begin{cases} \min\!\left(2 \cdot tr_{\mathrm{radius}}, \mathrm{max}_{\mathrm{radius}}\right), & \left(\mathrm{rho} > \frac{3}{4} \land \mathrm{step}_{\mathrm{norm}} \ge \frac{99}{100} \cdot tr_{\mathrm{radius}}\right) \\ tr_{\mathrm{radius}}, & \text{otherwise} \end{cases}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_trust_region_radius_update`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cov_to_corr_matrix`
*full covariance-to-correlation matrix.*

$$
\begin{aligned}
t_{1} &= \mathrm{diag}\!\left(\mathrm{cov}_{\mathrm{mat}}\right) \\
t_{2} &= \frac{1}{\sqrt{t_{1}}} \\
t_{3} &= t_{2} \cdot \mathrm{cov}_{\mathrm{mat}} \cdot t_{2} \\
f(\mathrm{cov}_{\mathrm{mat}}) &= \frac{1}{2} \cdot \left(t_{3} + t_{3}.\mathrm{T}\right)
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cov_to_corr_matrix`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_loo_combine`
*163: Combine the full term and the sum of the delete-one terms.*

$$
f(\mathrm{full}, \mathrm{replica}_{\mathrm{sum}}, k_{\mathrm{val}}) = k_{\mathrm{val}} \cdot \mathrm{full} - \frac{k_{\mathrm{val}} - 1}{\begin{cases} k_{\mathrm{val}}, & k_{\mathrm{val}} > 1 \\ 1, & \text{otherwise} \end{cases}} \cdot \mathrm{replica}_{\mathrm{sum}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_loo_combine`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_loo_rescale`
*164: Normalize the retained fraction of the events back to the full sample.*

$$
f(\mathrm{exclusive}_{\mathrm{sum}}, k_{\mathrm{val}}) = \mathrm{exclusive}_{\mathrm{sum}} \cdot \frac{k_{\mathrm{val}}}{\begin{cases} k_{\mathrm{val}} - 1, & k_{\mathrm{val}} > 1 \\ 1, & \text{otherwise} \end{cases}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_loo_rescale`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_loo_radius_squared`
*165: Joint squared displacement for the replicas, in units of the bound.*

$$
f(\mathrm{sum}_{\mathrm{sq}}, k_{\mathrm{val}}) = \frac{k_{\mathrm{val}} - 1}{\begin{cases} k_{\mathrm{val}}, & k_{\mathrm{val}} > 1 \\ 1, & \text{otherwise} \end{cases}} \cdot \mathrm{sum}_{\mathrm{sq}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_loo_radius_squared`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_loo_taper`
*166: Apply a common rational taper to all leave-one-out responses.*

$$
f(x_{\mathrm{dev}}, \mathrm{radius}_{\mathrm{sq}}) = \frac{x_{\mathrm{dev}}}{1 + \mathrm{radius}_{\mathrm{sq}}}
$$

- **Edge-case / AD guards:** when $1 + \mathrm{radius}_{\mathrm{sq}} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_loo_taper`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_loo_tanh`
*167: Analytically continue tanh(s)/s through zero including its derivatives.*

$$
\begin{aligned}
t_{1} &= \sqrt{\begin{cases} 1, & \mathrm{radius}_{\mathrm{sq}} < 1e-06 \\ \mathrm{radius}_{\mathrm{sq}}, & \text{otherwise} \end{cases}} \\
f(x_{\mathrm{dev}}, \mathrm{radius}_{\mathrm{sq}}) &= x_{\mathrm{dev}} \cdot \begin{cases} 1 - \frac{1}{3} \cdot \mathrm{radius}_{\mathrm{sq}} + \frac{2}{15} \cdot \mathrm{radius}_{\mathrm{sq}}^2, & \mathrm{radius}_{\mathrm{sq}} < 1e-06 \\ \frac{\tanh\!\left(t_{1}\right)}{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $\begin{cases} 1, & \mathrm{radius}_{\mathrm{sq}} < 1e-06 \\ \mathrm{radius}_{\mathrm{sq}}, & \text{otherwise} \end{cases} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_loo_tanh`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_loo_split_fraction`
*168: Fraction of each reference variance from processes with split MC.*

$$
f(\mathrm{split}_{\mathrm{var}}, \mathrm{total}_{\mathrm{var}}) = \frac{\mathrm{split}_{\mathrm{var}}}{\mathrm{total}_{\mathrm{var}}}
$$

- **Edge-case / AD guards:** when $\mathrm{total}_{\mathrm{var}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_loo_split_fraction`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_loo_profile_correction`
*169: Per-bin profile correction for a mix of split and unsplit processes.*

$$
f(\mathrm{split}_{\mathrm{var}}, \mathrm{cur}_{\mathrm{var}}, \mathrm{split}_{\mathrm{ref}}, \mathrm{ref}_{\mathrm{var}}) = \frac{1}{2} \cdot \left(\frac{\mathrm{split}_{\mathrm{var}}}{\mathrm{cur}_{\mathrm{var}}} - \frac{\mathrm{split}_{\mathrm{ref}}}{\mathrm{ref}_{\mathrm{var}}}\right)
$$

- **Edge-case / AD guards:** when $\mathrm{cur}_{\mathrm{var}} \le 0$, returns $1$ (AD-safe); when $\mathrm{ref}_{\mathrm{var}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_loo_profile_correction`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_loo_underpopulated`
*Numeric 0/1 mask.*

$$
f(\mathrm{retained}, \mathrm{variance}, \mathrm{threshold}) = \begin{cases} 1, & \mathrm{retained}^2 < \mathrm{variance} \cdot \mathrm{threshold} \\ 0, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_loo_underpopulated`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `mcstat_loo_shared_additive`
*Share an additive variation in proportion to the retained nominal where possible.*

$$
f(\mathrm{retained}, \mathrm{positive}_{\mathrm{full}}, k_{\mathrm{val}}, \mathrm{response}) = \begin{cases} \frac{\mathrm{retained}}{\mathrm{positive}_{\mathrm{full}}}, & \mathrm{positive}_{\mathrm{full}} > 0 \\ \frac{k_{\mathrm{val}} - 1}{\begin{cases} k_{\mathrm{val}}, & k_{\mathrm{val}} > 1 \\ 1, & \text{otherwise} \end{cases}}, & \text{otherwise} \end{cases} \cdot \mathrm{response}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_mcstat_loo_shared_additive`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `insitu_eff_sf`
*Shift the efficiency scale factor by the fitted polynomial.*

$$
f(\mathrm{pol}, \mathrm{offset}, \mathrm{coeff}_{\mathrm{scale}}) = 1 + \mathrm{offset} + \mathrm{coeff}_{\mathrm{scale}} \cdot \mathrm{pol}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_insitu_eff_sf`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `insitu_eff_fail`
*Complementary fail factor for a validated MC efficiency below unity.*

$$
f(sf, \mathrm{effmc}, \mathrm{headroom}) = \frac{1 - \mathrm{effmc} \cdot sf}{\mathrm{headroom}}
$$

- **Edge-case / AD guards:** when $\mathrm{headroom} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_insitu_eff_fail`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `insitu_rational_hinge`
*Squared shortfall with optional rational smoothing and zero inactive curvature.*

$$
\begin{aligned}
t_{1} &= \frac{\mathrm{lower} - \mathrm{factor}}{\mathrm{width}} \\
t_{2} &= t_{1}^2 \\
f(\mathrm{factor}, \mathrm{lower}, \mathrm{width}, \mathrm{smoothing}) &= \begin{cases} \frac{t_{2} \cdot t_{1}}{t_{1} + \mathrm{smoothing}}, & \mathrm{smoothing} > 0 \\ t_{2}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe); when $\mathrm{width} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_insitu_rational_hinge`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `insitu_softplus_hinge`
*Softplus-smoothed squared shortfall, with a strictly positive scale.*

$$
f(\mathrm{factor}, \mathrm{lower}, \mathrm{width}, \mathrm{smoothing}) = \left(\mathrm{smoothing} \cdot \mathrm{softplus}\!\left(\frac{\frac{\mathrm{lower} - \mathrm{factor}}{\mathrm{width}}}{\mathrm{smoothing}}\right)\right)^2
$$

- **Edge-case / AD guards:** when $\mathrm{width} \le 0$, returns $1$ (AD-safe); when $\mathrm{smoothing} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_insitu_softplus_hinge`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `log_sinhc`
*Logarithm of sinh(t)/t, including its analytic limit and derivatives at zero.*

$$
\begin{aligned}
t_{1} &= \left|t\right| \\
t_{2} &= \left(\begin{cases} t, & t_{1} < \frac{1}{100} \\ 0, & \text{otherwise} \end{cases}\right)^2 \\
t_{3} &= 2 \cdot \begin{cases} 1, & t_{1} < \frac{1}{100} \\ t_{1}, & \text{otherwise} \end{cases} \\
f(t) &= \begin{cases} t_{2} \cdot \left(\frac{1}{6} + t_{2} \cdot \left(-\frac{1}{180} + t_{2} \cdot \frac{1}{2835}\right)\right), & t_{1} < \frac{1}{100} \\ t_{1} + \ln\!\left(1 + \begin{cases} -\exp\!\left(\operatorname{clip}\!\left(-t_{3}, -500, 500\right)\right), & t_{1} \ge \frac{1}{100} \\ 0, & \text{otherwise} \end{cases}\right) - \ln\!\left(\begin{cases} t_{3}, & t_{1} \ge \frac{1}{100} \\ 1, & \text{otherwise} \end{cases}\right), & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_log_sinhc`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `tensor_writer_clip_response`
*Symmetric logarithmic bounds on one signed systematic response.*

$$
f(\mathrm{response}, \mathrm{limit}) = \operatorname{clip}\!\left(\mathrm{response}, -\mathrm{limit}, \mathrm{limit}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_tensor_writer_clip_response`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `tensor_writer_low_neff`
*Identify positive nominal yields with positive variance below the effective-event threshold.*

$$
\begin{aligned}
t_{1} &= \left(\mathrm{sumw} > 0 \land sumw2 > 0\right) \\
f(\mathrm{sumw}, sumw2, \mathrm{threshold}) &= \begin{cases} 1, & \left(t_{1} \land \frac{\mathrm{sumw}^2}{\begin{cases} sumw2, & t_{1} \\ 1, & \text{otherwise} \end{cases}} < \mathrm{threshold}\right) \\ 0, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_tensor_writer_low_neff`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `writer_covariance_update`
*Accumulate a block of fixed covariance from correlated nuisance responses.*

$$
f(\mathrm{covariance}, \mathrm{left}, \mathrm{right}) = \mathrm{covariance} + \mathrm{left} \, \mathrm{right}.\mathrm{T}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_writer_covariance_update`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `saturated_count_offset`
*Normalization relative to the saturated Poisson (+1) or gamma (-1) likelihood, with Stirling correction at large counts.*

$$
\begin{aligned}
t_{1} &= \ln\!\left(\mathrm{count}\right) \\
t_{2} &= \frac{1}{\begin{cases} \mathrm{count}, & \mathrm{count} > 256 \\ 1, & \text{otherwise} \end{cases}} \\
t_{3} &= t_{2}^2 \\
f(\mathrm{count}, \mathrm{log}_{\mathrm{gamma}}, \mathrm{log}_{\mathrm{sign}}) &= \begin{cases} \frac{1}{2} \cdot \left(1.83788 + \mathrm{log}_{\mathrm{sign}} \cdot t_{1}\right) + t_{2} \cdot \left(\frac{1}{12} + t_{3} \cdot \left(-\frac{1}{360} + t_{3} \cdot \frac{1}{1260}\right)\right), & \mathrm{count} > 256 \\ \mathrm{log}_{\mathrm{gamma}} + \mathrm{count} - \mathrm{count} \cdot t_{1}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $\mathrm{count} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_saturated_count_offset`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `direct_gn_quadratic`
*Half the per-bin quadratic after projection of the two yield curvatures onto a positive semidefinite matrix.*

$$
\begin{aligned}
t_{1} &= \max\!\left(\mathrm{wvv}, 0\right) \\
t_{2} &= \max\!\left(\mathrm{wcc}, 0\right) \\
t_{3} &= \sqrt{t_{1}} \cdot \sqrt{t_{2}} \\
f(dv, dc, \mathrm{wvv}, \mathrm{wvc}, \mathrm{wcc}) &= \frac{1}{2} \cdot \left(t_{1} \cdot dv \cdot dv + t_{2} \cdot dc \cdot dc\right) + dv \cdot dc \cdot \operatorname{clip}\!\left(\mathrm{wvc}, -t_{3}, t_{3}\right)
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe); when $t_{2} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 5 inputs
- **Navigate:** [`verus/src/kernels.rs::build_direct_gn_quadratic`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_resolution_log`
*Gaussian log characteristic function on standardized frequencies.*

$$
f(\mathrm{variance}, \mathrm{frequency}) = -\frac{1}{2} \cdot \mathrm{variance} \cdot \mathrm{frequency}^2
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_resolution_log`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_mass_integrand`
*Real part of the shifted characteristic function, including a complex multiplicative correction.*

$$
\begin{aligned}
t_{1} &= s_{\mathrm{im}} - \mathrm{effective}_{\mathrm{t}} \cdot \mathrm{delta} \\
t_{2} &= \cos\!\left(t_{1}\right) \\
t_{3} &= \sin\!\left(t_{1}\right) \\
t_{4} &= re \cdot t_{2} - im \cdot t_{3} \\
f(\mathrm{effective}_{\mathrm{t}}, \mathrm{delta}, s_{\mathrm{re}}, s_{\mathrm{im}}, re, im, w_{\mathrm{re}}, w_{\mathrm{im}}) &= \exp\!\left(\operatorname{clip}\!\left(s_{\mathrm{re}}, -500, 500\right)\right) \cdot \left(t_{4} + w_{\mathrm{re}} \cdot t_{4} - w_{\mathrm{im}} \cdot \left(re \cdot t_{3} + im \cdot t_{2}\right)\right)
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 8 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_mass_integrand`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_mixture`
*Background mixture with signal and background normalized on the same window.*

$$
f(\mathrm{density}, \mathrm{background}, \mathrm{fraction}) = \left(1 - \mathrm{fraction}\right) \cdot \mathrm{density} + \mathrm{fraction} \cdot \mathrm{background}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_mixture`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_candidate_nll`
*Weighted negative log of a positive candidate density with a log Jacobian.*

$$
f(\mathrm{density}, \mathrm{logjac}, \mathrm{weight}) = -\left(\mathrm{weight} \cdot \left(\ln\!\left(\mathrm{density}\right) + \mathrm{logjac}\right)\right)
$$

- **Edge-case / AD guards:** when $\mathrm{density} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_candidate_nll`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_soft_floor`
*Smooth positive density floor for a positive scale.*

$$
f(\mathrm{value}, \mathrm{width}) = \mathrm{width} \cdot \mathrm{softplus}\!\left(\frac{\mathrm{value}}{\mathrm{width}}\right)
$$

- **Edge-case / AD guards:** when $\mathrm{width} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_soft_floor`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_jensen_disc`
*Clamped discriminant for the exact Jensen residual transformation.*

$$
\begin{aligned}
t_{1} &= 1 + 4 \cdot \left(\frac{\mathrm{delta}}{\mathrm{mass}} - \frac{1}{2} \cdot \mathrm{variance}\right) \\
f(\mathrm{delta}, \mathrm{mass}, \mathrm{variance}, \mathrm{lower}) &= \begin{cases} \mathrm{lower}, & t_{1} < \mathrm{lower} \\ t_{1}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $\mathrm{mass} = 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_jensen_disc`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_jensen_residual`
*Residual coordinate for the positive branch of a quadratic response with continuation outside the correction window.*

$$
f(\mathrm{disc}, \mathrm{mass}, \mathrm{tail}) = \frac{1}{2} \cdot \left(\sqrt{\mathrm{disc}} - 1\right) \cdot \mathrm{mass} + \mathrm{tail}
$$

- **Edge-case / AD guards:** when $\mathrm{disc} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_jensen_residual`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_jensen_logjac`
*Log absolute derivative of the quadratic response on its active domain.*

$$
f(\mathrm{disc}, \mathrm{clipped}) = -\frac{1}{2} \cdot \ln\!\left(\begin{cases} \mathrm{disc}, & \left(\mathrm{disc} > 0 \land \mathrm{clipped} = 0\right) \\ 1, & \text{otherwise} \end{cases}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_jensen_logjac`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_window_integrand`
*Midpoint Fourier contribution to the probability in a shifted mass or pull window.*

$$
\begin{aligned}
t_{1} &= s_{\mathrm{im}} - \mathrm{effective}_{\mathrm{t}} \cdot \mathrm{dlo} \\
t_{2} &= s_{\mathrm{im}} - \mathrm{effective}_{\mathrm{t}} \cdot \mathrm{dhi} \\
f(\mathrm{effective}_{\mathrm{t}}, \mathrm{frequency}, \mathrm{dlo}, \mathrm{dhi}, s_{\mathrm{re}}, s_{\mathrm{im}}, \mathrm{phase}_{\mathrm{re}}, \mathrm{phase}_{\mathrm{im}}) &= \frac{\exp\!\left(\operatorname{clip}\!\left(s_{\mathrm{re}}, -500, 500\right)\right) \cdot \left(\mathrm{phase}_{\mathrm{re}} \cdot \sin\!\left(t_{1}\right) + \mathrm{phase}_{\mathrm{im}} \cdot \cos\!\left(t_{1}\right) - \left(\mathrm{phase}_{\mathrm{re}} \cdot \sin\!\left(t_{2}\right) + \mathrm{phase}_{\mathrm{im}} \cdot \cos\!\left(t_{2}\right)\right)\right)}{\mathrm{frequency}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $\mathrm{frequency} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 8 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_window_integrand`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_conditional_density`
*Condition a candidate density on its positive resolution-class selection probability.*

$$
f(\mathrm{signal}, \mathrm{probability}) = \frac{\mathrm{signal}}{\mathrm{probability}}
$$

- **Edge-case / AD guards:** when $\mathrm{probability} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_conditional_density`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_fluct_real`
*Real CF correction from centered phase slope and real and imaginary derivatives of the resolution exponent.*

$$
f(\mathrm{slope}, \mathrm{quadratic}, \mathrm{frequency}, d1_{\mathrm{re}}, d1_{\mathrm{im}}, d1_{\mathrm{origin\_im}}, d2_{\mathrm{im}}) = \mathrm{quadratic} \cdot \mathrm{frequency} \cdot \left(d2_{\mathrm{im}} + 2 \cdot d1_{\mathrm{re}} \cdot d1_{\mathrm{im}}\right) - \mathrm{slope} \cdot \left(d1_{\mathrm{im}} - d1_{\mathrm{origin\_im}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 7 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_fluct_real`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_fluct_imag`
*Imaginary CF correction from centered magnitude slope and real and imaginary derivatives of the resolution exponent.*

$$
f(\mathrm{slope}, \mathrm{quadratic}, \mathrm{frequency}, d1_{\mathrm{re}}, d1_{\mathrm{im}}, d1_{\mathrm{origin\_re}}, d2_{\mathrm{re}}) = \mathrm{slope} \cdot \left(d1_{\mathrm{re}} - d1_{\mathrm{origin\_re}}\right) - \mathrm{quadratic} \cdot \mathrm{frequency} \cdot \left(d2_{\mathrm{re}} + d1_{\mathrm{re}}^2 - d1_{\mathrm{im}}^2\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 7 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_fluct_imag`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_fluct_delta`
*Subtract the deterministic Jensen displacement in mass or transformed mass coordinates.*

$$
f(\mathrm{delta}, \mathrm{half}_{\mathrm{scale}}, \mathrm{variance}, \mathrm{mass}_{\mathrm{factor}}) = \mathrm{delta} - \mathrm{half}_{\mathrm{scale}} \cdot \mathrm{variance} \cdot \mathrm{mass}_{\mathrm{factor}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_fluct_delta`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_material_scale`
*Positive material amount or hit variance multiplier in the exponential or linear parametrization.*

$$
f(\mathrm{offset}, \mathrm{exponential}) = \begin{cases} \exp\!\left(\operatorname{clip}\!\left(\mathrm{offset}, -500, 500\right)\right), & \mathrm{exponential} > 0 \\ 1 + \mathrm{offset}, & \text{otherwise} \end{cases}
$$

- **Edge-case / AD guards:** when $1 + \mathrm{offset} < 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_material_scale`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_beam_xy`
*Transverse beam covariance from fractional variance shifts and the correlation coordinate.*

$$
f(ex, ey, \eta, sx, sy) = \tanh\!\left(\eta\right) \cdot \sqrt{1 + ex} \cdot \sqrt{1 + ey} \cdot sx \cdot sy
$$

- **Edge-case / AD guards:** when $1 + ex \le 0$, returns $0$ (AD-safe); when $1 + ey \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 5 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_beam_xy`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`

## `cf_beam_longitudinal`
*Change in xz or yz beam covariance with a shifted tilt and a transverse cross term.*

$$
f(\mathrm{slope}, \mathrm{tilt}, \mathrm{other}_{\mathrm{slope}}, \mathrm{other}_{\mathrm{tilt}}, \mathrm{cross}, \mathrm{long}_{\mathrm{var}}, \mathrm{ref}_{\mathrm{var}}, \mathrm{var}) = \left(\mathrm{slope} + \mathrm{tilt}\right) \cdot \left(\mathrm{long}_{\mathrm{var}} - \mathrm{var}\right) - \left(\mathrm{other}_{\mathrm{slope}} + \mathrm{other}_{\mathrm{tilt}}\right) \cdot \mathrm{cross} - \mathrm{slope} \cdot \left(\mathrm{long}_{\mathrm{var}} - \mathrm{ref}_{\mathrm{var}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 8 inputs
- **Navigate:** [`verus/src/kernels.rs::build_cf_beam_longitudinal`](../../../verus/src/kernels.rs) · tests: `tests/check_unbinned_cf.py`, `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`
