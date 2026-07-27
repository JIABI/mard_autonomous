# D2-v4 Selector Aggressiveness Risk–Return Frontier — Stage-1 Analysis Plan

    task            D2-v4 Selector Aggressiveness Risk–Return Frontier — Stage-1 Read-Only Exploratory Reanalysis
    run_role        DESCRIPTIVE_EXPLORATORY_RISK_RETURN_FRONTIER
    confirmatory    false
    scientific_evidence_eligible  false
    changes_original_D2_claims    false
    selects_best_lambda           false
    author_signed                 false
    frozen_source   outputs/opal_g3_d2_adoption_v4_development_HREF1000/
    freeze_manifest governance/D2_V4_CORRECTED_FREEZE_MANIFEST.json

This is a **read-only, descriptive, exploratory** reanalysis of the **frozen** D2-v4 development data. It
is not a new development iteration, not confirmatory, and modifies nothing. It measures the descriptive
risk–return frontier of learned-K-selector *aggressiveness* against an audited fixed-K baseline. It does
**not** select a "best" λ and produces **no** primary claim.

---

## 1. Scientific question

Is the D2-v4 learned K selector's modest measured performance versus fixed-K a consequence of the
selector being **too conservative**, or of switching having **no net value** in this frozen environment?

We freeze a single selector-aggressiveness policy family indexed by λ and report the full frontier

    λ  →  switch rate  →  V(π_λ) − V(π_fixed)  →  beneficial / harmful / neutral switch decomposition

at both the operational and lifecycle cost scales. The theoretical ceiling is

    sup_λ { V(π_λ) − V(π_fixed) }  ≤  G(X,Z)  ≤  G(M)

measured descriptively here by the per-bank oracle headroom `V(π_oracle) − V(π_fixed)`.

## 2. Timestamped exploratory forecast (NOT a preregistered hypothesis)

Because the D2-v4 results were already observed before this plan, the directional statement below is a
**timestamped exploratory forecast**, not a confirmatory hypothesis:

> In the frozen D2-v4 development data, we descriptively predict that **no scanned λ** will have a
> **simultaneous lower confidence bound above zero** relative to the audited fixed-K baseline, on either
> cost scale.

This forecast is recorded for calibration only. Stage-1 neither supports nor rejects any confirmatory
claim, and its outcome does not alter D2-v4 governance.

## 3. Estimand and value definition (exactly as the frozen D2-v4 K-selector used)

For bank *i* and K ∈ {0,1,2}, the **operational net value** is the quantity the frozen selector was
trained on and evaluated against:

    V_op(i,K) = success_value · p_i(K) − opcost(K)
    opcost(K) = (setup_cost_per_block + reservation_cost_per_unit·K + adaptive_decision_cost)  if K>0
              = adaptive_decision_cost                                                          if K=0

This is exactly `actual_value_K{K}` in `raw/k_selector_oof_predictions.csv`
(`k_selector_v4.select_k`, `value_by_bank_k`). The per-K success rates `p_i(K)` come from the
**training-label** acquisition (label seeds), never from evaluation outcomes, and are **CRN-paired across
K** by construction: `k_selector_v4`/`generate_d2` draw the label env/outcome/policy seeds from
`(master, bank_id, s)` with **no K in the seed**, so only `k_reserved` varies across K within a bank.
`V_op` is reconstructed and cross-verified against the independent raw ledger
`underwriter_crossfit_predictions.csv` (`label_p0`, `label_p2`) through the frozen cost contract.

The **lifecycle net value** subtracts the frozen shared model cost per deployment (K-invariant):

    V_life(i,K) = V_op(i,K) − shared_model_cost_per_deployment

`shared_model_cost_per_deployment = 2.845152` at the frozen primary reference H = 1000
(`DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json`). In the frozen resource-cost ledger both the learned
arms **and** `best_fixed_k` carry `bears_shared_model_cost = True`, so this cost is common to the learned
policy and the fixed-K baseline and, being K-invariant, **cancels in every contrast**
`V(π_λ) − V(π_fixed)`. The contrast is therefore scale-invariant; both scales are reported (they are
per-bank identical) as the amortization contract requires, and the absolute levels differ by the constant.

## 4. Deployable information set (unchanged by Stage-1)

The selector consumes only observable survey features
(`survey_variance, trend_signal_norm, history_step_variance, tracker_residual_variance,
process_proxy_variance, execution_noise_ratio_estimate, execution_noise_ratio_ci_width`) plus the
**survey-posterior** belief (`post_mean_{r,d,s}, post_var_{r,d,s}`, the `acq_strategy="survey"`,
`phi="NA"` posterior). Stage-1 uses the single frozen deployable information regime
`deployable_survey_posterior_frozen_oof`; it does **not** re-run probes, MoE, or the acquisition path,
and does **not** vary the information set. **λ (aggressiveness) is the only quantity that varies.**

`OOF Vhat_K` and `SE_K = resid_sd` are reproduced exactly from the frozen serialized fold models
(`artifacts/k_selector_oof_policy_manifest.json`) in a minimal read-only replay (no import of the
deployment selector); the models are trained leakage-free (a bank never predicts from its own outer fold).

## 5. Frozen λ policy family (`core_lambda_grid_v1`)

A single estimator (the frozen OOF `Vhat_K` and the same paired-contrast uncertainty), with λ the **only**
varying quantity. The grid is frozen in `stage1_frontier_config.json`:

| policy_id | λ | nominal one-sided α | semantics |
|---|---|---|---|
| greedy | 0.0 | 0.5 | cross-fitted net argmax, no confidence gate |
| legacy_lambda_0p25 | 0.25 | — | legacy D2-v4 reference coefficient (gated family point) |
| lambda_alpha_0p20 | 0.8416212335729143 | 0.20 | |
| lambda_alpha_0p10 | 1.2815515655446004 | 0.10 | |
| lambda_alpha_0p05 | 1.6448536269514722 | 0.05 | |
| lambda_alpha_0p003 | 2.7477813854449926 | 0.003 | |

Nominal α values only **label** aggressiveness; a normal quantile is never called a simultaneous
guarantee. Future studies must retain at least this grid to overlay directly. After Stage-1 runs, the
grid is not extended, deleted, or densified in "interesting" regions.

`tau_high` routing threshold and the belief/heterogeneity handling are unchanged; only λ changes.

## 6. Selector policies

**Greedy (λ = 0):** `chosen_K = argmax_K Vhat_iK`. It does not divide by SE and is never forced to
fall back on SE degeneracy. Tie-break §6.3.

**λ-gated (λ > 0):** for each `K ≠ K_base`,

    Δhat_iK = Vhat_iK − Vhat_i,K_base
    S_iK    = Δhat_iK / SE_i,{K−K_base}
    chosen  = argmax_{K≠K_base} S_iK   if  max_K S_iK > λ  and  Δhat > 0
            = K_base                    otherwise

The **paired contrast SE** is built from CRN-paired residual contrasts over the outer-training /
calibration banks `j ∉ test(f)`:

    r_j = (Y_jK − Vhat_jK) − (Y_j,K_base − Vhat_j,K_base),   SE = sample-SD(r_j) (ddof=1)

with `Y_jK = actual_value_K{K}(j)`. This uses the paired difference, so the K/K_base covariance is
captured; the independent-variance form `sqrt(SE_K² + SE_Kbase²)` is **never** used. λ changes only the
threshold, never the estimator, features, folds, SE method, or value.

**6.3 Tie-break** (frozen, `tie_tolerance`): (1) prefer `K_base`; (2) else smaller K; (3) record
`tie_break_reason`. Variable is `K_base` (K=0 is a legal action, never a sentinel).

**6.4 SE degeneracy:** for every λ-gated policy, if the paired SE is non-finite, ≤ `epsilon_se`,
calibration support < `min_calibration_support`, or the paired covariance is unreconstructable, force
`K_base` and record `DEGENERATE_SE_FALLBACK`. No SE floor is used to inflate a score. Greedy is exempt.
The degenerate-SE rate and affected folds/cells/K are reported.

**6.5 Legacy reproduction:** the frozen D2 learned-K decisions are independently replayed as
`argmax_K (LCB_K, −K)` with `LCB_K = Vhat_K − selected_lambda·SE_K` from the frozen OOF file, and matched
bank-by-bank against `chosen_K`. The frontier's `legacy_lambda_0p25` is a **different parametrization**
(gated paired-contrast) than the legacy selector (marginal-LCB argmax with per-fold λ); the two are not
expected to be identical and the difference is explained from the original algorithm semantics, not
forced to agree.

## 7. K_base provenance (audited, not assumed)

The frozen D2 fixed-K (`k_selector_v4.global_fixed_k`, `best_fixed_k` arm) is **learned from the D2
development population** (argmax over K of the mean operational value), so its provenance is
**OUTER_FOLD_LEARNED (Case B)**. Stage-1 therefore recomputes K_base **per outer fold** as
`argmax_K mean_{b: fold(b)≠f} V_op(b,K)` (outer-test fold excluded, tie → smaller K) and records each
fold's K_base and training support. The original all-banks fixed-K is reproduced **descriptively** and
kept separate from the fold-learned baseline; the two are never conflated. If provenance were ambiguous
the run fails closed.

## 8. Inference

**Independent unit = bank**, cell-stratified. Stage-1 **reuses** the frozen registered plan
`raw/primary_bootstrap_resample_plan.csv` (family `OPAL_D2_PRIMARY_ADOPTION_v4`, seed
`12718676792945686027`, 2000 reps, 45 cells × 16 banks = the exact 720-bank OOF population), recording
its `resample_plan_hash`. Episodes are never the bootstrap unit.

A **single** bootstrap sample is shared across the whole family `λ × information_regime × {operational,
lifecycle}`. For each family member the point estimate, SE, pointwise CI, and a **unified max-t
simultaneous** CI/LCB/UCB with its critical value are computed from that one resample set. The family is
non-empty and covers the full set; it is never split then reassembled as "controlled". This is an
**exploratory** simultaneous band and is not converted into confirmatory support/fail.

**No best λ is selected.** No `selected_lambda / recommended_lambda / optimal_lambda / winner` field is
emitted, and the maximum over λ of the point estimate is never presented as an independent estimate.

## 9. Switch decomposition

Per switched bank, two independent classifications are recorded:

- **Value** (from the CRN-paired realized gain `V(i,chosen) − V(i,K_base)`, `value_tolerance`):
  `BENEFICIAL` / `HARMFUL` / `OUTCOME_EQUIVALENT` / `NO_SWITCH`.
- **Oracle** (descriptive, evaluation-only `oracle_K = argmax_K V(i,K)`): `ORACLE_CORRECT_SWITCH` /
  `ORACLE_WRONG_SWITCH` / `ORACLE_TIE_COMPATIBLE` / `NO_SWITCH`. `chosen_K == oracle_K` never substitutes
  for the realized-value decomposition.

## 10. Governance

Read-only. The frozen source and all D1/D2/D3/D3B/S2/D4 artifacts are byte-identical before and after.
`output_sythetic` and any synthetic/smoke data are never read. Oracle truth never enters a selector
score. Evaluation outcomes never enter a decision threshold or calibration. The only new outputs are the
Stage-1 audit/scan/validation artifacts under `outputs/d2_v4_selector_frontier_stage1_v1/` with role
`DESCRIPTIVE_EXPLORATORY_RISK_RETURN_FRONTIER`; no `READY_TO_CONFIRM` / `SUPPORT_PRIMARY` marker is
emitted. If any input cannot be reconstructed, the run fails closed with a precise reason and produces no
frontier utilities.
