# D2-v4 Stage-1 v2 Baseline–Cost–Estimand Reconciliation Corrigendum — Plan

    run_role     DESCRIPTIVE_EXPLORATORY_BASELINE_COST_ESTIMAND_CORRIGENDUM
    confirmatory false | scientific_evidence_eligible false | author_signed false
    new_generation_experiment false
    supersedes_v1_interpretation  lifecycle-cancellation claim only (v1 K-only frontier retained)

This corrigendum is a strictly read-only reanalysis of the **frozen** D2-v4 development data. It does
not modify or delete Stage-1 v1, does not change any frozen D2/S2/D4 conclusion, and starts no new
experiment. It repairs three conflated objects in v1 and separates three estimands that v1 mixed.

## 1. The v1 problem

v1 reported a K-only exploratory frontier (greedy operational Δ ≈ +0.00555 vs the fold-learned fixed K)
and claimed the lifecycle contrast equals the operational contrast because "fixed and learned both
bear the shared model cost." Audit shows three **distinct** baseline objects were conflated:

1. **`FOLD_LEARNED_K_BASE`** — the v1 selector baseline: per outer fold `K_base = 1`
   (argmax over K of mean **label** value `V_obs`).
2. **`LEGACY_BEST_FIXED_K_ARM`** — `resource_cost_ledger` arm `best_fixed_k`: **K = 2**, registered in
   `generate_d2.MODEL_DEP` as learned-model dependent, so it bears the 2.845152 shared cost/deployment.
3. **`FACTORIAL_GLOBAL_FIXED_K_NO_PROBE`** — the executed factorial fixed baseline: **K = 2**,
   `learned = False`, `learned_model_dependent = False`, which does **not** bear the learned-model
   shared cost in the lifecycle.

v1 borrowed the legacy `best_fixed_k` shared-cost property (object 2) and applied it to the
fold-learned `K_base` (object 1) / factorial fixed baseline (object 3). Because object 2 (K=2,
model-dependent) and object 3 (K=2, not model-dependent) are **different policies** with the same K but
different cost identity, the "lifecycle cancellation" conclusion is not usable and is **withdrawn**.

Separately, v1's K-only surrogate (+0.00555) differs in sign from the executed factorial contrast:
`global_learned_K__no_probe_survey` (0.704432) − `global_fixed_K__no_probe_survey` (0.705246) =
**−0.000814**. These are two different estimands and must not be equated.

## 2. Three estimands (kept strictly separate)

- **E1 `K_ONLY_EQUAL_INFRASTRUCTURE_VALUE`** — decision value of changing only K under the frozen OOF
  value model, from `k_selector_oof_predictions.csv` `actual_value_K*` and the fold-learned `K_base`.
  Retained from v1 but labelled a **surrogate decision estimand**: not a full executed policy, no
  deployment/lifecycle claim on its own.
- **E2 `FULL_EXECUTED_POLICY_OPERATIONAL_VALUE`** — executed operational value of the real policies
  (`global_fixed_K__no_probe_survey` K=2, `global_learned_K__no_probe_survey`,
  `soft_experts_learned_K__no_probe_survey`) from `factorial_resource_ledger.csv`. Per-K executed
  utility is reconstructed from `counterfactual_episode_outcomes.csv` (MRAD / fully_reversible /
  microgate, survey belief digest, frozen `primary_phi = 1.0`, frozen cost contract) and **verified to
  reproduce the frozen factorial endpoints to 0.0 error**. Never substituted by E1 `actual_value_K`.
- **E3 `FULL_POLICY_ADOPTION_VALUE`** — E2 operational value plus Scenario A/B lifecycle cost at the
  frozen H scenarios. Never claimed from E1.

## 3. Two cost scenarios (both reported; B never passed off as A)

- **A `SIMPLE_FIXED_DEPLOYMENT`** — a simple fixed-K deployment needs no per-bank predictive model.
  The learned selector bears the incremental learned-model cost. Because selecting the single global
  best K arguably still needs the characterization pool, `C_fixed,selection` is
  **`NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER`**; we report the two sensitivity endpoints
  `C_incremental ∈ {2737.152 (characterization common), 2845.152 (ledger position: fixed bears
  nothing)}` and never invent a single value. `Δ_lifecycle = Δ_operational − C_incremental/H`.
- **B `COMMON_INFRASTRUCTURE`** — both policies use and bear the same shared infrastructure, so the
  common cost cancels: `Δ_lifecycle = Δ_operational`. This is an equal-infrastructure sensitivity, not
  the simple-policy adoption primary.

## 4. Offline↔executed reconciliation

The +0.00555 (E1) → −0.000814 (E2) gap is decomposed by a telescoping chain that changes one thing at
a time (value source → policy rule → baseline K), with the finer sub-terms (information set,
executor/exercise, action cost, probe, model cost) that the frozen ledger cannot separate marked
`NOT_IDENTIFIABLE`; probe = 0 and operational model cost = 0 are identifiable. The residual must be
within the frozen tolerance and is never force-assigned.

## 5. Arbitrary-λ full executed replay feasibility

Because the CF ledger contains per-bank per-K executed microgate outcomes at the survey belief digest
(reconstructing both factorial endpoints to 0.0 error), the full executed λ frontier **is** evaluable
from frozen raw. It is generated and validated bank-by-bank against the executed endpoints. (Had it
not been reconstructable, the corrigendum would still complete and emit
`FULL_POLICY_LAMBDA_FRONTIER_NOT_EVALUABLE_FROM_FROZEN_RAW`, keeping E1 and the two real endpoints.)

## 6. H scenarios / H*

- E1: `K_ONLY_CONDITIONAL_HSTAR_NOT_ADOPTION` only (surrogate planning quantity).
- E2/E3: if executed operational Δ ≤ 0 → `NO_FINITE_BREAK_EVEN_UNDER_NONNEGATIVE_INCREMENTAL_COST`; no
  negative or fake finite H*. H* CIs via simultaneous-band inversion; LCB ≤ 0 → `INF/RIGHT_CENSORED`.

## 7. Inference & governance

Bank-level, cell-stratified bootstrap reusing the frozen `primary_bootstrap_resample_plan.csv` (seed
12718676792945686027, 2000 reps); one shared resample across all estimands; exploratory max-t family
keyed by estimand/policy/cost-scenario/H/scale. No best λ selected. Read-only: v1, frozen D2, and all
D1/D2/D3/D3B/S2/D4 artifacts are byte-identical before and after. `output_sythetic` is never read;
oracle truth never enters a selector input. Only new outputs live under
`outputs/d2_v4_selector_frontier_stage1_v2_corrected/` and the two governance files. No confirmatory /
`READY_TO_DEPLOY` / recommended-λ marker is emitted.
