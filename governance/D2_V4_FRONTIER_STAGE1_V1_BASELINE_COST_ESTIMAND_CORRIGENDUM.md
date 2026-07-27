# D2-v4 Stage-1 v1 → v2 Baseline–Cost–Estimand Corrigendum

    status        DESCRIPTIVE_EXPLORATORY_BASELINE_COST_ESTIMAND_CORRIGENDUM
    confirmatory  false | scientific_evidence_eligible false | author_signed false
    v1_code       design/frontier_reanalysis/
    v1_output     outputs/d2_v4_selector_frontier_stage1_v1/   (retained, unmodified)
    v2_code       design/frontier_reanalysis/corrigendum_v2/
    v2_output     outputs/d2_v4_selector_frontier_stage1_v2_corrected/

## What this corrigendum does and does not do

- The Stage-1 **v1 K-only operational frontier is retained as a descriptive exploratory result.** It is
  **not** fabricated data and is **not** deleted or overwritten; its outputs are byte-identical.
- The v1 **lifecycle-cancellation interpretation is WITHDRAWN** and recomputed in v2. v1's manifest is
  **not** edited to hide the issue.
- v2 **does not change any frozen D2 / S2 / D4 conclusion**, is **not** a new development iteration, is
  **not** confirmatory, and starts **no** new experiment.

## The three conflated objects (v1 error)

v1 measured a K-only frontier against a fold-learned fixed K and asserted the lifecycle contrast equals
the operational contrast because "fixed and learned both bear the shared model cost." Audit shows three
**distinct** baseline objects were conflated:

| object | K | model-dependent | bears shared model cost | role |
|---|---|---|---|---|
| `FOLD_LEARNED_K_BASE` | **1** | yes (OOF) | (surrogate) | v1 E1 baseline (label V_obs argmax) |
| `LEGACY_BEST_FIXED_K_ARM` | **2** | yes | **yes (2.845152)** | legacy `resource_cost_ledger` arm |
| `FACTORIAL_GLOBAL_FIXED_K_NO_PROBE` | **2** | **no** | **no** | executed fixed comparator |

The legacy K=2 arm and the factorial K=2 policy share a K but have **different cost identity**; v1
transferred the legacy arm's shared-cost property onto the fold-learned / factorial baseline. Because
the objects are distinct policies, the lifecycle-cancellation conclusion is not usable and is withdrawn.

## Corrected estimands (kept strictly separate)

- **E1 `K_ONLY_EQUAL_INFRASTRUCTURE_VALUE`** — label decision value, vs fold-learned K=1. Greedy mean
  Δ = **+0.005549** (v1's number, reproduced). A **surrogate decision estimand**: not a full executed
  policy, no adoption/lifecycle claim by itself.
- **E2 `FULL_EXECUTED_POLICY_OPERATIONAL_VALUE`** — executed no-probe-survey value vs the executed-best
  fixed policy K=2. Actual selector mean Δ = **−0.000814** (reproduced exactly; DESCRIPTIVE_INDETERMINATE
  under the exploratory simultaneous band). Per-K executed utility is reconstructed from
  `counterfactual_episode_outcomes.csv` and reproduces both frozen factorial endpoints to **0.0 error**.
- **E3 `FULL_POLICY_ADOPTION_VALUE`** — executed operational + lifecycle cost. With executed Δ ≤ 0, both
  cost scenarios give **NO_FINITE_BREAK_EVEN**.

## Why +0.00555 (E1) and −0.000814 (E2) differ

Telescoping decomposition (residual 6.5e-19):

| change one thing | contrast | value |
|---|---|---|
| start | E1 greedy K-only vs fold K=1 | +0.005549 |
| value source (label→executed) | executed greedy vs fold K=1 | +0.011946 |
| policy rule (greedy→selector) | executed selector vs fold K=1 | +0.012047 |
| baseline (K=1→K=2) | executed selector vs fixed K=2 | −0.000814 |

The **dominant driver is the baseline change K=1→K=2** (−0.012862): the label-best fixed K is 1, but the
**executed-best** fixed K is 2. Finer sub-terms (information set, executor/exercise, action cost) are
bundled in the value-source term and marked `NOT_IDENTIFIABLE`; probe and operational model cost are 0.

## Cost scenarios

- **A `SIMPLE_FIXED_DEPLOYMENT`** — learned bears the incremental model cost; `C_fixed,selection` is
  `NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER`, reported as two sensitivity endpoints
  `C_incremental ∈ {2737.152, 2845.152}` (never a fabricated single value).
- **B `COMMON_INFRASTRUCTURE`** — common cost cancels; lifecycle contrast = operational contrast. Labelled
  an equal-infrastructure sensitivity, **not** the adoption primary.

## Corrected adjudication

| claim | status |
|---|---|
| K_ONLY_SELECTOR_VALUE | DESCRIPTIVE_POSITIVE (CONDITIONAL_SURROGATE_ONLY) |
| FULL_EXECUTED_SELECTOR_VALUE | DESCRIPTIVE_INDETERMINATE |
| SIMPLE_FIXED_DEPLOYMENT_LIFECYCLE_VALUE | NO_FINITE_BREAK_EVEN |
| COMMON_INFRASTRUCTURE_CONTRAST | DESCRIPTIVE_INDETERMINATE |
| FULL_EXECUTED_LAMBDA_FRONTIER | DESCRIPTIVE_NEGATIVE |
| HSTAR_ADOPTION_BOUNDARY | NO_FINITE_BREAK_EVEN |

## Bottom line

The v1 positive was a K-only decision-value surrogate measured against the label-best fixed K=1. Under
the correct **executed** value and the **executed-best** fixed baseline (K=2), the learned selector does
not beat simple fixed-K deployment operationally, and under any non-negative incremental model cost there
is no finite adoption break-even. Descriptive and development-only; a confirmatory question requires an
independent, adequately powered, preregistered Stage-2 study. No λ is selected; no deployment is
recommended.
