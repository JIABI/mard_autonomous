# OPAL-G3 D2 Cost-Aligned v2 — Protocol & Changelog

**Status:** `DRAFT_COSTALIGNED_V2_NOT_FROZEN`. No author signature. No `AUTHOR_CONFIRMED`. Not
confirmatory. The existing exploratory run
`outputs/opal_g3_d2_exploratory_full_rerun_20260721` is **unchanged** and remains valid
**diagnostic-only** material; nothing here overwrites, deletes, renames or re-interprets it, and no
existing real CSV was modified. New estimands apply to **future development and later phases only**.

## Why (the defect)
In the exploratory run the same shared learned-model R&D cost (`2737.152` training + `108.0`
characterization = per-bank `3.9516` at the run's `H=720`) was **baked into some policies' totals but
not others**, and the AIPW/IPS estimates were computed on operational utility while the on-policy
reference carried the shared cost. That made `AIPW ≈ 0.703` and `on-policy ≈ -3.245` **incomparable**
— a pure scale artifact, not a real advantage. Dividing the shared cost by the 720 evaluation banks
also silently treated the evaluation sample as a deployment population.

## What changed, classified honestly

### Bug fixes (accounting errors)
- **Dual cost scales** (`cost_contract.py` v4, `OPAL-G3-D2-COST-v4`):
  - `operational_resource_cost = commitment_cost_scaled + spot + decision + delay + runtime_probe_information` (no shared model cost).
  - `lifecycle_resource_cost(H) = operational + total_shared_training/H + total_shared_characterization/H`.
- **Dual-scale AIPW/IPS/on-policy** (`recycling_d2.aipw_dual`): estimator runs on operational utility;
  the target policy's shared model cost is subtracted **once** at the policy level (never inside an
  inverse-propensity term) to form the lifecycle estimate; the on-policy reference is built from the
  **same** operational utility so both scales are like-for-like. A **non-learned target bears zero**
  shared model cost. Verified diagnostic identity on the real run:
  `AIPW_operational 0.7033429 − shared 3.9516 = −3.2482571 ≈ on-policy −3.2451525` (±0.0031).
- **Learned/non-learned dependency** is derived from the run's own ledger (non-zero amortized cost),
  not a hand-maintained name list.

### Estimand redesign (new science, future phases only)
- **Three episode semantics** (`training_label_acquisition` / `monte_carlo_integration` /
  `evaluation`): training labels are a one-off shared-pool cost; MC integration draws are computation,
  never an information cost; evaluation episodes are scoring, not information. Only a realized runtime
  probe observation is a runtime information cost.
- **Deployment amortization contract**: `H = deployment_amortization_population` is an **external,
  author-frozen** quantity. It must not be derived from the evaluation sample size, C1 overlap, C7
  pass/fail or any observed/ideal result. A descriptive sensitivity grid `[720, 10000, 100000,
  1000000]` is provided for description only and must never auto-select a favourable `H`.
- **C4 future two regimes** (`active_decision_focused` vs `static_moe_no_probe`, both vs
  `reserve_all_with_microgate`): estimand `phi_star_static − phi_star_active` via a joint max-t
  simultaneous band and band inversion; censored when either regime lacks a supported crossing;
  `minimum_phase_boundary_shift = 0.5` is a **future** margin and does **not** rewrite the current
  exploratory C4 (which stays `CENSORED / no_crossing`).
- **C1/C5/C7** report **both** operational and lifecycle(H) scales; gates are split into
  `maximum_runtime_information_cost`, `maximum_lifecycle_information_cost(H)` and
  `minimum_oracle_recovery_fraction`.

### Still requires author decision (fail-closed until frozen)
- `deployment_amortization_population` (H) and its source — **the single quantity that gates every
  lifecycle claim**. While pending, all lifecycle results are `UNEVALUABLE_DEPLOYMENT_HORIZON_NOT_FROZEN`;
  operational results still run.
- `maximum_runtime_information_cost`, `maximum_lifecycle_information_cost(H)`,
  `minimum_oracle_recovery_fraction`, the operational and lifecycle equal-resource definitions (C1),
  the C4 registered margin, and `margin_status`.

## Honest current picture (operational scale, real exploratory data, read-only re-analysis)
`full_opal 0.6369` sits **below** `best_fixed_k 0.6526`, `reserve_all_with_microgate 0.6511` and
`static_moe_qualifier 0.6504`. On a like-for-like operational basis active OPAL shows **no advantage**;
the lifecycle verdict is `UNEVALUABLE` until `H` is frozen. No cost scale or amortization horizon may
be chosen to manufacture significance.
