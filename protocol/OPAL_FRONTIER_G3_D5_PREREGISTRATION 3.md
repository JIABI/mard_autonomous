# OPAL-FRONTIER G3-D5 — Selector Aggressiveness, Safe Adaptation, and Adoption Boundaries

    study_id      OPAL_FRONTIER_G3_D5
    status        DESIGN_FROZEN_READY_TO_IMPLEMENT
    run_role      DESIGN_ONLY_NOT_IMPLEMENTED
    confirmatory  false | scientific_evidence_eligible false | author_signed false
    new_experiment_started  false

This is a **new preregistered study design and power stage**. It is not a D2 corrigendum, not a
D3/D3B corrective run, not an S2/D4 modification, and not a confirmatory reinterpretation of Stage-1
v1/v2. No generator/reducer is implemented and no development/validation/confirmatory experiment is
started. Stage-1 v2 (`outputs/d2_v4_selector_frontier_stage1_v2_corrected/`, freeze manifest
`governance/D2_V4_FRONTIER_STAGE1_V2_FREEZE_MANIFEST.json`) is used **only** for variance/effect-size
and compute planning — never as evidence.

## 1. Scientific question

In environments where opportunity is **absent**, **ambiguous**, or **genuinely present**, how does
selector aggressiveness change switch rate, net value, and harm? Can a **cohort-safe** selector fall
back safely when there is no opportunity, and recover non-trivial oracle headroom when opportunity is
identifiable? The scientific object is the full risk–return frontier
`Δ_r(λ) = V_r(π_λ) − V_r(K*_fixed)` across pre-frozen truth regimes `r`, with

    G_M(r)  = V_r(π*_M)   − V_r(K*_fixed)      (oracle opportunity)
    G_XZ(r) = V_r(π*_{X,Z}) − V_r(K*_fixed)    (deployable opportunity)

and the registered constraint (verified on every fixture) `sup_λ Δ_r(λ) ≤ G_XZ(r) ≤ G_M(r)`. The
question is **not** "can we construct an environment where OPAL wins."

## 2. Theory (conditional propositions)

- **T1 (opportunity upper bound).** `sup_λ Δ(λ) ≤ G_XZ ≤ G_M`: the deployable, net-probe and full
  information action sets are nested and value is monotone in the information set. Verified per fixture.
- **T2 (aggressiveness endpoints).** As λ→0 the policy is the point-estimate greedy; as λ grows the
  switch set shrinks monotonically, so **switch rate is non-increasing in λ** (policy value need not be).
- **T3 (cohort-safe improvement).** Under the unified simultaneous-confidence event,
  `V(π_safe) ≥ V(K*_fixed) − ε`. This is a **cohort** guarantee, not a per-bank guarantee.
- **T4 (safe fallback).** If no λ meets the safety constraints, `π_safe = K*_fixed`.
- **T5 (adoption boundary).** If operational Δ>0 and incremental cost>0, `H* = C_incremental/Δ`; if
  operational Δ≤0 there is no finite positive H*.

## 3. Truth regimes (defined by ORACLE quantities only)

Frozen boundaries (facility-grounded multiples of the routing cost unit RC=0.0099; independent of any
OPAL/selector result): `g0 = 0.01` (NULL upper), `g1 = 0.03` (POSITIVE lower), `η_min = 0.50`.

- **NULL_OPPORTUNITY**: `G_M ≤ g0`.
- **WEAK_AMBIGUOUS_OPPORTUNITY**: `g0 < G_M < g1` — **descriptive only**, no hard OC target.
- **POSITIVE_ACTIONABLE_OPPORTUNITY**: `G_M ≥ g1` **and** deployable observability `η = G_XZ/G_M ≥
  η_min` **and** real K-heterogeneity (≥2 optimal-K classes with ≥0.15 mass, min class mass ≥0.10, min
  utility gap ≥0.005). OC targets bind on NULL and POSITIVE only.

**Facility axes.** AXIS-R (routing): capacity heterogeneity across banks, under/over-provision loss,
matched-capacity success. AXIS-I (observability): survey separability of the latent required capacity.
No "OPAL success probability" is set directly. Every fixture records its parameter→facility mapping.

**Fixture selection** uses only oracle `G_M`, `G_XZ`, optimal-K support, utility-gap support, and
facility plausibility — never OPAL/selector value, p-values, safety pass/fail, probe purchase, or MoE
results. Candidate mechanism grid = 432 fixtures; classified 12 NULL / 291 WEAK / 129 POSITIVE; three
per stratum are taken by frozen fixture-id hash ordering (no hand-picking). Feasible: POSITIVE and NULL
both have ≥3 fixtures. If POSITIVE were infeasible → `STAGE2_POSITIVE_TRUTH_REGIME_NOT_FEASIBLE`.

## 4. λ family (frozen `core_lambda_grid_v1`)

`greedy(0.0), legacy_lambda_0p25(0.25), lambda_alpha_0p20(0.8416…), lambda_alpha_0p10(1.2816…),
lambda_alpha_0p05(1.6449…), lambda_alpha_0p003(2.7478…)`. All λ share one value estimator, feature set,
cross-fitting, contrast-uncertainty definition, cost contract, CRN and bootstrap family; only the
threshold varies. **No best-λ selection**, ever (Stage-1 curve is not used to add a favourable λ).

## 5. Primary baseline and cohort-safe selector

`K*_fixed = argmax_K V(K)` estimated **only** on training/calibration population (validation never
participates). Reports distinguish training-learned fixed K, oracle best fixed K (descriptive), and
deployed fixed K.

**Cohort-Safe K.** `λ_safe` is selected **only** on calibration data by the frozen rule:

    λ_safe = min { λ : LCB_{1-α}[V(π_λ) − V(K*_fixed)] ≥ −ε  AND  UCB_{1-α}(per-deviation harm) ≤ h_max }

tie → larger λ; none → fixed-K fallback; frozen before lock-validation; unchanged after. **No per-bank
99.7% gate** — cohort-level simultaneous bound only. The safety budget is an explicit function:

    ε = r_switch_max · δ_harm_max + C_decision + C_probe
      = 0.20 · 0.05 + 0.0033 + 0 = 0.0133

`r_switch_max=0.20` (max cohort switch rate charged to safety), `δ_harm_max=0.05` (per-deviation
downside tolerance = 5% of success value, facility risk appetite), `C_decision=0.0033` (frozen D2 cost
contract), `C_probe=0` (NO_RUNTIME_PROBE primary). `h_max = δ_harm_max = 0.05`. Comparators registered:
fixed-K, greedy-K, all core λ, cohort-safe K, oracle-K (descriptive), legacy learned selector
(descriptive). **Greedy carries no safety claim.**

## 6. Probe and MoE (secondary; primary is isolated)

Primary selector isolates `GLOBAL_MODEL + NO_RUNTIME_PROBE`. Secondary 2×2×2 factorial: value model
∈ {global, global+soft residual experts}, information ∈ {survey-only, cost-aware probe}, selector ∈
{greedy, cohort-safe} = 8 executed policies plus fixed-K and oracle. Soft experts use nested CV with
one-SE selection and honestly degrade to `E=0 / GLOBAL_ONLY` when no stable heterogeneity exists (never
force-retained). Probe includes explicit `no_probe`; net EVOI = gross decision value − resource −
latency and counts only when the probe **changes the action**. Probe/MoE may be inactive without
failing the primary. Forced-exploration propensity is derived from `compute_probe_exploration_power.py`
to reach the action-change calibration precision under a cost cap; **required 0.21 ≤ cap 0.25** →
feasible, exploration cost fully charged, exploration closed during validation.

## 7. Primary claims (one multiplicity family, FWER α=0.05, max-t)

- **PC1 opportunity diagnostic OC** — NULL false-positive ≤ 0.05 (calibrated conservatively at the 97th
  percentile), POSITIVE sensitivity ≥ 0.90; thresholds frozen on independent calibration; WEAK descriptive.
- **PC2 cohort safety** — in each primary regime `V(π_safe) − V(K*_fixed) ≥ −ε` via simultaneous LCB;
  any significant adverse effect = FAIL.
- **PC3 positive-regime headroom recovery** — defined only when `LCB(G_M) > g0`:
  `ρ_safe = (V(π_safe) − V(fixed)) / (V(π*_M) − V(fixed))`, target `ρ_min = 0.25`.
- **PC4 frontier regime interaction** — equal-weight frontier functional
  `F_r = (1/|Λ|) Σ_λ Δ_r(λ)`, `F_POSITIVE − F_NULL > δ_F = 0.01` (scientific relevance, **not** the
  Stage-1 observed difference). No best-λ; full per-λ curve is secondary.
- **PC5 adoption boundary** — `Δ(λ,H) = Δ_op(λ) − (C_learned − C_fixed)/H`, `H*(λ) =
  C_incremental/Δ_op(λ)`; target is **boundary-estimation precision** (relative CI half-width ≤ 0.5),
  not lifecycle positivity at any favourable H.

## 8. Cost contract and H

Disambiguated components each with an independent ledger/source/unit/allocation/model-dependency:
`fixed_K_selection_cost` (partial-identification), `fixed_K_characterization_cost = 108`,
`learned_K_training_cost = 2737.152`, `soft_expert_incremental_cost`, `probe_training_cost`,
`runtime_probe_cost = 0.12`, `latency_cost = 0.02`, `deployment_inference_cost`. The fixed-K selection
cost is not identifiable to a single value from the external design, so it is frozen as a
**partial-identification interval** `C_incremental ∈ [2737.152, 2845.152]` (characterization common vs
fixed bears nothing); favourable endpoints are never chosen. H scenarios {250, 1000, 3000, 10000,
100000}: 1000 is the campaign-level reference (not a single truth), 100000 is stress-only. H is never
used to select the selector. H* is reported continuously with the incremental-cost band; operational
Δ≤0 → `NO_FINITE_BREAK_EVEN`; LCB≤0 → H* upper CI `RIGHT_CENSORED_INF`. At H=1000 the per-deployment
incremental cost (2.737–2.845) exceeds the per-deployment utility upper bound (success_value=1), so
lifecycle-positive at H=1000 is **mathematically impossible** and is **not** a success condition.

## 9. Data strata and iteration budget

Four isolated layers: `DESIGN_POWER_SIMULATION`, `CALIBRATION_DEVELOPMENT`, `LOCK_VALIDATION`,
`EXTERNAL_SHADOW_VALIDATION` — non-overlapping seeds, campaign IDs, banks, CRN registries and folds.
Stage-1/D2 banks never enter Stage-2 validation. Development iteration budget = **2**; power/design
simulations are logged separately; after lock-validation, λ/regime/margin/probe are frozen; no
rerun-until-pass.

## 10. Power (actually simulated; not hand-filled)

Frozen planning noise `σ_c = 0.06515` (D2 paired-contrast residual SD) × inflation `1.25` →
`σ_plan = 0.0814` (variance ×1.5625; basis: development→validation degradation + cross-fitting loss).
Candidate campaign sizes (banks/stratum) {400, 800, 1600, 3200}; **frozen size = 400** (smallest
meeting every primary target). At N=400: PC1 NULL-FP ≈ 0.037–0.047 (≤0.05), POSITIVE sensitivity 1.00;
PC2 safety power ≈ 0.94–1.00; PC3 recovery power 1.00; PC4 interaction power 1.00; PC5 relative
half-width ≈ 0.165 (≤0.5). If no size met all targets → `STAGE2_POWER_NOT_FEASIBLE_WITHIN_COMPUTE_BUDGET`.

## 11. Multiplicity

Primary family (7 members): PC1-NULL-FP, PC1-POSITIVE-sensitivity, PC2-NULL, PC2-POSITIVE, PC3, PC4,
PC5. Secondary family: full λ frontier, probe effects, MoE effects, 8-policy factorial, WEAK stratum, H
scenarios. All members carry explicit IDs, share one resample plan, and use max-t / registered strong
control; families are non-empty and never split-then-claimed-jointly-controlled.

## 12. Readiness

This design freezes when: protocol complete; frozen config has no placeholder; truth regimes feasible;
POSITIVE fixtures mechanism-defined; λ grid and λ_safe rule frozen; margins/ε independently sourced;
power met; sample sizes/probe rate frozen; cost ledger complete; H/H* rules frozen; multiplicity
complete; compute feasible; validator PASS; tests PASS; Stage-1/D2/S2/D4 byte-identical; readiness
hashes bound. Terminal state: `READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D5`. The next allowed action is to
**implement and validate** the new experiment pipeline — never to run it from this design stage.
