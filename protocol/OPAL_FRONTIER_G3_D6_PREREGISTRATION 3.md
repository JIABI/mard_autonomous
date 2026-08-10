# OPAL-FRONTIER G3-D6 Preregistration — Constrained-Risk Opportunity Diagnostic

- **study_id:** OPAL_FRONTIER_G3_D6
- **name:** CONSTRAINED_RISK_OPPORTUNITY_DIAGNOSTIC
- **role:** PROSPECTIVE_METHOD_REDESIGN_AND_INDEPENDENT_VALIDATION_PLAN
- **confirmatory:** false · **author_signed:** false · **experiment_run_permitted:** false (design/power only)

D6 is not a D5B rerun, not a threshold-lowering to salvage results, not a sensitivity-margin relaxation, not
a repackaging of the (exposed) D5B grid, and not a confirmatory D5. It redesigns the *threshold-calibration
rule* while keeping the frozen D5 opportunity score, and it validates on a fresh continuous mechanism
population. This document completes design, power and readiness-to-implement only; no D6 experiment,
generator, smoke or validation is run.

## 1. Core method (Neyman-Pearson / conformal risk control)
Frozen score `S(X)` = the D5 per-campaign opportunity statistic (mean greedy delta vs the deployed K0=1). The
threshold τ is selected ONLY on the D6 calibration population by the constrained rule

    maximize  Sensitivity(τ)   subject to   UCB_{1-alpha}( NULL FPR(τ) ) <= 0.05.

Because the score is monotone in τ, this is "choose the lowest τ that keeps the NULL false-positive risk
controlled." τ is never tuned on validation. If no non-trivial τ satisfies the risk constraint,
`fallback = ALWAYS_FIXED_K / ABSTAIN` (a legitimate result, not a failure).

## 2. Binding claim vs estimation
- **PC1_D6_NULL_RISK_CONTROL (BINDING):** independent-validation `UCB(NULL FPR) <= 0.05` (component α=0.005),
  plus `CALIBRATION_COVERAGE_OC_PASS` (the threshold-selection procedure controls risk under repeated study).
- **PC1_D6_POS_SENSITIVITY (ESTIMATION_ONLY):** point estimate, exact/simultaneous CI, calibration and
  validation estimates, cost-adjusted sensitivity, regime/fixture heterogeneity, action-change rate, net
  value. **No sensitivity threshold** (no >=0.90/0.85/anything) is registered; it does NOT enter joint primary
  success. A 0.5 descriptive reference line may be shown but is not a claim.

The scientific question is therefore "under controlled NULL false-positive risk, what sensitivity is
achievable?" — not a bet on a knife-edge sensitivity threshold.

## 3. Anti-trivial-abstain objective
Although sensitivity is not binding, the threshold objective genuinely maximizes sensitivity subject to risk
control (never a higher τ merely to make the risk number prettier). The design reports selected τ, activation
rate, sensitivity estimate, action-change rate, net operational value, regret vs fixed-K, and the fraction of
available oracle headroom recovered. A low sensitivity is reported honestly, never converted into a failure
threshold.

## 4. KNIFE_EDGE_REGISTRATION_PROHIBITED (governance rule)
A binding pass/fail quantity θ with limit c is allowed as a binary claim only if a design-stage assurance
margin exists: `|θ_plan − c| >= Δ_design`, where Δ_design = registered inferential half-width + Monte-Carlo
uncertainty allowance + transport/degradation allowance; equivalently `P(planned confidence bound meets
target) >= registered assurance` (assurance >= 0.80, point success probability >= 0.90). Otherwise
`quantity_role = ESTIMATION_ONLY`. Prohibited: moving the limit post hoc, subtracting a tiny epsilon from a
point estimate, registering ~0.902-vs-0.90 quantities as binary, or manufacturing significance by unbounded
simulation. Historical illustrations (rule only, never parameter tuning): D3B 0.8967 vs 0.90; G_M 0.0199 vs
g1=0.02; D5B 0.9021 vs 0.90.

## 5. FPR is not a knife-edge either
The NULL risk target 0.05 is unchanged. The threshold calibration carries a safety margin decided by the
algorithm and sample size so that `P(validation UCB(NULL FPR) <= 0.05) >= 0.80`. If the achievable FPR were
stuck at the 0.05 boundary, the response is more calibration information / a more conservative τ / demotion to
risk estimation — never relaxing 0.05. On the continuous population the frozen score's NULL FPR is ≈0.016 at
the operating τ, a comfortable ~0.034 below the limit (knife_edge=false).

## 6. Continuous mechanism population (CONTINUOUS_MECHANISM_POPULATION_V1)
Validation fixtures are drawn from a pre-registered continuous parameter distribution (continuous axes:
p_match, under/over penalty, signal_p, routing-cost multiplier, common-success shift; need_dist ~ Dirichlet).
The discrete D5/D5B lattice has Lebesgue measure 0 under this distribution, so no D6 fixture equals a lattice
point and no D5B fixture ID is reused. The D5B unused grid — whose mechanism truth was EXPOSED during D5B
design — is NOT used for D6 independent validation. Three isolated seed namespaces
(`D6_DESIGN_POWER_SIMULATION`, `D6_CALIBRATION`, `D6_INDEPENDENT_VALIDATION`) have zero overlap; the validation
seed is sealed by a commitment hash and read only by the final validation runner (a commitment, honestly not
hardware-enforced blinding).

## 7. Threshold calibration validity
Calibration uses a SPLIT design: a NULL threshold-tuning subset selects the candidate τ; an independent NULL
risk-lock subset applies the exact one-sided Clopper-Pearson UCB to the locked τ; if the lock UCB exceeds
0.05 the diagnostic falls back to ALWAYS_FIXED_K/ABSTAIN. Validation is fully independent. (A simultaneous
risk-band alternative over the whole threshold class is registered as a candidate; the split method is
selected for coverage stability.) The threshold class is a monotone fine grid frozen before any calibration
outcome; the "interesting region" is never adaptively refined after seeing the curve.

## 8. Secondary claims
- **PC2 Safe-K non-harm** may remain binding with ε=0.0133 UNCHANGED, but only if the knife-edge assurance
  margin holds; otherwise it is reported as a safety bound (estimation). ε is never modified.
- **PC3-PC5** (oracle-gap recovery, frontier interaction, H* boundary) remain secondary validation and are
  promoted to joint primary only under an independent power computation satisfying the knife-edge rule.

## 9. Design & power outcome (this study)
Frozen inputs: score, K0=1, ε=0.0133, FPR target 0.05, banks/campaign 200. Alpha: PC1_D6_NULL_RISK_CONTROL
component α=0.005 (one-sided exact CP), MC-coverage confidence α=0.01. The FPR upper bound is exact
Clopper-Pearson (conservative by construction; coverage confirmed across NULL truth zones). A cost-minimal
feasible design exists: n_null_tuning=30, n_null_risk_lock=40, n_pos_cal=30, n_null_val=50, n_pos_val=100,
M=16 campaigns/fixture, N=200 banks/campaign (250 fixtures, 4,000 campaigns, 800,000 banks). Risk-control
assurance ≈0.92 (point ≈0.92), operating FPR ≈0.016, sensitivity estimate ≈0.87 (CI half-width ≈0.022,
estimation-only), fallback rate ≈0.05.

    STATUS = READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6
    experiment_run_permitted = false

No D6 experiment generator is written and no smoke/validation is run in this task. The only next allowed
action is to implement and independently validate the D6 pipeline under the frozen design.
