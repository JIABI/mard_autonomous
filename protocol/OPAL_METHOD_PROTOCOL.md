# OPAL-G3 Method Protocol

Status: **DRAFT - DEVELOPMENT-READY, NOT FROZEN**
Date: 2026-07-20

This protocol fixes the OPAL estimands, policies, oracles and downgrade rules for
DEVELOPMENT. It is not FROZEN: confirmatory simulation and specification-locked
external evaluation are BLOCKED until this document, the power/compute report, the
data-selection protocol and the four governance files are frozen and hashed.

## Estimand
Registered friction-response value: D_pi(phi) = phi*S_pi - L_pi - C_info, using the
detailed frozen cost ledger (reservation, setup, idle, cancellation, spot, decision,
delay, info) when it is not reducible to the three-term form. phi scales ONLY the
commitment-friction components; info/decision costs do not share the coefficient
unless a frozen contract amendment says so.

## Unified structure
UNDERWRITE (mechanism-aware MoE; expert count by BIC on the development split;
observable features only; ABSTAIN out of support) -> ACQUIRE (decision-focused
EVOI; bank- and fleet-level; stop at non-positive net EVOI) -> RESERVE (K in {0,1,2},
configurable; separate cost ledger) -> EXERCISE (MRAD frozen executor + a second
sequential executor; adaptive noise only for adaptive policies) -> SETTLE (no-recycle
/ naive / IPS / DR with audit rates {0,.02,.05,.10}; overlap/ESS diagnostics;
time-fleet split).

## Arms (10)
one_look_no_reserve; reserve_all_mrad; fixed_eight_probe_g2; static_moe_qualifier;
am_evoi_no_option; full_opal; random_budget_matched; class_only_low_info;
uncertainty_only_acquisition; info_gain_untargeted_acquisition. Budget-matched
comparisons satisfy exact cohort-level budget conservation.

## Oracles (descriptive only)
contract_oracle; information_oracle; full_action_space_oracle. Cross-fitted
selection/evaluation; both directions reported; feasible-oracle gaps by mechanism,
friction, executor and evidence regime. A finite-action oracle is never called a
universal impossibility bound.

## Inference
Simultaneous max-t bands over the full friction grid; phi_star with uncertainty and
right-censoring (phi_star > phi_max) when no supported crossing occurs; success,
resource, cost-adjusted utility and tail-risk reported separately. Shape assumptions
are tested, not imposed.

## Downgrade rules
Unsupported/null/right-censored results are valid and reported unchanged. If the
public external layers do not pass Phase 0, their claims are downgraded or removed
before freeze; synthetic dynamics are never relabelled as physical validation.

## Freeze conditions
FROZEN requires: Phase-0 public-data lock complete with a non-empty eligible pool
meeting the power requirements (or the external layer formally removed); the
power/compute report fixing sizes, strata quotas and the friction grid; and recorded
SHA-256 for this protocol and the governance bundle.
