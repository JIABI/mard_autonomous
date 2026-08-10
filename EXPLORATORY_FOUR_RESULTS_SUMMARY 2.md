# OPAL-G3 D2 — full exploratory specification and four Results subsections

Status: **NON-EVIDENTIARY EXPLORATORY; NOT AUTHOR-SIGNED OR FROZEN**

Run: `outputs/opal_g3_d2_exploratory_full`  
Config SHA-256: `4934f28b4495256b985a7fe12d15e93b177adc31b65bc42572a4bbf17a346748`

## Final exploratory specification

The independent unit is the bank. Primary summaries are cell-balanced over 45 registered
in-support mechanism cells (720 banks; minimum 16 banks per cell). Paired contrasts use common
random numbers. The primary simultaneous family is C2, C3 and C5, controlled with a max-t band at
familywise alpha 0.05. C1 and C4 are descriptive; C7 is a separately reported secondary joint
criterion. Bank resampling is performed within mechanism cell for 95% intervals. Cross-policy
evidence recycling uses a five-fold cross-fitted AIPW estimator, with IPS and overlap/ESS as
diagnostics; it is suppressed rather than extrapolated when support fails.

### C1 — full-lifecycle resource feasibility

- Estimand: intersection of OPAL and registered-comparator attainable resource supports, followed
  by separate success, tail-risk, resource and utility frontiers.
- Resource: commitment-scaled + spot + decision + delay + probe information + amortized training
  + amortized characterization, per deployed bank.
- Comparator: `reserve_all_with_microgate`, with `one_look_no_reserve` as its low operating point.
- Tolerance: 0.001 resource units.
- Rule: if the supports do not overlap, report descriptive feasibility only; do not compute or
  claim an equal-budget superiority contrast, and exclude C1 from multiplicity testing.

### C4 — descriptive friction boundary

- Estimand: the first supported zero crossing of the cell-balanced paired contrast
  `full_opal - reserve_all_with_microgate` on the registered phi grid.
- Interval: inversion of the max-t simultaneous confidence band.
- Rule: if no supported crossing occurs, report phi-star as censored with its censoring code.
  There is no boundary-shift pass/fail margin because no scientifically distinct second regime was
  preregistered.

### C7 — evidence efficiency

- Primary oracle: cross-fitted `full_action_space_oracle_descriptive`.
- Baseline: `one_look_no_reserve`.
- Estimand: net oracle-recovery fraction after adding evidence cost back to reconstruct gross OPAL
  decision value, then deducting total evidence cost exactly once.
- Minimum meaningful net recovery: 0.50.
- Maximum total information cost: 4.12745 resource units = 3.8016 registered per-bank training +
  0.15 characterization + 0.17585 maximum complete registered probe panel
  (`0.02 + 0.06585 + 0.09`).
- Joint rule: support only when the lower 95% bound for net recovery is at least 0.50 and the upper
  95% cost bound is at most 4.12745. A non-positive oracle denominator is inconclusive.

The cost ceiling uses exactly the cost components in the estimand. The earlier exploratory value
0.36 was rejected because it was based on an incorrect `3 x 0.12` probe-cost description and
omitted the training and characterization components while calling itself a total-cost ceiling.

## Results subsection 1 — mechanism phase map

Both executors produced the same aggregate reservation phase map: mean K-star 1.75 across 45
cells; 36 cells always selected K=2 and three high execution/process-ratio cells always selected
K=0, with the remaining six high-ratio cells switching between levels. This is a descriptive
mechanism result, not a superiority claim.

Source: `summaries/01_phase_map_summary.csv`; figure: `fig_main_1_phase_map`.

## Results subsection 2 — commitment friction and boundary

At the primary phi=1, fully reversible OPAL exceeded hard-commitment OPAL by 0.05243 utility units
(paired 95% CI 0.04845 to 0.05642; simultaneous CI 0.04844 to 0.05642), giving exploratory support
for C2. For the C4 contrast against `reserve_all_with_microgate`, the simultaneous band remained
strictly negative at every registered phi from 0 to 2. The contrast ranged from -3.95044 at phi=0
to -3.94465 at phi=2; phi-star was therefore censored as
`no_crossing_same_sign_supported`. C4 is reported descriptively with an unbounded-in-grid
confidence set, not as a boundary shift.

Sources: `summaries/02_commitment_friction_response.csv`, `02b_friction_boundary.csv`, and
`02c_phi_star_confidence_set.csv`; figures: `fig_main_2_friction_response` and
`fig_main_5_friction_boundary`.

## Results subsection 3 — resource frontier and reserve/exercise decomposition

C1 found no common full-lifecycle resource support: OPAL's attainable interval was 3.96681 to
4.10721, whereas the registered comparator interval was 0.01394 to 0.02838. Consequently no
equal-budget target exists and no superiority contrast is estimated. The result is a descriptive
feasibility finding.

Under fully reversible commitment, full OPAL reserved 1.75 units on average, exercised 1.2042,
and bought 0.1083 spot units. Under hard commitment it reserved 0.8917, exercised 0.6844, left
0.2072 idle, and bought no spot capacity. The decomposition shows how the commitment contract
changes capacity use without treating structural cost non-overlap as policy superiority.

Sources: `summaries/03_equal_resource_frontier.csv`, `03b_equal_resource_budget_audit.csv`, and
`04_reserve_exercise_decomposition.csv`; figures: `fig_main_3_frontier` and
`fig_main_4_reserve_exercise`.

## Results subsection 4 — oracle gap and evidence efficiency

Against the full-action-space oracle, OPAL's gross improvement over the one-look baseline was
0.08781, versus an oracle improvement of 0.16918. Gross recovery was 0.5190 (95% CI 0.5096 to
0.5284). Total information cost was 3.95243 (95% CI 3.95193 to 3.95310), below the internally
consistent ceiling of 4.12745. However, after deducting that cost exactly once, OPAL's net
improvement was -3.86462 and net recovery was -22.843 (95% CI -23.178 to -22.508). Thus C7 fails
because the net-recovery criterion fails; it does not fail the corrected absolute-cost ceiling.

Oracle-regret non-inferiority also failed: full-action-space regret was 4.03381 with simultaneous
95% CI 4.03128 to 4.03633, far above the 0.01 margin. Decision-focused OPAL charged 67 probes in
total. The main economic conclusion is that gross decision recovery is positive, but the current
amortized model-training cost dominates net value.

Sources: `summaries/05b_evidence_efficiency.csv`, `05d_information_cost_reconciliation.csv`,
`11_oracle_gap_summary.csv`, and `21_registered_claim_checks.csv`; figure:
`fig_ext_5_oracle_regret`.

## Integrity and interpretation

The run contains 20,093,952 distinct counterfactual keys, with no duplicates or invalid binary
outcomes. Cost, commitment, utility and capacity identities have zero violations; independent
reconstruction and all 212,552 CRN replay checks pass. The code suite passes 150 tests and all
negative fixtures. These outputs may be used to draft exploratory Results text, but not as frozen
formal evidence.

“Margins signature” means the author's pre-outcome confirmation of estimands, scientifically
meaningful margins, cost ceilings, alpha, sample sizes, seeds and downgrade rules. It does not mean
signing that a result passed. No signature has been made here.
