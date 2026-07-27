# OPAL Frontier G3-D6 comparator reanalysis V1

Status: `FROZEN_REVIEWER_REQUESTED_RETROSPECTIVE_SECONDARY_ANALYSIS`

## Evidence role and immutability

This analysis was specified after the primary D6 independent-validation result
was known, in response to a reviewer request for sensitivity context. It is not
confirmatory, does not change the frozen D6 threshold or primary claim, and may
read but must not overwrite either D6 run directory. Outputs go only to
`outputs/opal_frontier_g3_d6_comparator_reanalysis_v1`.

The unit is one fixture with one campaign. All rules are applied to the same
400 NULL and 500 POSITIVE independent-validation fixture scores.

## Frozen battery

1. `always_abstain`: never activate; negative control.
2. `always_activate`: always activate; positive endpoint.
3. `zero_score`: activate iff the frozen evaluation score is greater than zero.
4. `gaussian95_tuning`: activate iff the score is greater than the NULL-tuning
   mean plus `1.6448536269514722` times the sample standard deviation.
5. `empirical95_tuning`: activate iff the score is greater than the empirical
   95th percentile of the 140 NULL-tuning scores, using the order statistic
   with one-based index `ceil(0.95*n)`.
6. `risk_controlled_d6`: activate iff the score is greater than the already
   frozen D6 threshold.
7. `oracle_regime_label`: activate exactly for the registered POSITIVE
   mechanism label; non-deployable descriptive ceiling.

Rules 3--6 use the same score and differ only in threshold selection. No
validation outcome is used to set a threshold.

## Frozen summaries

For every comparator report NULL false-activation count/rate and exact
two-sided 95% Clopper--Pearson interval, POSITIVE activation count/rate and
exact two-sided 95% interval, balanced accuracy, and activation rate over all
900 fixtures. Report the one-sided 99.5% NULL upper bound as a descriptive
risk diagnostic. Only `risk_controlled_d6` retains the original D6 binding
claim; no comparator receives a new pass/fail claim.

Pairwise differences from `risk_controlled_d6` are computed on the same units:
NULL false-activation difference and POSITIVE sensitivity difference, each
with a deterministic fixture-stratified percentile bootstrap (10,000
replicates, seed 20260726). These intervals are descriptive and unadjusted;
the full battery is shown without selecting a winner.

## Validation

The reducer must verify:

- the calibration freeze and independent-validation seal hashes;
- 140 unique NULL tuning fixtures, 400 unique NULL validation fixtures and 500
  unique POSITIVE validation fixtures;
- zero overlap among the three fixture sets;
- the D6 threshold equals the sealed threshold;
- recomputed D6 counts reproduce 0/400 and 342/500;
- the source run trees are byte-identical before and after the analysis;
- every output row is attributable to one frozen comparator definition.

