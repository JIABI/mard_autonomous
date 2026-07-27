# OPAL-G3 D2 full exploratory estimands

Status: **NON-EVIDENTIARY EXPLORATORY — NOT AUTHOR-FROZEN**

This document supplies a coherent result-independent specification for a full-size exploratory
run. It does not replace the formal author decision record and cannot authorize development,
internal-validation or confirmatory evidence.

## C1 — full-lifecycle resource feasibility

- Estimand: intersection of the attainable cohort resource supports for full OPAL and the
  registered comparator family, plus their separate success, tail-risk, resource and utility
  frontiers.
- Resource unit: `commitment_scaled + spot + decision + delay + probe_information +
  amortized_training + amortized_characterization` per deployed bank.
- Comparator: `reserve_all_with_microgate`, with `one_look_no_reserve` as the low operating point.
- Matching tolerance: 0.001 normalized resource units.
- Decision rule: when full-lifecycle supports do not overlap, report `DESCRIPTIVE` and do not test
  equal-budget superiority. Do not remove fixed model costs merely to create overlap.

There is consequently no numerical target budget when common support is empty. The target is
`null`/not applicable, not an outcome-dependent fallback.

## C4 — descriptive friction boundary

- Estimand: the first supported zero crossing of the cell-balanced paired contrast
  `full_opal - reserve_all_with_microgate` over the registered phi grid, using the max-t
  simultaneous band.
- Uncertainty: invert the simultaneous band to obtain the phi-star confidence set.
- Censoring: if no supported crossing occurs in-grid, report `CENSORED` with the registered
  censoring code.
- Decision rule: descriptive only; no boundary-shift margin and no pass/fail shift claim, because
  the design did not preregister a scientifically distinct second regime.

## C7 — evidence efficiency

- Primary oracle: cross-fitted `full_action_space_oracle_descriptive`.
- Baseline: `one_look_no_reserve`.
- Gross decision-value improvement is first reconstructed by adding evidence cost back to OPAL's
  stored all-in utility. Net recovery then deducts that evidence cost exactly once:

  `(OPAL decision value excluding evidence costs - total evidence cost - baseline decision value) /
  (oracle decision value - baseline decision value)`.

- Total information cost: probe information + amortized model-training + amortized
  characterization cost, cell-balanced over the 45 registered cells.
- Minimum meaningful recovery: 0.50. This encodes “recover at least half of the attainable
  improvement,” independent of the observed result.
- Maximum total information cost: 4.12745 normalized resource units. This is the registered
  per-bank training allocation (3.8016), full three-coordinate characterization (3 x 0.05 =
  0.15), and at most one complete registered probe panel (0.02 + 0.06585 + 0.09 = 0.17585).
  The ceiling therefore uses the same cost components as the estimand and does not depend on
  observed outcomes.
- Support requires both the lower 95% bootstrap bound of **net** recovery to be at least 0.50 and
  the upper 95% bootstrap bound of total information cost to be at most 4.12745. Clear failure of
  either bound is `FAIL`; overlap is `INCONCLUSIVE`; a non-positive oracle denominator is
  `INCONCLUSIVE_DENOMINATOR`.

Information cost is separated from gross decision value and subtracted exactly once when net
recovery is reported.

## Other margins retained for the exploratory run

- Familywise alpha: 0.05.
- Target power: 0.80.
- K-switching threshold: 0.0075 (a decision threshold, not a claim-sized detectable effect).
- Oracle-regret non-inferiority margin: 0.01; inability to resolve it is reported as
  `INCONCLUSIVE`, not converted to support.
- Primary max-t family: C2, C3 and C5. C1 and C4 are descriptive; C7 is a separately reported
  secondary joint criterion.

## Meaning of a formal margins signature

A formal signature is the author's pre-outcome confirmation that the estimands, smallest
scientifically meaningful effects, cost ceilings, alpha, sample sizes, seeds and downgrade rules
are fixed before viewing formal outcomes. It is not a signature that a result passed. This
exploratory specification deliberately uses
`margin_status=EXPLORATORY_PRE_SPECIFIED_NOT_AUTHOR_CONFIRMED`, so it cannot be frozen as formal
evidence.
