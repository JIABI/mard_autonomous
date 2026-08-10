# OPAL-G3 D2 — Unresolved Author Decisions (required before development freeze)

These are genuine scientific choices that must NOT be resolved in the direction that benefits
OPAL, and must NOT be selected from non-evidentiary smoke outcomes. Each blocks
`AUTHOR_FROZEN_D2_DEVELOPMENT` (the freeze scan rejects the `AUTHOR_PENDING` tokens).

## 1. Probe cost anchor / inactive-layer result (item H)
Smoke shows decision-focused EVOI ≪ the registered probe cost, so the probe layer is inactive.
Choose ONE, with written rationale, before freeze:
- **(a)** Keep the registered probe cost and record probe inactivity as a valid scientific result
  (an honest "information not worth its cost" finding). Claim `C9_probe_layer_activity` then reports
  a valid inactive-layer result.
- **(b)** Re-register a different probe cost or a higher-stakes decision context, justified by an
  external rationale independent of the smoke, before development freeze.
Do NOT lower the probe cost merely to make probes activate.

## 2. Commitment-mode contrast (item H)
Smoke shows fully_reversible, soft and strong commitment coincide because the executor leaves no
idle capacity. Choose ONE:
- **(a)** Retain soft/strong as mechanistic negative controls and make **fully_reversible vs hard**
  the principal commitment contrast (registered `C2`).
- **(b)** Register an independently motivated capacity-demand-mismatch scenario (which creates idle
  capacity) before freeze.
No scenario may be added only because it separates the modes favourably.

## 3. Phase-boundary shift estimand (item B3 / Blocker 6 — C4)
`minimum_phase_boundary_shift = 0.5` currently has `phase_boundary_shift_interpretation = AUTHOR_PENDING`.
The φ* boundary estimator, crossing/censoring taxonomy and simultaneous-band-inversion confidence set
are implemented (`inference_d2.phi_star`, `summaries/02c_phi_star_confidence_set.csv`), but the C4
*estimand* is not defined. Choose ONE **pre-outcome** alternative, justified independently of the
smoke's observed φ range:
- **(a)** Define C4 as the signed shift of the estimated friction boundary φ* between the two
  registered regimes, with the claim rule `lower end of the simultaneous φ*-difference confidence set
  ≥ minimum_phase_boundary_shift`. A censored boundary (no in-grid crossing) yields
  `NO_CROSSING_IN_GRID`, never a claimed shift.
- **(b)** Downgrade C4 to descriptive: report the φ* confidence set without a registered pass/fail
  margin, and remove C4 from the primary multiplicity family.
Do not invent a favourable interpretation; the estimand and margin must not come from the smoke's
observed range.

## 4. Evidence-efficiency margin (item B4)
`minimum_oracle_recovery_fraction` and `maximum_information_cost` are `AUTHOR_PENDING`. Register the
minimum oracle-recovery fraction and maximum information cost for `C7_evidence_efficiency`, or mark
the claim secondary/descriptive. Do not derive them from smoke outcomes.

## 5. Primary comparator / friction contrast (item B1/B3)
`primary_comparator = reserve_all_with_microgate` and `friction_contrast = full_opal_minus_primary_comparator`
are freeze-candidate defaults. Confirm the registered primary comparator and the direction-neutral
friction contrast, or register a different fixed primary comparator, before freeze.

## 6. Margins and sizes
Confirm `minimum_success_difference`, `minimum_cell_balanced_regret`, `familywise_alpha`,
`target_power`, `banks_per_cell`, `episodes_per_bank_seed`, seeds, then set
`d2_inference.margin_status = AUTHOR_CONFIRMED`.

## 7. Equal-resource target budget + resource definition (item A / Blocker 2 — C1)
The budget-matching algorithm (`budget_match_d2.match_cohort_budget`) and a **pre-outcome**
common-support analysis (`budget_match_d2.common_support`, resources only, no outcomes) are
implemented. The common-support analysis (`raw/equal_resource_operating_points.csv`,
`reports/C1_COMMON_SUPPORT_FEASIBILITY.md`) shows OPAL's cohort resource support (incl. amortized
training/characterization) does NOT overlap the non-learned comparators' attainable resource
interval, so the intersection is empty and no outcome-independent target budget exists. Consequently
the reducer sets `C1_equal_resource_opal_vs_comparator` to `AUTHOR_PENDING_DOWNGRADE` with role
`descriptive_feasibility_pending_author_downgrade`, and C1 is **not** in the primary multiplicity
family. Choose ONE **pre-outcome** alternative, justified independently of the smoke:
- **(a)** Accept the feasibility finding: register C1 as a *descriptive* equal-resource feasibility
  statement (no equal-budget SUPPORT/FAIL claim), keeping it out of the primary family. Sign the
  downgrade below.
- **(b)** Re-register the resource definition (which costs count) and/or a comparator family whose
  attainable resource interval can bracket a common target budget, then register that
  outcome-independent target budget (intersection midpoint). Do not choose the definition or
  comparator to make the intersection non-empty in OPAL's favour.
`equal_resource_target_budget` and `equal_resource_resource_definition` remain `AUTHOR_PENDING`; do
not derive either from the smoke.

## Signature block (author completes — software will NOT fill these)
| decision | estimand / units | admissible direction | registered value | author | date | sha256 |
|---|---|---|---|---|---|---|
| probe_cost_disposition | probe cost (resource units) | — | `PENDING` | ______ | ____ | ____ |
| commitment_mode_contrast | mode contrast | — | `PENDING` | ______ | ____ | ____ |
| phase_boundary_shift (C4) | φ-shift estimand + min shift (φ units) | ≥ | `PENDING` | ______ | ____ | ____ |
| c1_equal_resource_disposition | descriptive-feasibility downgrade OR re-registered target budget | — | `PENDING` | ______ | ____ | ____ |
| min_oracle_recovery_fraction | fraction ∈ [0,1] | ≥ | `PENDING` | ______ | ____ | ____ |
| max_information_cost | resource units | ≤ | `PENDING` | ______ | ____ | ____ |
| equal_resource_target_budget | resource units + which costs count | — | `PENDING` | ______ | ____ | ____ |
| primary_comparator/friction_contrast | arm + contrast | — | `reserve_all_with_microgate` (confirm) | ______ | ____ | ____ |
| margins_and_sizes → margin_status | — | — | `PENDING` | ______ | ____ | ____ |

Integrity PASS and scientific SUPPORT are separate: the audit may be `READY_FOR_AUTHOR_DECISIONS`
while these remain open. The software is fail-closed; no automated tool signed any row, set
`AUTHOR_CONFIRMED`, or derive a value from the smoke. Freeze stays blocked until the author signs this
file (a signed row replaces `PENDING` with a literal value + author + date + sha256) and it is added
to the freeze bundle.
