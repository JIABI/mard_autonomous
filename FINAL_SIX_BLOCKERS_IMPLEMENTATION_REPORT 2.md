# OPAL-G3 D2 — Final Six-Blocker Scientific-Implementation Report

**Final state: `READY_FOR_AUTHOR_DECISIONS`** (acceptance blockers: none; remaining items genuinely
require author signature). No formal development / internal-validation / confirmatory outcomes were
generated. No phase was frozen or run. No `AUTHOR_CONFIRMED` was set and no author-decision row was
signed by software. D1 is byte-for-byte unchanged (37/37 files). The retained smoke is preserved and
was used only diagnostically — never to choose any margin, budget, boundary, probe price, mechanism,
sample size or threshold.

All numeric claims below are replayed values / mathematical identities (see
`FINAL_SIX_BLOCKERS_NUMERICAL_AUDIT.json`), not file-or-column existence flags. The audit
(`final_audit.py`) reproduces each defect on a failing fixture and requires the fix.

---

## Blocker 1 — Frozen OOD / selective-risk threshold artifact
- New module `src/opal/ood_threshold_d2.py` (schema `OPAL-D2-OOD-THRESHOLD-v1`).
- **Development** builds `artifacts/ood_abstention_thresholds.json` with *literal* per-coverage
  uncertainty thresholds (e.g. `{0.5:48.50, 0.8:164.53, 1.0:164.53}`), the development bank-id hash,
  config/model/ledger hashes, and a recomputed `artifact_sha256`.
- **IV / confirmatory** LOAD the frozen artifact, call `verify_artifact()` (fail-closed on schema,
  `source_phase`, self-hash recompute, config hash, model hash) and `apply_literal()` — retaining
  banks with uncertainty ≤ the literal threshold, **no reranking or refitting** on their own banks.
- Missing / NaN / inf uncertainty → registered HIGH value (`1e6`) → **abstain first, never retained
  at zero** (`clean_uncertainty`).
- `summaries/12_abstention_selective_risk.csv` expanded (12 rows; literal_threshold, artifact hash,
  source phase, frozen flag, missing-uncertainty count, tail risk, calibration source).
- Failure injection: `test_ood_artifact_mutation_detected` (mutated threshold caught by self-hash;
  wrong config-hash / wrong phase refused), `test_ood_missing_uncertainty_abstains_never_zero`.
- Audit: `ood_threshold_artifact_and_replay = PASS`.

## Blocker 2 — Equal-resource estimand (C1) resolved scientifically
- New `budget_match_d2.common_support()` — **pre-outcome**, resources only (no success / utility /
  oracle information enters it). Symmetric resource frontiers for `full_opal` and the primary
  comparator are constructed from the cost contract; the target budget (if feasible) is the
  outcome-independent intersection midpoint.
- On the smoke, OPAL's attainable cohort resource interval **[0.3234, 0.3447]** (incl. amortized
  training/characterization) does **not** overlap the comparator's **[0.0137, 0.0285]**; the
  intersection is empty → no outcome-independent target budget exists.
- The reducer therefore sets C1 to **`AUTHOR_PENDING_DOWNGRADE`**, role
  `descriptive_feasibility_pending_author_downgrade`, and **removes C1 from the primary multiplicity
  family** (`02d`, manifest marks it `EXCLUDED_no_common_support`). It writes
  `reports/C1_COMMON_SUPPORT_FEASIBILITY.md` and `raw/equal_resource_operating_points.csv`.
- The audit's `c1_common_support_resolved` requires role ≠ primary — it does **not** pass merely
  because C1 is labelled `INFEASIBLE`. Author must sign the downgrade (a) or re-register a resource
  definition / comparator that yields common support (b) in `OPAL_D2_AUTHOR_DECISIONS.md` §7.
- Failure injection: `test_c1_common_support_empty_is_structural`.

## Blocker 3 — Genuine deterministic cross-fitted AIPW / DR
- New module `src/opal/recycling_d2.py`. Outcome regression `m(X,a)` is a per-`(fold,action)` ridge
  fitted on **other folds only** (`fold_of[b] != f`); standardization is fitted inside the training
  fold; **no all-data fallback** — an action with `< min_action_support` other-fold banks is
  suppressed.
- Fold assignment `stable_seed(master, "dr_fold", bank_id) % n_folds`; all bank keys sorted before
  aggregation (PYTHONHASHSEED-safe; two seeds byte-identical, audited).
- AIPW **0.6702** is distinct from IPS **0.6807**; `raw/evidence_recycling_aipw_ledger.csv` (45 rows)
  carries `m_X_A, m_X_pi, correction_term, aipw_term, fold`. Overlap / ESS / support failure →
  suppressed (aipw = None), never a silent fallback.
- Failure injection: `test_aipw_suppresses_on_insufficient_action_support`,
  `test_aipw_fold_map_deterministic_and_cross_fitted`, `test_crossfit_no_same_bank_leakage`.
- Audit: `aipw_ledger_and_cross_fitting = PASS`, `dr_cross_fitted_deterministic = PASS`.

## Blocker 4 — C7 evidence-efficiency economics completed
- `summaries/05b_evidence_efficiency.csv` gains the full cost stack: probe info cost, amortized
  training cost, amortized characterization cost, `total_information_cost`, `opal_net_improvement`,
  `net_recovery_fraction`, `cost_per_recovered_unit`.
- Reconciled to `raw/evidence_efficiency_bank_ledger.csv` via
  `summaries/05d_information_cost_reconciliation.csv`.
- Non-positive denominator → `cost_per_recovered_unit = INCONCLUSIVE_DENOMINATOR` (no division).
- Registered margins (`min_recovery_fraction`, `max_information_cost`) stay author-pending.
- Failure injection: `test_c7_nonpositive_denominator_inconclusive`. Audit:
  `c7_complete_information_costs = PASS`.

## Blocker 5 — Real simulation-based, cell-balanced max-t power module
- New module `src/opal/power_d2.py`. Power is **simulated** under the registered cell structure and
  the **actual max-t decision** (not Bonferroni-normal arithmetic); every estimate carries a
  Monte-Carlo SE; attrition allowance applied; OOD sized separately.
- Sizing uses development realized between-bank SD; smoke variance is never used. Missing variance →
  `MISSING_VARIANCE_OR_MARGIN` (never a fabricated size). `required_banks_per_cell` is monotone in SD
  and reproducible under a fixed seed.
- Outputs: `reports/OPAL_D2_IV_CONFIRMATORY_POWER_PROPOSAL.json` + `..._REPORT.md` +
  `summaries/20_power_and_precision_summary.csv`. The IV/confirmatory configs are never edited.
- Failure injection: `test_power_monotone_in_sd_and_reproducible`. Audit:
  `power_maxt_simulation = PASS`.

## Blocker 6 — φ* boundary estimator + production max-t family
- `inference_d2.phi_star` implements the crossing/censoring taxonomy — a censored boundary (no
  in-grid crossing) yields `NO_CROSSING_IN_GRID`, **never** a claimed shift — with a
  simultaneous-band-inversion confidence set (`summaries/02c_phi_star_confidence_set.csv`).
- Config fields `minimum_registered_cells = 45`, `minimum_banks_per_cell = 1`,
  `primary_multiplicity_family_members`, `bootstrap_replicates`, `max_t_family_id =
  OPAL_D2_PRIMARY_POOLED_v1` are **consumed**: they drive `maxt_family`'s cell-sufficiency gate. The
  registered production family is `{C2, C3, C5}`; C1 is excluded (no common support) in
  `raw/max_t_bootstrap_family_manifest.csv` and `summaries/02d_primary_multiplicity_family.csv`;
  `summaries/02b_friction_boundary.csv` records the boundary curve.
- **C4** estimand remains undefined → author must define the exact estimand + margin, or downgrade
  (`OPAL_D2_AUTHOR_DECISIONS.md` §3). Failure injection:
  `test_phi_star_censored_boundary_not_a_crossing`. Audit: `phi_star_confidence_set = PASS`,
  `production_min_cells_configured = PASS`.

---

## Item 7 — Audit acceptance logic
`final_audit.py` sets `BLOCKED_SCIENTIFIC_IMPLEMENTATION` if any six-blocker semantic check fails,
`READY_FOR_AUTHOR_DECISIONS` only when every scientific computation is complete and the remaining
items genuinely need author signature, `READY_FOR_AUTHOR_FREEZE` only after signing, and
`FROZEN_READY_FOR_DEVELOPMENT_RUN` only after a validated freeze. The seven six-blocker semantic
checks plus the restored acceptance conditions all pass; acceptance blockers list is empty.

## Item 8 — Author decisions
`governance/OPAL_D2_AUTHOR_DECISIONS.md` carries per-decision estimand / units / admissible direction
/ registered value / author / date / sha256, with **explicit pre-outcome alternatives** for C1 (§7:
accept descriptive-feasibility downgrade, or re-register resource definition/comparator) and C4 (§3:
define signed φ*-shift estimand + margin, or downgrade). Software signed nothing and derived nothing
from smoke.

## Item 9 — Guarded scripts
All freeze / prepare / run / preflight scripts and `run_opal_g3_d2_all_guarded.sh` resolve the repo
root from their own location and refuse fail-closed: with nothing frozen, the master runner stops at
`development NOT authorized (no valid independent freeze) — STOPPING`. Refusal behaviour is covered by
the unit suite (unfrozen-run, direct-invocation mismatch, placeholder-margin freeze, env drift, seed
overlap, phase-config mismatch).

## Item 10 — Verification
- Full suite: **146 tests, 0 failures, 0 errors, 0 skips** (includes 8 new six-blocker
  failure-injection tests).
- Two PYTHONHASHSEED reductions byte-identical (audited `deterministic_under_pythonhashseed`).
- Independent replays of the OOD thresholds, common-support budget, AIPW terms, C7 costs, max-t
  family and φ* confidence set (see numerical audit).
- D1 immutability: 37/37 files unchanged.
- Freeze / direct-invocation refusal verified.

**Bottom line:** all six scientific-implementation problems are closed in place with real estimators,
real artifacts and replayable numbers. The only remaining work is genuine author signature; the
system is fail-closed and cannot be frozen or run until the author signs
`governance/OPAL_D2_AUTHOR_DECISIONS.md`.
