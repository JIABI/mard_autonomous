# OPAL-G3 D2 Corrective Implementation Report (final pre-run pass)

Final state: **`READY_FOR_AUTHOR_DECISIONS`**. 138 tests, 0 failures/errors/skips. All 55 semantic
acceptance conditions pass; 20 negative fixtures pass; PYTHONHASHSEED determinism holds. D1 0/37
changed; retained diagnostic smoke preserved at `outputs/diagnostic_smoke_RETAINED/`. No formal phase
frozen or run; no `AUTHOR_CONFIRMED`; no author signatures created. Baseline hashes:
`governance/corrective_baseline/PRE_PATCH_ABC_HASHES.json`.

## Defects fixed
| Item | Defect | Fix |
|---|---|---|
| C | `hash(b) % 5` in DR fold (non-deterministic) | `stable_seed(master,"dr_fold",bank) % n`; fold-map hash recorded; PYTHONHASHSEED-identical summaries |
| J | `np.clip(evoi,...)` hid errors | `_attainable_utility_range` theoretical bound; **raise** on violation beyond 5·MC-SE; negatives preserved |
| F | max-t reported union `n_cells` for every key | per-key contributing cells/banks, `min_banks_per_cell`, `missing_cells`, `sufficient_cells`; `min_cells` enforced |
| B | missing uncertainty `setdefault(0.0)` | removed; missing/non-finite → registered HIGH uncertainty (abstain first); frozen-flag semantics corrected (dev=False, IV/conf=True) |
| A | C1 only labelled INFEASIBLE, no matching algorithm | new `budget_match_d2.py`: cohort budget matching via deterministic SHA-256 mixture of two registered comparator operating points; `equal_resource_assignment_ledger.csv`; C1 gated by real match; target budget author-pending |
| D | C9 counted all acquisition strategies | OPAL claim counts only `decision`-focused probes; `05c_probe_attribution.csv` with reconciliation identity (all == Σ by strategy) |
| I | partial-ID an ad-hoc attribute lost on copy | `partial_identified` + `support` are declared dataclass fields; `copy()`/`to_dict`/`from_dict` preserve; `update()` clips to support |
| E | evidence efficiency selected banks on eval improvement | cell-balanced aggregate ratio over all banks, bootstrap ratio CI, `INCONCLUSIVE_DENOMINATOR` |
| G | φ* was midpoint only | crossing/censoring taxonomy in `phi_star`; C3 requires a supported sign crossing |
| Genuine DR | `dr = ips` | cross-fitted AIPW with leave-own-fold-out outcome model; distinct from IPS; `raw` AIPW terms; suppressed on overlap/ESS failure |
| Tail | tail constant zero | tail joined from action-path ledger into the value table and frontier/safety summaries |

## Key numerical smoke diagnostics (non-evidentiary)
- Coordinate r prior mean bounded to registered support `[0.1, 8]` (max 4.56; was 24,710); var ≤ 15.6 (was 2.1e8).
- Decision EVOI validated within the attainable utility bound (was 2.1e8); negatives reported.
- Equal-resource: target 0.338 (OPAL cohort budget incl. amortized training) **not bracketed** by comparators' attainable interval `[0.0137, 0.0286]` → C1 `INFEASIBLE`, interval reported. Target budget + resource definition are author decisions.
- Probes charged: **OPAL decision-focused = 9**, all-strategy = 439 (infogain 144, panel 144, uncertainty 142); reconciliation identity holds.
- IPS 0.6693 vs genuine DR 0.6678 (distinct).
- PYTHONHASHSEED 0 vs 99: byte-identical scientific summaries.

## Author-freeze blockers (must be signed before freeze; `governance/OPAL_D2_AUTHOR_DECISIONS.md`)
C4 boundary-shift, C7 evidence-efficiency margins, `phase_boundary_shift_interpretation`,
`minimum_oracle_recovery_fraction`, `maximum_information_cost`, `equal_resource_target_budget`,
`equal_resource_resource_definition`, `margin_status=AUTHOR_CONFIRMED`. None were derived from the smoke.

## Readiness vocabulary
`BLOCKED_ENGINEERING` / `BLOCKED_SCIENTIFIC_IMPLEMENTATION` / `READY_FOR_AUTHOR_DECISIONS` /
`READY_FOR_AUTHOR_FREEZE` / `FROZEN_READY_FOR_DEVELOPMENT_RUN`. Only the last permits an executable
formal development command; the current state is `READY_FOR_AUTHOR_DECISIONS`.
