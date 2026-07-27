# OPAL-G3 D2 Corrective Implementation Report

Status: `DRAFT_D2_FREEZE_CANDIDATE` — no phase frozen, no `AUTHOR_CONFIRMED`, no evidentiary run.
Preserved pre-corrective hashes: `governance/corrective_baseline/PRE_CORRECTIVE_HASHES.json` (64 files).

## Final verdict
**`READY_FOR_AUTHOR_D2_FREEZE_REVIEW`** — every cost identity, information-set, order-invariance,
replay and freeze-integrity check passes; the simulator D2 engineering pipeline is complete. It is
**not** `NMI submission-package-complete`, because the external public-data layer remains honestly
fail-closed (Causal Chambers C4–C6 pending download; Olympus 0 provenance-verified families).

## Files changed / created
- **New:** `src/opal/cost_contract.py` (authoritative ledger), `src/opal/freeze_bundle.py` (bundle + replay gate),
  `CORRECTIVE_D2_COST_CONTRACT.md`, `CORRECTIVE_D2_TEST_REPORT.json`, `CORRECTIVE_D2_SCHEMA_CHANGELOG.md`,
  `requirements_lock.txt`, `READINESS_REPORT.md`.
- **Rewritten:** `src/opal/generate_d2.py` (episode-level, order-invariant, posterior→exercise, model-cost registry),
  `src/opal/reduce_d2.py` (independent identity recompute), `src/opal/validate_d2.py` (disk-backed SQLite).
- **Edited:** `src/opal/commitment.py` (`disposition_of_unused`), `src/opal/mechbelief.py` (delta-method uncertainty already present),
  `src/opal/phase_control.py` (freeze builds/gate verifies the bundle), `src/opal/d2_integration_check.py`,
  `config/opal_g3_d2.json` (propensity MC-SE tolerance), `scripts/_common.sh` (`MPLCONFIGDIR`), `tests/test_opal.py`.

## Formulas: before → after
| Item | Before (defect) | After (authoritative) |
|---|---|---|
| Spot | `spot_resource` computed, omitted from total | `total = commitment_scaled + spot + decision + delay + info + train + char` |
| φ-scaling | mixed | `commitment_scaled = φ·(reservation+setup+idle+net_cancellation)`; spot/decision/info/train unscaled; success never ·φ |
| Cancellation | `cancel_unit` unused | `net_cancellation = cancel_unit·k_cancelled·(1−refund)`; per-mode `disposition_of_unused` |
| Accounting | `cost(round(mean(k)))` | `mean(episode_ledger(k_i))` — episode-level integers |
| Training cost | all char → `best_fixed_k`, 0 → `full_opal` | model-dependency registry: every learned arm bears amortized train+char; non-learned = 0 |
| Reservation | lazy `dec_map_by` (loop-order dependent) | paths precomputed; reservation reads a frozen expected-exercise map |
| Exercise belief | survey `belief0` always | arm's probe-updated posterior (action path keyed by posterior digest) |
| Oracle | reservation-only utility | full episode-ledger utility (`_oracle_bestK` via `compute_path`) |
| Validator | in-memory Python set of every key | on-disk SQLite grouped queries (bounded memory) |
| Freeze | config-hash only | 26-file protected bundle + aggregate hash + env lock; recomputed at run |
| MoE | single ridge mislabelled | real `crossfit_perk` MoE (honestly selects 1 expert → reported as degenerate) |

## Model-dependency / cost-allocation matrix
| Arm | learned model | active probes | amortized train+char |
|---|---|---|---|
| full_opal, am_evoi, fixed_full_probe_panel, uncertainty/info-gain acq | yes | yes | **borne** |
| best_fixed_k, static_moe_qualifier | yes | no | **borne** |
| one_look, reserve_all_always/microgate, random, all descriptive oracles | no | no | 0 |
Verified in smoke: `full_opal`/`best_fixed_k` mean amortized_training ≈ 0.1584; `one_look`/`random` = 0.
`model_training_cost_ledger.csv` reconciles totals; every ledger row carries `scenario_id` + `training_cost_allocation_id`.

## Authoritative schema
`OPAL-G3-D2-COST-v2` (see `CORRECTIVE_D2_COST_CONTRACT.md`). `resource_cost_ledger.csv` carries every
primitive (`reservation/setup/idle/net_cancellation/gross_commitment/commitment_scaled/spot/decision/delay/
information/amortized_training/amortized_characterization/total`, `k_reserved/exercised/cancelled/idle/spot`,
`success`, `utility`, `schema`). Reducer + validator recompute the identity independently and reject mismatch > 1e-9;
the validator rejects any row whose `schema` ≠ current (old-schema rejection).

## Tests
**107 tests — 0 failures / 0 errors / 0 skips** (`CORRECTIVE_D2_TEST_REPORT.json`). Failure-injection + property tests:
spot-omitted, hard-mode-spot-raises, used/cancel/idle partition, cancellation analytic, rounded-average≠episode-level,
φ-scales-only-commitment, posterior→exercise, MoE serialization/OOF, heterogeneous probe costs, disk-backed duplicate
detection, freeze-bundle mutation, IV/confirmatory dependency, generation order-invariance.

## Smoke metrics (non-evidentiary)
- Banks 48 (45 in-support + 3 OOD); counterfactual rows **68,176**; cost-ledger rows **40,320**; assignment rows **20,160**;
  distinct action paths **4,261**; 22 raw tables, 25 summaries, 7 PDF+PNG figures.
- Generator ≈ 7 s; validator peak RSS **35.8 MB**, temp SQLite **≈ 10 MB** (deleted; `temp_cleaned=true`).

## The four independently re-verified properties
1. **Cost identity** — validator: 0 total / 0 commitment / 0 utility violations across 40,320 rows; spot present in 6,267 rows.
2. **Order invariance** — canonical vs `OPAL_PERMUTE=1`: byte-identical sorted `resource_cost_ledger`, `policy_assignment_ledger`,
   `reservation_decision_events`, `counterfactual_episode_outcomes` (also a suite test).
3. **posterior→exercise** — `full_opal` uses 77 distinct posterior digests (vs 1 for prior-only arms); a controlled two-posterior
   fixture changes `k_exercised` under fixed CRN.
4. **Freeze mutation** — mutating any of the 26 protected files (code or doc) makes `verify_bundle`/`phase_gate` FAIL.

## Determinism / replay
Second clean-directory rerun byte-identical. CRN structural audit 8,618/8,618 (env shared per bank/eval-seed, K-independent;
policy substream unique per canonical path). Full binary replay from recorded seeds covered by `D2ReserveExerciseTests`.

## Unresolved author decisions
Confirm sizes and `d2_inference` margins → set `margin_status=AUTHOR_CONFIRMED`; review the direction-neutral cancellation
interpretation; decide whether the degenerate single-expert MoE is acceptable or a larger candidate set is warranted; then run
`freeze_opal_g3_d2_development.sh` (independent), then IV, then confirmatory — each with its own bundle.

## Unresolved public-data / licence blockers
Causal Chambers C4–C6 need the measurement download; Olympus has 0 provenance-verified families (`OPTIONAL_DESCRIPTIVE`). These
block only the submission-package readiness state, not simulator development. `bottleneck 1.3.5` pandas warning is harmless
(optional acceleration; does not change results) and is documented in `requirements_lock.txt` context.

## Governance
No phase frozen; no `AUTHOR_CONFIRMED`; no author acknowledgement created; D1 byte-identical (0/37). No development/IV/
confirmatory/external evidentiary data generated. No parameter changed to make any result favourable.
