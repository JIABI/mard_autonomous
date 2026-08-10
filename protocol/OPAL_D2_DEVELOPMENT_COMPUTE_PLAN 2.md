# OPAL-G3 D2 Development Compute Plan (FREEZE CANDIDATE)

Status: `DRAFT_D2_FREEZE_CANDIDATE`. CPU-only, one worker by default. Row counts are exact
formulas from the production loops in `opal.generate_d2`; wall time / peak memory are
derived from the measured non-evidentiary smoke, not asserted.

## 1. Bank accounting

| Quantity | Value |
|---|---|
| In-support banks | 720 = 45 cells × 16 banks/cell |
| OOD banks (separate stratum) | 90 |
| **Total generated banks** | **810** |
| K levels | 3 (0,1,2) |
| Executors | 2 (MRAD, tracker_running_mean) |
| Label (cross-fit) seeds | 4 (0–3) |
| Evaluation seeds | 4 (4–7) |
| **episodes_per_bank_seed** (operative field) | 96 |
| Friction points φ | 7 |
| Arms | 11 |
| Commitment modes | 4 |

## 2. Exact raw row counts (normalized design)

The normalized design simulates each binary environment/K/executor outcome **once** and
reuses it through an assignment ledger; it does **not** duplicate binary outcomes per
arm/φ/mode.

**Counterfactual episode outcomes** (the only long table), streamed:
```
810 banks × 3 K × 2 executors × 4 eval seeds × 96 episodes = 1,866,240 rows
```
(Label-side simulation reuses the same evaluate_k over 4 label seeds for the underwriter and
is aggregated, not materialized per episode.)

**Assignment ledger** (one row per policy decision, no binary duplication):
```
11 arms × 4 modes × 7 φ × 810 banks × 2 executors = 498,960 rows
```

**Aggregates** (small): `bank_k_success` = 810×3×2 = 4,860; `underwriter_posterior_events`
= 810; `probe_acquisition_events` ≤ 810×4×(≤3); contracts and manifests O(10).

**Avoided duplication.** The old unnormalized design would have added a
`3-arm × 7 φ × 810 × 2 × 4 × 96 = 13,063,680`-row policy episode table (total ≈ 14.9M). The
normalized design replaces that 13.06M-row table with the 498,960-row assignment ledger +
a reconstruction join, a ~26× reduction in the second table.

## 3. Storage estimate

- Counterfactual table ≈ 1.87M rows × ~60 bytes ≈ **~110 MB** (streamed; gzip-friendly).
- Assignment ledger ≈ 499k rows × ~180 bytes ≈ **~90 MB**.
- Reports/aggregates ≈ a few MB.
- **Total raw ≈ 200–250 MB** (vs ≈ 1.5 GB for the old unnormalized design).

## 4. Measured smoke throughput → full-run projection

Non-evidentiary smoke (48 banks, 8 ep/seed, 2 eval seeds → 4,608 counterfactual rows):
- **Wall: 1.0 s. Peak RSS: 36.9 MB** (streaming; RSS bounded by per-key aggregates, not rows).

The full run simulates ≈ **405×** the smoke's counterfactual episode volume
(1,866,240 / 4,608). Simulation dominates runtime, so a first-order projection is **~7 min**
of counterfactual simulation plus label-side simulation, underwriter cross-fit, assignment,
reduction and validation — **estimated ~10–30 min wall on this machine**. This is a projection;
the actual wall time is recorded from the run and must not be asserted as final until then.

Peak memory stays low: the long table is **streamed** via `generate.StreamWriter`, and the
validator is **chunked** (`validate_d2`, bounded by the distinct-key set, no pandas full-file
read). Expected full-run RSS is a few hundred MB (numpy + per-key dicts of size 810×3×2).

## 5. Determinism / parallelism

- All seeds are SHA-256 derived (`governance.stable_seed`); no Python `hash()`.
- Default **one CPU worker**. Multi-worker CPU sharding is **not** implemented; the runner
  fails closed on `OPAL_WORKERS>1`. If added later it must use bank/cell-specific seeds with
  byte-stable merge ordering so 1-worker and N-worker outputs are numerically identical.
- No GPU/accelerator dependencies (CPU-only: numpy + stdlib).

## 6. Streaming requirement (retained)
`counterfactual_episode_outcomes.csv` is streamed row-by-row. `policy_episode_outcomes.csv`
is **not** produced by default (it was the duplicated canonical table); if ever needed it is
an optional derived export from the join, never materialized during the full run.
