# MRAD — how to run this

Single entry point: `./scripts/run_mrad.sh {smoke|main|ablations|mismatch|report|all}`.

## What each stage does

| stage | what it does | writes | est. wall (A100 box) |
|---|---|---|---|
| `smoke` | Tiny 2-episode dry run exercising every code path incl. report gen. | `results/mrad/smoke.json` | ~1 min |
| `main` | Full arm table: oracle / MRAD / mean-timed / best open-loop family / random on 30 held-out eps × 3 noise. | `results/mrad/main.json` | 5–10 min |
| `ablations` | MRAD vs MRAD-no-cert vs black-box-state filter on identical episodes. | `results/mrad/ablations.json` | 3–5 min |
| `mismatch` | Perturb data-generating physics (A × {0.5, 2}, σ × {0.5, 2}, bkg shift) with internal models fixed. Certificate + fallback behavior under mismatch. | `results/mrad/mismatch.json` | 10–15 min |
| `report` | Assembles all JSONs into `results/mrad/REPORT.md` with the pre-registered verdict evaluated literally. | `results/mrad/REPORT.md` | <10 s |
| `all` | smoke → main → ablations → mismatch → report | everything above | ~20–30 min |

Stages are **idempotent**: they skip if the JSON output already exists (rerun with `--force` inside the CLI or delete the JSON).

## Exact commands to run

Run from the **repo root** (the directory that contains both `scripts/` and
`idcoh/` — NOT from inside `idcoh/`, which is the Python package):

```bash
cd /path/to/icwm                # e.g. cd ~/icwm  — `ls` should show scripts/ AND idcoh/
./scripts/run_mrad.sh smoke     # first, quick verification (~1 min)
./scripts/run_mrad.sh all       # end-to-end (~20–30 min)
```

The script self-locates via `cd "$(dirname "$0")/.."`, so calling it by absolute
path from any cwd also works: `/path/to/icwm/scripts/run_mrad.sh smoke`.

To apply the round-1 patches (consistency check + rerun main/ablations/mismatch/report):

```bash
./scripts/run_mrad.sh patch        # ~20-30 min, aborts on config drift
```

**Round-2 audit** (leakage check + canonical config diff + canonical rerun +
n=270 paired power + certificate diagnosis + reconciliation of the three
historical anomalies (random 0.02 vs 0.63; mean-timed 0.80 vs 0.63; head 0.64
vs 0.93)):

```bash
./scripts/run_mrad.sh audit        # ~30-50 min; halts if leakage or drift found
```

Writes `results/mrad/audit/{leakage,canonical_config,canonical_arms,paired_power,mismatch}.json`
and `results/mrad/audit/AUDIT.md`. Exit code 2 = leakage; 3 = config drift; 0 = ran to completion.

**Round-3 audit2** (fair open-loop tuning · bank robustness · structure power at
~810 pairs · certificate redesign with an evidence-rate monitor):

```bash
./scripts/run_mrad.sh audit2                 # ~40-70 min
./scripts/run_mrad.sh audit2 --seeds 9       # structure at 810 pairs (default)
python -m scripts.mrad_audit2 --smoke        # ~1 min wiring check (tiny config)
```

Writes `results/mrad/audit2/{fair_tuning,bank_robustness,structure_power,cert_redesign}.json`,
`AUDIT2.md`, and `figs/bank_margin_vs_headroom.png`. Answers the four follow-ups:
(1) train-tuned-deployed mean-timed as the canonical rival (vs eval-argmax);
(2) per-bank gap distribution + MRAD margin-vs-headroom correlation;
(3) MRAD-vs-blackbox effect size + CI, scoped modest if ~+0.05;
(4) chi²-alarm fire-rate (≈0, blind) vs evidence-rate alarm (fires under
mismatch), with `evidence_safety_immediate` recovering to ≥ mean-timed.

**Round-4 audit3** (final iteration — the method as actually designed):

```bash
./scripts/run_mrad.sh audit3                  # ~30-50 min
python -m scripts.mrad_audit3 --smoke         # ~1 min wiring check
```

Writes `results/mrad/audit3/{admission_gated,sequential_alarm,relative_corr}.json`
and `AUDIT3.md`. Four items:
(1) **admission-gated MRAD** — per-bank admission from tuning-probe headroom (not
eval data); admitted banks run MRAD, rejected banks run the train-tuned
open-loop; ~8 banks spanning the headroom range; claim = conditional dominance
(admitted margin>0, capture≥0.5) + safety (rejected tie, never CI-disjoint worse);
(2) **sequential certificate** — k-of-n consecutive low-evidence rule, threshold
calibrated on tuning nominal for FP≤0.05, else honestly demoted to a
mismatch-detection diagnostic;
(3) **criterion-5 relative to oracle** — corr(MRAD)/corr(oracle) with CI;
(4) report-label fixes (capture literal value; certificate MRAD-id provenance).

Or run stages individually:

```bash
./scripts/run_mrad.sh main
./scripts/run_mrad.sh ablations
./scripts/run_mrad.sh mismatch
./scripts/run_mrad.sh report
```

Environment knobs (all optional):

```bash
MRAD_SEED=0            # deterministic seed (default 0)
MRAD_N_EPISODES=30     # override main/ablations/mismatch episode count
MRAD_N_NOISE=3         # override noise seed count
```

## Interpreting PASS / FAIL / AMBIGUOUS

The verdict is computed literally from the pre-registered criteria (in `REPORT.md`):

- **PASS** ⟺ ALL of:
  1. MRAD id ≥ 0.72
  2. MRAD beats mean-timed CI-disjoint
  3. MRAD beats every open-loop family member CI-disjoint
  4. MRAD closes ≥ 50% of (mean-timed → oracle) gap
  5. corr(resolve center, true q\*) > 0.14
  6. MRAD > blackbox-ablation CI-disjoint (else the structure claim fails; the win is generic filtering)
- **FAIL** ⟺ MRAD ≤ mean-timed OR MRAD ≤ blackbox.
- **AMBIGUOUS** ⟺ beats mean-timed but < 50% gap closure, or ties blackbox.

## What to send back

- `results/mrad/REPORT.md` (contains the verdict + arm table + honest limitations)
- `results/mrad/{smoke,main,ablations,mismatch}.json`
- `results/mrad/figs/*`
- `results/mrad/logs/*.stdout` (optional; for wall-time / stderr diagnostics)

## Preconditions

- Python env with `numpy`, `scipy`, `torch`, `matplotlib`, `pandas` (same env used through the rest of the project).
- Repo at `idcoh/` with `scripts/optionA_pre_probe_fc5.py`, `optionA_fcheck.py`, `optionA_fc5.py`, `optionA_gateA_full.py` present (unchanged from the prior arc). MRAD imports directly from these — no forks.
- If any precondition file is missing, the CLI exits non-zero with a message naming the specific file.
