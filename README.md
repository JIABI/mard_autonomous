# MRAD R1--R4 reproducibility package

This repository contains runnable code for all four Results subsections of **“Recoverable innovation qualifies repeated adaptation in mobile-ridge experimental design.”** It provides two deliberately separate workflows:

1. **Published-analysis reproduction** rebuilds summaries, figures and tables from the immutable numbered source ledgers.
2. **Scientific v5.2 reconstruction** generates new source ledgers from an explicit three-coordinate, three-decision simulator and executes R1--R4 end to end.

The historical v5 source-ledger generator was not included with the supplied paper. The v5.2 simulator is therefore not presented as a recovered historical generator, and published headline numbers are never used as generator inputs. See `AUDIT_CODE_TO_PAPER.md` before interpreting a newly generated run.

## 中文快速开始

```bash
# 1. 安装（只需一次）
./scripts/bootstrap.sh

# 2. 快速检查完整流程（小样本，不是论文最终结果）
./scripts/run_smoke.sh

# 3. 跑新的、完整的 v5.2 四部分实验
./scripts/reproduce_paper.sh --mode paper_v5_2_complete
```

分别运行四个 subsection：

```bash
./scripts/run_r1.sh --run-dir runs/r1
./scripts/run_r2.sh --run-dir runs/r2
./scripts/run_r3.sh --run-dir runs/r3
./scripts/run_r4.sh --run-dir runs/r4
```

这些脚本会自动补齐当前 subsection 的前置步骤，并且只写入指定的 `runs/<run_id>/`；不会覆盖原始 CSV。

如果目标是**精确重做当前论文的数据分析和作图**，应使用已有的冻结 files 1--12，而不是声称重新生成它们：

```bash
./scripts/reproduce_frozen_analysis.sh \
  /path/to/paper/output/statistics \
  /path/to/final/data_corrections \
  runs/frozen_analysis
```

第二个目录必须包含最终修正的：

- `file12_manifest_v51.csv`
- `file13_promoted.csv`
- `file18_promoted.csv`

## Install

Python 3.11 is the registered runtime.

```bash
./scripts/bootstrap.sh
source .venv/bin/activate
```

Equivalent manual install:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

A Conda definition is also supplied:

```bash
conda env create -f environment.yml
conda activate mrad-paper-v5
```

CPU/fp64 is the reproducibility baseline. The paper-facing pipeline does not require a GPU or PyTorch. The older retained modules may require dependencies from the optional `legacy` extra.

## The four experiments

| Subsection | Scientific question | Main executable | Source/summary files |
|---|---|---|---|
| R1 | Does later history change the action-relevant projection? | `experiments/r1_recoverability/run.py` | 4, 5, 6 → 13 |
| R2 | Does recoverable innovation remain positive under uncertainty and pass qualification? | `experiments/r2_qualification/run.py` | 1, 2, 7, 8 → 14, 15, 19 |
| R3 | Does gated MRAD improve policy value and satisfy the transport audit? | `experiments/r3_policy_transport/run.py` | 3, 9, 10 → 16, 17 |
| R4 | Does conditional value survive population routing and prospective shift? | `experiments/r4_population_drift/run.py` | 3, frozen calibration, 11 → 18 |

### R1: recoverable innovation

- Creates a genuine three-coordinate, three-decision environment.
- Fits one-look and adaptive multi-output ridge projections on two disjoint bank folds.
- Evaluates both fits on registered fold 3.
- Writes the long projection ledger and a curvature Hessian derived from the instrument forward Jacobian.
- Computes naive, cross-fit and held-out-risk estimators without clipping negative cross-fit values or confidence bounds.

### R2: certificate and qualification

- Scans `alpha = 0.005, 0.01, 0.025, 0.05, 0.1, 0.2`.
- Implements `psi=max(D-2*sqrt(D)*w-eta, 0)` and checks alpha monotonicity.
- Generates the constructed coverage event by explicit rejection conditioning; `covered` is recomputed from the accepted draw.
- Runs canonical refinement and checks both `J_refined >= J_base` and `J_refined-J_base >= S` pathwise.
- Implements Stage A/B/C and the documented `Agresti_Min_v1` paired interval.

### R3: policy and transport

All nine policies have separate implementations and declared information sets. A policy-access audit is written to `reports/policy_information_access.csv`. Paired comparisons use common latent episodes and outcome uniforms. Deployment modes (`full`, `ridge_frozen`, `clock_only`) are separate seed-matched executions. The identity-scale calibration explicitly uses `V=J`, `g(J)=J`, `g'=1`.

### R4: coverage and drift

Confirmatory `c`, `D_cond` and `D_route` are written to an immutable calibration artifact before the future runner starts. The future runner reads that artifact but does not refit or reweight it. The optional `run_drift_grid.py` writes to a separate exploratory directory and never enters the registered one-shift paper result.

## Full commands

```bash
# Fast wiring check; reduced counts are labelled smoke.
./scripts/run_smoke.sh

# New scientifically specified generator, complete 3-time decision ledger.
./scripts/reproduce_paper.sh \
  --mode paper_v5_2_complete \
  --run-dir runs/paper_v5_2

# Historical public schemas and 1,000-row time-1 decision export.
# Strict reconciliation fails closed if generated values differ.
./scripts/reproduce_paper.sh \
  --mode frozen_v5_compat \
  --run-dir runs/frozen_compat \
  --reference reference/frozen_v5_1
```

Direct Python form:

```bash
python -m mrad.paper_v5.cli \
  --config configs/paper_v5.yaml \
  --mode paper_v5_2_complete \
  --through r4 \
  --run-dir runs/paper_v5_2
```

Use `--skip-figures` when generating ledgers only.

## Output layout

Every run is isolated:

```text
runs/<run_id>/
  statistics/   numbered files 1--19
  figures/      4 main, 5 Extended Data, 6 Supplementary vector PDFs
  tables/       machine-readable CSV, LaTeX fragments, claims.json
  logs/
  manifest/     coverage provenance, frozen calibration, hashes, run metadata
  reports/      access audit, number checks, reconciliation
```

The original paper data are read-only references. No command writes to a supplied source directory unless the user explicitly runs a validated promotion workflow.

## Published analysis from frozen ledgers

The published package supports analysis reproduction even though it does not support historical data-generation reproduction.

`reproduce_frozen_analysis.sh` performs these steps:

1. copies files 1--11 and final corrected files 12/13/18 into a run-local reference;
2. records the ordered schema and row counts;
3. regenerates files 13--19 from files 1--11 and auditable metadata;
4. compares generated summaries against the final reference and refuses promotion on any mismatch;
5. regenerates all vector figures, tables and the claims map.

The source ledgers are never edited in place.

## Configuration and determinism

All scientific parameters live in `configs/paper_v5.yaml`, including cohort composition, instrument Jacobians, class dynamics, fold training, confidence radii, gate thresholds, policy budgets, transport calibration and future shift. Hierarchical seeds are SHA-256-derived from semantic paths, so loop order and parallel execution do not change an existing random stream.

Do not add published effects to the YAML. Published values are isolated in `paper/published_claims_v5_1.json` for regression checking only.

## Validation

```bash
pytest

python analysis_code/check_manuscript_numbers.py \
  --statistics runs/frozen_analysis/statistics \
  --report runs/frozen_analysis/reports/manuscript_numbers.json
```

For a new v5.2 scientific run, add `--allow-versioned-differences`; the checker then writes `proposed_claims_patch.json` rather than pretending the old prose still matches.

## Important limitations

- The 19 supplied CSVs are author-generated simulation ledgers, not measurements from a physical instrument.
- Exact historical generation of files 1--11 is impossible from the supplied materials because the v5 generator and its registered environment were absent.
- `paper_v5_2_complete` is a transparent replacement experiment. Its numerical results must be reported as v5.2 results and may require manuscript changes.
- `frozen_v5_compat` describes schema/export compatibility, not guaranteed numerical identity.
- Constructed certificate coverage is a theorem-domain event, not an empirical confidence-sequence calibration study.
- The privileged policy is non-deployable and is kept separate from deployable comparisons.

## Repository map

```text
mrad/paper_v5/                  paper-facing scientific implementation
experiments/r1_.../run.py       four Results-subsection entry points
analysis_code/                  reductions, tables, claims and reconciliation
plot_code/revised_figures.py    final evidence-first vector figures
configs/paper_v5.yaml           complete registered configuration
scripts/                        installation and one-command runners
tests/                          invariant and statistical unit tests
mrad/*.py                       retained earlier code, excluded from R1--R4 imports
```

For the design decisions and the historical mismatch, read `AUDIT_CODE_TO_PAPER.md`, `V5_2_CORRECTIONS.md` and `COMPLETION_REPORT.md`.
