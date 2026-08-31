# OPAL

## Held-out evidence resolves follow-up measurement decisions in biological screens

Adaptive algorithms can shape what science measures next. OPAL asks whether
target evidence is strong enough to give them that control; otherwise it
retains a prespecified fixed action.

On a held-out 11,265-compound Cell Painting evaluation, an expected-net-benefit
rule had the highest value lower bound among six prespecified rules, while
activating 96.0% of compounds and reaching a 97.1% false-activation upper
bound. OPAL activated 5.28%, its corresponding upper bound was 5.18%, and its
executed-value lower bound remained positive. The comparison separates value
maximization from authorization under a stated risk budget.

Across three biological archives, the evidence resolved different actions:
authorization was withheld for a sparse Cell Painting candidate, LINCS--LJP
supported broad acquisition rather than selective saving, and CTRP returned to
the fixed plan because its frozen score did not rank measured opportunity.

This repository contains the author-generated code used for the manuscript
**“Held-out evidence resolves follow-up measurement decisions in biological
screens”**. It
includes simulators, exact finite-population calculations, constrained-risk
calibration, policy evaluation, measured-outcome archive adapters, protocols,
validators, tests, phase-specific runners and compact author-derived figure
source tables.

The framework organizes authorization around five linked questions:
opportunity, finite-population certifiability, action value after cost,
prespecified fallback and adoption economics.

## Scientific scope

The reported analyses include:

- a retrospective capacity-selector risk–return frontier;
- an exact finite-campaign certification boundary;
- held-out simulator false-activation control;
- physical-archive score/action/fallback constructibility;
- a prospectively partitioned offline exact-outcome evaluation on measured
  Cancer Therapeutics Response Portal responses;
- a target-calibrated, single-held-out final evaluation on 11,265 compounds
  from the cpg0012 Cell Painting archive with a common-contract comparator
  battery and plate-block sensitivity analysis.
- an independently executed component-disjoint LINCS--LJP evaluation whose
  preregistered aggregate record, 4,049-row public episode index,
  105-component identity and partition map, frozen contracts and base pipeline
  are archived with the companion Zenodo release.

## Repository map

| Path | Contents |
|---|---|
| `src/opal/` | OPAL models, inference, simulators, reducers and validators |
| `src/publicdata/` | Public physical-archive inspection utilities |
| `config/` | Frozen, development, smoke and template configurations |
| `protocol/` | Study protocols and prespecified claim boundaries |
| `governance/` | Design freezes, readiness records and corrective provenance |
| `design/` | Exact calculations, power analyses and design certificates |
| `analysis/` | Read-only diagnostic and estimand audits |
| `tests/` | Source-only and evidence-bound test suites |
| `scripts/` | Release, audit and validation helpers |
| `manuscript/figure_code/` | Active and provenance-retained programs used to generate the manuscript figures |
| `manuscript/figure_assets/` | The 40 manifest-bound Cell Painting channel TIFFs and licensed visual assets required by the current figure build |
| `manuscript/analysis/cpg0012_plate_cluster_sensitivity/` | Portable 80-block fixed-assignment sensitivity reconstruction and compact inputs |
| `manuscript/figure_source_data/` | Publication-facing source records for the six main figures and associated Supplementary displays |
| `reproducibility/lincs_ljp/` | LINCS--LJP public episode/component indexes, deterministic builder, frozen contracts, base pipeline, aggregate continuation record and publication-facing aggregate tables |
| `run_*.sh` | Phase-specific workflow entry points |

Generated outputs, complete third-party raw archives, private seeds,
credentials, non-evidentiary smoke products and abandoned Remote Lab
preparation materials are intentionally excluded. The only redistributed raw
measurement subset is the 40 manifest-bound Cell Painting channel TIFFs needed
for the two manuscript microscopy examples; Cell Painting Gallery releases
these data under CC0 1.0, and every included file retains its source URL and
SHA-256 in the figure manifest.

## Installation

The reported CPU environment used Python 3.11.5.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
export PYTHONPATH="$PWD/src"
```

`requirements.txt` contains the pinned scientific, model and encryption
dependencies used by the reported analyses. `requirements_lock.txt` also
records the Python runtime.

The optional manuscript-figure environment additionally requires RDKit and
PyMuPDF. To rebuild the deposited chemical-structure and risk--value panels,
install the pinned figure dependencies with
`python -m pip install -e ".[figures]"` or
`python -m pip install -r requirements-figures.txt`.

## Source-only verification

The public source checkout can be tested without downloading the evidence
record:

```bash
./scripts/test_public_source.sh
```

This exercises the core simulator, cost contracts, inference, governance,
generation/reduction integration and outcome-blind exact-evaluation components.

Historical evidence-bound tests require the archive or result-map entry named
in `EVIDENCE_RECONSTRUCTION.md`; the current record does not restore every
historical output path with one command. Missing evidence should be reported
as unavailable rather than treated as a source-code failure.

The current manuscript figures and their locked numeric checks can be rebuilt
from the included publication-facing source tables and manifest-bound visual
assets with:

```bash
python -m pip install -e ".[figures]"
./scripts/rebuild_current_manuscript_figures.sh
```

Generated figure files are written under `manuscript/figures/` and remain
untracked. `manuscript/figure_code/LEGACY_BUILDERS.md` identifies superseded
layout builders retained only for provenance.

## Evidence and data

The GitHub repository contains code, compact author-derived source tables and
the licensed visual assets needed by the figure builders. The single companion
evidence and source-data record is:

- **Evidence and source data for Held-out evidence resolves follow-up
  measurement decisions in biological screens** —
  [Zenodo 10.5281/zenodo.21859443](https://doi.org/10.5281/zenodo.21859443)

That record contains frozen result ledgers, exact certificates, validation
reports, figure-source tables, a result-to-source map, and the LINCS--LJP
publication indexes and deterministic reconstruction materials. The indexes
contain public identifiers, metadata and frozen partitions, not L1000 profiles,
growth-response values, predictions or held-out statistics. Raw CTRP and Causal
Chambers distributions are not redistributed. Public source locations, pinned
versions and checksums are documented in `DATA_AVAILABILITY.md`.

The CTRP and Cell Painting evaluations are offline measured-data studies, and
the physical-archive analysis is a constructibility study rather than a claim
of clinical validity, causal treatment benefit or prospective laboratory
deployment.

Formal evidence is immutable. Reproduction runs must write to a new output
directory and must not overwrite a deposited validation or locked-evaluation
record.

## Principal workflow entry points

| Analysis | Entry point |
|---|---|
| Selector frontier and corrected execution audit | `design/frontier_reanalysis/run_stage1_frontier.sh` |
| Finite-campaign certification | `run_opal_s2_d4.sh` |
| Held-out risk-control validation | `run_opal_frontier_g3_d6.sh` |
| Physical-archive constructibility | `run_opal_study4p.sh` |
| CTRP metadata and design | `run_opal_hte03_ctrp.sh`, `run_opal_hte03_ctrp_design.sh` |
| CTRP development and calibration | `run_opal_hte03_ctrp_development.sh`, `run_opal_hte03_ctrp_calibration.sh` |
| Locked CTRP exact-outcome evaluation | `run_opal_hte04_ctrp.sh` |
| cpg0012 target-calibrated development and final test | `analysis/develop_cpg0012_v4_second_adjustment.py`, `analysis/cpg0012_v5_final_test.py` |
| cpg0012 read-only final audit | `analysis/audit_cpg0012_v5_final_test.py` |
| Current six-main-figure release | `scripts/rebuild_current_manuscript_figures.sh` |
| Cell Painting population, microscopy and criteria | `manuscript/figure_code/build_data_dense_figures_1_2_6.py` |
| Exact boundary and finite-campaign displays | `manuscript/figure_code/build_sa_figures_3_5_and_supp.py` |
| Executed-value reversal | `manuscript/figure_code/build_data_dense_figure4.py` |
| LINCS--LJP aggregate verification | `reproducibility/lincs_ljp/README.md` |
| Historical risk--value frontier and fixed-assignment cost sensitivity | `manuscript/figure_code/build_frontier_story_figures.py` |
| cpg0012 80-block plate-map sensitivity | `manuscript/analysis/cpg0012_plate_cluster_sensitivity/run_plate_cluster_sensitivity.py` |

Each formal runner is fail-closed and may require a frozen configuration,
source snapshot, model bundle, seed commitment or predecessor seal. Read its
corresponding protocol before execution. The cpg0012 model bundle, sealed
assignments and final result-bearing tables are evidence rather than source
code and are supplied in the companion Zenodo evidence package.

## Citation

Please cite the accompanying manuscript and the evidence and source-data
record at [Zenodo 10.5281/zenodo.21859443](https://doi.org/10.5281/zenodo.21859443).
A machine-readable citation template is provided in `CITATION.cff`.

## Licence

Author-generated software in this repository is released under the MIT
License; see the top-level `LICENSE` file. This repository-level licence does
not replace the separate terms attached to third-party datasets, software or
visual assets, which remain governed by their original licences and the
redistribution boundaries documented in `DATA_AVAILABILITY.md` and
`THIRD_PARTY_NOTICES.md`.
