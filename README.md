# OPAL

## Testing when adaptive data acquisition can replace fixed measurement plans

Adaptive measurement rules can shape what science measures next. The
opportunity-aware protocol for authorizing learned measurement rules (OPAL)
asks whether evidence from the intended setting is strong enough to replace a
prespecified fixed measurement plan. If it is not, the fixed plan is retained.

On a held-out 11,265-compound Cell Painting evaluation, an expected-net-benefit
rule had the highest value lower bound among six prespecified rules, while
activating 96.0% of compounds and reaching a 97.1% false-activation upper
bound. OPAL activated 5.28%, its corresponding upper bound was 5.18%, and its
executed-value lower bound remained positive. The comparison separates value
maximization from authorization under a stated risk budget.

This repository contains the complete code used for the manuscript
**“Testing when adaptive data acquisition can replace fixed measurement plans”**. It
includes simulators, exact finite-population calculations, constrained-risk
calibration, measurement-rule evaluation, measured-outcome archive adapters,
protocols, validators, tests, phase-specific runners and compact
author-derived figure source tables.

The framework organizes authorization around five linked questions:
opportunity, finite-population certifiability, action value after cost,
prespecified fallback and adoption economics.

## Scientific scope

The reported analyses include:

- a retrospective capacity-selector risk–return frontier;
- an exact finite-campaign certification boundary;
- held-out simulator false-activation control;
- physical-archive score/action/fallback constructibility;
- a pre-partitioned offline exact-outcome evaluation on measured
  Cancer Therapeutics Response Portal responses;
- a target-calibrated, single-held-out final evaluation on 11,265 compounds
  from the cpg0012 Cell Painting archive with a common-contract comparator
  battery and plate-block sensitivity analysis.

## Repository map

| Path | Contents |
|---|---|
| `src/opal/` | OPAL models, inference, simulators, reducers and validators |
| `src/publicdata/` | Public physical-archive inspection utilities |
| `config/` | Frozen, development, smoke and template configurations |
| `protocol/` | Study protocols and prespecified claim boundaries |
| `governance/` | Design freezes and corrective provenance |
| `design/` | Exact calculations, power analyses and design certificates |
| `analysis/` | Read-only diagnostic and estimand audits |
| `tests/` | Source-only and evidence-bound test suites |
| `scripts/` | Release, audit and validation helpers |
| `manuscript/figure_code/` | Final builders for all seven main figures and supplementary figures |
| `manuscript/analysis/cpg0012_plate_cluster_sensitivity/` | Portable 80-block fixed-assignment sensitivity reconstruction and compact inputs |
| `manuscript/figure_source_data/` | Compact source records for all current manuscript figures and Table 1 |
| `manuscript/working/fig2_image_quant_candidate/` | Minimal derived Cell Painting display assets required by the final Fig. 1 and Fig. 2 builders |
| `run_*.sh` | Phase-specific workflow entry points |

Generated outputs, raw third-party datasets, private paths or credentials,
non-evidentiary smoke products and abandoned Remote Lab preparation materials
are intentionally excluded.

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

## Evidence and data

The GitHub repository contains code, compact author-derived source tables and
the licensed visual assets needed by the figure builders. The single companion
evidence and source-data record is:

- **Evidence and source data for Testing when adaptive data acquisition can
  replace fixed measurement plans** —
  [Zenodo 10.5281/zenodo.21859443](https://doi.org/10.5281/zenodo.21859443)

That record contains frozen result ledgers, exact certificates, validation
reports, figure-source tables and a result-to-source map. Raw CTRP and Causal
Chambers distributions are not redistributed. Their public source locations,
pinned versions and checksums are documented in `DATA_AVAILABILITY.md`.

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
| Main Fig. 1--7 rebuild | `manuscript/figure_code/build_nc_main_figures.py` |
| Main Fig. 2 risk--value frontier and fixed-assignment cost sensitivity | `manuscript/figure_code/build_frontier_story_figures.py` |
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

No open-source licence has been assigned automatically. Public visibility does
not grant permission to reuse, modify or redistribute this release. The
authors must select and add a licence before treating it as open-source.
