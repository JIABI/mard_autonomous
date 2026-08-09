# OPAL

## Learning when to authorize adaptive experimentation

OPAL is a decision-theoretic and statistical framework for deciding whether
adaptive experimental capacity is supported by the information available when
the deployment decision must be made.

The framework separates five questions that are often conflated:

1. **Opportunity:** would different experimental units benefit from different
   capacity decisions if their relevant state were known?
2. **Certifiability:** can decision-time observations identify that
   heterogeneity with controlled error?
3. **Action:** can a learned policy improve on a frozen comparator after probe,
   latency and execution costs?
4. **Fallback:** when the evidence is insufficient, can the method return to a
   prespecified fixed action with an auditable safety guarantee?
5. **Adoption:** is any operational improvement large enough to amortize shared
   development and training costs?

This repository contains the complete code used for the manuscript
**“Learning when to authorize adaptive experimentation”**. It
includes simulators, exact finite-population calculations, constrained-risk
calibration, policy evaluation, measured-outcome archive adapters, protocols,
validators, tests and phase-specific runners.

## Scientific scope

OPAL is a certification framework, not a claim that a complex adaptive policy
must outperform a fixed policy. The reported analyses include:

- a retrospective capacity-selector risk–return frontier;
- an exact finite-campaign certification boundary;
- held-out simulator false-activation control;
- physical-archive score/action/fallback constructibility;
- a prospectively partitioned offline exact-outcome evaluation on measured
  Cancer Therapeutics Response Portal responses;
- a target-calibrated, single-held-out final evaluation on 11,265 compounds
  from the cpg0012 Cell Painting archive, including the frozen assignment
  seal, common-contract comparator battery and read-only 46-check audit.

The physical-archive analysis does not establish causal physical-policy value.
The CTRP analysis is an offline assay-capacity abstraction, not an online
treatment recommendation, clinical validation or prospective facility
deployment.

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
| `manuscript/figure_code/` | Programs used to generate the deposited manuscript figures |
| `run_*.sh` | Phase-specific workflow entry points |

Generated outputs, raw third-party datasets, private seeds, credentials,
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

The optional manuscript-figure environment additionally requires RDKit. To
rebuild the deposited chemical-structure panels, install the pinned figure
dependency with `python -m pip install -e ".[figures]"` or
`python -m pip install -r requirements-figures.txt`.

## Source-only verification

The public source checkout can be tested without downloading the evidence
record:

```bash
./scripts/test_public_source.sh
```

This exercises the core simulator, cost contracts, inference, governance,
generation/reduction integration and outcome-blind exact-evaluation components.

Some tests intentionally replay frozen outputs or verify byte-level historical
immutability. Those tests require the companion evidence record to be
reconstructed at the paths documented in `EVIDENCE_RECONSTRUCTION.md`. A
missing evidence directory is therefore not a scientific test failure.

## Evidence and data

The GitHub repository contains code only. The companion Zenodo deposits are:

- **OPAL: software and reproducible analysis code**
- **OPAL: evidence package and source data**

The evidence record contains frozen result ledgers, exact certificates,
validation reports, figure-source tables and a result-to-source map. Raw CTRP
and Causal Chambers distributions are not redistributed. Their public source
locations, pinned versions and checksums are documented in
`DATA_AVAILABILITY.md`.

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

Each formal runner is fail-closed and may require a frozen configuration,
source snapshot, model bundle, seed commitment or predecessor seal. Read its
corresponding protocol before execution. The cpg0012 model bundle, sealed
assignments and final result-bearing tables are evidence rather than source
code and are supplied in the companion Zenodo evidence package.

## Citation

Please cite the accompanying manuscript and the Zenodo software and evidence
records. A machine-readable citation template is provided in `CITATION.cff`;
reserved DOI placeholders must be completed before the public GitHub release.

## Licence

No open-source licence has been assigned automatically. The authors must select
and add a licence before making this repository public. Until then, the absence
of a licence means that reuse permission has not been granted.
