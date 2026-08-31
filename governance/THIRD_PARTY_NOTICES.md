# Third-Party Notices - OPAL-G3

> **Historical protocol record.** This file is the design-era notice template
> referenced by frozen governance configurations; it is retained unchanged in
> substance for provenance and is not the v1.3.0 public-release notice. Current
> redistribution terms and included-asset notices are stated in the top-level
> `THIRD_PARTY_NOTICES.md` and `DATA_AVAILABILITY.md`.

Status: **TEMPLATE - GENERATED NOTICES NOT YET FROZEN**  
Template date: 2026-07-20  

This file will be generated from the passing records in `OPAL_DATA_SOURCE_REGISTRY.csv`. Until the
license preflight and dependency freeze are implemented, the entries below are templates and must not
be represented as a completed release notice.

Raw third-party measurements and facility-policy documents are not redistributed with OPAL. The
release will provide pinned download locations, expected SHA-256 hashes, transformation code, and
derived statistics.

## Software

### Olympus

- Project: Olympus experiment-planning benchmark suite
- Copyright and license: retain the copyright and MIT license text from the pinned release
- Source: https://github.com/aspuru-guzik-group/olympus
- Version/commit: not yet pinned
- Citation: Haese et al., *Olympus: a benchmarking framework for noisy optimization and experiment
  planning*, Machine Learning: Science and Technology 2, 035021 (2021),
  https://doi.org/10.1088/2632-2153/abedc8

### Causal Chamber Python package

- Project: `causalchamber`
- License: MIT
- Source: https://github.com/juangamella/causal-chamber-package
- Version/commit: not yet pinned
- Citation: Gamella, Peters and Buehlmann, *Causal chambers as a real-world physical testbed for AI
  methodology*, Nature Machine Intelligence 7, 107-118 (2025),
  https://doi.org/10.1038/s42256-024-00964-x

### Scientific Python dependencies

The exact versions and bundled notices for NumPy, SciPy, pandas, scikit-learn, and any additional
dependency will be generated from the frozen environment. No license is asserted here before that
dependency audit.

## Data

### Causal Chambers datasets

- License: CC BY 4.0
- Source: https://github.com/juangamella/causal-chamber
- Version/commit: not yet pinned
- Attribution: the dataset authors and dataset-specific citations recorded in the frozen registry
- Modification notice template: selected public measurements were copied into a read-only raw-data
  store, partitioned into preregistered bank/probe structures, and summarized into derived OPAL
  evaluation statistics. Original measurement files were not altered and are not redistributed.

### Olympus experimentally derived benchmarks

Each included benchmark will receive a separate notice identifying the original experiment,
benchmark item, data terms, citation, pinned artifact, and transformation. No benchmark enters the
evaluation through the repository-level software notice alone. Raw benchmark data are not included
in the OPAL release.

## Cite-only facility documents

The study may summarize factual contract features from public SOLEIL, SSRL, APS, and NSLS-II
policies. Every fact will be paired with a URL, access date, document revision or section, and archived
snapshot record. No facility document, screenshot, table, figure, or extended text is republished.

## Conditional manuscript statement

Use the following statement only after the license preflight reports all core records as `PASS`:

> All external research inputs used in the reported analyses were obtained from pinned public
> sources under the licenses or cite-only conditions recorded in the data-source registry. Raw
> third-party measurements and facility-policy documents are not redistributed. The released
> workflow records checksums, reproduces transformations, and distributes only OPAL-derived
> statistics.



## Pinned commits (machine-recorded 2026-07-20)
- DS01: aspuru-guzik-group/olympus @ 440b6b58ebfcaa2391cff7e94b570fb4fda98d68
- DS03: juangamella/causal-chamber @ 6da4e646cf62bc902f87911c866298a8c98ad2eb
- DS04: juangamella/causal-chamber-package @ 9fb5d82e391bb91a89a64f2e1c9b6ae8e7aed6d6
