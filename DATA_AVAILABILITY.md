# Data availability

## Author-generated evidence and source data

Frozen result ledgers, exact certificates, validation reports, manuscript
figure-source tables and the result-to-source map are deposited separately as:

> **OPAL: evidence and source data for Held-out evidence resolves follow-up
> measurement decisions in biological screens**

Zenodo DOI: <https://doi.org/10.5281/zenodo.21859443>.

Reproducible analysis code is available at
<https://github.com/JIABI/mard_autonomous>.

Author-generated software is released under the MIT License. The software
licence does not extend to third-party datasets or visual assets, which retain
their original terms and are governed by the redistribution boundaries below.

## LINCS--LJP

- LINCS L1000 profiles: GEO accession `GSE70138`
- Matched growth-rate resource: Niepel et al., 2017
- Publication-facing aggregate evidence: Zenodo record 21859443

The Zenodo record contains all 29 calibration candidates, certification and
FINAL aggregate results, the 4,049-row publication episode index, the
105-component identity and partition map, source manifests, deterministic
index reconstruction code, final-continuation records, frozen contracts and
the base analysis pipeline. The independent evaluation itself returned the
preregistered aggregate records. After that evaluation was complete, the two
publication indexes were reconstructed deterministically from public metadata
and the frozen matching and partition rules solely to support reproducibility;
no model fitting, rule selection or outcome aggregation was repeated.

The indexes contain public identifiers, metadata and fixed partition
assignments. They do not redistribute L1000 expression profiles,
growth-response values, model predictions or held-out statistics. Full
episode-level numerical reanalysis therefore requires reacquiring the cited
third-party inputs and running the deposited pipeline.

## Cancer Therapeutics Response Portal

- Resource: Cancer Therapeutics Response Portal v2
- Broad Institute portal: <https://portals.broadinstitute.org/ctrp.v2.1/>
- NCI CTD2 Data Portal: <https://ocg.cancer.gov/programs/ctd2/data-portal>
- Pinned archive: `CTRPv2.0_2015_ctd2_ExpandedDataset.zip`
- Pinned archive SHA-256:
  `8f62b3b5ed70cfd367cf52ce0a99884dd0a674d1a8c301474b707648689bdee3`

The repository does not redistribute the raw CTRP archive. The evidence record
contains frozen partitions, pre-outcome assignments, derived measured-value
ledgers, source manifests and locked evaluation tables.

## cpg0012 Cell Painting

- Resource: Cell Painting Gallery
- Dataset: `cpg0012-wawer-bioactivecompoundprofiling`
- Profile object:
  `broad/workspace/gigascience_profiles/CDRP.tar.gz`
- Gallery: <https://github.com/broadinstitute/cellpainting-gallery>

The repository does not redistribute the raw cpg0012 profile archive. The
evidence record contains author-generated partitions, the frozen target gate
and model manifest, 11,265 sealed pre-outcome assignments, derived final
outcomes, a common-contract comparator table and a read-only 46-check audit.

For transparent reconstruction of the two microscopy examples, the repository
does redistribute exactly 40 manifest-bound raw channel TIFFs (2 compounds ×
4 replicate roles × 5 channels) from the Cell Painting Gallery. The Gallery
releases its data under CC0 1.0 Universal. Source URLs, object metadata and
SHA-256 values are recorded in
`manuscript/figure_source_data/main_fig2_selected_raw_asset_manifest.csv`.
This bounded visual subset is not the cpg0012 profile archive or the complete
image collection.

## Causal Chambers

- Repository: <https://github.com/juangamella/causal-chamber>
- Pinned commit:
  `6da4e646cf62bc902f87911c866298a8c98ad2eb`

The repository does not redistribute downloaded Causal Chambers archives or
raw extracted trajectories. The evidence deposit contains derived
compatibility manifests, proxy mappings, replay audits and session summaries.

## Redistribution boundary

No credential, patient-level record, private facility trace, Remote Lab
observation or complete third-party raw LINCS, CTRP, cpg0012 or Causal Chambers
archive is included in this source repository. The sole raw-measurement
exception is the 40-file CC0 Cell Painting visual subset documented above.
