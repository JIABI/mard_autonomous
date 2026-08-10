# Reconstructing evidence-dependent analyses

The source-only test suite runs directly from this checkout:

```bash
./scripts/test_public_source.sh
```

Two manuscript reconstructions also run directly from the compact derived
tables included here:

```bash
python manuscript/figure_code/build_frontier_story_figures.py
python manuscript/analysis/cpg0012_plate_cluster_sensitivity/run_plate_cluster_sensitivity.py
```

The companion record at
[Zenodo 10.5281/zenodo.21859443](https://doi.org/10.5281/zenodo.21859443)
contains a replacement ZIP whose
`EVIDENCE_SOURCE_DATA_PAYLOAD/manuscript_figures_and_source_data.tar.gz`
member provides the current manuscript sources, figure records and portable
analysis inputs. `RESULT_TO_SOURCE_MAP.csv` inside the evidence payload maps
reported results to those records.

Historical evidence-bound tests may additionally expect frozen
`OPAL_G3/outputs/`, `OPAL_G3/reports/`, model bundles or predecessor seals.
The public repository does not claim that the single current Zenodo archive
restores every historical test path with one command. Run an evidence-bound
suite only when its required archive or result-map entry is present, and follow
the corresponding protocol. Third-party raw archives remain excluded and must
be downloaded from their original providers.

Do not overwrite deposited formal evidence. A fresh execution must target a
new output directory and be labelled as reproduction.
