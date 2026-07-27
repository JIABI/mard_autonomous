# Reconstructing the evidence-bound test environment

The GitHub repository is intentionally code-only. Tests that replay frozen
results require the companion Zenodo record:

> **OPAL: evidence package and source data**

Extract the evidence archives into the repository root while preserving the
internal `OPAL_G3/outputs/`, `OPAL_G3/reports/` and related paths. If an archive
extracts an outer `OPAL_G3/` directory, copy its contents into this checkout
rather than creating `github_code/OPAL_G3/`.

The authoritative archive-to-result mapping is
`RESULT_TO_SOURCE_MAP.csv` in the evidence record. Third-party raw archives
remain excluded and must be downloaded from their original providers.

After reconstruction, run the evidence-bound suites individually according to
the relevant protocol. Do not use a reproduction run to overwrite deposited
formal evidence. A fresh execution must target a new output directory and be
labelled as reproduction.

