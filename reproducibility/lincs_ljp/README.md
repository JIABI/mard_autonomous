# LINCS–LJP reviewer-facing reproducibility material

This directory preserves the analysis code and publication-facing outputs
available in the manuscript workspace for the LINCS–LJP evaluation.

- `base_pipeline/` contains the source acquisition, restoration, frame
  construction, component-disjoint splitting, modeling, calibration,
  evaluation, return-contract, and test code used by the base workflow.
- `final_aggregate_return/` contains the separately authorized final aggregate
  continuation, its rule change, access receipts, artifact bindings, report,
  and integrity manifest.
- `lincs_calibration_candidates_publication.csv` contains all 29 calibration
  candidates shown in the figure.
- `lincs_partition_aggregates_publication.json` contains the calibration,
  certification, and final aggregates reported in the manuscript.

The third-party LINCS expression files and matched growth-response source are
not redistributed here. The independent execution returned only the
preregistered aggregate records; the 4,049-row derived episode table and the
105-component identity list were not transferred to the manuscript authors.
They are therefore unavailable for redistribution and are not silently
reconstructed here. This boundary is stated in the manuscript,
`DATA_AVAILABILITY.md` and the companion Zenodo record.

Accordingly, this directory supports code inspection, validation of the 29
calibration rows and verification of the reported partition-level aggregates.
It does not claim episode-level reproduction from records that the authors do
not possess.

`final_aggregate_return/run_authorized_final_continuation.py` is a sanitized
publication copy of the executed continuation runner. Its original
host-specific absolute workspace locator was replaced by the environment
variable `OPAL_LINCS_CONTINUATION_WORKSPACE`; the decision module, rule diff,
aggregate values and access receipts were not changed. The original executed
runner SHA-256 was
`ca37afe9b4d90db3ad1b7d1c272e038d8b95db8bc7287997f5e73d50312d2d8e`.
