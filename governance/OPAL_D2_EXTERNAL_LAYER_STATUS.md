# OPAL-G3 D2 External Layer Status

Date: 2026-07-20

## Causal Chambers (DS03)
- 21 datasets enumerated from the pinned commit; per-dataset `variables.csv` inspected.
- 20/21 pass schema-level C1-C3 (timestamps, >=2 sensors, actuator+response present).
- C4 (chronological split feasibility) and C5 (reproducible transforms) require the
  MEASUREMENT files, downloaded via the pinned causalchamber package. Status per task:
  SCHEMA_PASS_BLOCKED_PENDING_DATA_DOWNLOAD.
- Remaining author/compute step: download the pinned measurement artifacts, verify
  independent units + chronological splits + hashes, populate C4-C6, and select the
  fully eligible task set. No OPAL external policy result is computed until then.

## Olympus (DS02)
- 43 benchmarks enumerated; 0 have machine-verifiable original-dataset provenance
  (repository MIT does not establish each experimental dataset's license). Ambiguous
  children are excluded, not blocked-forever.
- Fewer than three provenance-verified coherent task families survive. Per the D2
  stopping/allowed-changes rules, the Olympus external-benchmark layer is therefore
  marked **OPTIONAL_DESCRIPTIVE** for D2: it does NOT block D2 development (which is
  simulator-based) and does not enter any primary claim. If an author later documents
  provenance for >=3 families, it may be reinstated as a specification-locked layer.

## Consequence
D2 DEVELOPMENT (simulator, 45-cell grid) is NOT blocked by the external layers.
EXTERNAL POLICY EVALUATION remains BLOCKED (fail-closed) until CC C4-C6 pass and/or
Olympus provenance is documented and the protocol is frozen.
