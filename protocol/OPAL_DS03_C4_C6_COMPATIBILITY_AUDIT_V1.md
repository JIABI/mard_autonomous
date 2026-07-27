# DS03 Causal Chambers C4–C6 compatibility audit V1

Status: `FROZEN_BEFORE_MEASUREMENT_DOWNLOAD`

## Scope

The audit uses the Causal Chambers dataset repository at commit
`6da4e646cf62bc902f87911c866298a8c98ad2eb` and the access package at
commit `9fb5d82e391bb91a89a64f2e1c9b6ae8e7aed6d6`. Dataset archives are
downloaded from the URLs and verified against the MD5 checksums in the pinned
repository `datasets/directory.yaml`. A mutable online directory is not used.

The primary audit pool is every non-image dataset in that pinned directory.
Image archives are excluded before measurement inspection because OPAL's
candidate deployable score uses registered scalar sensor and actuator
measurements; image features would require a separate representation,
calibration and compute contract. Their metadata remain in the audit trail.

## Independent unit

One named experiment CSV is one candidate physical session. Timestamp rows
within an experiment are repeated measurements and are never counted as
independent validation units.

## C4: split feasibility

- `PASS_EXPERIMENT_LEVEL` requires at least three distinct experiment CSVs,
  each with ordered timestamps and non-empty registered actuator and response
  columns. Deterministic experiment assignment is by
  `SHA256(dataset_id | experiment_name | OPAL-DS03-C4C6-20260726-v1)`.
- `PASS_TIME_SEGMENT_DESCRIPTIVE_ONLY` may be recorded when only one or two
  experiment sessions exist but an ordered series has at least 300 rows. Such
  segments cannot support independent-binomial risk claims.
- otherwise C4 fails.

The split audit does not fit a model and does not inspect a policy result.

## C5: reproducible transformations

C5 passes only if the archive checksum matches the pinned checksum, every
measurement CSV parses, the schema is stable within a dataset, timestamps are
finite and monotone non-decreasing, raw files remain unchanged, and the
derived manifest can be reproduced byte-for-byte. The audit transformation is
limited to parsing, type classification, missingness counts and deterministic
session assignment. It does not impute, rescale or discard outcome rows.

## C6: evidence-recycling label

- `RANDOMIZED_PROPENSITY_SUPPORTED` requires a documented randomized action
  assignment and a logged probability for every evaluated action.
- `RANDOMIZED_ACTION_NO_PROPENSITY` records randomized interventions without
  complete propensities; policy-value reuse remains descriptive.
- `ARCHIVAL_INTERVENTIONAL_DESCRIPTIVE` records interventions without a
  reconstructable randomization probability.
- `OBSERVATIONAL_DESCRIPTIVE` records no auditable intervention assignment.

Only the first status can support propensity-based policy-value inference.
Specification locking can constrain analysis flexibility, but it cannot
create propensities or independent physical sessions.

## Outputs and immutability

Raw archives and extracted files are stored under
`external_data/ds03/raw/` and are read-only after hashing. Derived manifests
are written under `external_data/ds03/derived/c4_c6_audit_v1/`. The existing
registry is not overwritten; the audit emits a V2 registry and an explicit
Study 4A decision report.

