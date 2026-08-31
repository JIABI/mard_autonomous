# OPAL v3 four-stage implementation

This directory contains the target-facing contract and templates.  It does
not contain a selected target or confirmatory result.

## Stage A

An independent broker completes:

- `broker_manifest.template.json`;
- `units.template.csv`;
- `actions.template.csv`;
- `planned_assays.template.csv`.

The planned-assay files must not be derived from fitted-response row
availability.  Run:

```text
python analysis/run_opal_v3_stage_a_schema_lock.py \
  --manifest <broker-manifest.json> \
  --output <new-stage-a-directory>
```

A `STAGE_A_NO_GO` result is terminal for that candidate.  It is appended to
the target exclusion ledger; no target outcome is opened.

For the JUMP-native adaptive-microscopy candidate, the generic templates are
insufficient.  An independent broker must instead complete
`jump_stage_a_broker_packet/` and run:

```text
python analysis/run_opal_v3_jump_stage_a_readiness.py \
  --manifest <jump-broker-manifest.json> \
  --output <new-stage-a-directory>
```

The JUMP validator distinguishes canonical-compound inference clusters from
scaffold split groups and binds the non-target adapter, native-cost,
preprocessing, external-gallery, failure-taxonomy and access-control records.
It refuses image/profile-derived columns and unresolved template values.

## Stage B

The broker releases only tuning and certification outcomes.  A frozen
development model produces the exact registered score columns.  Run:

```text
python analysis/run_opal_v3_target_calibration.py \
  --scores <target-tuning-and-certification-scores.csv> \
  --calibration-outcomes <target-tuning-and-certification-outcomes.csv> \
  --stage-a-dir <stage-a-directory> \
  --output <new-stage-b-directory>
```

The program rejects `FINAL_LOCK` labels.  A Stage-B failure leaves final
outcomes unopened.

## Stage C

The broker completes `final_score_manifest.template.json`, binding the final
scores, model bundle and observable snapshot.  Run:

```text
python analysis/run_opal_v3_final_assignment_lock.py \
  --score-manifest <final-score-manifest.json> \
  --stage-a-dir <stage-a-directory> \
  --stage-b-dir <stage-b-directory> \
  --output <new-stage-c-directory>
```

This stage uses no final truth or gain.  It must establish non-zero activation
before final outcome release.

## Stage D

Only after Stage-C GO may the broker complete
`final_outcome_release.template.json` and release one canonical row for every
sealed assignment.  Run:

```text
python analysis/run_opal_v3_final_evaluation.py \
  --outcome-manifest <final-outcome-release.json> \
  --stage-a-dir <stage-a-directory> \
  --stage-b-dir <stage-b-directory> \
  --stage-c-dir <stage-c-directory> \
  --output <new-stage-d-directory>
```

The output directory is write-once.  A crash may be replayed only from the
same hashes into a new audit directory.  No opened final partition can be
reused by a changed policy.

## Current blocker

The JUMP packet and validator are ready, but no independent broker has supplied
an outcome-independent planned-assay release or the provisional 3,000
independent feature-complete registry units needed to give both evaluation
partitions at least 1,253 units with a hash-split cushion.  The template-only
dry run is `STAGE_A_NO_GO` and created no Stage-A seal.  Therefore no
confirmatory Stage-A seal exists.
