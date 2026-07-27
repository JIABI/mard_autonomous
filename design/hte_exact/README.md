# HTE exact-counterfactual adapter area

This directory is reserved for dataset-specific, outcome-blind canonicalization
adapters. An adapter must produce:

- `unit_action_outcomes.csv` — one unique measured row for every unit and every
  registered nested capacity action;
- `decision_observables.csv` — long-format decision-time features only;
- `source_manifest.json` — raw and canonical hashes, licence, physical-design,
  replicate and action-bundle contracts.

Do not put formal result files here. Formal output belongs under `outputs/` only
after the dataset-specific protocol and design freeze pass.

## Runner modes

```bash
./run_opal_hte_exact.sh --smoke-only
./run_opal_hte_exact.sh --readiness

./run_opal_hte_exact.sh --freeze-action-bundles \
  --raw-csv <pinned-full-factorial.csv> \
  --mapping <frozen-bundle-selection-design.json> \
  --freeze <development-selected-bundle-mapping.json>

./run_opal_hte_exact.sh --canonicalize \
  --raw-csv <pinned-full-factorial.csv> \
  --mapping <frozen-dataset-mapping.json> \
  --canonical-dir <new-canonical-directory>

./run_opal_hte_exact.sh --audit-only \
  --config <dataset-specific-config.json> \
  --canonical-dir <canonical-directory> \
  --output-dir <audit-report-directory>
```

The `--freeze-design` and `--evaluate` modes exist but remain fail-closed until
the dataset-specific protocol and power report are complete.

## Public-source audit disposition

The pinned HTE01 and HTE02 snapshots are audited by:

```bash
./run_opal_hte_public_source_audit.sh --all
```

This is a compatibility-and-power runner, not an evaluation runner. HTE01 is
development/descriptive only because its outcome was exposed before the
dataset-specific freeze. HTE02 remains outcome-blind, but its 91 physical
screens do not support a common global condition bundle or the separate
family-level calibration and locked-validation risk checks. The sealed current
status is therefore
`NO_PUBLIC_ARCHIVE_ELIGIBLE_FOR_ONE_TIME_FORMAL_EVALUATION`.
