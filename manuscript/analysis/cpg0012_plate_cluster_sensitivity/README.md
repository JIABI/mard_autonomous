# cpg0012 plate-block sensitivity analysis

This is an independent, post-hoc robustness analysis for the frozen cpg0012
final assignments. It does not retrain the predictor, alter a threshold or
select a new rule.

The pre-profile design contains 320 physical `assay_plate_barcode` values.
They form 80 non-overlapping `plate_map_name` blocks, each containing four
physical plates. Every compound has four replicate roles on four distinct
plates within one block: decision-time base, two authorized increments and a
held-out verifier. Roles are randomized across the four plates at compound
level, so an individual physical plate contains a mixture of all four roles.
All 320 plates also contain compounds from all three target partitions.

For that reason, the scientifically coherent single clustering unit is the
four-plate `plate_map_name` block, not an individual plate. The script joins
the sealed 11,265 final assignments and measured outcomes to this frozen
design mapping and aggregates sufficient statistics within the 80 blocks.
One reported sensitivity readout uses a shared set of 20,000 block-bootstrap
indices and pointwise one-sided 95% percentile endpoints: upper 95th
percentiles for false activation and FDP, and lower 5th percentiles for
sensitivity and executed value (NumPy's linear quantile convention). Paired
cluster-BCa endpoints are reported alongside them as a method-sensitivity
diagnostic.

This analysis can assess sensitivity of the fixed-policy metrics to
within-block dependence. It cannot turn the compound-held-out split into a
plate-held-out evaluation: development and final compounds share the same 80
blocks. Accordingly, these endpoints are post-hoc robustness summaries and
do not replace the registered compound-level Clopper--Pearson and BCa bounds.

When a `source_data` subdirectory is present, the script uses the compact
bundled ledgers. Otherwise it resolves the authoritative project files in
`CODE_AND_RESULTS/OPAL_G3`. Run from this directory or any other working
directory:

```bash
python run_plate_cluster_sensitivity.py \
  --source-dir source_data \
  --output-dir build
```

Both paths may be changed explicitly. The default output is the local `build`
directory, so deposited compact records are never overwritten. Add
`--include-draws` only when the 20,000 OPAL bootstrap draws are needed; they
are reproducible from the compact block summaries and are not stored in the
GitHub package.

Outputs include the design mapping, physical-plate and block summaries,
per-block sufficient statistics for all six frozen rules, cluster-BCa metrics,
OPAL leave-one-block-out results and a compact QA record.
