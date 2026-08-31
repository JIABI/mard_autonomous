# JUMP-native metadata-only Stage-A broker packet

## Status

`PACKET_TEMPLATE_ONLY__NO_BROKER_RELEASE__NO_STAGE_A_GO`

This directory is an outcome-blind hand-off package.  It is not a populated
JUMP manifest, does not select JUMP as a target and does not authorize access
to images, profiles or target outcomes.

Only an independent broker may replace the template values and populate the
CSV files.  The authors, modelling team and evaluator must not use public
post-assay availability, image-derived quality control or profile survival to
construct the registry.

## Permitted inputs

- the pre-imaging design manifest and plate map;
- canonical chemical identifiers and molecular structures available before
  imaging;
- planned centres, sites, wells, replicates and image channels;
- opened-development overlap flags computed from chemical identity or
  structure only;
- non-target preprocessing, external-gallery, failure-taxonomy and native-cost
  freeze records;
- access-control and non-access attestations.

## Forbidden inputs

- raw or corrected images;
- CellProfiler well or single-cell profiles;
- morphology embeddings;
- image-derived quality control or cell counts;
- observed profile availability or post-assay missingness;
- replicate correlations, retrieval scores or phenotypic activity;
- any target-fitted normalization or target outcome.

## Broker procedure

1. Copy this directory to a write-once broker-controlled location.
2. Replace every template value and populate `units`, `actions` and
   `planned_assays` exclusively from the pre-imaging design system.
3. Calculate SHA-256 hashes only after the files are final and enter them in
   the manifest and adapter freeze.
4. Keep target outcomes physically inaccessible to Stage A.
5. Run:

```text
python analysis/run_opal_v3_jump_stage_a_readiness.py \
  --manifest <broker_manifest.json> \
  --output <new_empty_output_directory>
```

`STAGE_A_NO_GO` is terminal for that release.  `STAGE_A_GO` still does not
authorize final outcome access; it only permits public preregistration and
provisioning of the separately sealed Stage-B release.

## Required unit semantics

- `unit_id`: one canonical chemical perturbation;
- `cluster_id`: the independent inference cluster and therefore unique per
  canonical compound;
- `split_group_id`: a development-frozen scaffold group; multiple compounds
  may share it and must remain in one partition;
- every well, site and technical replicate remains inside its compound unit.

The provisional design requires at least 3,000 eligible canonical compounds,
including at least 150 tuning, 1,253 certification and 1,253 final units after
the salted scaffold-group split.
