# Cell Painting exemplar assets for final Fig. 1 and Fig. 2

This directory contains only the minimal derived display assets required by
the final manuscript figure builders. Generated candidate figures, caches and
internal QA outputs are intentionally excluded.

The two examples were chosen from the frozen final-lock outputs by the
same deterministic rule within each outcome group: minimum absolute
distance to the exact group median gain, with lexicographic `unit_id`
as the exact-tie breaker.

- active POSITIVE: `BRD-K62307953-001-02-2`, gain +0.103157902153, group median +0.103259563074.
- active measured NULL: `BRD-K55252655-001-01-2`, gain -0.066589622148, group median -0.066589622148.

Microscopy is archived cpg0012 raw TIFF from the CC0 Cell Painting
Gallery, site 1 only, five channels per well. All eight displayed wells
share one channel-wise percentile transform and one additive colour map.
The images are post-lock visualizations of the archive underlying the
profile-based offline evaluation, not a prospective deployment.

Files:

- `selection_summary.csv`: deterministic exemplar selection.
- `selection_role_map.csv`: frozen base/add/add/verifier plate-well map.
- `raw_asset_manifest.csv`: S3 key, ETag, timestamp, size and SHA-256.
- `display_transform.json`: fixed display transform and colours.
- `raw_tiff/structures/`: two structure renderings used beside the exemplars.
- `derived_composites/`: fixed five-channel composites for the two selected
  compounds and four measurement roles.

Dataset citation/license: Cell Painting Gallery cpg0012 (CC0 1.0),
with Wawer et al., Bray et al. and the Cell Painting Gallery resource
cited in the manuscript.
