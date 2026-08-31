# Supplementary Figure S11 visual contract (legacy s10 filename)

## Artifact

Supplementary Figure S11: real-data Cell Painting selection, outcome, block
stability, and fixed-assignment cost sensitivity.

## Core claim

Across the frozen 11,265-unit Cell Painting evaluation, OPAL selection enriched
realized gain without separating the selected and nonselected populations
completely. The resulting executed value was stable to omission of individual
plate-map blocks, while block-bootstrap uncertainty and acquisition cost bound
the strength and economic interpretation of that result.

## Reviewer question

Does the Cell Painting conclusion remain visible at the unit level, under
plate-block perturbations, and across acquisition costs rather than only in a
single aggregate summary?

## Evidence and panel map

- **A, unit-level comparison:** all 11,002 measured realized gains against their
  frozen predicted gains, with OPAL-selected units highlighted. The 263
  technical failures are retained separately as 129 feature-complete score
  ticks and a count of 134 feature-incomplete units; no missing realized gain is
  assigned a plotting value.
- **B, distributional overlap:** empirical CDFs of measured realized gain for
  selected and nonselected units, with sample sizes, means, and medians.
- **C, block stability:** the 20,000-draw plate-block percentile bootstrap
  distribution of executed value together with all 80 leave-one-block-out
  estimates and the frozen full-sample value.
- **D, cost sensitivity:** fixed-assignment least-favourable executed value for
  OPAL and five comparators across 33 acquisition costs. Assignments remain
  frozen at cost 0.02 and no rule is retrained or reselected.

## Statistical labeling

Panel A reports descriptive Pearson correlation only. Panel B is an ECDF rather
than a parametric distributional model. Panel C labels the central 95%
block-bootstrap percentile interval and the leave-one-block-out range. Panel D
shows point values for every rule and the OPAL point-to-95% BCA lower-bound
band.

## Output and accessibility

Full-width 178-mm layout; ordinary text at least 7.2 pt; uppercase panel labels
to match the current Science Advances package; stable teal encoding for OPAL;
neutral or distinguishable comparator colors with redundant line styles.
Exports are editable-text PDF and SVG, 600-dpi color PNG, and 600-dpi grayscale
PNG. All plotting tables are compact, staged derivatives of canonical project
sources and are accompanied by a deterministic source manifest.
