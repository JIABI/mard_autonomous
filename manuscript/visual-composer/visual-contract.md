# OPAL Science Advances reference-style visual contract

## Scientific conclusion

The figure system must make one decision logic visible: predicted value alone
does not determine whether a learned rule should change a biological screen.
Held-out evidence resolves three measured-data states: a sparse Cell Painting
candidate whose FDP uncertainty retains the fixed plan, broad acquisition with
a positive mean point estimate in LINCS--LJP, and fallback in CTRP.

## Evidence logic

1. Show the complete OPAL sequence before individual results: observable input,
   a fixed assignment, held-out evaluation, acquisition-error/value/support
   evidence, and adopt-or-fallback execution.
2. Pair archived visual inputs with their own quantitative results. Cell
   Painting images and chemical structures are evidence-linked exemplars, not
   decorative assay context.
3. Use hero panels for the principal claim and compact secondary panels for
   uncertainty, diagnostics, and mechanism.
4. Show measured, exact, simulated, and illustrative evidence with unobtrusive
   source tags. Do not blur those evidentiary roles.
5. Preserve every staged value. No figure build may refit a model, resample an
   analysis, invent an observation, or silently change an acceptance rule.

## Reference-derived composition rules

The uploaded Nature Machine Intelligence paper is used only as a visual
reference. Its reusable principles are: one page-filling canvas, asymmetric
but aligned evidence modules, light-gray group fields, real inputs next to
their quantification, thin borders, direct labels, and little decorative
whitespace. Its distinctive layouts, colors, and graphics are not copied.

## Common geometry

- Main Figures 1--7: fixed 7.20 x 6.45 inch canvas.
- LaTeX placement: 0.98 text width for every main figure.
- Content box: at least 88% of the canvas area; margins 0.35--0.55 inch.
- Panel gaps: 0.10--0.17 inch (approximately 2.5--4.3 mm).
- No automatic tight-crop that changes the exported page dimensions.
- Panel letters: 10--10.5 pt bold.
- Panel titles: 8.4--9.0 pt, with restrained bolding.
- Axis, tick, legend, and annotation text: at least 7.2 pt at final size.
- Axis strokes: 0.6--0.8 pt; primary data strokes: 1.0--1.5 pt.
- A figure must remain interpretable in grayscale and at 100% PDF zoom.

## Visual language

- White page; pale gray module backgrounds (#F3F5F5); thin gray module borders.
- Ink #283038; gray #70787D; light gray #DDE3E5.
- Teal #2C817D: supported/positive evidence.
- Navy #315F87: frozen/held-out decision evidence.
- Gold #BE8A38: selected threshold or registered point.
- Vermillion #B34B42: failed criterion or unresolved boundary.
- Purple #74658A: opportunity that remains undeployable.
- Avoid saturated rainbows, heavy background grids, rounded marketing cards,
  oversized headings, and text floating across data marks.

## Molecular structures and microscopy

- Chemical structures are regenerated from the staged frozen SMILES, with
  explicit stereochemistry, on transparent or white backgrounds.
- Displayed structure width is at least 32 mm where a structure is a principal
  visual input; surrounding blank margin is at most 3 mm.
- Archived Cell Painting TIFFs are transformed once under a documented pooled
  display transform. The primary composite maps W3/RNA to red, W4/AGP to
  green, and W1/DNA to blue; channels are assigned directly rather than added.
- The same center crop, pooled percentile limits, and gamma are applied to all
  displayed images. Per-channel highlight clipping must remain below 1%.
- Each microscopy row has an explicit channel key and a 50-um nominal scale bar
  based on the documented 0.656 um/pixel acquisition geometry.
- The two fixed exemplars show a correct activation and an active measured-NULL
  case, linked to their signed observed gains.

## Figure-level contracts

- **Figure 1:** full-paper framework. A full-width evidence sequence, followed
  by quantitative split/evidence gates and the three measured regimes. The two
  Cell Painting thumbnails and the BRD-K62307953-001-02-2 structure/identifier
  must remain legible at final page size; no border may cross the identifier.
  Replace the low-information three-bar regime summary with equal-width
  evidence cards that state the measured outcome directly. Carry the common
  ``MEASURED ARCHIVE'' source badge in the reserved top-right margin.
- **Figure 2:** quantitative Cell Painting rule evidence above two full-width
  exemplar rows. Each row contains a large vector-derived structure and the
  four archived image roles under one transform. Direct labels must be offset
  from points, including ``Fallback'', and the selected-rule label must remain
  inside the plotting area. OPAL, risk-only, uncertainty and ENB use a common
  two-line name/value grammar; the 7.5% criterion label may not cross the axis.
  Carry the common ``MEASURED ARCHIVE'' source badge in the top-right margin.
- **Figure 3:** exact certifiability boundary, with a clean hero landscape,
  directly labeled regions/contours, and two supporting exact views. Boundary
  annotations, including the n=0.45 label, must use contrast-aware text boxes;
  panel-C axis text may not intrude into panel B.
- **Figure 4:** 2 x 2 executed-value reconciliation. Preserve all 720 banks,
  separate text from marks, and give the probe trajectory enough area. Panel D
  is a compact waterfall/decomposition of the observed execution correction,
  not a multi-line trace whose ordering is visually ambiguous. Panel A is
  subordinate because most points lie exactly on the identity line; panel C is
  the interval-focused hero panel. The -12.862 correction label must remain
  fully legible outside its narrow negative bar in both color and grayscale.
- **Figure 5:** compact campaign composition strip, large finite-evidence hero
  panel, and two supporting economics/coverage panels. Panel B summarizes the
  q-dependent negative-value distribution with quantile bands and representative
  points, using the common semantic palette rather than a saturated heat map.
  The all-negative conclusion must be visible without spending half the panel
  on a single-color field.
- **Figure 6:** clean held-out risk and sensitivity panels; replace the dense
  paired-line panel with paired values or a delta display that retains all 500
  fixtures and makes unchanged, declined, and harm-removed cases explicit.
- **Figure 7:** LINCS--LJP and CTRP each occupy a coherent half-page evidence
  block; avoid mixed scales and label overlap. The CTRP structure and measured
  dose response remain large enough to inspect. The LINCS final-selection
  statement occupies its own clear row and may not be crossed by a divider.
  Separate the selected-threshold callout from the component-split note, keep
  the 0.45 criterion below the panel heading, and move the CTRP maximum-score
  summary away from the score curve. Panel C owns the fallback conclusion; no
  section-level phrase floats between panels. Carry the common ``MEASURED
  ARCHIVE'' source badge in the top-right margin.

## Main-table contracts

- **Table 1:** sections A and B both expose a concise status column. The
  executed-value row reports the staged point estimate unchanged and carries a
  note distinguishing the nominal BCa criterion from the more conservative
  empirical-Bernstein sensitivity bound (−1.099 x 10^-3).
- **Table 2:** use short, readable state labels (Sparse candidate, Broad
  acquisition, Fallback) in a deliberately wider final column. Put full
  qualifications in the table note instead of forcing the state into four
  wrapped lines.

## Export and QA

- Export PDF and SVG with live text; export 600-dpi color and grayscale PNGs.
- Record canvas, minimum type size, source hashes, counts, and panel semantics.
- Render every PDF and inspect for clipping, overlap, illegible structures,
  missing scale bars, inconsistent axes, and unused space.
- Validate all plotted publication values against the staged tables before
  compiling the manuscript.
