# OPAL HTE09 expanded PRISM endpoint-lock protocol v1

## Status and evidentiary label

This protocol is frozen before downloading or reading the PRISM Repurposing
19Q4 secondary-screen dose-response curve-parameter file (Figshare file
20237739). The 23Q2 primary matrix has already been opened in HTE08 and is used
only for adaptive development. The 19Q4 secondary AUC endpoint is held out at
the assay/endpoint level. Because all registered secondary cell lines overlap
the newer 23Q2 registry, HTE09 is **not** an independent-cell-line,
temporally-forward, prospective, or newly generated external validation.

## Outcome-blind panel

The panel is the 48-drug list sealed in
`config/opal_hte09_prism_expanded_panel_v1.json`. It was selected from
treatment metadata only: cross-screen availability, launched/late-phase
status, oncology or haematologic-malignancy disease area, a nonempty mechanism
annotation, at least one direct target with decision-time CCLE expression and
copy-number data, and deterministic mechanism-diversity rules. Paclitaxel,
doxorubicin and vorinostat were retained as legacy comparators. Bortezomib was
excluded because the official secondary README defines it as a positive
control. The selection did not use primary or secondary response values.

## Decision-time observables

The policy may use only CCLE/DepMap 24Q4 expression, damaging mutation,
hotspot mutation, copy number, their drug-target aggregates, profile
availability indicators and cell-line metadata. It may not use PRISM response
values, curve-fit diagnostics, AUC, or any downstream label at decision time.

## Adaptive primary development

The pre-existing outcome-blind HTE08 cell-line partition is retained.
Development families train a five-fold out-of-fold 48-output ExtraTrees
response ranker. OOF rankings generate K1, K2 and K4 action values. A K4-versus-
K2 gain model and benefit classifier are fitted from development-only OOF
values. Calibration families select one frozen score threshold subject to all
of:

- 99.5% one-sided Clopper--Pearson false-activation upper bound no greater
  than 0.05 with at least 104 NULL families;
- activation coverage at least 0.01;
- POSITIVE sensitivity and beneficial-action sensitivity at least 0.25;
- strictly positive mean executed gain and strictly positive one-sided 97.5%
  paired-t lower confidence bound.

K1 is retained only as a descriptive comparator in HTE09; the only
nondefault action the policy can authorize is K4. If no threshold meets every
condition, the policy freezes to always-K2. The former HTE08
`LOCKED_EVALUATION` partition is an adaptive primary diagnostic here and cannot
be relabelled as a new lock.

## Common value contract

For either endpoint, lower values mean greater activity. Within each cell line,
efficacy for drug \(j\) is

\[
e_j = \frac{\operatorname{median}(y_1,\ldots,y_{48})-y_j}
{\operatorname{IQR}(y_1,\ldots,y_{48})}.
\]

At least 40 of 48 outcomes and a finite IQR greater than \(10^{-8}\) are
required. All four preassigned top-ranked drugs must be finite. K1, K2 and K4
values are the maximum measured efficacy among the first 1, 2 or 4 ranked
drugs minus \(0.01(k-1)\). K2 is the fixed comparator. Oracle headroom no
greater than 0.01 is NULL, at least 0.05 is POSITIVE, and intermediate values
are AMBIGUOUS.

## Secondary outcome resolution and one-shot lock

Before the secondary outcome is downloaded, the fitted model, threshold,
top-four rankings, candidate action, selected action and all hashes are
written to a versioned assignment bundle. After that bundle is sealed:

1. Download only official Figshare file 20237739 and verify MD5
   `e629b9d505ad3d6bf65fde96f1c54bee`.
2. Retain registered STR-passing DepMap cell lines.
3. Resolve each compound by perturbagen ID, preferring screens in the frozen
   order MTS010, MTS006, MTS005, HTS002; within a screen, use the
   lexicographically first batch ID.
4. Require a converged curve and finite AUC.
5. Apply the frozen completeness and value rules without altering the panel,
   model, assignments, threshold or truth cutoffs.

The lock report must expose NULL/AMBIGUOUS/POSITIVE counts, false activation,
99.5% risk upper bound, coverage, POSITIVE sensitivity, beneficial sensitivity,
executed mean gain, its one-sided 97.5% lower bound, fallback frequency, and
always-K2/K4 comparators. A favourable result may support assay-endpoint
transfer only; an unfavourable result remains part of the audit trail.
