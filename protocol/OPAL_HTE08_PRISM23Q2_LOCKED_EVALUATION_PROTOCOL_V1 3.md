# OPAL HTE08 PRISM 23Q2 analyst-side locked evaluation protocol (v1)

## Status and purpose

HTE08 tests whether the OPAL authorization contract shows nontrivial progress
on a second pharmacogenomic archive after the negative CTRP result. CTRP is
retained unchanged as a negative measured-outcome stress test.

PRISM 23Q2 is a public archive, so this study is not equivalent to newly
generated external data. However, before any PRISM outcome-matrix body row was
read, the 919 matrix cell-line identifiers were assigned by a deterministic
hash to development (414), calibration (230) and locked evaluation (275).
The analysis therefore provides an analyst-side held-out test with a
chronologically sealed assignment, subject to the limitation that the source
archive itself was already public.

## Fixed panel, endpoint and action contract

The panel contains the same four drugs used in CTRP, in fixed order:
paclitaxel, doxorubicin, bortezomib and vorinostat. Their exact PRISM profile
identifiers and 2.5 micromolar dose are frozen in
`config/opal_hte08_prism23q2_panel_v1.json`.

The raw outcome is median-collapsed, ComBat-corrected log2 fold change in
viability relative to DMSO. Lower raw LFC means greater growth inhibition.
Using development outcomes only, a global robust scale is the IQR of all
finite four-drug development LFC values. Dimensionless efficacy is
\(-\mathrm{LFC}/\mathrm{IQR}_{dev}\). The action contract is then unchanged:

- actions K1, K2 and K4 expose the top 1, 2 or 4 compounds under the predicted
  ranking;
- fixed comparator K2;
- value is maximum measured efficacy among exposed compounds minus
  \(0.01(K-1)\);
- NULL if oracle headroom over K2 is at most 0.01;
- POSITIVE if oracle headroom is at least 0.05; and
- AMBIGUOUS otherwise.

Complete-case eligibility requires finite outcomes for all four drugs and is
applied within, but may not alter, the preassigned partition.

## Decision-time features

Only baseline metadata and DepMap Public 24Q4 CCLE molecular information are
used:

- Oncotree lineage, primary disease, subtype, growth pattern and PRISM culture;
- expression, damaging/hotspot mutation and relative copy number for 16
  prespecified direct-target genes; and
- 12 prespecified mechanism-linked ssGSEA pathways.

The feature table was constructed before outcome opening. It contains no
PRISM efficacy value. Imputation, scaling and one-hot encoding are fit using
development families only.

## Transferred models

To avoid a new PRISM model search, HTE08 transfers one architecture fixed from
the preceding CTRP action-biology work:

- multi-output ExtraTrees response ranker, 256 trees, minimum leaf size 15,
  max-features 0.7;
- multi-output ExtraTrees action-value model with the same settings; and
- balanced logistic beneficial-action models for K1 and K4, C=1.

Five development-only folds produce OOF response rankings for development
action targets. The full development response ranker assigns compound rankings
to calibration and locked cell lines. The action-value and beneficial-action
models are then fit using development only. Candidate K1/K4 actions must have
predicted harm probability at most 0.40.

## Calibration and locked assignment

After the development artifact and hash seal are written, calibration outcomes
may be opened. The frozen threshold grid is

\[
\{0,0.001,0.0025,0.005,0.0075,0.01,0.015,0.02,0.03,0.05,0.075,0.1\}.
\]

A calibration threshold is jointly eligible only if:

1. at least 104 calibration NULL families are available;
2. the one-sided 99.5% Clopper--Pearson false-activation upper bound is at
   most 0.05;
3. coverage is at least 0.01;
4. POSITIVE sensitivity is at least 0.25;
5. POSITIVE beneficial-action sensitivity is at least 0.25;
6. mean executed gain is strictly positive; and
7. the one-sided 97.5% paired-\(t\) executed-gain lower bound is strictly
   positive.

Among eligible thresholds, select the largest value lower bound, then the
largest mean-minus-standard-error score, then sensitivity and coverage.
If none is eligible, the final policy is always-K2.

The selected threshold, all locked candidate scores and all locked actions are
written and hash-sealed before any locked outcome column is read.

## Locked reporting

After assignment freeze, only the preassigned locked columns are opened. The
report includes:

- always-K2;
- always-K4;
- harm-screened expected-net-benefit at threshold zero;
- harm-screened simple margin at threshold 0.01;
- calibration risk-only threshold; and
- the selected OPAL joint policy.

Each policy reports false activation and its exact risk bound, coverage,
fallback, POSITIVE and beneficial-action sensitivity, realized executed value,
the one-sided 97.5% value lower bound, harmful activation and selected action
cost.

No HTE08 result may modify CTRP data, assignments, outputs or conclusions.
