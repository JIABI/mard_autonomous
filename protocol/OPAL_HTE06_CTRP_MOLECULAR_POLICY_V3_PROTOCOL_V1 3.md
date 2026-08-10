# OPAL HTE06 CTRP retrospective molecular policy-v3 protocol V1

## Evidence status

HTE06 is a retrospective development analysis initiated after the HTE04 CTRP
outcomes were opened. It is not a rerun of HTE04, an independent lock,
prospective evidence or external validation. HTE04 assignments, seals, inputs,
outputs and conclusions are protected from mutation. The original pre-outcome
compound ranking for each family remains fixed.

The objective is to test whether genuine baseline molecular measurements
available before a policy decision—CCLE/DepMap expression, mutation and copy
number—improve the risk–coverage–sensitivity–value trade-off relative to the
previous metadata-only policy class.

“Decision-time available” means that a covariate is a baseline property of the
cell model and does not depend on the CTRP response, the action eventually
selected, oracle headroom or a truth stratum. It does not mean that the 24Q4
release existed before the historical 2015 CTRP experiment. Therefore all
HTE06 results remain retrospective and require a new untouched lock before
they can support a prospective claim.

## Data release and identifier freeze

Molecular inputs come from **DepMap 24Q4 Public**, DOI
`10.25452/figshare.plus.27993248.v1`. Every downloaded file is checked against
the MD5 published in the Broad DepMap Figshare record and additionally hashed
with SHA-256 locally.

The primary files are:

- `OmicsExpressionProteinCodingGenesTPMLogp1.csv`;
- `OmicsSomaticMutationsMatrixDamaging.csv`;
- `OmicsSomaticMutationsMatrixHotspot.csv`; and
- `OmicsCNGene.csv`.

`OmicsCNGene.csv` is the registered copy-number input because the
WGS/WES-derived relative gene-level matrix covers substantially more of the
historical CTRP panel than the auxiliary absolute-copy-number matrix.

Before model fitting, each CTRP `master_ccl_id` is mapped to a DepMap `ModelID`
using normalized `CellLineName`, `StrippedCellLineName` and `CCLEName`. Derived
resistant models and matched-normal derivatives are excluded from ambiguous
name matches. CCLE site is an identifier-only tie-break. Two explicit legacy
aliases are frozen: `H292` to the canonical NCI-H292 model and `NCIH1339` to
the DepMap stock documented as previously carrying that label. Mapping and
modality availability are performed without reading CTRP response outcomes.
Unmapped or unprofiled families remain in the analysis with explicit
modality-missing indicators.

## Independent unit, actions and outcomes

The independent unit is one of the corrected 623 `master_ccl_id` families.
The original DEVELOPMENT, CALIBRATION and LOCKED_EVALUATION labels are retained
only as provenance and are prohibited features.

Actions remain `K1`, `K2` and `K4`, with `K2` the common comparator. The
family-specific pre-outcome v1 compound ranking defines nested top-\(K\)
bundles. Measured value remains

\[
V_i(K)=\max_{j\in\operatorname{top}K_i}R_{ij}-0.01(K-1).
\]

HTE06 changes the action-value learner and authorization gate only. It does not
retune the response ranker, action cost, action bundles, truth margins or value
definition.

## Fold-safe molecular representation

No global imputation, gene selection, scaling or dimension reduction is
permitted before cross-fitting. For every training/validation split:

1. expression genes are ranked by variance in the training families only; the
   top 2,000 are median-imputed, standardized and reduced to 32 training-fitted
   principal components;
2. damaging and hotspot mutation channels are combined with distinct feature
   labels; features must occur in at least five training models and in no more
   than 95% of training models, after which at most 512 recurrent features are
   selected by training variance, standardized and reduced to 32 components;
3. copy-number genes are ranked by training-only variance; the top 2,000 are
   median-imputed, standardized and reduced to 32 components; and
4. one missing indicator is appended for each included modality. Two mutation
   burden channels are also appended when mutation is used.

Every transformation learned in a training fold is applied unchanged to its
validation fold. Molecular feature selection cannot use action values,
response outcomes, truth strata, oracle headroom or validation-fold
statistics.

## Candidate feature and model classes

The frozen feature-set comparison contains:

- metadata-only control;
- metadata plus expression;
- metadata plus damaging/hotspot mutation and copy number; and
- metadata plus all three molecular modalities.

The metadata block matches the coarse deployable HTE05 observables. All
categorical encoding and numeric preprocessing are also fitted inside the
training fold.

For each feature set, the action-value model grid contains ridge regression
with penalties 0.1, 1, 10, 100 and 1,000; extremely randomized trees with
minimum leaf sizes 5 and 15; and random forests with minimum leaf sizes 5 and
15. Tree ensembles use 128 trees and a 0.7 feature fraction.

## Nested tuning and authorization

Five outer family folds provide the primary retrospective estimate. Each outer
training set uses four-fold internal cross-fitting to select the feature set,
model hyperparameters and gate threshold. Site and growth mode are used only
to balance deterministic fold allocation.

The candidate action is the predicted-value maximizer. Activation occurs only
when the candidate differs from `K2` and its predicted value exceeds predicted
`K2` value by more than the selected threshold.

A jointly eligible inner candidate must satisfy:

1. one-sided 99.5% Clopper–Pearson NULL false-activation upper bound at most
   0.05;
2. activation coverage at least 0.01;
3. POSITIVE sensitivity point estimate at least 0.25; and
4. positive all-family mean executed gain versus `K2`.

Among eligible candidates, selection maximizes mean executed gain minus one
standard error, with registered tie-breaks for sensitivity, coverage,
threshold and model complexity. If no jointly eligible candidate exists, that
outer fold returns to always `K2`.

Truth strata are evaluation-only: NULL headroom is at most 0.01, POSITIVE
headroom is at least 0.05 and intermediate families are AMBIGUOUS.

## Endpoints and stop rule

Every policy reports NULL false activation and its 99.5% exact upper bound,
activation coverage, fallback frequency, POSITIVE sensitivity with exact 95%
interval, AMBIGUOUS activation, all-family and activated-family executed gain,
one-sided 97.5% paired-\(t\) lower bound, harmful-activation fraction and mean
selected capacity.

Comparators are always `K2`, always `K4`, ungated expected net benefit, a fixed
simple margin gate, a risk-only calibrated gate and the full molecular OPAL-v3
joint gate. HTE05 metadata-only results remain a separately versioned
historical comparator.

The registered grid is not expanded after observing HTE06 results. Failure to
find a joint candidate is reported as always `K2`. A successful retrospective
candidate may justify a future untouched lock, but it cannot replace the HTE04
independent result.
