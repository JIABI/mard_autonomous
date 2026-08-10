# OPAL HTE07 CTRP action-biology policy-v4 protocol (v1)

## Evidence status

HTE07 is an **adaptive retrospective development analysis performed after
inspection of HTE06**. It is not a new independent lock, is not confirmatory,
and cannot repair or replace the historical HTE04 result. A candidate selected
here is eligible only for a subsequently specified, genuinely unopened
external evaluation.

The protocol, biology registry, feature definitions, model grid, harm screen,
threshold grid and eligibility criteria are frozen before fitting or inspecting
any HTE07 model result. No further parameter change on these same outcomes is
permitted under the HTE07 label.

## Fixed data and decision-time information

The 623-family corrected CTRP cohort, four-compound panel, pre-outcome v1
compound rankings, actions \(K\in\{1,2,4\}\), comparator \(K_0=2\), cost
\(\lambda=0.01\), and capacity-value definition are inherited unchanged.

Decision-time covariates are:

1. the observable metadata available to the original v1 ranker;
2. the frozen pre-outcome identity of the compound at ranks 1--4;
3. baseline DepMap Public 24Q4 CCLE expression, damaging/hotspot mutation and
   relative gene-level copy number for prespecified drug targets; and
4. baseline DepMap 24Q4 ssGSEA scores for prespecified mechanism-linked
   pathways.

The exact 16 target genes and 12 named pathways are frozen in
`config/opal_hte07_action_biology_registry_v1.json`. Selection used drug
identity and mechanism only. It did not use CTRP efficacy, headroom, truth
strata, policy gain or model importance.

The derived action-biology feature table is prepared by an outcome-blind
program that has no response-file input. Per-fold imputation, scaling and
categorical encoding are fit on the training families only.

## Feature sets and models

Three prespecified feature sets are compared:

- `RANK_METADATA_CONTROL`: metadata, pre-outcome rank identities and modality
  availability only;
- `RANK_TARGET_ONLY`: control plus all direct-target expression, copy-number,
  damaging/hotspot mutation, per-drug aggregates and rank-aligned aggregates;
- `RANK_TARGET_PATHWAY`: target-only plus all frozen pathway scores, per-drug
  pathway aggregates and rank-aligned pathway aggregates.

For each feature set the action-value model grid contains ridge regression
with \(\alpha\in\{0.1,1,10,100\}\), extra-trees with minimum leaf size 5 or 15,
and random forest with minimum leaf size 5 or 15. Tree ensembles contain 128
trees. This is 24 model specifications in total.

Each specification predicts the measured values of K1, K2 and K4. In the same
training fold, two balanced logistic regressions estimate whether K1 and K4,
respectively, have strictly positive measured gain versus K2. A one-class
training sample uses its empirical constant probability.

## Harm-screened gate

The raw candidate is the action with maximum predicted value. If it is K2, the
policy falls back. For K1 or K4, the candidate must have predicted harm
probability at most 0.40. A candidate that fails the harm screen receives score
zero. Otherwise its score is predicted candidate value minus predicted K2
value. Activation uses the strict rule score \(>\tau\).

The frozen threshold grid is
\[
\{0,0.001,0.0025,0.005,0.0075,0.01,0.015,0.02,0.03,0.05,0.075,0.1\}.
\]

## Nested family-level evaluation

All tuning and evaluation are family-level:

- five deterministic outer folds estimate policy-family performance;
- four deterministic inner folds select model specification and threshold
  within each outer training set; and
- a separate five-fold full-development cross-fit selects the artifact that
  may be carried to a future unopened external lock.

The original development/calibration/HTE04 provenance is retained for
reporting but is not used as a train/test shortcut.

## Frozen joint eligibility

A threshold is jointly eligible only if all conditions hold in the relevant
inner or full-development OOF ledger:

1. at least 104 NULL families are available;
2. the exact one-sided 99.5% Clopper--Pearson false-activation upper bound is
   at most 0.05;
3. activation coverage is at least 0.01;
4. POSITIVE activation sensitivity is at least 0.25;
5. POSITIVE correct-action sensitivity (active and measured gain \(>0\)) is at
   least 0.25;
6. mean executed gain versus always-K2 is strictly positive; and
7. the one-sided 97.5% paired-\(t\) lower bound for executed gain is strictly
   positive.

If no candidate satisfies every condition, HTE07 returns always-K2. It is not
permissible to describe risk-only eligibility, positive mean without a
positive lower bound, or activation with the wrong action as full policy
success.

## Mandatory reporting

The nested OOF report includes always-K2, always-K4, harm-screened
expected-net-benefit (\(\tau=0\)), harm-screened simple margin
(\(\tau=0.01\)), the risk-only calibrated gate and the full OPAL-v4 joint gate.
For every policy it reports false activation, exact risk bound, coverage,
fallback, POSITIVE/AMBIGUOUS activation, POSITIVE correct-action sensitivity,
harmful activations, mean/total executed value, the executed-value lower bound,
selected slots and incremental information/action cost.

HTE04, HTE05 and HTE06 implementations, seals, assignments and versioned
outputs are hashed before and after HTE07 and must remain unchanged.
