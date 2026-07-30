# OPAL HTE11 GDSC2 risk-budgeted external-lock protocol v2

## Why v2 exists

HTE11 v1 was sealed while GDSC2 outcomes were absent. Its conservative
intersection assigned zero activations. Pre-outcome diagnostics showed that
the K4-minus-K2 gain has a deterministic lower floor of \(-0.02\); consequently
the tree-level 10th percentile was \(-0.02\) for every GDSC2 row. Maximum-fold
conformal p-value aggregation plus that degenerate lower tail therefore forced
always-abstain before any outcome was opened.

V1 remains immutable. V2 is a new pre-outcome seal that changes only the
authorization statistic and activation allocation. The unseen registry,
16-drug panel, response ranker, CCLE features, actions, endpoint, truth
thresholds and 5%/99.5% external risk contract remain unchanged.

## Risk-budgeted value ranking

The same 453 evaluable PRISM16 development rows are used. Five-fold OOF
predictions are generated for NULL probability, POSITIVE probability, mean
K4-minus-K2 gain, gain lower tail and OOD. Candidate activation budgets are
fixed at 5, 7, 10, 12 and 16. Within each budget, complete-omics rows are
ordered by:

1. predicted mean gain descending;
2. authorization score descending;
3. OOD percentile ascending; and
4. stable row ID ascending.

For each budget, the one-sided 99.5% Clopper--Pearson false-activation upper
bound and the one-sided 97.5% executed-value lower bound are computed from OOF
rows. A budget is eligible only if risk is at most 0.05, activation count is at
least five, coverage is at least 1%, executed-value LCB is strictly positive,
and false activations do not exceed five. The last requirement protects the
predeclared \(n_{\mathrm{NULL}}=279\) boundary, at which five false activations
remain certifiable but six do not.

Eligible budgets are selected by POSITIVE sensitivity, then value LCB, then
smaller budget. This rule is evaluated only on the already opened PRISM
development data. GDSC2 outcomes and outcome missingness remain forbidden.

After the budget is frozen, the three heads are refit on all PRISM16
development rows. Among GDSC2 rows with all three DepMap 24Q4 CCLE modalities,
exactly the frozen budget is assigned K4 by the same mean-gain ranking. Every
other row receives K2. This explicitly defeats always-abstain before outcome
opening while bounding how many external false activations are possible.

## External success and reporting

All registry, panel, value, truth and completeness rules in HTE11 protocol v1
apply unchanged. The primary external risk remains the one-sided 99.5%
Clopper--Pearson bound at a 5% target; no false-activation allowance is
declared automatically. One observed false activation passes only when the
realized NULL denominator is at least 146. The complete-omics risk is a
mandatory co-report.

Success requires risk and value jointly: at least five activations, at least
1% coverage, at least one recovered POSITIVE, positive mean executed gain, and
a strictly positive one-sided 97.5% LCB. A strict claim additionally requires
25% POSITIVE sensitivity. The frozen budget, model, ranking, endpoint, panel
and thresholds cannot change after the v2 seal.

Only after independent verification of the v2 assignment seal may the official
GDSC2 fitted-response workbook be downloaded and read once.
