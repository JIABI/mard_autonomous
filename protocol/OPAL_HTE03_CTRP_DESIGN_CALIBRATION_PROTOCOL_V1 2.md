# OPAL HTE03–CTRP dataset-specific design and calibration protocol V1

**Status: PROSPECTIVE DESIGN — TO BE HASH-FROZEN BEFORE RESPONSE-VALUE ACCESS**

**Source role: offline exact-counterfactual policy evaluation on measured
physical cell-viability outcomes**

## 1. Scope

HTE03 adapts the OPAL capacity-selection problem to a public high-throughput
physical assay. The decision is how many compound dose--response assays to
authorize for a cancer cell line when assay capacity is limited. CTRP contains
physically measured dose--response curves for a large panel of cell lines and
compounds. Complete measured support permits exact lookup of the outcomes of
all registered capacity actions after a policy assignment has been sealed.

This study is offline. It does not establish prospective clinical benefit,
online laboratory deployment, patient treatment recommendations, facility
economics or probe timing. HTE03 performs DEVELOPMENT and CALIBRATION only.
HTE04 is a separate one-time evaluation on locked families.

## 2. Source and outcome blindness

The source snapshot is
`CTRPv2.0_2015_ctd2_ExpandedDataset.zip`, bound by
`OPAL_HTE03_CTRP_SOURCE_SNAPSHOT_V1.json`. The metadata compatibility audit
used only `experiment_id`, `master_cpd_id` and `master_ccl_id` from the
outcome-bearing curve table and established sufficient family-level coverage.

Before this protocol and its machine-readable mirror are frozen:

- no AUC, EC50, fitted response, viability or sensitivity value may be read;
- no compound or cell line may be ranked by response;
- no response-derived threshold, margin or model choice may be introduced.

Whole-file hashes and binary identifier coverage are not outcome access.

## 3. Scientific panel selected without outcomes

The candidate panel contains one single-agent compound from each of four
mechanistically distinct anticancer axes:

1. microtubule assembly;
2. topoisomerase;
3. proteasome;
4. histone deacetylase.

Within each axis, candidates must satisfy all of:

- `cpd_status == FDA`;
- `inclusion_rationale` contains `std-of-care`;
- `cpd_name` contains no colon, excluding archived combination products;
- the frozen target/activity regular expression for that axis;
- measured post-QC coverage in the CTRP identifier mask.

The selected member is the candidate with the greatest number of
SNP-matched-reference cell-line families with a measured curve. Ties are broken
by numeric `master_cpd_id`. This rule uses annotation and availability only.
The concrete four-compound registry and its joint-support family list are
written and frozen before response values are opened.

The four compounds are an assay-capacity panel, not recommended therapies.

## 4. Family, repeats and partition

The independent unit and family are a unique `master_ccl_id`. Only experiments
with `snp_fp_status == SNP-matched-reference` are retained. A family must have
post-QC measurements for all four frozen panel compounds. Multiple
experiment-level curves for the same family--compound pair are technical or
temporal repeats, not independent observations. After outcome access, their AUC
values are aggregated by the median, fixed in advance.

The family partition is the metadata-only SHA-256 split already registered:

- `DEVELOPMENT`: hash-uniform value below 0.20;
- `CALIBRATION`: value from 0.20 to below 0.60;
- `LOCKED_EVALUATION`: value at least 0.60.

No family appears in more than one partition. Row order cannot change the
partition. HTE03 may open DEVELOPMENT and subsequently CALIBRATION outcomes.
LOCKED_EVALUATION outcomes remain prohibited until an HTE04 freeze.

## 5. Decision-time observables

The policy may use only features available before compound outcomes:

- cell-line tissue of origin (`ccle_primary_site`);
- broad and specific histology (`ccle_primary_hist`,
  `ccle_hist_subtype_1`);
- growth mode and culture medium, aggregated by modal value across eligible
  experiments with lexicographic tie breaking;
- median `log1p(cells_per_well)` and median `log1p(baseline_signal)` across
  eligible experiments;
- missingness indicators for every field.

`experiment_date`, `run_id`, assay-plate response statistics, curve-QC
statistics, compound outcomes, oracle headroom and truth strata are prohibited
features. Categorical missing values use an explicit `<MISSING>` level.
Numeric values use DEVELOPMENT medians after missingness indicators are
created. Categories unseen in DEVELOPMENT map to `<OTHER>`.

## 6. Capacity actions and measured value

A DEVELOPMENT-only response ranker orders the four frozen compounds for each
family. Once that ranker is frozen, the actions are:

- \(K=1\): assay the top-ranked compound;
- \(K=2\): assay the top two compounds;
- \(K=4\): assay all four compounds.

The actions are nested within each family. CTRP AUC is oriented so that lower
values indicate greater sensitivity. Define measured efficacy
\(R_{ij}=1-\mathrm{AUC}_{ij}\). Values outside the documented interval
\([0,1]\), non-finite values or missing panel outcomes fail closed.

Each compound uses a 16-concentration series in duplicate: one slot therefore
corresponds to 32 compound wells. For an AUC-equivalent slot penalty
\(\lambda\),

\[
V_i(K;\lambda)=\max_{j\in\operatorname{top}K_i}R_{ij}
                 -\lambda(K-1).
\]

The primary reporting scale fixes \(\lambda_{\rm ref}=0.01\). Descriptive
sensitivity scales are \(0,0.005,0.02\). These are normalized operational
trade-offs, not monetary costs. Physical resource use is always reported
separately as 32, 64 and 128 compound wells.

## 7. DEVELOPMENT-only model fitting

### 7.1 Response ranker

A single global ridge model predicts \(R_{ij}\) from the frozen cell-line
observables, compound identity and compound-by-cell-feature interactions. This
global model is intentionally used instead of MoE: HTE03 tests the core
capacity selector on external measured outcomes and does not reopen the
development-stage expert search.

Development estimates are obtained by five outer family folds, stratified as
closely as possible by primary site and growth mode. Ridge penalty
\(\alpha\in\{0.1,1,10,100\}\) is selected inside each outer-training fold by
four inner family folds using mean squared prediction error and the one-SE rule
favouring the larger penalty. Predictions are clipped to \([0,1]\). A final
ranker is fit on all DEVELOPMENT families with the modal selected penalty.

### 7.2 Capacity value model and fixed baseline

Out-of-fold response predictions define top-1/top-2/top-4 membership for
DEVELOPMENT families. For each \(K\), a global ridge value model predicts
\(V_i(K;\lambda_{\rm ref})\) from decision observables. The same nested-CV
penalty grid and one-SE rule apply.

The fallback `global_fixed_K` is the \(K\) with greatest mean out-of-fold
DEVELOPMENT value. If actions are within one standard error of the best, the
smaller \(K\) is selected. The final ranker, value models, feature encoder and
fixed action are frozen before CALIBRATION outcomes are opened.

Five hundred family bootstrap refits of the complete DEVELOPMENT fitting
pipeline estimate the standard error of each predicted contrast. Bootstrap
resamples and the canonical family-index hash are recorded. Non-finite standard
errors or values below \(10^{-6}\) force fallback.

## 8. Safe capacity score and CALIBRATION

For family \(i\), let

\[
\widehat k_i=\arg\max_K\widehat V_i(K),\qquad
S_i =
\frac{\widehat V_i(\widehat k_i)
      -\widehat V_i(K_{\rm fixed})}
     {\max\{\widehat{\rm se}_i,10^{-6}\}}.
\]

Ties select the smaller \(K\). If \(\widehat k_i=K_{\rm fixed}\), the policy
falls back and the score is zero.

The only threshold grid is
\[
\mathcal T=\{0,0.5,1,1.5,2,2.5,3,4\}.
\]
Every threshold is applied to the same frozen score and action candidate.

Measured evaluation-only oracle headroom is
\[
G_i=\max_K V_i(K;\lambda_{\rm ref})
      -V_i(K_{\rm fixed};\lambda_{\rm ref}).
\]
Truth strata are fixed at:

- NULL: \(G_i\le g_0=0.01\);
- AMBIGUOUS: \(0.01<G_i<0.05\);
- POSITIVE: \(G_i\ge g_1=0.05\).

AMBIGUOUS families are descriptive and never enter calibration risk control.
For each threshold, CALIBRATION computes false activation among NULL families.
The selected threshold is the smallest threshold whose exact one-sided
Clopper--Pearson upper bound at \(\alpha=0.005\) is at most 0.05. If no
threshold qualifies, or fewer than 104 CALIBRATION NULL families exist, the
policy freezes to always-fallback. Sensitivity and active-selection rate are
estimation targets without binding pass limits.

One HTE03 DEVELOPMENT run and one CALIBRATION run are permitted. Calibration
cannot alter the panel, features, model class, score, threshold grid, costs,
truth margins or partition.

## 9. HTE04 locked evaluation contract

If HTE03 calibration completes, the assignment table for every
LOCKED_EVALUATION family is computed from observables and frozen artifacts,
then hash-sealed before any locked outcome join. HTE04 reports:

1. NULL false activation and its exact 99.5% upper bound;
2. active selection, fallback and action frequencies;
3. paired measured executed value relative to `global_fixed_K`;
4. POSITIVE sensitivity with an exact interval, estimation-only;
5. oracle headroom and recovered fraction only where the denominator is
   positive;
6. the same quantities at the descriptive cost-sensitivity scales.

The binding external-evidence claim requires both the registered NULL risk
bound and a positive one-sided 97.5% paired confidence bound for mean executed
value versus the fixed baseline. A significant adverse value contrast fails.
No threshold is changed after a locked result.

## 10. Power and feasibility

Power calculations are design-only and use no CTRP response value. They report:

- exact assurance that each partition contains at least 104 NULL families over
  a grid of hypothetical NULL prevalence;
- exact probability that a candidate threshold satisfies the CP risk rule over
  a grid of true false-activation rates;
- paired-value power and minimum detectable mean differences over registered
  standard-deviation and activation-rate scenarios.

These tables are planning statements, not empirical CTRP results.

## 11. Stop rules and claims

The study stops before HTE04 if source hashes drift, panel coverage is
insufficient, any locked family is accessed, the DEVELOPMENT or CALIBRATION
artifact freeze is missing, fewer than 104 NULL calibration families exist, or
the validator cannot reconstruct every assignment from observables.

Passing HTE03 authorizes only HTE04 execution. It is not a positive result.
Regardless of outcome, HTE04 runs once and is reported without changing the
registered design.

