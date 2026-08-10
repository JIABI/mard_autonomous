# OPAL HTE11 GDSC2 independent external-lock protocol v1

## Evidentiary status

HTE11 is an outcome-unopened, independent-unit, cross-assay external lock.
Before the assignment seal is created, the GDSC2 fitted-response workbook and
raw-response archive must be absent from the HTE11 workspace and no response,
IC50, AUC, Z-score, curve-fit or response-missingness value may be read.
Cell Model Passports model metadata, dataset-availability metadata and compound
annotation are permitted. PRISM and CTRP outcomes are permitted only as
previously opened development evidence.

The lock is not prospective in calendar time and is not newly generated wet-lab
evidence. Its strongest permissible label is a one-shot public-archive external
validation on previously unseen cell-line units and a different assay.

## Unseen-unit registry

The candidate registry is built deterministically from Cell Model Passports
data version 2.19.0. A row must:

1. be a cell-line model with GDSC2 drug data;
2. have current metadata indicating expression, mutation and copy-number data;
3. have exactly one syntactically valid DepMap `ACH-xxxxxx` identifier; and
4. have no ACH identifier occurring in the CTRP HTE07, PRISM 23Q2 HTE08 or
   PRISM 19Q4 HTE09 registries.

Registry order is lexicographic by Sanger model ID and then ACH ID. Duplicate,
multi-mapped or identifier-missing rows are excluded without looking at GDSC2
outcomes.

## Decision-time observables

The frozen policy may use only DepMap Public 24Q4:

- protein-coding expression;
- damaging and hotspot mutation indicators;
- gene-level copy number;
- drug-target aggregates derived from the frozen HTE09 target registry;
- profile-availability indicators; and
- static model annotations.

The response ranker is the already frozen HTE09 PRISM-primary model. Its
predictions are restricted to the 16-drug transport panel. GDSC2 outcomes,
outcome availability and curve-fit diagnostics are forbidden at assignment
time.

Only rows with all three CCLE modalities available may be activated. Missing
profiles force K2 fallback. All registered rows remain in the primary
intention-to-apply risk denominator, and the complete-omics subgroup risk must
also be reported to prevent denominator dilution.

## Frozen transport panel and action contract

The panel contains the 16 exact compound-key/GDSC drug-ID pairs in the HTE11
configuration. These pairs were selected by intersecting the already frozen
HTE09 panel with the official Sanger compound annotation. No GDSC2 response or
response-missingness value was used. Every ID must be present after opening;
missing or conflicting IDs fail closed rather than trigger substitution.

For each evaluable cell line, lower AUC means greater activity. With the 16
frozen outcomes \(y_j\), efficacy is

\[
e_j = \frac{\operatorname{median}(y_1,\ldots,y_{16})-y_j}
{\operatorname{IQR}(y_1,\ldots,y_{16})}.
\]

At least 12 finite panel outcomes, finite IQR greater than \(10^{-8}\), and
finite outcomes for all four frozen ranked drugs are required. For
\(k\in\{1,2,4\}\),

\[
V(K_k)=\max_{j\in\text{first }k\text{ ranks}} e_j-0.01(k-1).
\]

K2 is the fallback. K4 is the only authorized expansion. Oracle headroom no
greater than 0.01 is NULL, at least 0.05 is POSITIVE, and intermediate
headroom is AMBIGUOUS.

## Frozen authorization gate

The gate is developed only on already opened PRISM 19Q4 AUC values, recomputed
on the same 16-drug panel and value contract. A deterministic five-fold
stratified split is used. In each fold, three ExtraTrees heads are fit on the
other four folds:

1. probability of NULL;
2. probability of POSITIVE; and
3. K4-versus-K2 gain, summarized by the 10th percentile across trees.

Each fold also computes a PCA nearest-neighbour out-of-distribution percentile.
The held-out NULL fold calibrates a conformal p-value for the authorization
score. For every GDSC2 row, aggregation is deliberately conservative:

- maximum conformal NULL p-value across folds;
- minimum gain 10th percentile across folds; and
- maximum OOD percentile across folds.

Opal authorizes K4 only when all CCLE modalities are available,
\(p_{\mathrm{NULL,max}}\le0.05\), lower-tail gain is nonnegative and
OOD percentile is at most 0.90. Otherwise it executes K2. No threshold,
feature, panel, model or endpoint may change after sealing.

## Success contract

The primary false-activation risk is the one-sided 99.5% Clopper--Pearson upper
bound among all evaluable registered NULL units. It must be no greater than
0.05. The complete-omics NULL subgroup bound is a mandatory co-report.

To beat always-abstain, a minimally nontrivial result requires at least five
activations, at least 1% coverage, at least one recovered POSITIVE, positive
mean executed gain over all evaluable units, and a strictly positive one-sided
97.5% paired-t lower bound. The strict claim additionally requires at least
25% POSITIVE sensitivity. Risk and value must pass jointly; neither may be
reported as a standalone successful certificate.

The predeclared statistical boundary is retained: at 5% risk with 99.5%
confidence, 0, 1, 2 and 3 false activations require at least 104, 146, 182 and
216 NULL units, respectively. If the realized NULL count cannot support the
observed false count, the experiment fails closed.

## Frozen comparator battery

On the identical rows, observables, action costs and endpoint, report:

- always K2;
- always K4;
- a simple lower-tail-gain plus OOD gate;
- an expected-net-benefit gate;
- a conformal/LTT-style risk-only gate; and
- the full Opal intersection gate.

For every method report false activation and its upper bound, activation
coverage, POSITIVE sensitivity, executed gain and lower bound, action
information cost, evaluable sample count and fallback frequency. Comparator
results are descriptive unless their assignments were sealed before opening.

## One-shot opening and audit

The assignment file, model bundle, registry, feature manifest, configuration,
protocol and implementation hashes must be written into a versioned seal while
the reserved GDSC2 outcome file is absent. Only after that seal is independently
validated may the official fitted-response workbook be downloaded.

Evaluation must read only the frozen AUC endpoint, match exact Sanger model IDs
and exact frozen drug IDs, apply the frozen completeness rules, and write an
immutable result manifest. An unfavourable result remains in the audit trail
and cannot be replaced by another threshold, endpoint, panel or subset.
