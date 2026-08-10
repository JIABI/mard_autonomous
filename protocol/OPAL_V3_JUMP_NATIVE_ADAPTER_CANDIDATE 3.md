# OPAL v3 JUMP-native adapter candidate

## Status

`BROKER_PACKET_AND_VALIDATOR_READY__NO_TARGET_SELECTED__NO_STAGE_A_GO__NO_IMAGE_OR_PROFILE_ACCESS`.

This document freezes a direction for metadata-only feasibility work.  It is
not a Stage A manifest, not a target registration and not permission to
download or inspect `cpg0016` images, CellProfiler profiles, morphology
features, replicate correlations or retrieval outcomes.

## Scientific question

Can a decision-time molecular and plate-metadata policy authorize acquisition
of two additional Cell Painting channels only for compounds where the added
microscopy information is likely to produce risk-controlled, strictly
positive replicate-retrieval value after native acquisition and computation
cost?

This is an adaptive microscopy information-acquisition question.  It is not a
drug efficacy, treatment-selection or therapeutic-opportunity question.

## Independent unit

One canonical chemical perturbation, deduplicated by canonical InChIKey, is
one inferential unit.  All wells, sites, batches and technical replicates of a
compound remain inside that unit.  Scaffold families are the split groups, so
near-identical structures cannot cross tuning, certification and final
partitions.

Before target selection, an independent broker must demonstrate at least
3,000 units that have:

- decision-time structure and design metadata;
- no overlap with opened development compounds;
- the registered planned cross-site replicate pattern;
- every registered imaging channel planned;
- a unique scaffold-cluster assignment.

Observed image quality, cell count, profile availability, phenotypic activity
and replicate correlation are forbidden at this stage.

## Capacity actions

The fallback is

\[
K_2=\{\mathrm{DNA},\mathrm{RNA}\}.
\]

A single nested K4 bundle must be selected and frozen using only an opened,
non-target development resource:

\[
K_4=K_2\cup\{c_a,c_b\},\qquad
\{c_a,c_b\}\subset\{\mathrm{ER},\mathrm{AGP},\mathrm{Mito}\}.
\]

The three possible K4 bundles are a development candidate class, not three
post-target alternatives.  One bundle is frozen before any target phenotype
is accessed.  K5 may be retained as a descriptive development ceiling but is
not a confirmatory action.

Arbitrary two- and four-channel subsets are not permitted with standard
CellProfiler processing because segmentation depends on DNA and RNA.  A
segmentation-free channel-masking encoder would be a new adapter version.

## Outcome and utility

For bundle \(b\), the bounded unit utility is

\[
Y_i(b)=\operatorname{AP}
\left(
\text{hash-fixed query replicates of }i,\ 
\text{hash-fixed reference replicates of }i,\ 
\mathcal G_{\mathrm{dev}}
\right)\in[0,1],
\]

where \(\mathcal G_{\mathrm{dev}}\) is a frozen, source-balanced negative
gallery containing no target unit.

The preprocessing, encoder, feature aggregation, distance, tie-breaking,
query/reference allocation and gallery are frozen before target outcomes.
Nothing is refitted on target certification or final units.  Global target-set
mAP, target-fitted Harmony and any normalization using final profiles are
forbidden because they couple units or leak the final distribution.

Let \(c_{\mathrm{native}}\) be the measured per-unit incremental cost of the
two added exposures, files and processing on the same \([0,1]\) utility scale.
Then

\[
\Gamma_i=Y_i(K_4)-Y_i(K_2)-c_{\mathrm{native}}.
\]

For a frozen non-negative cost \(c_{\mathrm{native}}\), the exact range is
\([-1-c_{\mathrm{native}},\,1-c_{\mathrm{native}}]\).  If cost is known only
to satisfy \(0\leq c_{\mathrm{native}}\leq c_{\max}\) when the adapter is
frozen, the preregistered conservative range must be at least
\([-1-c_{\max},\,1]\).  The clipping rule, cost and final bounded interval
must all be frozen before the general v3 value certificate can be imported.
In particular, the pharmacogenomic placeholder cost 0.02 is invalid for this
adapter.

Measured units are classified by the target-specific frozen net-gain rule:

- NULL: \(\Gamma_i\leq0\);
- POSITIVE: \(\Gamma_i\geq\delta_+>0\);
- AMBIGUOUS: \(0<\Gamma_i<\delta_+\).

The positive margin \(\delta_+\) must exceed numerical image-processing noise
and be selected on development only.

## Decision-time observables

Permitted candidate features are:

- canonical molecular structure descriptors computed from the pre-existing
  SMILES/InChI representation;
- compound source and library metadata known before imaging;
- planned plate, centre and acquisition metadata;
- development-frozen missingness flags for those fields.

Target morphology, cell count, image QC, well/profile survival, replicate
correlation, target retrieval score and any phenotype-derived annotation are
forbidden.

## Four-stage application

### Stage A

The broker releases compound IDs, scaffold clusters, permitted observables,
the pre-imaging plate/channel/replicate manifest and overlap flags.  Outcomes
and image-derived availability are physically absent.  Stage A applies the
3,000-unit independent-cluster and planned-channel requirements.

### Stage B

Only target tuning and certification image outcomes are released.  One
pointwise NULL-risk/ENB/OOD rule is selected on tuning and tested once on
certification.  Failed image processing remains an intention-to-authorize
failure; it is never silently removed.

### Stage C

Final assignments identify K2 fallback or the single frozen K4 bundle.  At
least 20 units and 2% of the final frame must receive K4 before any final image
outcome is released.

### Stage D

The broker releases one canonical status row per assignment.  The all-unit
executed-gain empirical-Bernstein lower bound, exact NULL-risk,
active-set NULL-or-unevaluable-fraction and sensitivity bounds and the
missingness contract are evaluated once.

## GO requirements before executable target config

All items must be resolved:

1. independent broker and access-control owner;
2. unopened author attestation;
3. canonical compound/scaffold registry with at least 3,000 eligible units;
4. pre-imaging planned-assay source;
5. one development-frozen K4 bundle;
6. development-only encoder, gallery and outcome program;
7. native incremental cost and positive margin;
8. source-overlap exclusion;
9. target-specific power assumptions and sensitivity analysis;
10. public timestamp before target image/profile access.

The metadata-only implementation now includes:

- a JUMP-specific Stage-A-only configuration with two actions, \(K_2\) and one
  frozen \(K_4\);
- separate `cluster_id` and `split_group_id` fields, so the canonical compound
  is the inference unit while scaffold families remain partition-pure;
- a broker packet that binds the pre-imaging source manifest, access records,
  native cost, preprocessing, external gallery and failure taxonomy;
- automatic rejection of image/profile-derived columns, unresolved cost,
  target-fitted normalization, insufficient cross-site replicate plans and
  hash mismatches.

A template-only dry run correctly returns `STAGE_A_NO_GO` and creates no
Stage-A seal.  Until an independent broker replaces the templates with an
attested release, the correct decision is
`NO_BROKER_STAGE_A_GO__NO_OUTCOME_ACCESS_AUTHORIZED`.
