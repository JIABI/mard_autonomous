# OPAL cpg0012 procedurally self-blinded protocol v1

## Evidence status

This is an author-controlled, procedurally self-blinded archive study. It is
not independently brokered confirmation and must not be described as a
prospective physical experiment. Its purpose is to test whether a frozen
target-calibrated authorization procedure reproduces on a final partition
that was not used for target tuning, certification, threshold selection or
endpoint design.

The public cpg0012 archive was selected using publication-level design facts:
30,616 compounds were planned in quadruplicate in 406 384-well plates. Before
the Stage-A audit, no cpg0012 image, profile, morphology-derived quality
metric, retrieval score or phenotypic outcome was downloaded or inspected in
this project. Public documentation and S3 object names/sizes are not outcomes.

## Stage A: design-only audit

Permitted inputs are:

- the original publication and public archive documentation;
- S3 object keys, sizes, timestamps and ETags;
- barcode-to-platemap records;
- published plate maps and chemical annotations;
- compound structures and identifiers.

Forbidden inputs are images, per-cell or per-well profiles, derived
embeddings, morphology-derived QC, profile availability, replicate
correlations, retrieval results and any computed gain or truth label.

The audit must reconstruct the planned compound--well denominator without
using profile survival. All planned replicates remain in the
intention-to-authorize frame. Missing outcome objects later count under the
frozen failure rule and never justify removing a unit.

Stage A is GO only if:

1. at least 3,000 unique non-control compound identifiers have four planned
   wells before any profile-derived exclusion;
2. the barcode and platemap records deterministically identify those wells;
3. target units can be split by compound without a well or replicate crossing
   partitions;
4. a minimum-data profile extraction can be specified without opening any
   profile value during protocol construction;
5. overlap exclusions use chemical identifiers or structures only.

## Unit and adaptive-replicate action

The inferential unit is one canonical compound. All wells and archived
replicates of that compound form one cluster.

Four planned replicates receive deterministic roles by a frozen SHA-256 order:

- one initial, decision-time observable replicate;
- two additional replicates acquired only when authorized;
- one evaluation-only held-out verifier.

The gate observes the initial profile, compound structure and pre-imaging
plate metadata. It never observes either additional profile or the held-out
verifier before authorization.

The baseline estimate is the initial replicate profile. The authorized
estimate is the mean of the initial and two additional profiles. Utility is
the half-scaled cosine similarity between the estimate and the held-out
verifier:

\[
U_i(a)=\frac{1+\cos\{\widehat z_i(a),z_{i,\mathrm{verify}}\}}{2}\in[0,1].
\]

The target-tuning partition alone fits feature selection and normalization.
Those transformations are frozen before certification. Certification and
final profiles cannot be used to refit normalization, select features or
repair batches.

The incremental net gain is

\[
\Gamma_i =
U_i(\mathrm{ADD\_TWO})-U_i(\mathrm{FALLBACK})-c,
\]

where the candidate primary normalized cost is \(c=0.02\). The native
information bill is also reported in wells, fields, channels and archived
bytes. A cost curve over the predeclared grid is secondary; the primary cost
cannot change after any profile is opened.

## Outcome separation

The unit partition is created from design metadata only:

- 10% `TARGET_TUNING`;
- 45% `TARGET_CERTIFICATION`;
- 45% `FINAL_LOCK`.

Only tuning profiles are exposed during model development. The chosen
features, model family, score construction and threshold grid are then
frozen. Certification profiles are opened once to select one rule and test
the joint Stage-B contract. If Stage B fails, final profiles remain unopened.

Before final outcome access, the frozen gate must assign at least 20 final
units and at least 2% final coverage. Final base-observable profiles may be
used to compute assignments; additional and verifier profiles remain
inaccessible. A one-shot final evaluator then reveals only the registered
rows needed to compute the frozen endpoints.

Because the authors control this separation, file permissions, hashes and
write-once manifests provide procedural evidence rather than independent
blinding.

## Joint certification contract

Certification and final evaluation each require:

- one-sided 99.5% Clopper--Pearson false-activation UCB at most 0.05;
- one-sided 99% active-set NULL-or-unevaluable UCB at most 0.25;
- one-sided 99% positive-sensitivity LCB at least 0.25;
- one-sided 97.5% bounded executed-value LCB at least 0.005;
- at least 20 activations and 2% coverage;
- no more than 5% missing or unevaluable units.

NULL means \(\Gamma_i\leq0\), POSITIVE means
\(\Gamma_i\geq0.005\), and intermediate measured units are AMBIGUOUS.
Every fallback has executed gain zero. An activated unit with a missing
additional or verifier profile is false-or-unevaluable and receives the
frozen lower gain bound.

## Comparator battery

All applicable methods receive identical decision-time observables, target
label budget, action, cost and outcome rows:

- always fallback;
- forced acquisition;
- simple uncertainty gate;
- expected-net-benefit rule;
- risk-only calibrated gate;
- a scalar LTT/CRC-style risk-calibrated gate;
- OPAL full multi-head pipeline.

HCPI, SPIBB and CSPI-MT are structurally inapplicable because the archive does
not contain a logged behaviour policy and action propensities. Conservative
bandit and Bayesian-optimization policies are inapplicable because this is a
fixed one-shot archive, not an online sequential interaction. These
inapplicability decisions are frozen before profile access.

## Permitted claims

If all stages pass, the study supports a procedurally self-blinded
within-archive replication of target-calibrated authorization under the
declared adaptive-replicate action and bounded endpoint. It does not establish
independent confirmation, drug efficacy, clinical utility or prospective
laboratory deployment.

If Stage A, B or final evaluation fails, that failure is reported without
changing the endpoint, cost, split, threshold or missingness rule.
