# OPAL target-calibrated authorization protocol v3

## Status and evidence boundary

This document defines a new study chain.  It is not an amendment that can
restore confirmatory status to HTE10 or HTE11.

The current implementation status is
`IMPLEMENTATION_CANDIDATE_NO_TARGET_SELECTED_NOT_A_CONFIRMATORY_LOCK`.
The numerical contract may be changed only while using already opened
development data and before a target is selected.  A target-specific version
must be externally timestamped before any target outcome is released.

CTRP, PRISM and GDSC2 have been opened.  They may be used for development,
power analysis and negative controls, but none may serve as the v3 final
target.  In particular, the GDSC2 16-drug lock terminated after outcome-file
access at a panel-compatibility check, and its 15-drug analysis is a
post-outcome diagnostic.

The v3 claim, if every stage succeeds, is target-calibrated authorization
within one prospectively partitioned target sampling frame.  It is not
zero-shot transport, robustness to arbitrary future shift, clinical utility
or online physical-facility deployment.

## Registered objects

For unit \(i\), let \(X_i\) contain only decision-time observables.  Let
\(H_i\in\{\mathrm{NULL},\mathrm{POSITIVE},\mathrm{AMBIGUOUS}\}\) be an
evaluation-only outcome stratum, and let

\[
\Gamma_i=U_i(K_4)-U_i(K_2)
\]

be incremental value after the frozen incremental information cost.  The
authorization gate \(A(X_i)\in\{0,1\}\) executes \(K_4\) when active and
falls back to \(K_2\) otherwise.  The executed all-unit value is

\[
G_i=A(X_i)\Gamma_i.
\]

The strata are not broker discretion: measured units are deterministically
classified as NULL when \(\Gamma_i\leq0\), POSITIVE when
\(\Gamma_i\geq0.005\), and AMBIGUOUS otherwise.  The evaluator recomputes
this mapping and rejects an inconsistent label.

The primary target population contains units that pass the outcome-independent
unit registry, source-overlap and complete decision-time-feature criteria.
Feature-incomplete registry units are separately counted as out-of-support
fallbacks; they cannot be used to dilute the primary supported-population
risk denominator.

The gate is pointwise:

\[
A(x)=
1\left\{
\widehat p_{\mathrm{NULL}}(x)\leq\tau_R,\quad
\widehat{\mathrm{ENB}}(x)\geq\tau_V,\quad
\widehat d_{\mathrm{OOD}}(x)\leq\tau_S
\right\}.
\]

There is no exact top-\(B\) activation budget.  Activation count is an output
of absolute evidence thresholds.

## Why target calibration is required

Source outcomes and unlabelled target covariates do not identify the sign of
target executed value under unrestricted conditional outcome shift.  Two
target laws can produce identical pre-outcome observables and assignments
while assigning opposite outcomes to the activated region.  A uniformly
valid non-trivial source-only certificate is therefore unavailable without
target labels or explicit transport assumptions.

V3 uses target-labelled calibration.  This replaces unrestricted transport by
auditable assumptions:

1. the target tuning, certification and final units arise from the same
   declared target sampling frame;
2. the split is fixed before outcomes are released;
3. the pointwise rule is fixed before certification outcomes are used;
4. the final partition is untouched until the final assignment seal passes;
5. the bounded endpoint, cost and missingness rules are identical across
   target partitions.

These assumptions do not protect against drift after the locked target
sampling frame.

## Stage A: schema eligibility and outcome-blind target split

### Candidate registry

Before checking candidates, a target-specific preregistration must contain:

- the complete candidate-dataset registry and fixed priority order;
- a deterministic rule selecting the first eligible candidate;
- the dataset and release identifiers;
- the outcome-independent assay-design source;
- unit, cluster, action and chemical-ID namespaces;
- the deterministic panel-intersection algorithm;
- duplicate, source-overlap and feature-completeness rules;
- target split salt and allocation;
- the bounded value endpoint and cost;
- the intended broker and access-control procedure.

Every rejected candidate remains in a public exclusion ledger.  Candidates
cannot be reordered or skipped using response availability, fitted rows,
outcome prevalence or apparent opportunity.

### Broker manifest

The independent broker supplies only:

- `units.csv`;
- `actions.csv`;
- `planned_assays.csv`;
- hashes of the underlying planned-assay or plate manifest;
- an attestation that response columns are physically absent and outcome
  storage is inaccessible to Stage A.

The planned-assay source must precede response fitting.  A fitted-response
workbook with AUC removed is not an outcome-independent design manifest,
because row presence can depend on curve-fit success.

Stage A rejects:

- AUC, IC50, viability, response or outcome fields;
- curve-fit, finite-response or assay-success fields;
- truth, headroom or gain fields;
- duplicate unit/action identifiers;
- one-to-many action mappings;
- selected panel actions not planned for every eligible unit;
- any target previously used in opened development;
- any broker manifest lacking physical outcome separation.

The panel is chosen deterministically by frozen candidate priority among
dataset-planned, eligible actions.  No response property enters panel
selection.

### Target split

The broker-visible registry is split group-wise by the frozen salted hash into:

- `TARGET_TUNING`;
- `TARGET_CERTIFICATION`;
- `FINAL_LOCK`.

Cluster members cannot cross partitions.  No outcome-derived stratification
is allowed.  The present iid certificate additionally requires one retained
unit per inference cluster; repeated wells, doses, sites or technical
replicates cannot inflate the denominator.  Stage A knows the number of
eligible, feature-complete independent clusters but does not know the number
of NULL or POSITIVE units.

Under the current development-only assurance scenario, each certification or
final partition requires at least 1,253 independent feature-complete units.
This powers a 0.0075 design LCB target, leaving a prespecified cushion above
the confirmatory 0.005 value margin.  The nominal
\(1{,}253/0.45\approx2{,}785\) registry leaves no hash-split margin.  A
binomial-marginal union-bound calculation requires 2,900 registry units for
at least 95% planning assurance that both 45% partitions meet 1,253 and the
10% tuning partition meets 150; the implementation candidate rounds this to
3,000.  These numbers depend on assumed target prevalence, component error
rates, all-unit executed-value mean/variance and missingness.  Tuning-rule
selection success is not included.  The calculation must be replaced by a
target-specific outcome-blind power plan before public preregistration and is
not a universal minimum.

Stage-A GO authorizes only target calibration.  It never authorizes final
evaluation.

## Stage B: target tuning and independent joint certification

Only tuning and certification outcomes are released.  Final scores and
outcomes are not accepted by the calibration program.

### Score construction

Model architecture, feature allowlist, preprocessing, candidate threshold
grid and tie-breaking are frozen before target tuning outcomes are used.
The score model contains:

1. a NULL-risk head;
2. a strictly-positive-gain probability head;
3. a conditional gain-magnitude head;
4. an expected-net-benefit score containing incremental cost;
5. an OOD/support score.

The two-part expected net benefit is

\[
\widehat{\mathrm{ENB}}(x)=
\widehat P(\Gamma>\delta_+\mid x)
\widehat E(\Gamma\mid\Gamma>\delta_+,x)
+
\widehat P(\Gamma\leq\delta_+\mid x)
\widehat E(\Gamma\mid\Gamma\leq\delta_+,x).
\]

The displayed products are terms in a sum; the implementation may estimate
the two conditional contributions directly.  No q10-to-q25 substitution is
used to force activation.

### Tuning

`TARGET_TUNING` selects exactly one candidate rule from the frozen grid.
Selection uses the prespecified order:

1. worst-case intention-to-authorize mean executed gain;
2. positive sensitivity;
3. coverage;
4. active-set NULL-or-unevaluable fraction;
5. stable rule ID.

This is selection evidence, not a certificate.

### Certification

The selected rule is applied once to `TARGET_CERTIFICATION`.  It is not
refitted and no second threshold is attempted if it fails.

The implementation-candidate joint contract is:

- one-sided 99.5% Clopper--Pearson FPR upper bound at most 0.05;
- one-sided 99% Clopper--Pearson upper bound at most 0.25 for the active-set
  NULL-or-unevaluable fraction;
- one-sided 99% exact positive-sensitivity lower bound at least 0.25;
- bounded one-sided 97.5% executed-value lower bound at least 0.005;
- at least 20 activations;
- activation coverage at least 0.02;
- missing/unevaluable fraction at most 0.05.

The component alpha allocation is

\[
0.005+0.01+0.01+0.025=0.05.
\]

Because one rule is fixed before certification, FPR, the active-set
NULL-or-unevaluable fraction, sensitivity and value may be evaluated on the
same independent certification set.  A union bound controls the joint
false-authorization probability; the endpoints need not be mutually
independent.  AMBIGUOUS measured units are reported separately and are not
silently relabelled as POSITIVE.

The value endpoint must be frozen in a bounded interval.  The current
implementation candidate uses \([-0.02,1]\), which requires a target adapter
based on a naturally bounded response utility.  The HTE11 median/IQR value
cannot be imported unchanged because it is not uniformly bounded when IQR is
near zero.

The implementation constructs one all-unit vector with registered net gain
for measured active units, the registered lower gain bound for unevaluable
active units and zero for every fallback.  A bounded empirical-Bernstein
lower bound is applied directly to its mean; a Hoeffding lower bound is
reported as a conservative cross-check.  This makes the endpoint exactly mean
executed value rather than an active-subset bound multiplied by observed
coverage.  Its repeated-sampling interpretation requires independent units
from the declared target frame; for a completely observed fixed archive the
observed mean is an archive property, not an unknown-archive confidence
interval.

### Final-size feasibility

NULL prevalence remains unknown at Stage A.  Stage B obtains a conservative
lower bound on target NULL prevalence from certification and checks the exact
binomial probability that the already frozen final partition contains the
NULL count required for the registered false-activation allowance.  A
97.5% prevalence lower bound followed by 97.5% conditional count assurance
gives a combined assurance lower bound of 95% by the union bound.

At FPR 0.05 and alpha 0.005, the exact NULL requirements are:

| false activations | required NULL units |
|---:|---:|
| 0 | 104 |
| 1 | 146 |
| 2 | 182 |
| 3 | 216 |
| 4 | 248 |
| 5 | 279 |
| 6 | 309 |

These are conditional boundaries, not universal target sample sizes.  The
current development scenario plans for at most six false activations.  If the
frozen final partition is underpowered under the target-calibration prevalence
lower bound, Stage B is NO-GO.

Stage-B failure leaves the final partition unopened.

## Stage C: final pre-outcome assignment and non-triviality lock

An independently attested final score manifest binds:

- the final decision-time score table;
- the model bundle;
- the observable snapshot;
- the Stage-A/B seals;
- the complete implementation dependency closure.

The Stage-C program structurally accepts only the registered score columns.
It rejects truth, gain and every final outcome field.  It recomputes the
frozen rule and generates final assignments for OPAL and every applicable
comparator.

Before outcome release, OPAL must have:

- at least 20 active units;
- activation coverage at least 0.02;
- all active units within the registered support contract.

This proves that the locked final policy is not always-abstain without using
final labels.  It does not prove positive sensitivity.

If the pre-outcome non-triviality check fails, final outcomes remain unopened.

## Stage D: one-shot final evaluation

The broker releases one canonical row for every sealed final assignment.
Each row has one status:

- `MEASURED`;
- `DESIGN_NOT_ASSAYED`;
- `TECHNICAL_FAILURE`;
- `CURVE_FIT_FAILURE`;
- `ID_UNRESOLVED`.

Rows cannot disappear.  The outcome release manifest binds the Stage-C
assignment seal, and the evaluator refuses any changed implementation or
dependency hash.

For both target calibration and final evaluation, `MEASURED` rows must carry
finite gain and its deterministically implied truth stratum.  Non-measured
rows must carry neither truth nor gain.

### Intention-to-authorize missingness

For an activated measured unit, primary gain is the registered net gain.
For an activated unit whose truth or gain is unavailable:

- it counts as a false-or-unevaluable activation for risk and the active-set
  NULL-or-unevaluable fraction;
- its gain is the registered lower bound;
- it cannot count as a recovered POSITIVE.

For sensitivity, outcome-unevaluable inactive units are treated as potential
POSITIVEs.  Fallback units have executed gain zero.  Complete-case results are
secondary and cannot replace the intention-to-authorize result.

### Primary final endpoints

The joint final claim requires all Stage-B contract components to pass again:

- FPR UCB;
- active-set NULL-or-unevaluable-fraction UCB;
- positive-sensitivity LCB;
- executed-value LCB above the meaningful margin;
- activation count and coverage;
- missingness contract.

Failure of one component means the joint authorization claim is unsupported.
No threshold, panel, endpoint, subset or missingness rule may change.  Any
change creates a new protocol version and the opened final partition cannot be
reused as confirmatory evidence.

## Comparator contract

Every applicable method uses identical:

- target partitions;
- decision-time observables;
- target-label budget;
- K2/K4 actions;
- costs and bounded endpoint;
- missingness rules;
- final outcomes.

The always-K2, forced-activation, simple uncertainty and expected-net-benefit
baselines are structurally applicable.  A risk-only matched-threshold rule is
reported explicitly as an ablation, not as a full LTT or CRC implementation.

HCPI, SPIBB and CSPI-MT are included only if the target supplies the required
behaviour policy, propensity and support objects or a preregistered valid
one-step reduction.  EVSI is included only when the target contains a genuine
optional information-purchase action and a frozen posterior decision model.
Inapplicable methods remain in the table with their structural reason; they
are not approximated and relabelled.

All applicable policies report:

- FPR and exact UCB;
- active-set NULL-or-unevaluable fraction and its upper bound;
- false-or-unevaluable activations;
- coverage and fallback;
- positive sensitivity;
- intention-to-authorize executed value and LCB;
- active-unit value;
- information cost;
- missingness and OOD frequency;
- target labels consumed.

## Permitted claim language

If all stages pass:

> On untouched units from a prospectively partitioned target archive, the
> target-calibrated, observable-only OPAL-v3 policy met the prespecified joint
> authorization contract for false activation, active-set error,
> non-trivial coverage, positive sensitivity and intention-to-authorize
> executed value.  The result applies to the locked target sampling frame
> under the stated exchangeability, bounded-endpoint and missingness
> assumptions; it does not establish zero-shot transport or robustness to
> arbitrary future shift.

If Stage A fails:

> The target was rejected at the outcome-independent schema-compatibility
> gate and yielded no policy evaluation.

If Stage B fails:

> The target-domain calibration certificate did not authorize progression;
> the final partition remained unopened.

If Stage D fails:

> The prespecified joint authorization claim was not supported; no threshold,
> panel, endpoint or missingness rule was revised after release.
