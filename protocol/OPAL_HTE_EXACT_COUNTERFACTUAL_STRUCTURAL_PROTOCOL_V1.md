# OPAL HTE exact-counterfactual evidence layer — structural protocol V1

**Status: DRAFT STRUCTURAL CONTRACT — DATASET-SPECIFIC DESIGN NOT FROZEN; NO HTE OUTCOME EVALUATION AUTHORIZED**

## 1. Evidence role and claim boundary

This layer is intended to evaluate whether an outcome-free OPAL decision rule can
activate, fall back and improve over a fixed capacity on an archive of physically
measured high-throughput chemistry. Its strongest permitted label is
**offline exact-counterfactual policy evaluation on measured HTE outcomes**. It is
not a prospective online deployment, a facility-economics validation, or evidence
that archive order and carryover are ignorable unless a dataset-specific audit
establishes those conditions.

The frozen D2, D6 and Study 4P outputs are historical evidence and are not inputs
to HTE model or threshold selection. This implementation creates new paths only.

## 2. Scientific unit and measured capacity actions

A dataset-specific adapter must define one experimental family and one decision
unit without inspecting locked-evaluation yields. The raw archive must contain
measured outcomes for every registered condition in every retained unit.

The capacity actions are **nested, frozen experimental bundles**, not arbitrary
relabellings of individual chemistry conditions. For example, \(K_0\), \(K_1\)
and \(K_2\) may authorize nested sets of 1, 2 and 4 documented condition bundles.
For unit \(i\), the measured potential value of action \(K\) is the best measured
yield among the conditions in the frozen bundle, minus its registered assay and
information cost. Every constituent measurement must exist in the archive.

Before any outcome access, the dataset-specific protocol must freeze the bundle
sizes and deterministic DEVELOPMENT-only bundle-selection algorithm. The
concrete condition membership can then be selected using DEVELOPMENT families
and must be hash-frozen before any LOCKED_EVALUATION yield is used. The protocol
must also freeze:

1. the unit and family keys;
2. the physical condition columns and yield column;
3. the nested action-bundle sizes and selection algorithm, followed by the
   DEVELOPMENT-selected concrete registry;
4. the deterministic within-bundle utility aggregation;
5. technical-replicate aggregation;
6. action and information costs in a common unit;
7. the development, calibration and locked-evaluation family split.

Changing bundle membership after viewing a CALIBRATION or LOCKED_EVALUATION
yield is prohibited. Mutating either partition must leave the selected registry
byte-identical.

## 3. Deployment-isomorphic information

`decision_observables.csv` contains one long-format row per
unit–feature pair. Only `PRE_EXPERIMENT_DESCRIPTOR` and a separately costed
`PILOT_MEASUREMENT` may have `available_before_decision=true`. Locked outcomes,
archive-oracle labels, and statistics computed from the full action table are
evaluation-only.

The policy is fitted on DEVELOPMENT families. One fixed action is selected on
DEVELOPMENT outcomes and recomputed inside that partition. Action-specific ridge
value models use the same frozen descriptor matrix. CALIBRATION families select
one threshold from a frozen grid; each threshold is applied to the same predicted
gain score. The threshold must satisfy the registered exact upper confidence
bound for false activation in the NULL stratum. If none qualifies, the policy
always falls back.

For LOCKED_EVALUATION units, `policy_assignment.csv` is written and hash-sealed
before any join with `unit_action_outcomes.csv`. The evaluator then performs an
exact keyed lookup of the physically measured selected, fixed and oracle bundle
values.

## 4. Opportunity strata and estimands

The full measured action table defines evaluation-only oracle headroom
\[
G_i=\max_K V_i(K)-V_i(K_0).
\]
Thresholds \(g_0<g_1\) must be fixed by an independent power/design calculation.
Units with \(G_i\le g_0\) are NULL, those with \(G_i\ge g_1\) are POSITIVE, and
the intermediate band is AMBIGUOUS and descriptive only.

The reports contain:

- false activation and an exact binomial upper confidence bound in NULL;
- active selection and fallback rates;
- measured executed value relative to the fixed action;
- oracle headroom;
- recovered fraction only when the mean positive denominator is strictly
  positive.

The numerator and denominator use the same measured utility and cost contract.

## 5. Identification conditions

Propensity scores are not required only if all of the following pass:

- every retained unit has a physical measurement for every registered action
  bundle and every constituent condition;
- action support is complete within every evaluation stratum;
- the parallel-plate or registered blocking design supports static potential
  outcomes;
- interference is absent by physical isolation or controlled by registered
  blocking;
- technical replicates are aggregated by a pre-outcome rule.

Failure of any item stops the study at compatibility audit. A large number of
rows does not substitute for positivity.

## 6. Prospective governance sequence

1. Pin and hash a public source snapshot and its licence.
2. Inspect metadata/schema only and draft the unit/action mapping.
3. Freeze the dataset-specific mapping, family split, score, threshold grid,
   costs, strata and power report.
4. Canonicalize the raw source and run the compatibility audit.
5. If and only if it passes, create the design-freeze record.
6. Run the locked evaluation once, validate by independent recomputation and
   seal the result irrespective of outcome.

The present code is ready for steps 1–4 and for non-evidentiary synthetic smoke.
It does not authorize step 5 or 6 for either candidate source.
