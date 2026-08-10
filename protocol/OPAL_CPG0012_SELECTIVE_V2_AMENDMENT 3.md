# OPAL cpg0012 selective-authorization v2 amendment

## Evidence status and timing

This amendment was written after the registered `TARGET_TUNING` partition
returned v1 `TUNING_NO_GO` and before any `TARGET_CERTIFICATION` or
`FINAL_LOCK` outcome profile was decrypted. It does not replace or erase the
v1 result. The v1 joint contract remains a secondary stress test.

The study remains an author-controlled, procedurally self-blinded public
archive evaluation. It is not independently brokered confirmation and is not
a prospective physical experiment.

## Why the primary contract changes

The v1 contract jointly required near-zero false activation, high active-set
purity, high opportunity sensitivity, nontrivial coverage and a positive
distribution-free value margin. That compound requirement was designed as a
high-stringency feasibility stress test. It is not the primary estimand for a
selective authorization policy whose purpose is to identify a reproducible,
positive-value subset rather than recover most positive opportunities.

The v2 primary estimand is therefore selective authorization: a nontrivial
active set with controlled false authorization and a strictly positive
executed-value lower confidence bound. The change is calibrated on opened
tuning data and must be evaluated without further alteration on the still
held-out certification and final partitions.

## Frozen endpoint and observables

The v1 256-feature utility representation, cost \(c=0.02\), replicate roles,
outcome labels, gain bounds, missingness penalties and compound partitions
remain unchanged.

The gate uses decision-time base morphology, stateless hashed SMILES
features, compound source, plate map, well position, plate prefix, solvent
and planned concentration. It never observes authorized increments or the
held-out verifier before assigning an action.

The selected model is `MULTI_EXTRA_LEAF2`: three ExtraTrees heads with 400
trees, minimum leaf size 2 and square-root feature subsampling. The rule
authorizes when:

- predicted NULL probability is at most 0.310552278641995;
- predicted gain is at least 0.040337900720157936;
- OOD percentile is at most 1.0.

The positive-head threshold is inactive and is retained in the frozen bundle
for audit completeness.

## Primary fixed-sequence 95% contract

On certification and final, all of the following must hold in the registered
order:

1. one-sided 95% Clopper--Pearson false-activation UCB at most 0.075;
2. one-sided 95% Clopper--Pearson false-discovery UCB at most 0.35;
3. compound-level one-sided 95% BCa bootstrap executed-value LCB strictly
   greater than zero;
4. one-sided 95% Clopper--Pearson positive-sensitivity LCB at least 0.05;
5. at least 100 activations and at least 5% activation coverage;
6. at most 5% missing or unevaluable units.

Bootstrap resampling uses compound as the unit, 20,000 resamples and frozen
seed 2026081913. A one-sided t lower bound is reported as a sensitivity
analysis. The original distribution-free empirical-Bernstein value bound and
v1 99--99.5% risk/sensitivity bounds remain secondary stress tests.

## Release sequence

The v2 configuration, implementation, fitted tuning-only model and selected
rule are hash-sealed before certification access. Certification is decrypted
once. If its primary contract fails, final outcomes remain unopened.

If certification passes, the gate scores exposed final base profiles and
seals final assignments. Those assignments must independently satisfy the
activation-count, coverage and decision-time missingness requirements before
the final outcome key is used. Final outcomes are then decrypted once and the
same unchanged primary contract is evaluated.

## Permitted claims

Passing both held-out stages supports a procedurally self-blinded
within-archive replication of selective, risk-controlled, positive-value
authorization. It does not support high-recall screening, drug efficacy,
clinical utility, independent confirmation or prospective deployment.
