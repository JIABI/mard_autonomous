# OPAL-G3 Public Data Selection Protocol

Status: **DRAFT - EXTERNAL EVALUATION BLOCKED**  
Protocol date: 2026-07-20  
Selection salt: `OPAL-G3-PUBLIC-DATA-20260720-v1`  

This document must be frozen and hashed before any OPAL external-data result is computed. It is
paired with `OPAL_DATA_SOURCE_REGISTRY.csv`, `OPAL_LICENSE_AUDIT.md`, and
`THIRD_PARTY_NOTICES.md`. A source is usable only after its registry row is `PASS`. A change after
freeze requires a dated amendment that states whether any outcome was visible when the change was
made.

## 1. Evidence roles are exclusive

| Layer | Source | May support | May not support |
|---|---|---|---|
| Mechanistic simulator | Frozen OPAL generator | Full factorial mechanism-by-friction map; policy-specific confirmatory evaluation; three-tier oracle analysis | A real-facility value of the friction threshold |
| Fleet benchmark | Eligible Olympus task families | Cross-bank underwriting; task-family transfer; fleet-EVOI; emulator-uncertainty sensitivity | Real temporal drift; real execution noise; prospective physical deployment |
| Public physical dynamics | Eligible Causal Chambers time-series/intervention task | Probe-to-posterior-to-reserve-to-exercise chain; real temporal response; tracker sanity check | Unbiased evidence recycling unless logging propensities or randomized audit actions are available |
| Facility policy | Public SOLEIL, SSRL, APS, or NSLS-II document | Contract structure such as block size, scheduling, charging, cancellation, or rescheduling when the cited source states it | A conversion from facility time or money into scientific-success utility without a separately registered valuation model |

No source may substitute for another layer. Public benchmark results are not called prospective
deployment results.

## 2. Olympus eligibility and provenance rules

An Olympus benchmark enters the eligible pool only if all conditions below pass.

1. A child record exists in the source registry for that benchmark, including its original
   experimental citation and any dataset-specific terms.
2. The benchmark is experimentally derived rather than an analytical test function.
3. Either the released emulator exposes a predictive distribution whose calibration can be
   evaluated, or the released measurements permit a preregistered cross-fitted probabilistic
   emulator. The emulator-fitting split must remain disjoint from policy evaluation.
4. A registered mapping exists from benchmark variables to observable bank descriptors, probe
   actions, response, and cost. OPAL may not access emulator internals or latent source labels.
5. The benchmark belongs to a declared task family satisfying the exchangeability rules in
   Section 3. A family requires at least six candidate banks for engineering evaluation; inferential
   eligibility additionally requires the sample size in the frozen power report.
6. Data density and support are sufficient for every evaluated policy's registered episode budget.
   Policies may not query outside the released support unless the emulator explicitly permits it.
7. Emulator error, calibration, and posterior-sample sensitivity are reported separately from
   policy value.

A failure on any condition is recorded with a criterion code `O1`-`O7`. Excluded benchmarks stay
in the audit trail. No benchmark may enter or leave the evaluated pool after the first external
policy result is computed.

## 3. Exchangeability and bank construction

A fleet is defined only within a registered task family. Members of a family must have:

- the same observable feature contract;
- transferable mechanism quantities with the same interpretation and units;
- compatible action and outcome definitions; and
- a documented scientific reason why evidence from one member can improve decisions for another.

A bank is one campaign or condition domain, not automatically one dataset. Examples include a
substrate-specific campaign, a batch/noise regime, or a condition block. The bank-construction
script must be deterministic and its output manifest hashed.

Fleet-EVOI is accumulated only within a task family. Cross-family transfer is prohibited in the
primary analysis. An unsupported or unseen family must trigger `ABSTAIN`. Family-level
leave-one-family-out evaluation is mandatory, and the validator must prove that the held-out family
did not contribute labels, emulator fitting, feature scaling, expert selection, or threshold tuning.

## 4. Public physical-dynamics eligibility

The minimum core includes at least one CC BY 4.0 Causal Chambers task that satisfies all of the
following before selection:

1. ordered observations and intervention/action timestamps are available;
2. at least two registered probe choices can be constructed without using future values;
3. a tracker action and response outcome can be defined from observed physical variables;
4. train, calibration, and locked evaluation segments can be separated by experiment or time;
5. transformations preserve the raw files and are documented as derived processing; and
6. evidence recycling is labelled descriptive unless logged propensities or randomized audit
   actions establish the required support.

If no public physical dataset satisfies these requirements, the public-physical claim is removed
before protocol freeze; synthetic dynamics may not be relabelled as physical validation.

## 5. Deterministic selection within an oversized eligible pool

All eligible sources are included when computationally feasible. If the frozen power and compute
report imposes a cap, the eligible pool is stratified by task family, experiment type, input
dimension, noise level, and data density. Within each stratum, records are ordered by

`SHA256(normalized_source_id | task_family | bank_id | OPAL-G3-PUBLIC-DATA-20260720-v1)`.

The first records up to the preregistered stratum quota are selected. Quotas must be fixed in the
power report before outcome evaluation. The full eligible list, exclusions, strata, hashes, and
selected records are published.

## 6. Frozen artifacts and data hygiene

For every used source, freeze:

- public URL and citation/DOI;
- exact tag, commit, dataset version, or access date;
- SHA-256 of the downloaded artifact or cite-only snapshot;
- license text and license scope (software, data, or cite-only document);
- raw input/output columns, units, missing-data rule, and conversions;
- bank and task-family construction;
- development, emulator-fitting, calibration, and locked-evaluation splits;
- download and transformation script versions; and
- emulator calibration and support diagnostics.

Raw external files are read-only. Processed data are written to a separate directory with a lineage
manifest. The submission package contains derived statistics and download instructions; it does not
redistribute third-party raw data.

## 7. Result naming and governance

- Frozen unseen simulator evaluation: `confirmatory simulation evaluation`.
- Public Olympus evaluation: `preregistered specification-locked external benchmark evaluation`.
- Causal Chambers evaluation: `public physical-system evaluation`.
- Facility policy scenarios: `structurally anchored friction scenarios`.
- No result is called `prospective deployment` without a newly run physical deployment.

Public data are visible in principle; preregistration controls analysis flexibility but does not make
them blinded confirmatory data. Any result viewed before freeze is declared as development evidence.

## 8. Freeze conditions

This protocol may change from `DRAFT` to `FROZEN` only when:

1. all core registry records are `PASS`;
2. every included Olympus benchmark has a passing child record;
3. at least one public physical-dynamics task passes Section 4 or that evidence layer is formally
   removed before freeze;
4. the power and compute report fixes family sample sizes, strata quotas, and the friction grid;
5. the OPAL method protocol fixes estimands, policies, oracles, and downgrade rules; and
6. the four governance files and all referenced protocols have recorded SHA-256 hashes.

