# OPAL-FRONTIER G3-D5 Development Corrective Reanalysis V1

**Type:** IMPLEMENTATION_AND_ADJUDICATION_CORRECTION · author_signed=false · confirmatory=false ·
new_scientific_iteration=false · generator_rerun_permitted=false · raw_data_modification_permitted=false

This corrigendum is a strictly read-only re-adjudication of the completed formal development run
`outputs/opal_frontier_g3_d5_development_v3` (96 fixtures, 144 campaigns, 28,800 banks, 86,400 potential
outcomes, 172,800 validation outcomes, 153,600 factorial rows). **No raw outcome, fixture, seed, λ, τ,
cost, margin, sample size or policy is changed. The generator is never invoked.**

## Defect A — validator lifecycle error (`47_no_formal_dev_output`)
The post-run development validator applied a **pre-run** readiness condition ("development output must be
absent"). A correctly completed development run therefore failed a check that only belongs to the pre-run
gate. Fixed as a phase-aware check `47_phase_and_output_lifecycle_consistent`:
- **pre-run gate**: development output MUST be absent;
- **post-run development validator**: development output MUST exist, `phase==development`, `run_role==DEVELOPMENT`;
- **smoke validator**: a pre-existing development directory is irrelevant to smoke data quality;
- **corrective validator**: `mode==corrective-reanalysis-v1`, source raw path fixed and unchanged, generator not invoked.

## Defect B — PC1 aggregate claim error
`reduction_result.json` set the top-level `pc1.claim` from `claim(evidentiary)` instead of testing the two
registered PC1 conditions. It read **SUPPORTED** while both components in `19_registered_claim_checks.csv`
were correctly **NOT_SUPPORTED**. Correct rule (recomputed from raw, not hard-coded):
```
pc1_null_ok  = cp_upper(fp_k, n_null, alpha_rate) <= null_fp_max
pc1_pos_ok   = cp_lower(sens_k, n_pos, alpha_rate) >= positive_sens_min
pc1_joint_ok = pc1_null_ok AND pc1_pos_ok
```
Actual (unchanged): NULL FPR 0/24 → CP-upper@0.01 = 0.17460 > 0.05 → **NOT_SUPPORTED**; POSITIVE
sensitivity 23/24 → CP-lower@0.01 = 0.75375 < 0.90 → **NOT_SUPPORTED**; **PC1_JOINT = NOT_SUPPORTED**.

## Defect C — PC1 estimand / inference-unit mismatch
This is **not** an error in Clopper-Pearson; the inference target and sampling unit are inconsistent:
- the outer Monte Carlo `R=1000` estimates the diagnostic's Monte-Carlo operating characteristic across
  hypothetical repeated whole studies;
- `R=1000` is **not** the independent scientific fixture count of a single formal development run;
- the single run's fixture-level effective sample size is **n=24 per stratum**;
- the design power report certified the outer-study OC's Monte-Carlo precision, but never certified that a
  single study's fixture-level CP interval can reach the registered thresholds;
- the reducer correctly computes CP bounds on the study's 24 validation fixtures per stratum.

These are different estimands → a planning-to-analysis mismatch (see the PC1 feasibility audit).

## Frozen-text conflicts (documentation vs machine contract)
- **τ percentile**: protocol prose says "97th percentile"; the frozen JSON / design / implementation /
  executed manifest all use `alpha_rate=0.01 → 0.99` percentile. Corrective interpretation: **executed τ
  percentile = 0.99**; the 97th-percentile prose is a `DOCUMENTATION_INCONSISTENCY`. τ is **not** recomputed.
  A protocol amendment to 99th percentile is required before any lock-validation retaining this design.
- **multiplicity**: protocol prose says "7 primary members share one max-t family"; the frozen config and
  implementation register **three preallocated α blocks** (PC1 0.01 exact CP; PC2–PC4 0.035 shared cluster
  max-t; PC5 0.005; total 0.05). Adjudicated under the executed machine contract; the prose is a
  `DOCUMENTATION_TO_MACHINE_CONTRACT_INCONSISTENCY`. Multiplicity is **not** reconstructed from results.

## Provenance
The original `generation_manifest.json` did not embed a generation-time code/gate binding. Provenance is
`RECONSTRUCTED_FROM_PRECORRECTION_UNCHANGED_WORKTREE_AND_READINESS` (the current code-tree hash equals the
hash bound in the implementation readiness; the worktree was unchanged between readiness and generation).
This is **not** described as a cryptographic binding held by the original manifest. Future lock-validation
must have the generator write the code/readiness/gate/runner/protocol/config/fixture/seed hashes into the
manifest at generation start.

## Adjudication (recomputed from frozen raw)
PC1 NULL **NOT_SUPPORTED**, PC1 POSITIVE **NOT_SUPPORTED**, PC1 JOINT **NOT_SUPPORTED**, PC2-POS
**SUPPORTED**, PC2-NULL **NOT_SUPPORTED** (LCB −0.0138 < −0.0133), PC3 **SUPPORTED**, PC4 **SUPPORTED**,
PC5 **SUPPORTED**. **joint_primary_success = false.** Honest statement: development evidence supports
PC2-POS, PC3, PC4 and PC5; PC1 and PC2-NULL are not supported under registered inference — this is not a
full-OPAL primary success. A validator PASS certifies pipeline integrity, not that all primary claims hold.
