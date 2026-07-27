# OPAL Study 4P — Descriptive Public Physical-System Constructibility Evaluation

**Evidence role (always):** `DESCRIPTIVE_PUBLIC_PHYSICAL_SYSTEM_CONSTRUCTIBILITY`.

This is **not** Study 4A, **not** a confirmatory physical validation, **not** a causal policy-value evaluation,
and it **cannot** be used to claim OPAL is better than fixed-K. Formal Study 4A remains **not started** by the
frozen go/no-go rule (`DESCRIPTIVE_PHYSICAL_CONSTRUCTIBILITY_ONLY`; max independent sessions in one dataset = 59;
0 tasks with ≥104 independent NULL-validation sessions; 0 tasks with logged per-action propensities).

Every output carries: `evidence_role=DESCRIPTIVE_PUBLIC_PHYSICAL_SYSTEM_CONSTRUCTIBILITY`, `study4a=false`,
`causal_policy_value_eligible=false`, `risk_control_claim_eligible=false`, `confirmatory_eligible=false`.

## 1. Questions (the only ones this study answers)
1. Can a deployment-time-observable, **pilot-only** score be constructed on public real physical measurements?
2. Do physical tasks/responses/measurement-capacity/fallback form a complete, replayable data flow?
3. Do the score, action and fallback depend **only** on information available at deployment time?
4. On the archived suffix, what is the **descriptive** predictive performance of the selected capacity?
5. Which data/task conditions block further risk-control or causal policy-value validation?

## 2. Frozen inputs and pins
Dataset repository commit `6da4e646cf62bc902f87911c866298a8c98ad2eb`; causal-chamber package commit
`9fb5d82e391bb91a89a64f2e1c9b6ae8e7aed6d6`. Authoritative frozen inputs (hash-verified in preflight): the C4–C6
task registry V2, the session manifest V1, and the Study-4A decision JSON. The six image datasets are excluded
before any measurement inspection (unregistered representation/compute contract).

## 3. Study population — 13 eligible scalar datasets (machine-selected)
From `OPAL_CAUSAL_CHAMBERS_TASK_REGISTRY_V2.csv`: `image_dataset==false`, `archive_md5_verified==PASS`,
`c1_ordered==PASS`, `c2_two_probes==PASS`, `c3_tracker_response==PASS`, `c5_reproducible==PASS`,
`study4a_scalar_score_constructible==true`, `final_status` starts with `C1_C5_PASS` ⇒ **exactly 13**. No
result-based selection. The only permitted exclusions are pre-defined technical failures (raw hash mismatch,
unparseable schema, no defensible response, fewer than two documented optional probe families, insufficient
pilot/suffix length, all-non-finite required measurements, metadata/schema conflict), logged in
`raw/02_technical_exclusion_ledger.csv`. Datasets with `c4_splits==PASS_TIME_SEGMENT_DESCRIPTIVE_ONLY` still
enter the constructibility audit but carry `independent_session_inference_eligible=false`.

## 4. Independent unit and partitions
**One named experiment CSV = one physical session.** Timestamp rows are repeated measurements and are **never**
independent validation units; all summaries, bootstraps and intervals resample at the session level. Partitions
(`TRAIN` / `CALIBRATION` / `LOCKED_EVALUATION`) come from the frozen session manifest and are never re-drawn;
train/calibration/locked sessions are disjoint.

## 5. Metadata-only physical mapping (frozen before any outcome)
`raw/03_physical_task_mapping_registry.csv` is built only from documented column roles/units (Causal Chambers
wind-tunnel and light-tunnel conventions), never from predictive performance. Capacity K is an **archive-backed
predictive measurement-capacity proxy**, not a physically randomised OPAL intervention and not a physical
treatment. `K=0`: documented actuators/state + lagged baseline response history only. `K=1`: K0 + one documented
optional scalar probe family. `K=2`: K0 + two distinct documented optional scalar probe families. If fewer than
two defensible probe families exist ⇒ `MAPPING_NOT_DEFENSIBLE` (schema constructibility only, no synthetic K
action). Wind tunnel: response `pressure_downwind`; actuators `hatch,load_in,load_out,pot_1,pot_2`; probe family
1 = auxiliary barometers `{pressure_upwind,pressure_ambient,pressure_intake}`; probe family 2 = acoustic
microphone `{mic,signal_1,signal_2}`. Light tunnel: response `vis_1`; actuators
`red,green,blue,pol_1,pol_2,angle_1,angle_2`; probe family 1 = infrared photodiodes `{ir_1,ir_2,ir_3}`; probe
family 2 = infrared thermal `{t_ir_1,t_ir_2,t_ir_3}`.

## 6. Pilot window (strict time prefix)
`pilot_rows = min(500, max(100, floor(0.20·n_rows)))`; suffix descriptive evaluation only when
`n_rows − pilot_rows ≥ 100` (else `INSUFFICIENT_SUFFIX`). Pilot features are built only from the first
`pilot_rows`; the suffix is never read when constructing the action.

## 7. Deployable descriptive score
`S_dep = normalized_loss(K0) − min(normalized_loss(K1), normalized_loss(K2))`, where each per-K loss is the
pilot-internal rolling-origin next-step squared prediction error of the registered response under a frozen
standardized ridge model, normalized by a frozen robust response scale. Ridge penalty is selected on
TRAIN+CALIBRATION; normalization is fit on TRAIN+CALIBRATION. LOCKED_EVALUATION is never used for the model,
penalty, normalization, feature-group or threshold selection.

## 8. Actions and fallback
`GREEDY_ARCHIVAL_PREDICTIVE_CAPACITY`: `K̂ = argmin_K pilot loss(K)` (tie → smaller K). Primary rule
`ONE_SE_ARCHIVAL_FALLBACK`: deviate from K0 only if the best more-complex K's pilot loss improvement exceeds its
session-level standard error; else K0. Forced fallback on: missing mandatory pilot fields, non-finite score,
zero/degenerate uncertainty, insufficient pilot, insufficient suffix, OOD pilot features, mapping not defensible,
prediction fit failure, no positive pilot-only improvement. There is **no** active-rate pass/fail threshold.

## 9. Prefix-only deployment-isomorphism invariant (primary validator)
For every evaluable session: computing the score/action/fallback on the true pilot prefix, then arbitrarily
permuting/replacing the suffix response and probe values, must leave the score, action and fallback reason
byte-identical (`summary/05_prefix_only_invariance.csv`; `n_action_mismatches=0`, `n_score_mismatches=0`).

## 10. Archival descriptive evaluation (run-after only)
The locked suffix is used only for run-after descriptive evaluation: per (session, K) normalized predictive loss,
MAE, RMSE. The `NON_DEPLOYABLE_ARCHIVAL_PREDICTIVE_ORACLE` = the K with minimum observed suffix predictive loss
(never a physical/causal/potential-outcome oracle). Reporting is limited to session-level paired descriptive loss
differences, session-cluster bootstrap intervals (resample unit = session, stratified by dataset), dataset
medians/IQR, action/fallback distributions, finite-score/constructibility/OOD/replay rates. **No** FPR,
sensitivity, treatment effect, causal gain, policy value, risk-control pass, non-inferiority or external
validation is computed.

## 11. Freeze order and honest adjudication
preflight → baseline hashes → protocol → config → metadata-only mapping → implementation → synthetic + TRAIN-only
tests → smoke → validator dry run → **design freeze (before reading any locked-evaluation suffix performance)** →
full descriptive run exactly once → validator → deterministic replay → protected-history recheck → results seal →
manuscript-integration memo. Valid honest outcomes include `COMPLETE_CONSTRUCTIBILITY_DEMONSTRATED`,
`COMPLETE_PARTIAL_CONSTRUCTIBILITY`, `COMPLETE_NO_DEFENSIBLE_ACTION_MAPPING`,
`COMPLETE_SCORE_CONSTRUCTIBLE_BUT_ALWAYS_FALLBACK`, `COMPLETE_ARCHIVAL_PREDICTIVE_ADVANTAGE_NOT_OBSERVED`. A poor
scientific result is a valid result and is never grounds to change task/response/mapping/pilot/threshold or to
drop failing sessions. No manuscript is modified; only a manuscript-integration memo is produced.
