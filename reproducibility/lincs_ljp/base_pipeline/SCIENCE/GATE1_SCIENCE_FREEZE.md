# LINCS–LJP Gate 1 science freeze

Date: 2026-08-20  
Status: `SCIENCE_AND_STATISTICS_V2_FROZEN_RUNNER_REBUILD_REQUIRED`  
Outcome access authorized: **NO**

This V2 amendment fixes the complete-case estimand, excluded-frame boundary, scientific endpoint, loss, normalized cost, component allocation and claim ceiling before any Gate 1 outcome is opened. It supersedes the earlier treatment of the 70 XZ-without-M episodes as partition-inherited sensitivity records. It does not authorize data access, create component assignments or declare the design adequately powered.

## Gate 0 basis

The accepted V1.3 safe return has SHA-256 `3e26d339803625973eb2c598c9aae2778642a2881cccc5de44579d80d06347a3` and reports:

- 105 retained complete-XZM singleton identity-dependence components and 105 retained direct IDs;
- 4,049 exact `X ∩ Z ∩ M-present` batch-level episodes and 3,763 corresponding biological conditions;
- 12 observed `LJP batch × cell line` groups formed by two batches and six cell lines;
- 70 otherwise eligible `X ∩ Z` episodes without M, outside the 4,049-episode complete-case frame.

The terminal V1.2 structural return has SHA-256 `261fc45dc882e0146a3ad99f8cf0920e7d380c560fecc45cd01dc7d77e204d18`. It records that development, certification and final outcomes remained `UNOPENED`, the scientific gate was not assessed and the run stopped at structural mapping. The resulting value-free reconciliation establishes that the 70 XZ-without-M episodes arise from two missing-only singleton direct IDs with zero overlap with the 105 primary direct IDs or components: one direct ID is in the cross-source candidate inventory and one is signature-only. No identifier, component membership, compound identity, L1000 value or GR value was used to write this amendment. The machine-readable boundary is [`../DATA_CONTRACT/COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json`](../DATA_CONTRACT/COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json), with estimand scope `FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY`.

## Unit, independence group and allocation

The episode is one exact `(LJP batch, cell line, retained component/direct ID, dose)` tuple. The primary independence and allocation unit is one of the 105 complete-XZM identity-dependence components. Every primary dose, cell line, batch and replicate belonging to one primary component stays in one partition. The two disjoint missing-only components are outside this allocation.

The 105 singleton components are allocated without outcome information as follows:

| Partition | Components | Permitted role |
|---|---:|---|
| `LEARN` | 42 | Fit the frozen learner and preprocessing |
| `CALIBRATION` | 21 | Fit only prespecified calibration and acquisition-rule quantities |
| `CERTIFICATION` | 21 | Apply the locked development rule and decide whether final opening is allowed |
| `FINAL_LOCK` | 21 | One untouched evaluation after certification GO |

The quotas apply to components, not episodes. No component may move between partitions after an outcome-bearing file is accessed, and episode balancing cannot override component separation. This 40/20/20/20 allocation is a clean leakage boundary; by itself it is not evidence that 21 certification or final components provide adequate power.

## Frozen X, Z and M semantics

- `X` is the 3 h L1000 landmark-gene response for the exact episode and is available before the optional later profile is processed.
- `Z` is the matched 24 h L1000 landmark-gene response for that episode and is the optional information action.
- X and Z use the official GSE70138 Level 5 MODZ matrix and the same ordered 978 directly measured landmark genes, with no additional replicate collapse, as fixed in [`../DATA_CONTRACT/XZ_REPRESENTATION_FREEZE.md`](../DATA_CONTRACT/XZ_REPRESENTATION_FREEZE.md). Custodian structural verification remains required before any value release.
- `M_raw` is the arithmetic mean of exactly three unique finite published 72 h `GRvalue` biological replicates for the matched episode, as fixed in the data contract. Niepel et al. measured cell number at 0 and 72 h and calculated GR from treated, same-plate control and day-0 counts ([Nature Communications 8, 1186](https://doi.org/10.1038/s41467-017-01383-w)). It is an endpoint GR value, not `GR50`, `GRmax`, `GRinf` or `GRAOC`. A selected episode without exactly three unique finite replicate values is unevaluable and receives the frozen least-favourable treatment.

The prespecified decision endpoint is

\[
M^*=\min\{1,\max\{-1,M_{raw}\}\}.
\]

This transformation is part of the utility definition, not a claim that every published raw GR value is naturally confined to `[-1,1]`. Values above 1 receive no extra decision credit beyond untreated-rate growth; values below -1 are bounded at -1. Finite raw values are retained only for automated range and anomaly auditing and cannot enter preprocessing, learner selection, calibration, policy fitting or certification. M must not otherwise be winsorized, rescaled or replaced.

Predictions are projected to `[-1,1]` before scoring. The scientific endpoint is therefore explicitly **bounded 72 h GR decision loss**.

## Complete-case estimand and excluded XZ-only frame

The estimand is fixed to the 4,049 Gate 0 episodes with exact X, Z and M presence in 105 complete-XZM singleton components. The 70 `X ∩ Z` episodes without M arise from two missing-only IDs that are disjoint from the primary IDs and components. They are entirely outside the estimand: they receive no partition, action, action registry, FDP/value calculation or sensitivity analysis, and they do not expand the primary universe to 107 components or the episode frame to 4,119. They are never imputed, used as pseudo-labels or attached to a primary component.

Only the following aggregate limitation may be returned: two excluded XZ-without-M direct IDs, 70 excluded episodes, zero overlap with primary direct IDs, category counts of one cross-source candidate-inventory ID and one signature-only ID, and the role `DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION`. No excluded identifier or membership may be returned. This exclusion makes every primary result conditional on M observability; the numerical size of the excluded frame does not establish that selection bias is negligible.

The 4,049-episode denominator is then fixed. In `LEARN` or `CALIBRATION`, failure to decode exactly three unique finite GR replicates for any declared training episode is `STOP_DEVELOPMENT_M_FRAME_DRIFT`: the frozen outcome and acquisition learners cannot be fitted, and the episode may not be deleted, replaced or imputed. No certification or final outcome is then accessed.

In `CERTIFICATION` or `FINAL_LOCK`, the primary action map is fixed and hashed before M is decoded. If numeric decoding or execution then makes a locked primary episode technically or scientifically unevaluable, it is not deleted or replaced. When selected, it is a false selection and receives the least-favourable bounded gain defined below; when inactive, its executed value is zero. Its component remains in its original partition. A finite value outside `[-1,1]` is not missing and is handled by the frozen clipping rule. Primary stage-time missing and unevaluable counts must be reported by partition and by the 12 batch-by-cell groups. This least-favourable rule applies only to episodes already inside the locked 4,049-episode primary frame; it does not pull the 70 pre-excluded episodes into the estimand.

## Selective bounded-GR value, opportunity and normalized cost

For episode `i`, let `p_X,i` and `p_XZ,i` be the clipped predictions from X and from X plus Z. Define

\[
L_{X,i}=|M_i^*-p_{X,i}|,\qquad
L_{XZ,i}=|M_i^*-p_{XZ,i}|,
\]

and the gross improvement

\[
g_i=L_{X,i}-L_{XZ,i}.
\]

Let

\[
A_i=a(X_i,W_i)\in\{0,1\}
\]

be the frozen acquisition action, where `W_i` contains only cell line, log10 molar dose and LJP batch. `A_i=1` means that the 24 h profile is processed and the X-plus-Z prediction is executed; `A_i=0` retains the X-only action. The action must be fixed before the episode's Z or M is opened and may not depend on Z, `M_raw`, `M*`, `g_i`, an outcome-derived evaluability flag, certification/final outcomes or any statistic computed from them. The learner and action contracts are frozen under `../MODEL_CONTRACT/`; a new V2 runner must implement them without alteration.

Let `E_i=1` when all required values and predictions for the selected episode are technically valid and M is finite, so that `g_i` is evaluable. If a selected episode has `E_i=0`, set `g_i=-2`, the least-favourable gain permitted by two absolute errors on `[-1,1]`. The executed episode value is

\[
y_i=A_i(g_i-c^*).
\]

Thus every inactive episode contributes exactly zero. A selected, unevaluable episode contributes `-2.02` after the frozen cost and cannot be removed from the denominator.

The normalized information cost is frozen at

\[
c^*=0.02\ \text{bounded-GR MAE units}.
\]

Because the bounded endpoint spans two units, `0.02` is 1% of the full endpoint range. It is a prospective utility convention for this archival decision, not a conversion of L1000 processing into dollars, instrument time or clinical benefit. A descriptive estimate of approximately `$2/sample` must not be used to derive or validate `c*` and cannot support an economic-savings claim.

For component `j` with fixed eligible episode set `I_j`, define

\[
v_j=\frac{1}{|I_j|}\sum_{i\in I_j}y_i.
\]

The primary value estimand is the equal-component mean of `v_j` over all components in the evaluated partition, including components on which the rule never activates. The net-value decision boundary is `delta = 0`: the frozen one-sided lower confidence bound for this all-component executed mean must be strictly greater than zero.

For FDP, define the selected and false-selected episode counts within component `j` as

\[
S_j=\sum_{i\in I_j}A_i,
\]

\[
F_j=\sum_{i\in I_j}A_i\left[(1-E_i)+E_i\mathbf 1\{g_i\leq c^*\}\right].
\]

A selected episode is therefore false when its evaluable gross improvement does not strictly exceed `0.02`, or when a technical or outcome failure makes it unevaluable. For `S_j>0`, let `q_j=F_j/S_j`. The primary FDP estimand is the equal-component mean of `q_j` over activated components only. A component with `S_j=0` does not enter the FDP denominator, but remains in the executed-value estimand with `v_j=0`; zero activation cannot create a favourable value or FDP claim.

| Episode state | Contribution to `S_j` | Contribution to `F_j` | Executed value `y_i` |
|---|---:|---:|---:|
| `A_i=0` | 0 | 0 | 0 |
| `A_i=1, E_i=0` | 1 | 1 | -2.02 |
| `A_i=1, E_i=1, g_i<=0.02` | 1 | 1 | `g_i-0.02 <= 0` |
| `A_i=1, E_i=1, g_i>0.02` | 1 | 0 | `g_i-0.02 > 0` |

The development opportunity margin is the per-selected-episode boundary `g_i>c*=0.02` bounded-GR MAE. It is not an unconditional 0.02 improvement requirement and is not subtracted twice. The binding statistical contract uses one-sided `alpha=0.05` component-level bounds: KL–Hoeffding for FDP with `tau=0.35`, and Hoeffding for the all-component executed mean with `delta=0`. Before either outcome gate can be considered, both `CERTIFICATION` and `FINAL_LOCK` require at least 14 activated components and component-equal episode activation fraction strictly greater than `0.5395375244676814`.

## Twelve-block boundary

The 12 `batch × cell line` groups are shared technical strata, not 12 untouched acquisition campaigns. Only two batches are represented, and the component split does not create a block-held-out test because episodes from the same batch-by-cell group may occur in all four component partitions.

Primary uncertainty must use the component as the independent unit. Batch-by-cell summaries and leave-one-group influence checks may diagnose concentration of the result, but cannot be presented as inference to new batches, new cell lines, new physical plates or new laboratories. Physical L1000 plate identity was not established by Gate 0 and cannot be substituted by the 12 aggregate groups.

## Claim ceiling

Even if every later gate passes, the strongest supported statement is:

> In an outcome-locked archival replay prospectively restricted to the complete-XZM frame of 105 identity components and 4,049 episodes, the prespecified selective rule satisfied the frozen FDP and executed-value gates on held-out components within the same six-cell-line, two-batch frame.

Inactive primary episodes contribute zero, and any selected primary episode that becomes unevaluable at evaluation time receives the least-favourable value. The claim is conditional on M observability and does not cover the two disjoint XZ-only identifiers or their 70 episodes. It is not a claim that X plus Z improves prediction when supplied universally.

The design cannot establish missing-at-random, missingness robustness, transport from the complete-XZM estimand to the XZ-only identifiers, prospective laboratory performance, causal value of waiting to 24 h, real monetary savings, generalization to unseen batches, cells, plates, laboratories, chemical classes or clinical settings, or improved prediction of uncapped raw GR values. Predictive improvement outside the executed selective rule does not pass.

## Current authorization state

- L1000 expression matrix accessed by the analysis team: `NO`
- GR result values accessed by the analysis team: `NO`
- Split membership created or viewed: `NO`
- Gate 1 outcome release authorized: `NO`
- Science Advances route: `HOLD`

Outcome access remains prohibited until a new V2 runner, RETURN contract and package implement this primary-only amendment and pass independent audit without reference to X, Z or M values.
