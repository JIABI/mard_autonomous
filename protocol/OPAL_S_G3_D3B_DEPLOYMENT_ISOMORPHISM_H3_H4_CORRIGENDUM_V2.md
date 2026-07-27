# OPAL-S / G3-D3B — Deployment-Isomorphism and H4 Routing-Assurance Corrigendum V2

    authorization            D3B_DEPLOYMENT_ISOMORPHISM_AND_H4_ASSURANCE_CORRIGENDUM_V2
    status                   AUTHOR_APPROVED_NOT_SIGNED
    author_signature         null
    run_role                 DEVELOPMENT_CORRECTIVE_NOT_CONFIRMATORY
    supersedes               D3B design freeze v3 (H3/H4 corrigendum v1)
    active design freeze     governance/D3B_DESIGN_FREEZE_MANIFEST_V4.json

This corrigendum repairs a demonstrated **information-set inconsistency** between calibration and
deployment. It is not a scientific iteration in pursuit of a positive result: no endpoint, no
threshold, no cost, no truth stratum and no environment parameter is changed. The manuscript is
**not** signed, **not** confirmatory and **not** independently verified.

---

## 1. The invalidated run

`outputs/opal_s_g3_d3b_development_corrective_h3h4_v1` completed and is preserved byte-exactly under
`governance/D3B_INVALID_IMPLEMENTATION_PILOT_CALIBRATION_MISMATCH_MANIFEST.json`
(549 files, `scientific_evidence_eligible = false`,
`interpretation = PROHIBITED_AS_DEPLOYMENT_MATCHED_H3_EVIDENCE`).

Observed:

| endpoint | result |
|---|---|
| H1 actionable sensitivity | 4202/4268 — SUPPORT |
| H2 latent-null specificity | 5371/5373 — SUPPORT |
| H3 nonactionable abstention | **2996/5373 = 0.557603 — FAIL** |
| H4 safe-fallback NI | **actual K0-routed n = 8856 < 10208 — UNDERPOWERED** |
| H5 actionable recovery | SUPPORT |

Validator failures: `45_dev_power_met`, `61_dev_h4_cohort_meets_required_n`.

### 1.1 Why the H3 failure is an implementation defect, not a scientific finding

Three facts, each verified directly against the code and the run:

1. **Calibration used every bank.** At the `tau_and_diagnostic_calibration` stage,
   `generate_d3b._cell_bank_feats(...)` was called with its defaults, i.e.
   `context_idx = target_idx = range(banks_per_cell) = range(16)`. The threshold was therefore
   selected against a **16-bank** score distribution.
2. **Deployment used four banks.** The official evaluation scored each cell from the **pilot only**,
   `FOLD.pilot_deployment_split(i, 16, 0.25) == "pilot"`, i.e. 4 banks.
3. **The pilot was confounded with the latent ordering.** `pilot_deployment_split` returns
   `"pilot"` iff `bank_idx < 4` — a fixed prefix — while `ENV._assign_kstar` lays k\* down in
   contiguous blocks. For `R_POSITIVE` (`[(0, 0.5), (2, 0.5)]`) the 16 banks are therefore
   `k* = [0]*8 + [2]*8`, so

   ```
   pilot      banks 0-3   -> k* = [0, 0, 0, 0]
   deployment banks 4-15  -> k* = [0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2]
   ```

   The pilot is a **deterministic function of the hidden latent ordering**, not a sample from it.

A threshold chosen on a 16-bank distribution and applied to a 4-bank, latent-skewed distribution
carries no operating-characteristic guarantee. The observed abstention rate is an artefact of that
mismatch. It is recorded as evidence of the defect and is **prohibited** from being reported as a
property of the diagnostic.

### 1.2 The H4 arithmetic defect

The previous rule provisioned `N_eligible = ceil(10208 / 0.95) = 10746`. That equates an
**expectation** with a **guarantee**: `10746 x 0.95 = 10208.7` is a mean, and under the single
authoritative tail definition

```
P(X >= 10208 | N, p) = scipy.stats.binom.sf(10208 - 1, N, p)
```

the actual assurance was

| N | p | P(X ≥ 10208) |
|---|---|---|
| 10746 | 0.95 | **0.523816** |
| 10785 | 0.95 | 0.953338 |
| 10785 | 0.94 | 0.002081 |
| 10905 | 0.94 | 0.958213 |

(Recomputed on Python 3.11.5 / SciPy 1.17.1; all four reproduce exactly.) A coin-flip is not an
assurance, and the routing rate `p` was itself an unvalidated point estimate. The realised cohort was
8856.

---

## 2. Registered global invariant

> ### `DEPLOYMENT_INFORMATION_SET_ISOMORPHISM`
>
> Any quantity used at deployment time to **decide, route, probe, cost or infer** must be computable
> from **only** the information set actually available at deployment time. Training, calibration,
> power simulation and validator replay must produce that quantity through the **same callable**, the
> **same amount of data**, the **same temporal order** and the **same cost accounting** as
> deployment.

This invariant applies to **all future OPAL experiments**, not only D3B.

**Explicitly prohibited:**

- calibration consuming more banks than deployment;
- calibration consuming any latent/oracle field invisible at deployment
  (k\*, truth stratum, `G_M`/`G_X`/`G_A`/`eta`);
- a fixed-index pilot coupled to the latent ordering;
- maintaining a second, "equivalent-looking" copy of the calibration scorer;
- evaluation data entering the choice of threshold, pilot size, `p_lb` or H4 `N`;
- selecting a new threshold from the distribution of the invalidated evaluation;
- modifying the environment generator to produce better results.

**Unchanged by this corrigendum:** the environment generator, `R_KSTAR_MIX`, the latent ordering and
`_assign_kstar`. Only pilot **selection** and the **scoring pipeline** are repaired.

---

## 3. Repairs

### 3.1 Unbiased, replayable pilot selection

`src/opal/d3b_pilot_v2.py :: select_pilot_indices(cell_id, banks_per_cell, pilot_size,
frozen_master_seed, namespace="D3B_PILOT_SELECTION_V2")`

For each bank index a stable SHA-256 key is computed over **only** `(namespace, frozen_master_seed,
cell_id, bank_index)`; the `q` smallest keys are selected (ties broken by bank index). The selector
cannot read k\*, truth stratum, `G_M/G_X/G_A/eta`, the survey realization, a model prediction, an
action, a cost outcome or any evaluation outcome. Selection is deterministic, replayable, varies with
cell id, and the deployment set is exactly the complement. Inclusion rate is recorded as `q/16`.

Empirically, over 4000 cells each of the 16 bank positions is selected 949–1037 times at `q=4`
(expected 1000) — the fixed-prefix coupling is gone.

### 3.2 One shared deployment-matched scorer

`src/opal/d3b_pilot_v2.py :: score_cell_from_deployment_pilot(...)` is the **single** callable used by
threshold tuning, lock validation, smoke, the official evaluation and validator replay. It selects the
pilot, uses that same pilot as both the diagnostic context and target, consumes the observable
features of those `q` banks only, and calls the authoritative `DIAG.cell_scores`. It returns the pilot
indices/ids, the pilot selection hash, pilot size, inclusion probability, an observable-feature
digest, `ghat_x`, `omega_hat`, `combined_score/lcb/ucb` and survey heterogeneity — and no latent or
oracle field. The caller supplies `vote_fn(bank_index)`, which the scorer invokes **only** for pilot
indices, so restriction to the deployment information set is structural rather than conventional.

The value model and `K0` are frozen by Phase A and **loaded** by the evaluation, so the threshold is
applied to precisely the scoring function it was calibrated on.

### 3.3 Tuning / lock split

`tau_and_diagnostic_calibration` is replaced by two disjoint stages:

| | cell ids | seed namespace | role |
|---|---|---|---|
| `pilot_threshold_tuning` | `pilot_threshold_tuning__*` | `pilot_threshold_tuning` | selects `(q, tau_high)` |
| `pilot_threshold_lock_validation` | `pilot_threshold_lock_validation__*` | `pilot_threshold_lock_validation` | validates that single pair |

Cell ids are stage-prefixed and therefore disjoint by construction; truth hashes are recorded
separately; neither stage reads any evaluation output. **After a lock failure there is no return to
tuning** — `q`, `tau_high` and the sample size are not reselected.

### 3.4 Preregistered pilot-size curve

Candidate `q ∈ {4, 6, 8}` (no post-hoc additions). `tau_high` is the **only** primary routing
threshold, on the frozen grid `0.000 … 0.060` step `0.001`. `tau_low` and the heterogeneity threshold
retain their registered grid and rule but only split the three non-actionable states descriptively;
they cannot affect an H1/H2/H3 actionable call, which is exactly `combined_lcb > tau_high`.

A threshold is **eligible** iff the tuning point rates satisfy `H1 ≥ 0.90`, `H2 ≥ 0.95` **and**
`H3 ≥ 0.95`. Within a `q`: maximise `H1+H2+H3`, ties to smaller `tau_high`. Across `q`: take the
**smallest** `q` admitting an eligible threshold (preregistered cost-first rule). If no `q` qualifies,
the study terminates `D3B_DEPLOYMENT_MATCHED_DIAGNOSTIC_NOT_FEASIBLE` with the full feasibility curve
and no evaluation readiness.

### 3.5 Exact simultaneous lock bounds

Risk budget: `gamma_OC_total = 0.025`, `alpha_per_endpoint = 0.025/3 = 0.008333…`.

One-sided Clopper–Pearson lower bounds `CP_L(k, n, alpha) = BetaInv(alpha; k, n-k+1)`
(`CP_L(0,n,α) = 0`). The lock passes only if

```
CP_L(H1) >= 0.90    and    CP_L(H2) >= 0.95    and    CP_L(H3) >= 0.95
```

Point rates are **never** substituted for bounds.

Lock sizing uses power-only design alternatives (endpoint targets unchanged), `power ≥ 0.90`,
`alpha = 0.025/3`, recomputed exactly in code:

| endpoint | p0 | p1 | n | critical value | power | type-I |
|---|---|---|---|---|---|---|
| H1 | 0.90 | 0.95 | **378** | 354 | 0.903243 | 0.008269 |
| H2 | 0.95 | 0.99 | **234** | 230 | 0.912510 | 0.008153 |
| H3 | 0.95 | 0.99 | **234** | 230 | 0.912510 | 0.008153 |

`TRANSITION` and `WEAK` supply structural fixtures and descriptive curves only; they never enter a
primary denominator.

### 3.6 H4 routing assurance

Computed **only** after the lock passes:

```
p_lb  = min( CP_L(H2 lock), CP_L(H3 lock) )
N     = min { N : binom.sf(10208 - 1, N, p_lb) >= 1 - beta_H4_routing }
```

with `beta_H4_routing = 0.025` and `required_actual_K0_routed_n = 10208` (unchanged). This is
conservative binomial domination on a validated simultaneous lower bound — never a point estimate.
Overall assurance: `1 - gamma_OC_total - beta_H4_routing = 0.95`.

`N` is split `ceil(N/2)` / `floor(N/2)` across `LATENT_NULL` and `LATENT_POSITIVE_NONACTIONABLE`, never
below any existing per-stratum minimum. `TRANSITION`/`WEAK` may contribute to the realised H4 cohort
but are excluded from the a-priori guarantee. H4 is still evaluated on the **actually K0-routed**
cohort, and `n < 10208` still yields `H4_UNDERPOWERED_ACHIEVED_COHORT` with `p = 1`.

If the required `N` breaches 20,000,000 episodes or 64 GiB, the study fails closed with
`D3B_H4_ASSURANCE_INFEASIBLE_UNDER_COMPUTE_CAP`. Lowering the assurance, endpoint, margin or target is
prohibited.

### 3.7 Pilot cost accounting

`summaries/pilot_size_oc_cost_curve.csv` reports, per `q`: pilot fraction, deployment banks `16-q`,
diagnostic resource cost, latency cost, pilot opportunity cost, total pilot cost, tuning H1/H2/H3, and
the eligible/selected flags, plus the lifecycle and H\* cost inputs. All registered cost constants and
H scenarios are unchanged; no probe, pilot, latency or shared cost is reduced. H4's registered
operational estimand is unchanged.

---

## 4. Execution phases

| phase | command | output |
|---|---|---|
| A calibration only | `--pilot-v2-calibrate` | `outputs/opal_s_g3_d3b_pilot_calibration_v2` |
| B smoke / gate | `--pilot-v2-smoke-only`, `--pilot-v2-development --gate-check-only` | smoke dir only |
| C official evaluation | `--pilot-v2-development` | `outputs/opal_s_g3_d3b_deployment_isomorphic_corrective_v2` |

Phase A generates **no** official evaluation cell outcome. Phase C is run manually by the author and
is never started automatically. No previous output directory is reused, renamed or overwritten; the
invalidated run may not be resumed.
