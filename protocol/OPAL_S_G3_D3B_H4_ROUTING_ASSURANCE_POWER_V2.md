# OPAL-S / G3-D3B — H4 Routing-Assurance Power V2

    authorization    D3B_DEPLOYMENT_ISOMORPHISM_AND_H4_ASSURANCE_CORRIGENDUM_V2
    status           AUTHOR_APPROVED_NOT_SIGNED   (author_signature = null)
    run_role         DEVELOPMENT_CORRECTIVE_NOT_CONFIRMATORY
    instantiation    METHOD_REGISTERED_NOT_INSTANTIATED

This document registers the H4 provisioning method. It is **not** instantiated: calibration
terminated `D3B_DEPLOYMENT_MATCHED_DIAGNOSTIC_NOT_FEASIBLE` at the tuning stage, so no lock ran and
neither `p_lb` nor `N` exists. The arithmetic below is implemented, unit-tested and reproducible; it
will bind whenever a lock passes.

## 1. What was wrong

The superseded rule set `N_eligible = ceil(required_n / p) = ceil(10208 / 0.95) = 10746`, treating the
mean `10746 × 0.95 = 10208.7` as a guarantee. Under the single authoritative tail definition

```
P(X >= k | N, p) = scipy.stats.binom.sf(k - 1, N, p)
```

that design delivered `P(X ≥ 10208 | 10746, 0.95) = 0.523816` — a coin flip. Worse, `p = 0.95` was an
unvalidated point estimate. The realised cohort was **8856**.

## 2. Frozen risk budget

| symbol | value | meaning |
|---|---|---|
| `gamma_OC_total` | 0.025 | total operating-characteristic risk across H1, H2, H3 |
| `alpha_per_endpoint` | 0.025/3 = 0.00833… | simultaneous per-endpoint one-sided level |
| `beta_H4_routing` | 0.025 | routing-shortfall risk |
| overall assurance | `1 − 0.025 − 0.025` = **0.95** | lower bound on the joint guarantee |
| `required_actual_K0_routed_n` | **10208** | unchanged registered requirement |

## 3. Lock sizing (power-only alternatives; endpoint targets unchanged)

Exact one-sided binomial, `power ≥ 0.90`, `alpha = 0.025/3`. Recomputed in code, never hand-entered:

| endpoint | p0 (target) | p1 (power-only) | n | critical value | power | type-I |
|---|---|---|---|---|---|---|
| H1 | 0.90 | 0.95 | **378** | 354 | 0.903243 | 0.008269 |
| H2 | 0.95 | 0.99 | **234** | 230 | 0.912510 | 0.008153 |
| H3 | 0.95 | 0.99 | **234** | 230 | 0.912510 | 0.008153 |

`p1` affects **only** sizing. The endpoint targets remain 0.90 / 0.95 / 0.95.

## 4. Exact simultaneous bounds

One-sided Clopper–Pearson `CP_L(k, n, α) = BetaInv(α; k, n−k+1)`, `CP_L(0, n, α) = 0`, which satisfies

```
CP_L(k, n, α) >= p0   <=>   P(X >= k | n, p0) <= α
```

The lock passes only if `CP_L(H1) ≥ 0.90`, `CP_L(H2) ≥ 0.95` and `CP_L(H3) ≥ 0.95`. Point rates are
never substituted. A lock failure is terminal: no return to tuning, no reselection of `q`, `tau_high`
or the sample size.

## 5. Routing assurance

Computed only after the lock passes:

```
p_lb = min( CP_L(H2 lock, α), CP_L(H3 lock, α) )
N    = min { N : binom.sf(10208 - 1, N, p_lb) >= 1 - beta_H4_routing }
```

This is conservative binomial domination on a **validated** simultaneous lower bound: if the true
routing rate is at least `p_lb`, the true tail is at least the computed tail. A point estimate of
0.95 is never written as a guarantee.

`N` is split `ceil(N/2)` / `floor(N/2)` across `LATENT_NULL` and `LATENT_POSITIVE_NONACTIONABLE`, never
below an existing per-stratum minimum. `TRANSITION` and `WEAK` may contribute to the realised cohort
but never to the a-priori guarantee. H4 is still evaluated on the **actually K0-routed** cohort, and
`n < 10208` still yields `H4_UNDERPOWERED_ACHIEVED_COHORT` with `p = 1`.

### Reproducible fixtures

| N | p | `binom.sf(10207, N, p)` |
|---|---|---|
| 10746 | 0.95 | 0.523816 |
| 10785 | 0.95 | 0.953338 |
| 10785 | 0.94 | 0.002081 |
| 10905 | 0.94 | 0.958213 |

Minimal `N` at `beta = 0.025` (target tail ≥ 0.975): `p_lb = 0.95 → N = 10792` (tail 0.975262);
`p_lb = 0.94 → N = 10912` (tail 0.976670).

Verified on **Python 3.11.5 / SciPy 1.17.1**. All four reference tails reproduce exactly.

## 6. Compute caps

If the required `N` implies more than 20,000,000 episodes or more than 64 GiB, the study fails closed
with `D3B_H4_ASSURANCE_INFEASIBLE_UNDER_COMPUTE_CAP`. Lowering the assurance, the endpoint, the margin
or the target is prohibited.
