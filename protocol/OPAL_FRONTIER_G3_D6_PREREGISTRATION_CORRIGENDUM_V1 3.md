# OPAL-FRONTIER G3-D6 — Preregistration Corrigendum V1

**Supersedes** the revoked `READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6` design (see
`governance/OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1.json`). The old D6 design files are preserved
(hash-snapshotted in `governance/OPAL_FRONTIER_G3_D6_PRECORRIGENDUM_V1_HASHES.json`); this corrigendum writes
only NEW paths (`design/frontier_d6/corrigendum_v1/`, `reports/opal_frontier_g3_d6_design_corrigendum_v1/`,
`config/opal_frontier_g3_d6_corrigendum_v1.*`).

No experiment is run. No generator is implemented. No smoke and no validation are executed. The final
validation seed is NOT created here.

## 1. Why the old readiness was invalid

| # | Defect | Correction |
|---|--------|-----------|
| 1 | `CAMPAIGN_CLUSTER_TREATED_AS_IID` — pooled `n_fixtures × M` campaigns into one Clopper–Pearson binomial | **M_primary = 1** fresh campaign per distinct fixture; CP n = number of DISTINCT fixtures (§3) |
| 2 | `TUNING_LOCK_VALIDATION_FIXTURE_OVERLAP` | disjoint partitions, audited overlap == 0 (§5) |
| 3 | `WITH_REPLACEMENT_PARTITION_SAMPLING` | sampling WITHOUT replacement within a study (§5) |
| 4 | `INSUFFICIENT_NULL_TRUTH_FIXTURE_POOL` (~33–90 NULL) | design-power library of 10,000 distinct NULL fixtures (≥10× the largest single-study need) (§9); sampler returns exactly n or fails (§8) |
| 5 | `PLAINTEXT_VALIDATION_SEED_IN_SOURCE` | plaintext removed; old seed revoked; new secret supplied at a future run gate (§11) |
| 6 | `NONDETERMINISTIC_PYTHON_HASH_SEEDS` | SHA-256(canonical-json) seeds, deterministic across processes (§10) |
| 7 | `ASSURANCE_LCB_NOT_COMPUTED` — point == "assurance" | assurance = exact MC Clopper–Pearson LOWER bound, distinct from the point (§13) |
| 8 | `UNUSED_POSITIVE_CALIBRATION_COUNT` | `n_pos_cal = 0` (§6) |
| 9 | `THRESHOLD_SUPPORT_NOT_JUSTIFIED` (`[0,0.02]` grid) | pre-registered ORDER-STATISTIC threshold class (§7) |
| 10 | `VALIDATOR_CHECKED_LABEL_NOT_ASSUMPTIONS` | validator verifies the CP iid conditions numerically, not a string (§19) |

## 2. Primary estimand (unchanged population, precise definition)

Population `CONTINUOUS_MECHANISM_POPULATION_V1` (6 continuous mechanism axes + Dirichlet([2,2,2]) need mix).
Conditional sampling:

```
F ~ P_F( · | regime, oracle_fixed_K = 1 )      # regime ∈ {NULL_OPPORTUNITY, POSITIVE_ACTIONABLE_OPPORTUNITY}
C ~ fresh campaign randomness
D(F,C; τ) = 1{ diagnostic_score(F,C) > τ }
```

- NULL risk: `R0(τ) = P_{F,C}{ D=1 | F ∈ NULL }`.
- Sensitivity: `Sens(τ) = P_{F,C}{ D=1 | F ∈ POSITIVE }`.

**Binding claim (the only one):** `PC1_D6_NULL_RISK_CONTROL` — `UCB_{1−α}( R0(τ̂) ) ≤ 0.05` with α = 0.005.
**Sensitivity is ESTIMATION_ONLY** (a precision target, no ≥0.90 threshold; no lower bound re-registered).

## 3. Primary risk inference: one fixture, one campaign

`M_primary = 1`. Each scientific observation is one independent continuous fixture draw + one fresh campaign +
one binary flag, so `D_i ~ iid Bernoulli(R0(τ))` and exact Clopper–Pearson on the flag count is valid. The
primary CP sample size unit is the **number of distinct fixtures**, never `fixtures × campaigns`. Any `M > 1`
is only a SECONDARY within-fixture variance decomposition (fixture = cluster, cluster-valid inference) and
never enters the primary CP n.

## 4. Threshold-selection rule (frozen before any calibration)

- **Threshold class** `TUNING_SCORE_ORDER_STATISTIC_CLASS`: candidates = sorted unique NULL tuning scores ∪
  {−∞, +∞}; mechanically generated from the tuning scores (no eyeballing a curve).
- **Tuning:** select the lowest τ whose tuning FPR Clopper–Pearson UCB(α=0.005) ≤ 0.05 (maximise sensitivity
  subject to the risk screen). This is a *screen only* — it does not carry the final guarantee.
- **Risk-lock:** apply the single selected τ to an INDEPENDENT NULL lock set; if `UCB(α=0.005) > 0.05` →
  fallback `ALWAYS_FIXED_K / ABSTAIN`, `active_diagnostic = false`. Because lock is independent of tuning,
  conditional on τ the lock CP bound is valid.
- **Validation:** only if locked, evaluate the binding claim on an INDEPENDENT NULL validation set
  (`UCB(α=0.005) ≤ 0.05`). Sensitivity is estimated on an INDEPENDENT POSITIVE set (exact binomial CI, n =
  distinct positive fixtures). τ is never adjusted using validation data.

## 5. Knife-edge / admissibility (assurance-based, not a hardcoded margin)

A binary claim is admissible at design time only if, on the DESIGN-power simulation:

```
point success probability            ≥ 0.90
exact MC Clopper–Pearson LCB(success) ≥ 0.80
coverage-valid inference
```

The literal "lowest τ with UCB ≤ 0.05" would otherwise land the operating `R0` AT the 0.05 limit (a knife-edge:
certification assurance ≈ 0). The design therefore operates at an `R0` with a genuine assurance margin below
0.05; the tuning screen at α=0.005 with a finite tuning set induces that margin. Governance illustrations of
failed margins (ESTIMATION_ONLY): D3B 0.8967 vs 0.90, G_M 0.0199 vs 0.02, D5B 0.9021 vs 0.90. FPR target 0.05
and ε=0.0133 are frozen; sensitivity has no threshold.

## 6. Sample-size units & cost

`M_primary = 1`, banks/campaign = 200, `n_pos_cal = 0`.

```
total_fixtures  = n_null_tuning + n_null_risk_lock + n_null_validation + n_positive_validation
total_campaigns = total_fixtures            (M_primary = 1)
total_banks     = total_fixtures × 200
```

Secondary within-fixture (`M > 1`) cost, if ever used, is reported separately and never enters the primary
readiness.

## 7. Seeds & sealing

Seeds are `int(SHA-256("|".join(namespace, *keys))[:16], 16)` — deterministic across processes; no Python
`hash()`. Three disjoint namespaces (`D6C_DESIGN_POWER_SIMULATION`, `D6C_CALIBRATION`,
`D6C_INDEPENDENT_VALIDATION`). The validation namespace has NO readable seed and NO commitment here; the secret
and its commitment are supplied at the future run gate (no hardware blinding is claimed).

## 8. Final status rule

`READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1` (implementation_permitted = true,
experiment_run_permitted = false) **iff** a candidate design meets assurance-LCB ≥ 0.80, point ≥ 0.90, MC
half-width ≤ registered limit, sensitivity CI half-width ≤ 0.05, fallback ≤ 0.10, disjoint partitions, and
coverage-valid; otherwise `OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_DESIGN_NOT_FEASIBLE` (report the minimum
feasibility boundary; the 0.05 limit and 0.90 sensitivity role are NOT relaxed).
