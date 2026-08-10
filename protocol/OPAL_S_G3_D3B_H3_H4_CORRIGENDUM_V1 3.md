# OPAL-S / G3-D3B — H3/H4 Implementation & Power Corrigendum V1

**Authorization:** `D3B_H3_H4_IMPLEMENTATION_AND_POWER_CORRIGENDUM_V1` · `AUTHOR_APPROVED_NOT_SIGNED`
**Scope:** narrow implementation-contract + power-allocation correction. **No** primary endpoint,
scientific threshold, truth stratum, value model, probe cost, or H-scenario is changed.

## 1. H3 implementation-contract defect

H3 (nonactionable safe abstention ≥ 0.95 on `LATENT_POSITIVE_NONACTIONABLE`) is a **frozen primary
endpoint**, but the authoritative calibrator `d3b_diagnostic.calibrate` took only `S_min` and `Sp_min`;
`generate_d3b` never passed `abstention_min`. The selected diagnostic threshold therefore guaranteed
only H1 and H2. Consequently the observed H3 false-activation rate in the preserved run
(abstention 683/5104) is an **implementation-contract artefact, not a compliant algorithmic result**,
and that F1 table must not be used for any claim.

**Fix.** Candidate eligibility now requires all three frozen OC targets simultaneously on the
INDEPENDENT calibration cells:

```
calib actionable sensitivity        >= S_min          = 0.90
calib latent-null safe specificity  >= Sp_min         = 0.95
calib nonactionable safe abstention >= abstention_min = 0.95
```

Safe abstention is `state != ACTIONABLE_OPPORTUNITY` (INDETERMINATE, NONACTIONABLE_OR_TOO_LATE and
NO_OPPORTUNITY are all safe; only ACTIONABLE_OPPORTUNITY is an H3 failure). `hetero_thresh` only splits
the three non-actionable states and can never make a cell ACTIONABLE.

**Deterministic selection** (minimal mechanical extension of the existing rule): exclude any candidate
failing H1/H2/H3 → maximise `H1+H2+H3` → tie: narrower `tau_high-tau_low` → tie: smaller `tau_high` →
tie: larger `tau_low`. All tie-breaks are recorded. The threshold is **computed**, never hardcoded, and
is selected **only** from K0-selection / policy-training / calibration cells — never from evaluation
outcomes.

**Feasibility (calibration cells only).** Recomputing the frozen grid on the preserved calibration
ledger shows eligible candidates exist (`tau_high` ∈ {0.005, 0.006, 0.007, 0.008}); the rule selects
`tau_low=0.004, tau_high=0.005` with calibration H1=0.974, H2=1.000, H3=1.000. This fact is used only
to confirm the corrected implementation contract is satisfiable.

## 2. H4 power-allocation defect

H4's analysis population is **the cells actually routed to K0**. The original allocation treated the
*eligible strata count* (`LATENT_NULL 5104 + LATENT_POSITIVE_NONACTIONABLE 5104 = 10208`) as if it
were the *actually-K0-routed* count. At the registered minimum safe-routing rates (H2 ≥ 0.95,
H3 ≥ 0.95) the guaranteed K0-routed cohort is only `10208 × 0.95 = 9698 < 10208`.

**Purely arithmetic top-up** (no endpoint, margin, test or required-n change):

```
required K0-routed cells          = 10208            (unchanged)
registered minimum routing rate   = 0.95             (unchanged)
required eligible cells           = ceil(10208/0.95) = 10746
previous eligible cells           = 5104 + 5104      = 10208
top-up                            = 538  (+269 LATENT_NULL, +269 LATENT_POSITIVE_NONACTIONABLE)
```

**Corrected evaluation allocation**

| Stratum | Cells |
|---|---|
| LATENT_POSITIVE_ACTIONABLE | 4268 |
| LATENT_NULL | 5373 |
| LATENT_POSITIVE_NONACTIONABLE | 5373 |
| LATENT_POSITIVE_TRANSITION | 412 |
| LATENT_WEAK | 622 |
| **evaluation cells** | **16048** |
| development cells | 674 |
| **total cells** | **16722** |

`banks = 16722 × 16 = 267552` · `episodes = 267552 × 64 = 17,123,328` (< 20,000,000) ·
`counterfactual rows = 17,123,328 × 6 = 102,739,968` · `storage ≈ 24.49 GiB` (< 64 GiB).
Minimum guaranteed K0-routed cells `= 10746 × 0.95 = 10208.7 ≥ 10208` ✓.

The top-up count was fixed **before** any corrected evaluation result was observed.

## 3. H4 inference rule (unchanged endpoint, enforced population)

H4 is computed on the **actually K0-routed** cells only — never a truth-based cohort, never duplicated
rows. The reducer reports `actual_K0_routed_n`, `required_n=10208`, `meets_power`, `mean_delta`, `SE`,
`LCB`, `margin=-0.005`, bootstrap p-value and status. If `actual_K0_routed_n < 10208` the endpoint is
`H4_UNDERPOWERED_ACHIEVED_COHORT` and **F1 = FAIL** — a zero-variance result can **not** bypass the
sample-size contract. The canonical cell-level resample plan includes the top-up cells.

## 4. H3 inference

H3 uses all `LATENT_POSITIVE_NONACTIONABLE` evaluation cells (5373) with a one-sided exact binomial
(`H0: abstention ≤ 0.95`), reporting n, count, rate, exact lower bound, one-sided p, Holm-adjusted p,
false-activation rate and the state breakdown. If H3 still fails after the contract correction, that is
a **scientific result** (`H3_FAIL_AFTER_CONTRACT_CORRECTION`) — no further threshold tuning and no
additional corrective run.

## 5. What is NOT changed

H1–H5 definitions; 0.90 / 0.95 / −0.005 / 0.50; g0=0.005, g1=0.020; η bands 0.20/0.60; truth strata;
value model; costs; probe cost; H scenarios; required H4 n=10208. The corrected run remains
`DEVELOPMENT_NOT_CONFIRMATORY`. The preserved original run is never deleted, overwritten or rerun.
