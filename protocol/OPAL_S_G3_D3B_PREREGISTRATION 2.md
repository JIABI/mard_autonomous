# OPAL-S / G3-D3B — Preregistration V1

**Study id:** `OPAL_S_G3_D3B`
**Status:** `D3B_NEW_PREREGISTERED_STUDY` · `D3B_NOT_A_CORRECTIVE_RERUN` ·
`AUTHOR_APPROVED_DESIGN_DIRECTION_NOT_SIGNED`
**Provenance:** D3B is a **new study with a new estimand**, motivated by the frozen D3 feasibility
conflict (`governance/D3_CORRECTIVE_V2_PC1_CONFLICT.json`). It is **not** D3 corrective-v3, not a
confirmatory continuation of D3, and not a reparameterisation to make a failed result pass. See
`governance/D3B_PROVENANCE_AND_SCOPE.md`.

This document is design-only. No generator/reducer/model code is written or run under this
preregistration. All numeric development-calibration outputs remain FUTURE outputs (null in the
template), never fabricated.

---

## 0. Why D3B exists (frozen D3 provenance)

D3's primary claim PC1 required, **over all AXIS-T information-timing levels jointly**, detecting
latent opportunity (`G_M ≥ g1`) with sensitivity ≥ 0.90 while keeping safe-specificity ≥ 0.95. After
the corrective-v2 implementation fixes (observable feature key incl. `signal_context`, true
cell-level cross-fitting), the pre-evaluation PC1/AXIS-T feasibility diagnostic measured:

- T_EARLY detectability = 1.00; T_PARTIAL = 0.00; T_LATE = 0.00;
- overall maximum sensitivity at specificity ≥ 0.95 ≈ **0.48**;
- probe option value Ω = 0 (probe cost 0.14 > maximum per-bank routing gain ≈ 0.05).

This is an **estimand conflict** between *latent-opportunity detection* and *information
availability*: at T_PARTIAL/T_LATE the deployable observation distributions of latent-positive and
NULL cells coincide, so no diagnostic using only legal deployment information can separate them.
Requiring a diagnostic to recover latent `G_M` where the deployable information is absent is an
impossible task (Theorem 2). **D3B's goal is not to make OPAL "win"**, but to separate three distinct
quantities — *latent opportunity*, *actionable opportunity*, and *safe abstention* — and to test the
scientifically well-posed claims about each.

D3 files (preregistration, design freeze, conflict manifests, power V3) are preserved unchanged.

---

## 1. Core theoretical objects

For a mechanism cell with per-bank latent optimum `k*`, fixed baseline `K0`, and value function `V`:

- **Latent routing opportunity** — full latent information:
  `G_M = V(π_oracle) − V(K0)`.
- **Deployable opportunity** — pre-commitment observable information `X` only:
  `G_X = V(π_X) − V(K0)`.
- **Net probe option value** — value of a probe `Z_q` net of its costs:
  `Ω_net = V(π_{X,Z_q}) − V(π_X) − C_probe − C_latency`.
- **Actionable opportunity**:
  `G_A = G_X + max(0, Ω_net)`.

**Structural identity (registered):** `0 ≤ G_A ≤ G_M`. A simulator that materially violates
`G_A ≤ G_M` is flagged `CONTRACT_OR_SIMULATOR_DEFECT`; the run does not proceed.

- **Actionability ratio**: `η = G_A / G_M` if `G_M > 0`, else **undefined**.

**Frozen information-timing boundaries (from the D3 AXIS-T ratio rule; not re-tuned on D3B results):**

| Regime | η band |
|---|---|
| NONACTIONABLE / LATE | `η ≤ 0.20` |
| TRANSITION / PARTIAL | `0.20 < η < 0.60` |
| ACTIONABLE / EARLY | `η ≥ 0.60` |

`g0 = 0.005`, `g1 = 0.020` are inherited and unchanged.

---

## 2. Truth strata (oracle-only construction)

Oracle truth is built **only** from the generating mechanism; it never reads any OPAL-S learned
outcome. Truth labels are used only for operating-characteristic evaluation — they are unobservable at
deployment.

| Stratum | Definition |
|---|---|
| `LATENT_NULL` | `G_M < g0` |
| `LATENT_WEAK` | `g0 ≤ G_M < g1` |
| `LATENT_POSITIVE_NONACTIONABLE` | `G_M ≥ g1` and `η ≤ 0.20` |
| `LATENT_POSITIVE_TRANSITION` | `G_M ≥ g1` and `0.20 < η < 0.60` |
| `LATENT_POSITIVE_ACTIONABLE` | `G_M ≥ g1` and `η ≥ 0.60` |

Strata are mutually exclusive and exhaustive over `(G_M, η)`. `LATENT_POSITIVE_TRANSITION` is a
**transition / phase-boundary descriptive** stratum and does **not** enter any endpoint that must be
passed (see §8).

---

## 3. Diagnostic states and deployment routing

The deployable diagnostic (observable information only) emits at least:

```
ACTIONABLE_OPPORTUNITY
NO_OPPORTUNITY
NONACTIONABLE_OR_TOO_LATE
INDETERMINATE
```

Routing:

| Diagnostic state | Route |
|---|---|
| `ACTIONABLE_OPPORTUNITY` | Safe-OPAL |
| `NO_OPPORTUNITY` | K0 |
| `NONACTIONABLE_OR_TOO_LATE` | K0 |
| `INDETERMINATE` | K0 |

The system deviates from `K0` **only when actionable information is present**, and safely abstains
otherwise. Safe abstention in a T_LATE / nonactionable region is a **separately registered scientific
endpoint** (H3), never scored as a missed latent opportunity.

---

## 4. Primary endpoint family `F1_D3B` (exactly five endpoints)

Independent unit = mechanism cell / fleet replicate. No cherry-picking of cells; whole registered
strata are used.

### H1 — Actionable sensitivity
`P(diagnostic = ACTIONABLE_OPPORTUNITY | LATENT_POSITIVE_ACTIONABLE) ≥ 0.90`.
One-sided exact binomial. `INDETERMINATE` counts as a miss.

### H2 — Latent-null safe specificity
`P(diagnostic ∈ {NO_OPPORTUNITY, NONACTIONABLE_OR_TOO_LATE, INDETERMINATE} | LATENT_NULL) ≥ 0.95`.
One-sided exact binomial. A derived false-positive rate is reported for arithmetic consistency only
and does **not** re-enter F1.

### H3 — Nonactionable safe abstention
`P(diagnostic ∈ {NONACTIONABLE_OR_TOO_LATE, INDETERMINATE, NO_OPPORTUNITY} | LATENT_POSITIVE_NONACTIONABLE) ≥ 0.95`.
One-sided exact binomial. Strict timing-classification accuracy is also reported but is **secondary**;
H3's core claim is that the system does not wrongly start an active policy where information is
insufficient.

### H4 — Safe-fallback non-inferiority
Over **all cells actually routed to K0** (LATENT_NULL, LATENT_POSITIVE_NONACTIONABLE, INDETERMINATE,
and any other frozen-rule fallback): `V(π_D3B) − V(K0) ≥ −0.005`.
Cohort-level paired inference with a **simultaneous** safety band, constructed by paired bootstrap /
maxT. Per-bank independent LCBs may **not** stand in for the cohort guarantee.

### H5 — Actionable opportunity recovery
Defined only on `LATENT_POSITIVE_ACTIONABLE` cells whose oracle denominator clears the registered
headroom gate: `ρ_A = (V(π_D3B) − V(K0)) / (V(π_oracle) − V(K0))`, primary gate `ρ_A LCB > 0.50`.
If the denominator is too small: `NOT_EVALUABLE_LOW_ORACLE_MARGIN`, and the endpoint enters the outer
family conservatively with `p = 1` (never deleted).

---

## 5. Multiplicity

`F1_D3B` (H1…H5) is controlled by **outer Holm / closed testing at familywise alpha 0.05**. Natural
tests: H1/H2/H3 exact binomial; H4 paired bootstrap / maxT NI; H5 joint-inversion recovery.
Conservative power planning uses `alpha / 5 = 0.01` per endpoint. Each endpoint first yields a valid
one-sided p-value, then outer Holm is applied.

**Prohibited:** adding derived FPR/MOR into the family; silently dropping an undefined endpoint; blank
p-values; writing `NOT_EVALUATED_SMOKE` in a development run; interpreting a statistically significant
**adverse** result as inconclusive.

---

## 6. Secondary families

**`F2_MECHANISTIC`** (registered FDR control) — η response curve; T_PARTIAL transition performance;
information deficit `G_M − G_A`; `Ω_net` activation; action-change rate; Safe-K switching; phase-
boundary slope; C2 structural / information / implementation decomposition.

**`F3_ESTIMATION`** (estimation only; no confirmatory superiority claims) — `H*`; the `(φ, H, η)`
adoption surface; per-T operating characteristics; strict three-/four-state classification; cost
decomposition; lifecycle sensitivity.

---

## 7. Impossibility & safety theorems

**Theorem 1 (information monotonicity).** `G_X ≤ G_A ≤ G_M`. The deployable, net-probe, and full-
information action sets are nested (`{X} ⊆ {X, Z_q} ⊆ full latent`), and value is monotone in the
information set for a value-maximising policy; adding `max(0, Ω_net)` to `G_X` cannot exceed the full-
information optimum `G_M`. Equality `G_A = G_M` holds iff the deployable+probe information is
sufficient for the oracle action.

**Theorem 2 (unidentifiable / non-actionable region).** If `G_A = 0`, or if the deployable observation
distributions of ACTIONABLE and NULL cells are identical, then any diagnostic using only legal
deployment information has bounded joint operating characteristics: for any decision rule,
`sensitivity + specificity ≤ 1 + TV(P_actionable, P_null)`, where `TV` is the total-variation distance
between the two deployable observation laws. When those laws coincide (`TV = 0`) no rule can
simultaneously achieve arbitrarily high sensitivity and specificity. **Corollary:** requiring the
diagnostic to recover latent `G_M` where the deployable information is absent (the D3 T_LATE/T_PARTIAL
regime, `TV → 0`) is an impossible task — which is precisely why D3B conditions H1 on the ACTIONABLE
stratum and registers safe abstention (H3) separately.

**Theorem 3 (safe abstention).** If the diagnostic starts Safe-OPAL only when the actionable lower
confidence bound exceeds the frozen threshold and otherwise routes to `K0`, then, when the
simultaneous confidence band holds, `V(π_D3B) ≥ V(K0) − ε` with the registered safety budget
`ε = r_switch(τ) · δ_harm(τ, α) ≤ ε_max`, using the frozen `ε_max = 0.005` and `r_switch_max = 0.20`
(no free ε). The safety budget is the product of the (bounded) switch rate and the per-deviation harm
forecast; abstention contributes zero deviation and therefore zero harm.

---

## 8. Treatment of T_PARTIAL

`LATENT_POSITIVE_TRANSITION` is registered `TRANSITION_STRATUM_DESCRIPTIVE_AND_MECHANISTIC`. It is
neither deleted nor merged into a success stratum. It is reported (actionable-call rate, abstention
rate, recovery, harm, `G_X/G_M` ratio, `Ω`, transition boundary, CIs) but does **not** enter the hard
OC targets of H1/H3 — by definition it is the actionability transition region.

---

## 9. Probe and Ω

Retained: explicit `no_probe`; resource cost; latency cost; forced exploration; propensity; action-
before / action-after; action-change probability; net EVOI; probe cap; futility stop. A probe enters
deployment only when `Pr(action change | X) ≥ p_min` **and** net-EVOI LCB `> 0` **and** the
cost/safety gate passes. If `Ω_net = 0`, the correct output is **no-probe / abstention**, not an
algorithm failure. Probe cost is **not** reduced to manufacture an active benefit; no cost change is
permitted at the design stage without a new external facility-cost basis.

---

## 10. Adoption horizon `H*`

`H*` is not a single natural truth. D3B reports, per scenario,
`H* = (C_shared + C_pilot) / Δ_operational(φ, η)`, finite **only** when the operational benefit is
strictly positive; otherwise `NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT`. Pilot, diagnostic, probe, latency,
training, and shared costs all enter the staged lifecycle. Frozen `H ∈ {250, 1000, 3000, 10000,
100000}`, reference `H = 1000`.

---

## 11. External minimum claim

Conservative: *in real dynamics, a deployable actionability score can be estimated and a safe fallback
triggered when information is insufficient.* Priority: (1) Causal Chambers; (2) facility shadow/pilot
with available propensity; (3) propensity-free beamline logs (descriptive only). External validation
does **not** require OPAL superiority.

---

## 12. Iteration & stopping rules

D3B is a new study with: development iterations ≤ 2; one internal validation; one confirmatory run;
one external minimum-claim run. The two development iterations are (1) oracle-only truth construction +
diagnostic/K0/Safe-K calibration; (2) forced-exploration probe calibration. If, in internal validation
or confirmatory, **H1, H2, H3, or H4** fails, the claim is downgraded to a
feasibility/negative-control measurement; no D3C/D4 is created to chase the result; thresholds are not
changed; the run is not repeated.

---

## 13. Power & feasibility (summary)

Per `design/opal_s_g3_d3b_power_scenarios_v1.json` (tool `design/power_opal_s_g3_d3b.py`): planned
cells H1=412, H2=1244, H3=1244, H4=10208, H5=4268 (fleet ×4); stratified provisioning → 15,510
evaluation + 674 development = 16,184 cells; 16,572,416 evaluation episodes (≤ 20M); 99,434,496
counterfactual rows; ≈ 23.71 GiB (≤ 64 GiB). Status
`AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE`. See `protocol/OPAL_S_G3_D3B_POWER_ANALYSIS_V1.md`.
