# OPAL-S / G3-D3 — Power & feasibility analysis V2 (author-specified thresholds)

Status: `AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE`. This V2 supersedes the V1 candidate-scenario report;
V1 (the 103–702 candidate-grid numbers) is retained as superseded design history only. This V2
computes the design at the AUTHOR-SPECIFIED scientific thresholds (2026-07-23), with the
CONSERVATIVE Bonferroni per-endpoint α = α/4 = 0.0125 for F1 planning; the Holm-aware joint
simulation is reported as expected power and NEVER shrinks n below the Bonferroni-planned value.
Design-only: no D3 experiment code, no D2 writes, no threshold selected by the tool.

Reproduce:

```bash
python3 design/opal_s_g3_d3_power.py --author-selected \
  --inputs design/opal_s_g3_d3_author_selected_design_inputs.json \
  --out    design/opal_s_g3_d3_power_scenarios_v2.json
```

## 0. Author-specified scientific inputs (fixed; not chosen by power or D2 performance)

`selection_basis = AUTHOR_SPECIFIED_SCIENTIFIC_UTILITY_AND_SAFETY_TOLERANCE_2026_07_23`,
`not_selected_from_d2_observed_performance = true`, `author_signed = false`.

| Field | Value | Field | Value |
|---|---|---|---|
| g0 | 0.005 | g1 | 0.020 |
| ε_max | 0.005 | r_max | 0.20 |
| ρ_min | 0.50 | α (FWER) | 0.05 |
| S_min | 0.90 | Sp_min | 0.95 |
| p_min | 0.10 | min action-change | 0.10 |
| min net gain | 0.010 | propensity floor | 0.20 |

Derived (arithmetic complements, NOT independent hypotheses): F_max = 1 − Sp_min = 0.05,
M_max = 1 − S_min = 0.10. Future development-calibration outputs (still null): numeric τ, numeric
K0, numeric diagnostic threshold.

## 1. Unified primary F1 (four endpoints, Holm, α = 0.05)

F1 is EXACTLY four independent endpoints; FPR/MOR are derived consistency checks, never
re-counted in Holm.

| # | Endpoint | Limit | Test | Conservative planning α | Required cells |
|---|---|---|---|---|---|
| H1 | sensitivity ≥ 0.90 | one-sided exact CP | 0.0125 | **344** (assumed true 0.95) |
| H2 | safe-routing specificity ≥ 0.95 | one-sided exact CP | 0.0125 | **469** (assumed true 0.98) |
| H3 | PC2 safe fallback NI at −0.005 | bootstrap/maxT | 0.0125 | **199 / 609 / 2433** (cell SD 0.02 / 0.035 / 0.07) |
| H4 | PC3 recovery ρ_LCB > 0.50 | joint Fieller | 0.0125 | **1017 / 255** (G_M = 0.02 / 0.04) |

Planning uses α/4 = 0.0125 per endpoint (Bonferroni), each powered to 0.90. The Holm-aware joint
simulation (exchangeable ρ = 0.3, 20 000 reps) at the illustrative per-endpoint SEs returns a
joint rejection probability of ≈ 0.44 — a reminder that joint success is NOT automatic, which is
exactly why the design is planned at the conservative Bonferroni n and the Holm result may only
raise, never lower, expected power. FPR ≤ 0.05 and MOR ≤ 0.10 are reported as derived consistency.

## 2. Safe-K design table (§B6 three-ε separation)

`ε_max = 0.005`, `r_max = 0.20` ⇒ required `δ_harm(τ,α) ≤ ε_max/r_max = 0.025`, so that
`ε_registry = r_max · δ_harm ≤ 0.005`. τ candidate grid and the FORECAST δ_harm (design
assumption, to be replaced by calibration):

| τ | forecast δ_harm | ε_registry = 0.20·δ_harm | meets ε_max ≤ 0.005 |
|---|---|---|---|
| 0.000 | 0.050 | 0.0100 | no |
| 0.0025 | 0.030 | 0.0060 | no |
| 0.005 | 0.020 | 0.0040 | **yes** |
| 0.010 | 0.012 | 0.0024 | **yes** |
| 0.020 | 0.006 | 0.0012 | **yes** |

At least one τ (≥ 0.005) meets the theorem bound, so Safe-K is feasible WITHOUT relaxing ε or
r_max. Registered rule: if calibration finds NO τ with `r_switch_UCB ≤ 0.20` and `δ_harm ≤ 0.025`,
the policy degrades to **global fixed K0, no switch** — ε and r_max are NEVER raised. Two freezes:
`DESIGN_FREEZE` fixes {τ grid, selection algorithm, r_max, ε_max, fold contract} now;
`DEVELOPMENT_ARTIFACT_FREEZE` fixes {numeric τ, K0, model artifacts} after development iteration 1.
Finite policy class = the 5-point τ grid × {switch, no-switch}; K0 = argmax_k V̂(k) on the
calibration fold; K0/policy-training/τ-calibration/evaluation folds are disjoint; per-bank LCBs are
forbidden for PC2; bounded utility on the D2 v4 operational scale.

## 3. Safe-Probe design table (§B7)

`p_min = 0.10`, min action-change 0.10, min net gain 0.010, propensity floor 0.20. Powered at
α/4 = 0.0125, 0.90:

| Quantity | Value |
|---|---|
| action-change (Bernoulli) explored banks | 78 |
| net-gain (continuous) explored banks (binding) | **311** |
| implied minimum pilot banks (floor 0.20) | **1 555** |
| registered per-probe resource cost | 0.12 |
| probe cost cap = ⌈1.10·311⌉ probes | **343 probes → cost 41.16** |

Cost-cap formula: `1.10 × required_explored_banks × per_probe_cost`, rounded up to an integer
probe count; the 10% margin is design-only and never result-dependent. Stratified randomised
forced exploration with a known propensity ≥ 0.20 floor; a positivity validator and IPW
variance-inflation report are required; development exploration / staged pilot / confirmatory
evaluation data are disjoint; early stop only on safety / cost cap / statistical futility; all
exploration cost enters ARM-STAGED and H*.

## 4. PC4 / H* (estimation objective)

Simultaneous H* relative width ≈ 100% at ΔV = 0.02 and several-fold at weak ΔV; ΔV ≤ 0 →
`NO_FINITE_ADOPTION_H`. PC4 stays a PRIMARY ESTIMATION OBJECTIVE, not an F1 hypothesis.

## 5. Compute budget and feasibility

Independent unit = mechanism cell / fleet replicate. The binding required cell count is the PC2 NI
worst case (cell SD 0.07 → 2 433 cells). A 3×3 = 81-cell grid replicated **31×** (fleet replicates)
supplies 2 511 ≥ 2 433 cells:

| Quantity | Value | Cap | Within cap |
|---|---|---|---|
| storage | 3.68 GiB | 64 GiB | yes |
| eval episodes | 2 571 264 | 20 000 000 | yes |

**Compute is not binding.** With a more realistic cell SD (0.035 → 609 cells) the replication and
cost drop sharply; the 2 433-cell figure is the conservative worst case.

## 6. Development iteration budget

Two development iterations (§0 definition). Iteration 1: diagnostic-threshold + τ calibration on
independent calibration simulations. Iteration 2: forced-exploration pilot-design calibration.
Design-only analytic power (this report) consumes none.

## 7. Feasibility gate

`AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE` — the author-specified thresholds are jointly powerable under
the compute cap (via cheap fleet replication), and Safe-K is feasible at τ ≥ 0.005. The tool did
NOT, and may not, relax ε (0.005), ρ_min (0.50), g1 (0.020), S/Sp (0.90/0.95), the propensity floor
(0.20), or α (0.05). If a future refinement made the design infeasible, the only permitted output
is `D3_AUTHOR_SPECIFIED_DESIGN_POWER_BLOCKED` with a minimal resource/scientific-change
recommendation — never an automatic margin loosening.

## 8. Seeds and determinism

Deterministic seed registry: seeds are a stable hash of study ID + stage, written into every
manifest; no ad-hoc random draws. The design seed used here is 20260901.

## 9. Superseded

V1 (`protocol/OPAL_S_G3_D3_POWER_ANALYSIS.md`, the 103–702 candidate-grid numbers with unadjusted
α=0.05) is retained as revision history only and is NOT the operative sample-size basis.
