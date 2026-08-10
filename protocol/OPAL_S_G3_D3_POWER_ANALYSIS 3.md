# OPAL-S / G3-D3 — Design-stage power & feasibility analysis

Status: `RECOMMENDATION_NOT_FROZEN_AUTHOR_SELECTION_REQUIRED`. This is DESIGN-ONLY analysis. It
reports required sample sizes / MDE / band width / compute for AUTHOR-candidate scientific
thresholds. It does NOT select any threshold, is not a development iteration, runs no D3
experiment code, and writes nothing into any D2 output directory.

Reproduce:

```bash
python3 design/opal_s_g3_d3_power.py \
  --inputs design/opal_s_g3_d3_power_inputs.template.json \
  --out    design/opal_s_g3_d3_power_scenarios.json
python3 design/validate_opal_s_g3_d3_prereg.py
```

Design constants (candidate, not frozen): one-sided α = 0.05, target power/assurance = 0.90,
exact-binomial CP confidence = 0.95. Independent unit for every OC/PC endpoint = **mechanism
cell / fleet replicate** (not banks within a cell); the compute grids below supply cells and
banks-per-cell, and additional independent units come from fleet replicates of each cell.

## 1. Inputs and sources (read-only D2 variance; provenance recorded)

D2 summaries are used ONLY for variance / bounded-outcome / compute calibration — NEVER to choose
g0/g1/ε/ρ_min (those are author scientific decisions).

| Quantity | Value | Source (read-only) | sha256 (prefix) |
|---|---|---|---|
| realized between-bank SD (friction / equal-resource / flex-vs-hard / oracle-regret) | 0.068 / 0.131 / 0.129 / 0.134 | reanalysis_r2 `20_power_and_precision_summary.csv` | `9ab1f70c…` |
| worst-case between-bank SD bound | 0.5 | same | `9ab1f70c…` |
| information-oracle regret (operational, full dev data) | 0.0202, simult [0.0172, 0.0232] | reanalysis_r2 `11_oracle_gap_summary.csv` | `31b13b2c…` |
| realized probe gain SE (Ω) | 0.000298 (point ≈ −0.00053, CONSISTENT_WITH_ZERO) | reanalysis_r2 `31b_probe_realized_gain_ci.csv` | `cd8bcc74…` |

Cell-level SD candidates used below (bank-level SD aggregated over ~16 banks/cell plus a
conservative inflation): 0.02, 0.035, 0.07.

## 2. Blocking author decisions (each must be selected on scientific/facility grounds)

Every field below is `null` in `config/opal_s_g3_d3.template.json` and `AUTHOR_SELECTION_REQUIRED`.
The power consequence is shown so the author can weigh feasibility — but feasibility is NOT the
selection criterion.

| Field | Meaning | Candidate range explored | Power/cost consequence |
|---|---|---|---|
| `g0` | max negligible routing headroom | 0.0025 / 0.005 / 0.01 | sets NULL boundary + ρ denominator gate |
| `g1` | min scientifically meaningful opportunity | 0.01 / 0.02 / 0.04 | smaller g1 ⇒ more POSITIVE cells but harder separation |
| `ε_max` | max acceptable fallback harm (PC2) | 0.0025 / 0.005 / 0.01 | tighter ε ⇒ steeply more cells (§4) |
| `ρ_min` | min meaningful recovery (PC3) | 0.25 / 0.50 | higher ρ_min + low headroom ⇒ infeasible n (§5) |
| `S_min` / `Sp_min` | sensitivity / safe-routing specificity | 0.80/0.90 ; 0.90/0.95 | higher target ⇒ more cells (§3) |
| `F_max` / `M_max` | false-positive / missed-opportunity caps | 0.10 explored | binding cell counts (§3) |
| `r_max` | pre-freeze switch-rate cap (ε_registry) | author | fixes the theorem bound; NOT tuned to data |
| `min_action_change` / `min_net_gain` | Safe-Probe detection targets | 0.10–0.15 / 0.005–0.01 | net-gain drives pilot size (§6) |
| `α` | familywise error rate | 0.05 explored | Holm allocation across F1 |
| PC4 H interval (optional) | only if PC4 is a hypothesis | — | default: PC4 is an estimation objective (§7) |

## 3. PC1 diagnostic OC — required independent cells (one-sided exact binomial)

At assurance 0.90, CP confidence 0.95:

| Endpoint (candidate target, assumed true rate) | Required cells |
|---|---|
| Sensitivity ≥ 0.80 (true 0.90) | 112 |
| Sensitivity ≥ 0.90 (true 0.95) | 239 |
| Safe-routing specificity ≥ 0.90 (true 0.97) | 103 |
| Safe-routing specificity ≥ 0.95 (true 0.99) | 153 |
| False-positive ≤ 0.10 (true 0.03) | 103 |
| Missed-opportunity ≤ 0.10 (true 0.03) | 103 |

Interpretation: even the least demanding OC target needs ~100 independent cells PER binding
stratum (NULL and POSITIVE separately). A 45–81-cell single grid pass is under-powered at cell
independence; the shortfall is covered by fleet replicates of each cell (compute is cheap — §8).

## 4. PC2 safe-fallback non-inferiority — required cells

One-sided NI, true effect 0, margin −ε_max:

| ε_max | cell SD | Required cells |
|---|---|---|
| 0.0025 | 0.02 | 549 |
| 0.005 | 0.02 | 138 |
| 0.005 | 0.035 | 420 |
| 0.01 | 0.035 | 105 |
| 0.01 | 0.07 | 420 |

Tightening ε_max from 0.01→0.0025 at fixed SD raises n ≈ 16× (∝ 1/ε²). This is a genuine
scientific/precision trade-off for the author, NOT a knob to loosen for power.

## 5. PC3 opportunity-recovery ratio — required cells (joint/Fieller forecast)

Denominator (oracle headroom G_M) gates the estimand; low headroom is expensive:

| ρ_min | ρ_true | G_M (headroom) | Required cells |
|---|---|---|---|
| 0.25 | 0.50 | 0.02 | 399 |
| 0.25 | 0.50 | 0.04 | 100 |
| 0.50 | 0.70 | 0.04 | 176 |
| 0.50 | 0.70 | 0.02 (low headroom) | 702 |

The `UNDEFINED_INSUFFICIENT_ORACLE_HEADROOM` gate is essential: as G_M→0 the required n diverges,
so PC3 is only meaningfully powered in cells with real oracle headroom (G_M ≳ g1).

## 6. Safe-Probe forced exploration — pilot size (Bernoulli + continuous)

Both a Bernoulli action-change detection and a continuous minimum-net-gain detection are powered;
the net-gain endpoint binds:

| Scenario (Δaction, Δnet-gain, floor) | action-change banks | net-gain banks (binding) | implied min pilot banks |
|---|---|---|---|
| 0.15 / 0.010 / 0.20 | 49 | 215 | 1075 |
| 0.10 / 0.005 / 0.20 | 78 | 857 | 4285 |
| 0.10 / 0.005 / 0.10 | 78 | 857 | 8570 |

The continuous net-gain detection dominates pilot size; halving the detectable net gain roughly
quadruples the explored-bank requirement, and a lower propensity floor multiplies the pilot pool.
All exploration cost is charged to ARM-STAGED and H*.

## 7. PC4 / H* — simultaneous-band width forecast

| Scenario (ΔV_per-deploy, cost diff) | H* | Status | Relative simultaneous width |
|---|---|---|---|
| 0.02 / 20 | ~1000 | FINITE_FORECAST | ~1.02 (±100%) |
| 0.005 / 20 | ~4000 | FINITE_FORECAST | ~4.09 (±400%) |
| −0.001 / 20 | — | `NO_FINITE_ADOPTION_H` | — |

Even in the favourable ΔV=0.02 case the simultaneous relative width is ~100%; at weak ΔV it is
several-fold. **This is why PC4 is registered as a PRIMARY ESTIMATION OBJECTIVE by default, not a
superiority hypothesis** — the design cannot pin H* to a narrow band at realistic cell counts. If
the author insists on PC4 as a hypothesis, §B11 of the prereg requires registering a facility H
interval, a finite-boundary criterion, and a maximum acceptable relative width before freeze.

## 8. Environment grid and compute budget

| Grid | cells | banks | eval episodes | storage (GiB) | within cap |
|---|---|---|---|---|---|
| 2×2 (45 cells, 16 bpc) | 45 | 720 | 46 080 | 0.07 | yes |
| 3×3 (81 cells, 16 bpc) | 81 | 1 296 | 82 944 | 0.12 | yes |
| 3×3 (81 cells, 24 bpc) | 81 | 1 944 | 186 624 | 0.27 | yes |

Compute cap: 64 GiB storage / 2×10⁷ eval episodes. **Compute is NOT the binding constraint** —
all grids are far under cap. The binding constraints are the required INDEPENDENT-UNIT counts
(§3–§6): to reach ~100–700 cells the grid must be replicated as fleet replicates, which is cheap.

## 9. Development iteration budget

Two development iterations maximum (per the §0 iteration definition: one pre-hashed,
non-partially-restartable calibration/pilot-design batch each). Recommended use: iteration 1 =
diagnostic-threshold + τ calibration on independent calibration simulations; iteration 2 =
forced-exploration pilot-design calibration. Design-only analytic power (this report) does not
consume the budget.

## 10. Feasible / infeasible design combinations

- **Feasible** (cheaply, via fleet-replicated cells): PC1 OC at S_min ≤ 0.90; PC2 at ε_max ≥ 0.005
  with cell SD ≤ 0.035; PC3 at ρ_min = 0.25 with G_M ≥ 0.04; forced exploration at Δnet-gain ≥ 0.01.
- **Expensive / borderline**: ε_max = 0.0025 (≈550 cells); ρ_min = 0.50 at low headroom (≈700
  cells); Δnet-gain = 0.005 with floor 0.10 (≈8 600 pilot banks).
- **Structurally undefined** (not an infeasibility to fix by more n): PC3 in cells with G_M below
  the denominator gate → `UNDEFINED_INSUFFICIENT_ORACLE_HEADROOM`; H* when ΔV ≤ 0 →
  `NO_FINITE_ADOPTION_H`.

No single combination is impossible under the compute cap, so the report does NOT emit
`D3_PREREG_POWER_DESIGN_BLOCKED`. It emits `RECOMMENDATION_NOT_FROZEN_AUTHOR_SELECTION_REQUIRED`.

## 11. Recommended design region (NOT frozen)

`RECOMMENDATION_NOT_FROZEN_AUTHOR_SELECTION_REQUIRED`. A region that is jointly powered at modest
fleet-replication and leaves scientific margins for the author to accept or reject:

- S_min = 0.90, Sp_min = 0.95, F_max = M_max = 0.10 → ~150–240 cells/stratum;
- ε_max = 0.005 (cell SD ≤ 0.035) → ~420 cells; or ε_max = 0.01 → ~105 cells;
- ρ_min = 0.25, restricted to cells with G_M ≥ g1 ≈ 0.04 → ~100 cells;
- forced exploration Δaction ≥ 0.10, Δnet-gain ≥ 0.01, floor 0.20 → ~1 075 pilot banks;
- PC4 as an estimation objective (simultaneous H* bands reported, not gated).

This region is a SUGGESTION for the author to evaluate on scientific/facility grounds; it is not a
selection and confers no freeze.

## 12. Blocking author-decision table (mirror of JSON `author_decision_blockers`)

| Field | Basis required | Status |
|---|---|---|
| g0, g1 | routing-headroom / opportunity utility scale | AUTHOR_SELECTION_REQUIRED |
| ε_max, r_max | acceptable fallback harm / switch-rate cap | AUTHOR_SELECTION_REQUIRED |
| ρ_min | meaningful recovery floor | AUTHOR_SELECTION_REQUIRED |
| S_min, Sp_min, F_max, M_max | deployment-diagnostic OC | AUTHOR_SELECTION_REQUIRED |
| min_action_change, min_net_gain | Safe-Probe detection targets | AUTHOR_SELECTION_REQUIRED |
| α | familywise error rate | AUTHOR_SELECTION_REQUIRED |
| PC4 H interval | only if PC4 is a hypothesis | OPTIONAL |

Until every non-optional field is author-selected on scientific grounds, the study status remains
`READY_FOR_AUTHOR_SELECTION_OF_D3_DESIGN_INPUTS` and no bundle is frozen, no D3 runner exists, and
no experimental data has been generated.
