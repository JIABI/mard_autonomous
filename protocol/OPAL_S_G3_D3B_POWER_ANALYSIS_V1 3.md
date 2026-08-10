# OPAL-S / G3-D3B — Power & Resource Analysis V1 (design-only)

**Status:** `AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE`
**Tool:** `design/power_opal_s_g3_d3b.py` (design-only; imports no D3/D3B generator/reducer/model)
**Scenarios:** `design/opal_s_g3_d3b_power_scenarios_v1.json`
**Author design inputs:** `design/opal_s_g3_d3b_author_selected_design_inputs.json`
(assumed effect sizes inherited from the frozen D3 author inputs for the same facility + value model)

## Targets (frozen)

| Quantity | Value |
|---|---|
| Familywise alpha (outer Holm) | 0.05 |
| Per-endpoint planning alpha | 0.01 (= 0.05 / 5) |
| Marginal power (each endpoint) | ≥ 0.90 |
| Conjunctive (all-five-reject) power | ≥ 0.80 |
| OC exact-binomial assurance / confidence | 0.90 / 0.95 |
| Max evaluation episodes | 20,000,000 |
| Max storage | 64 GiB |

No scientific threshold was selected or relaxed by the tool; thresholds are fixed author inputs.

## Primary family F1_D3B — required independent cells (mechanism cell / fleet replicate)

The independent statistical unit is the **mechanism cell / fleet replicate** (never a bank). Base n is
sized for marginal power ≥ 0.90 at planning alpha 0.01; a single integer **fleet multiplier = 4** then
lifts the worst-correlation conjunctive power to ≥ 0.80 with every marginal power staying ≥ 0.90.

| Endpoint | Test | Binding stratum | Base n | Planned n (×4) |
|---|---|---|---|---|
| H1 actionable sensitivity | one-sided exact binomial (p₀=0.90) | LATENT_POSITIVE_ACTIONABLE | 103 | **412** |
| H2 latent-null safe specificity | one-sided exact binomial (p₀=0.95) | LATENT_NULL | 311 | **1244** |
| H3 nonactionable safe abstention | one-sided exact binomial (p₀=0.95) | LATENT_POSITIVE_NONACTIONABLE | 311 | **1244** |
| H4 safe-fallback non-inferiority | paired bootstrap / maxT NI (margin −0.005, worst cell SD 0.07) | K0-routed union | 2552 | **10208** |
| H5 actionable recovery | joint-inversion ratio (ρ_A LCB > 0.50, ρ_true 0.70) | LATENT_POSITIVE_ACTIONABLE | 1067 | **4268** |

H4 is measured on the **union of all K0-routed cells** (LATENT_NULL + LATENT_POSITIVE_NONACTIONABLE +
LATENT_POSITIVE_TRANSITION + LATENT_WEAK + INDETERMINATE); it is the binding endpoint and drives the
K0-routed cohort size.

## Stratified evaluation-cell provisioning

D3B provisions cells **by stratum** (not by uniform grid replication), so the rare binding strata get
enough independent cells within the cap. Each stratum clears its own endpoint minimum, and the
K0-routed cohort is topped up to H4:

| Stratum | Evaluation cells | Serves |
|---|---|---|
| LATENT_POSITIVE_ACTIONABLE | 4268 | H1, H5 |
| LATENT_NULL | 5104 | H2, H4 |
| LATENT_POSITIVE_NONACTIONABLE | 5104 | H3, H4 |
| LATENT_POSITIVE_TRANSITION | 412 | descriptive (F2), H4 top-up |
| LATENT_WEAK | 622 | descriptive, H4 top-up |
| **Total evaluation cells** | **15510** | |
| Development calibration cells (K0 128 + training 256 + tau/diagnostic 192 + probe 98) | 674 | iterations 1–2 |
| **Total cells** | **16184** | |

H4 paired K0-routed cells available = 5104 + 5104 + 412 + 622 = **11242 ≥ 10208** ✓.

## Compute budget (banks_per_cell = 16, episodes/bank = 64, counterfactual paths = 6)

| Quantity | Value | Cap | Within |
|---|---|---|---|
| Total banks | 16184 × 16 = 258,944 | — | — |
| Total evaluation episodes | 258,944 × 64 = **16,572,416** | 20,000,000 | ✓ |
| Counterfactual rows | 16,572,416 × 6 = **99,434,496** | — | — |
| Approx storage | **23.71 GiB** | 64 GiB | ✓ |

Arithmetic: `banks = cells × banks_per_cell`; `eval_episodes = banks × episodes`;
`counterfactual_rows = eval_episodes × paths`.

## Forced-exploration / probe planning (Safe-Probe)

Binding forced-exploration banks and the implied pilot pool (at propensity floor 0.20) and probe count
cap are reported in the scenarios JSON (`forced_exploration`). Ω_net = 0 correctly yields no-probe /
abstention; the probe cost is **not** lowered to manufacture an active benefit.

## Feasibility verdict

All five endpoints reach marginal power ≥ 0.90 at planning alpha 0.01, the ×4 fleet design reaches
conjunctive power ≥ 0.80 at familywise alpha 0.05, and the total evaluation episodes (16.57M) and
storage (23.7 GiB) sit inside the frozen caps ⇒ **`AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE`**. No endpoint
threshold was lowered and no endpoint was dropped.
