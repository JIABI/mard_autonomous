# OPAL-S / G3-D3 — Power analysis V3 (conjunctive-power corrected)

Status: **AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE**. Supersedes V2's marginal-only feasibility call. V2 marked the design
feasible on marginal power alone while the Holm JOINT (conjunctive) power at illustrative SEs was
only ~0.44 — that was not acceptable. The author now registers, in addition to marginal power
≥ 0.90 per endpoint at familywise α = 0.05, a **conjunctive power ≥ 0.80** that ALL FOUR F1
endpoints pass simultaneously. This V3 sizes the design to meet BOTH targets WITHOUT relaxing any
scientific margin (only integer fleet replicates are added).

Reproduce:

```bash
python3 design/opal_s_g3_d3_power.py --v3-conjunctive \
  --inputs design/opal_s_g3_d3_author_selected_design_inputs.json \
  --out    design/opal_s_g3_d3_power_scenarios_v3.json
```

## Targets (author-registered)

| target | value |
|---|---|
| marginal power (each F1 endpoint) | ≥ 0.90 |
| conjunctive power (all 4 pass) | ≥ 0.80 |
| familywise α (outer Holm) | 0.05 |
| correlation sensitivity grid | [0.0, 0.3, 0.6] |
| Monte-Carlo replicates | 50000 (deterministic seed 20260901) |

F1 endpoints (unchanged, author values): H1 sensitivity ≥ 0.90, H2 safe-routing specificity
≥ 0.95, H3 PC2 non-inferiority at −ε_max=0.005, H4 PC3 recovery ρ_LCB > 0.50. FPR/MOR are derived
consistency only. No margin relaxed; S/Sp/ρ/ε/α unchanged.

## Result

Solution: fleet multiplier **2×** the marginal-power base n.

| endpoint | required cells |
|---|---|
| H1 sensitivity | 688 |
| H2 safe-routing specificity | 938 |
| H3 PC2 non-inferiority | 4866 |
| H4 PC3 recovery | 2034 |

Conjunctive power by correlation: [(0.0, 0.992), (0.3, 0.992), (0.6, 0.991)]
→ **worst-case conjunctive = 0.9914 ≥ 0.80**; every marginal ≥ 0.90.

Simulation: exact-binomial-calibrated z for H1/H2, paired continuous z for H3, joint-ratio z for
H4, exchangeable Gaussian copula over the correlation grid, outer Holm at α=0.05.

## Compute feasibility

Binding required independent cells = **4866** (H3 worst-case cell SD). A 81-cell grid
replicated **61×** supplies them:

| quantity | value | cap | within |
|---|---|---|---|
| storage | 7.238 GiB | 64 GiB | True |
| eval episodes | 5059584 | 20,000,000 | True |

**Feasible under the compute cap.** No scientific input was relaxed to achieve it.

## Superseded

V1 (`OPAL_S_G3_D3_POWER_ANALYSIS.md`) and V2 (`OPAL_S_G3_D3_POWER_ANALYSIS_V2.md`) are retained as
revision history. This V3 is the operative sizing basis; the operative feasibility status is
`AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE`.
