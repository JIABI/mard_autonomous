# D3B — Provenance & Scope

## Governance status

```
D3_FROZEN_AS_FEASIBILITY_CONFLICT
D3B_NEW_PREREGISTERED_STUDY
D3B_NOT_A_CORRECTIVE_RERUN
AUTHOR_APPROVED_DESIGN_DIRECTION_NOT_SIGNED
```

D3B is **not** D3 corrective-v3, **not** a confirmatory continuation of D3, and **not** a
reparameterisation to make a failed D3 result pass. It is a new study with a **new estimand** —
actionable opportunity — motivated by, but scientifically distinct from, D3.

## What D3 required, and what was actually measured (honest record)

- **D3 PC1 requirement:** over **all** AXIS-T information-timing levels jointly, detect latent
  opportunity (`G_M ≥ g1`) with sensitivity ≥ 0.90 while keeping safe-specificity ≥ 0.95.
- After the corrective-v2 implementation fixes (observable feature key now includes `signal_context`;
  true cell-level cross-fitting), the pre-evaluation PC1/AXIS-T feasibility diagnostic measured:
  - **T_EARLY detectability = 1.00**
  - **T_PARTIAL = 0.00**
  - **T_LATE = 0.00**
  - **overall maximum sensitivity at specificity ≥ 0.95 ≈ 0.48**
  - **Ω = 0** (probe cost 0.14 > maximum per-bank routing gain ≈ 0.05)
- Therefore D3's PC1 is an **estimand conflict between latent-opportunity detection and information
  availability**: at T_PARTIAL/T_LATE the deployable observation distributions of latent-positive and
  NULL cells coincide, so no diagnostic using only legal deployment information can separate them.

The D3 conflict is preserved as feasibility evidence (`governance/D3_CORRECTIVE_V2_PC1_CONFLICT.json`,
`governance/D3_CORRECTIVE_V1_CALIBRATION_FAILURE_MANIFEST.json`,
`governance/D3_INVALID_IMPLEMENTATION_RUN_MANIFEST.json`). None of these is modified by D3B.

## D3B's scientific goal

D3B does **not** try to make OPAL "win". It **separates three distinct quantities**:

1. **latent opportunity** (`G_M`) — what a full-information oracle could gain;
2. **actionable opportunity** (`G_A = G_X + max(0, Ω_net)`) — what a deployable policy could gain using
   only pre-commitment observable information plus a net-positive probe;
3. **safe abstention** — routing to `K0` when actionable information is insufficient,

and tests well-posed claims about each (H1 actionable sensitivity, H2 latent-null specificity, H3
nonactionable safe abstention, H4 safe-fallback non-inferiority, H5 actionable recovery). Safe
abstention in a T_LATE / nonactionable region is a **separately registered endpoint (H3)**, never
scored as a missed latent opportunity.

## Immutable / preserved (D3B must not touch)

```
D1 (all)                                     — 37/37 immutable
D2 (all, incl. raw fingerprint + freezes)
outputs/opal_s_g3_d3_development             — invalid run (preserved)
outputs/opal_s_g3_d3_development_corrective_v1 — v1 calibration-failure partial (preserved)
protocol/OPAL_S_G3_D3_PREREGISTRATION.md
protocol/OPAL_S_G3_D3_POWER_ANALYSIS_V2.md
design/opal_s_g3_d3_power_scenarios_v3.json
governance/D3_DESIGN_FREEZE_MANIFEST.json
governance/D2_V4_CORRECTED_FREEZE_MANIFEST.json
governance/D3_CORRECTIVE_V2_PC1_CONFLICT.json
governance/D3_CORRECTIVE_V1_CALIBRATION_FAILURE_MANIFEST.json
```

Frozen scientific quantities (`g0=0.005, g1=0.020, S_min=0.90, Sp_min=0.95, epsilon_max=0.005,
r_max=0.20, rho_min=0.50, p_min=0.10, min_action_change=0.10, min_net_gain=0.010,
propensity_floor=0.20, tau_grid, diagnostic threshold grid 0.000..0.060 step 0.001, H scenarios, cost
contract, power-V3 sample sizes) and the AXIS-T η boundaries (0.20 / 0.60) are **not** changed by D3B,
and were **not** re-tuned in response to D3 results.

## What this task did and did NOT do

- **Did:** froze the D3 conflict as feasibility evidence; wrote the D3B theory + preregistration +
  machine-readable template; produced a design-only power tool + scenarios + feasibility report; wrote
  the author design-input record; ran design-only tests; and (on full consistency) froze the D3B
  design.
- **Did NOT:** write any D3B generator/reducer/model; run any D3B smoke/development; modify D1/D2/D3;
  create a corrective-v3; or raise information quality / lower any scientific threshold based on D3
  results.

The only next step is a **separate D3B implementation prompt**.
