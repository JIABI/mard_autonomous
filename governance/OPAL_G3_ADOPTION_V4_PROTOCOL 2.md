# OPAL-G3 D2 Adoption-v4 Protocol (method_schema OPAL-G3-D2-ADOPTION-v4)

**Status:** development-derived, `author_signed=false`, `DEVELOPMENT_ONLY_NOT_CONFIRMATORY`. Nothing here
overwrites the historical H=100000 development run, the V1 contract, the v3 configs/readiness, or any
prior output. Baseline hashes of all immutable history are recorded in
`governance/adoption_v4_baseline_hashes.json` and re-verified at the end of every adoption-v4 run.

## 1. Deployment-amortization contract V2 (H reference = 1000)
`governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json` (SHA-256 `4cc61b11b486734b988ba6c65a44accfbffe4feca2c8e93dd54f785c5ea219c2`, distinct from V1).
- `primary_reference_H = 1000` — the future-IV **campaign-level** reporting anchor, externally anchored to
  the annual allocated-proposal/campaign order of magnitude (ESRF 989, Diamond 1312 awarded proposals/yr).
  It is **not** selected from any C1/C4/C5/C7 outcome.
- Shared model pool: training `2737.152` + characterization `108.0` = `2845.152`; per deployment at the
  reference H = `2.845152`.
- Empirical-distribution rule (reserved, not auto-enabled): expected shared cost `= C_shared · E(1/H)`,
  never `C_shared / E(H)`.

## 2. H-scenario registry (`governance/H_SCENARIO_REGISTRY_V1.csv`) — fixed, unweighted sensitivity
| H | scenario | primary_eligible | unit_compatible | shared/deployment |
|---|---|---|---|---|
| 250 | run-cycle campaign (1312/5) | false | true | 11.380608 |
| **1000** | **annual campaign reference** | **true** | true | **2.845152** |
| 3000 | run-cycle condition-block (15972/5) | false | true | 0.948384 |
| 10000 | annual high-throughput | false | true | 0.2845152 |
| 100000 | long-reuse/sample-level **stress only** | **false** | **false** | 0.02845152 |

`H=100000` is `UNIT_RELAXED_STRESS_ONLY`: reported separately, never used to select a claim pass/fail or a
favourable H. No result-derived probability weights are attached to any scenario.

## 3. Adoption boundary H\*(φ)
For each information regime and registered φ, with `Δ_operational(φ) = op-utility(policy) −
op-utility(reserve_all_with_microgate)` and `C_Δ` = shared cost borne by the policy minus the comparator
(read from the authoritative model-dependency registry; `2845.152` when the comparator is non-learned):

- `Δ_operational ≤ 0` → `NO_FINITE_ADOPTION_H`.
- `H*_point = C_Δ / Δ`, and by simultaneous-band inversion `H*_lo = C_Δ / U`, `H*_hi = C_Δ / L`
  (finite upper bound only when `L > 0`).

## 4. Method upgrades (this protocol version)
- Cross-fitted decision-focused **K selector** (`k_selector_v4`), regret-weighted, outer-5/inner-4,
  bank-grouped, cell-balanced, operational value target (shared cost is K-invariant).
- **Global model + soft residual experts** (`soft_experts_v4`), E∈{0,1,2,3}, soft gating, one-SE rule,
  min effective support 50, mandatory global fallback.
- Probe **gross/net option value** (Ω) with action-change and factorial ablation.
- Unified **primary multiplicity family** with a single shared within-cell bootstrap (P1 C1_operational,
  P2 C2, P3 C3 active-endpoint, P4 C5 operational non-inferior); H\*(φ) is a separate joint-band estimand;
  C7 secondary on operational + H-scenario lifecycle.

Margins, seeds, costs, oracle definitions and results are never altered to manufacture significance.
