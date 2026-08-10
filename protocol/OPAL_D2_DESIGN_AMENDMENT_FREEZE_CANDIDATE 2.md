# OPAL-G3 D2 Design Amendment — FREEZE CANDIDATE

Status: DRAFT_D2_FREEZE_CANDIDATE (author freeze required).

Numerical, executable D2 design. The 45-cell dimensionless grid DRIVES the generator (verified: execution/process ratio spans the phase boundary, adaptation gain +0.385 at 0.25 to -0.251 at 4.0). Config: config/opal_g3_d2.json. Compute: protocol/OPAL_D2_DEVELOPMENT_COMPUTE_PLAN.md. Probes: OPAL_D2_PROBE_CONTRACT.md. Commitment: OPAL_D2_COMMITMENT_CONTRACT.md. Estimands: OPAL_D2_ESTIMAND_AND_INFERENCE_PLAN.md.

Author must freeze: banks/cell (16), episodes (96), seeds (8, 0-3 label / 4-7 eval), probe costs, commitment coefficients, feasibility criteria; then set protocol_status=AUTHOR_FROZEN_D2 and hash the bundle. Single D2 development run; no D3.
