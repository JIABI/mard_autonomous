# OPAL-G3 Power and Compute Report

Status: **DRAFT - NOT FROZEN**
Date: 2026-07-20

This report will fix the formal sample sizes, family quotas, strata, friction grid,
fleet-replicate counts and compute budget. Until FROZEN, the cohort sizes in
config/opal_g3.json are PLANNING DEFAULTS only and do not authorize confirmatory
simulation.

## Planning defaults (not registered sizes)
- 300 development / 300 internal-validation / 600 confirmatory banks
- 5 mechanism families, 7 friction points, 10 arms, 8 evaluation seeds
- 96 episodes per bank-policy-friction-seed
- fleet sizes N in {25,50,100,200,400}, >= 30 replicates per N

## Required before freeze
- minimum detectable friction-threshold shift and simultaneous-band power
- family sample sizes for Olympus transfer (contingent on Phase-0 eligible pool)
- physical-task count for Causal Chambers (contingent on Phase-0 compatibility)
- unseen confirmatory master seed distinct from development/internal-validation/future

Confirmatory simulation and external evaluation remain BLOCKED until this report is
FROZEN and hashed and the eligible external pool satisfies the registered power.
