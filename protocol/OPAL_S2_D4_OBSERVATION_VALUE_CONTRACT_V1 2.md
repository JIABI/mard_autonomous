# OPAL-S2/D4 observation-channel and value contract V1

**Status:** frozen by explicit author direction on 2026-07-24.  
**Role:** design input, not experimental evidence.

## Observation channel

The finite campaign has `N=16` banks and latent capacity class
`k* ∈ {0,1,2}`. Pilot banks are selected without replacement. The registered simulated
observation channel is known by design:

```text
P(S=s | k*=k,p) = p I(s=k) + (1-p)/3,
p ∈ {0.70, 0.80, 0.92}.
```

This freezes the existing implementation in
`src/opal/d3b_environment.py::_survey_likelihood`; it does not estimate `p` from S2 outcomes.
The exact proof must enumerate every registered p. The known-channel assumption is a simulation
claim only. Any external validation must estimate the channel on an independent calibration
population, form a simultaneous confidence set for it, and propagate its worst case.

## Value function

The primary simulated value function is also known by design:

```text
P(success | K,k*) = min{1, 0.5 + 0.2 min(K,k*)}
cost(K) = 0.005 + 0.02K + 0.01 I(K>0)
V(K,k*) = P(success | K,k*) - cost(K).
```

The frozen table, with rows K and columns k*, is:

| K | k*=0 | k*=1 | k*=2 |
|---:|---:|---:|---:|
| 0 | 0.495 | 0.495 | 0.495 |
| 1 | 0.465 | 0.665 | 0.665 |
| 2 | 0.445 | 0.645 | 0.845 |

The source is `src/opal/d3_cost.py`. No learned value nuisance enters the S2 primary analysis,
so its allocated error probability is zero. A learned or externally calibrated value function
would be a separate protocol amendment and would require its own uncertainty budget.

## Deployment-isomorphism invariant

The deployable S2 rule may use only frozen identifiers and randomisation, registered context p,
observed pilot signals available by look q, and the registered action/cost contracts. It may not use
latent class, composition, oracle actions, future observations, or evaluation outcomes.

The primary study has no active probe layer. This isolates the finite-population sequential-pilot
claim; adding a learned probe channel would change the observation contract and is not authorised
under V1.
