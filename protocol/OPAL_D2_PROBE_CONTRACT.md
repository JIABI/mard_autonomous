# OPAL-G3 D2 Probe Contract (freeze candidate)

Three heterogeneous probes, each identifying a different mechanism coordinate. Costs are in RESOURCE units (measurement/action counts). No success-utility conversion.

## repeated_tracker_probe
- target coordinate: execution_process_ratio
- measurements: 6 x 0.02 = 0.12 resource units
- latency: 1 steps
- observation noise: 0.6 (effective 0.245 after averaging)
- likelihood: Gaussian(mean=true_coord, sd=obs_noise/sqrt(n))
- posterior update: conjugate Gaussian (mean and variance move)
- support: paired repeated tracker readings under the same state/action
- Causal Chambers analogue: repeated sensor readings at fixed actuator setpoint

## temporal_probe
- target coordinate: normalized_drift
- measurements: 4 x 0.03 = 0.12 resource units
- latency: 2 steps
- observation noise: 0.5 (effective 0.250 after averaging)
- likelihood: Gaussian(mean=true_coord, sd=obs_noise/sqrt(n))
- posterior update: conjugate Gaussian (mean and variance move)
- support: ordered temporal measurement sequence
- Causal Chambers analogue: time-ordered sensor sequence under drift

## substitute_response_probe
- target coordinate: substitutability
- measurements: 3 x 0.04 = 0.12 resource units
- latency: 1 steps
- observation noise: 0.4 (effective 0.231 after averaging)
- likelihood: Gaussian(mean=true_coord, sd=obs_noise/sqrt(n))
- posterior update: conjugate Gaussian (mean and variance move)
- support: response to a registered alternative action
- Causal Chambers analogue: response to an alternative actuator setting
