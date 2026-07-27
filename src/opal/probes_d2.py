"""OPAL-G3 D2 probe contract: three heterogeneous probes identifying different
mechanism coordinates. Each probe observes the REAL system (true coordinate + probe
noise) and returns a Gaussian likelihood used for a conjugate posterior update. Costs
are derived from the number of measurements/actions, NOT chosen to make EVOI positive.
Success-utility conversion is never done here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Probe:
    probe_id: str
    target_coordinate: str        # which dimensionless coordinate it identifies
    n_measurements: int           # measurement/action count -> drives cost
    per_measurement_cost: float   # resource units per measurement
    latency_steps: int
    obs_noise: float              # observation-model noise (sd)
    support_requirement: str

    @property
    def resource_cost(self) -> float:
        return self.n_measurements * self.per_measurement_cost

    def observe(self, true_coord: float, rng: np.random.Generator) -> float:
        """Sample the probe observation from the real system: mean of n noisy
        measurements of the true coordinate (measurement noise shrinks with count)."""
        eff_noise = self.obs_noise / np.sqrt(max(self.n_measurements, 1))
        return float(true_coord + rng.normal(0.0, eff_noise))

    def effective_obs_noise(self) -> float:
        return self.obs_noise / np.sqrt(max(self.n_measurements, 1))

    def posterior_update(self, prior_mean: float, prior_var: float, obs: float) -> tuple[float, float]:
        prec0 = 1.0 / max(prior_var, 1e-12)
        precn = 1.0 / max(self.effective_obs_noise() ** 2, 1e-12)
        post_var = 1.0 / (prec0 + precn)
        return float(post_var * (prec0 * prior_mean + precn * obs)), float(post_var)


def registered_probes() -> list[Probe]:
    return [
        Probe("repeated_tracker_probe", "execution_process_ratio", n_measurements=6,
              per_measurement_cost=0.02, latency_steps=1, obs_noise=0.6,
              support_requirement="paired repeated tracker readings under the same state/action"),
        Probe("temporal_probe", "normalized_drift", n_measurements=4,
              per_measurement_cost=0.03, latency_steps=2, obs_noise=0.5,
              support_requirement="ordered temporal measurement sequence"),
        Probe("substitute_response_probe", "substitutability", n_measurements=3,
              per_measurement_cost=0.04, latency_steps=1, obs_noise=0.4,
              support_requirement="response to a registered alternative action"),
    ]


def probe_contract_rows() -> list[dict]:
    rows = []
    for p in registered_probes():
        rows.append({"probe_id": p.probe_id, "target_coordinate": p.target_coordinate,
                     "n_measurements": p.n_measurements, "per_measurement_cost": p.per_measurement_cost,
                     "resource_cost": p.resource_cost, "latency_steps": p.latency_steps,
                     "obs_noise": p.obs_noise, "effective_obs_noise": p.effective_obs_noise(),
                     "support_requirement": p.support_requirement,
                     "likelihood": "Gaussian(mean=true_coord, sd=obs_noise/sqrt(n))",
                     "posterior_update": "conjugate Gaussian (mean and variance move)",
                     "causal_chamber_analogue": {
                         "execution_process_ratio": "repeated sensor readings at fixed actuator setpoint",
                         "normalized_drift": "time-ordered sensor sequence under drift",
                         "substitutability": "response to an alternative actuator setting",
                     }[p.target_coordinate]})
    return rows
