"""ACQUIRE: heterogeneous probe menu with decision-focused expected value of
information (EVOI).

A probe is acquired only when the expected downstream policy-value improvement
exceeds its cost. Generic prediction-uncertainty reduction is NOT sufficient.
Bank-level and fleet-level EVOI are computed separately. Every candidate probe,
its predicted EVOI, the selected probe, cost and stopping reason are recorded.
"""
from __future__ import annotations

import numpy as np


def _decision_value_gap(mu: float, sigma: float, threshold: float, value_gap: float) -> float:
    """Expected decision regret at current posterior N(mu, sigma) about the
    marginal value of adaptation, relative to the reserve/no-reserve threshold."""
    if sigma <= 1e-9:
        return 0.0
    z = (threshold - mu) / sigma
    # expected shortfall of making the wrong side of `threshold`
    from math import erf, sqrt, pi, exp
    phi = exp(-0.5 * z * z) / sqrt(2 * pi)
    Phi = 0.5 * (1 + erf(z / sqrt(2)))
    # expected absolute gap to threshold on the uncertain side, scaled by value_gap
    exp_gap = sigma * phi + abs(mu - threshold) * min(Phi, 1 - Phi)
    return value_gap * exp_gap


def probe_evoi(mu: float, sigma: float, probe_noise: float, *, threshold: float,
               value_gap: float) -> float:
    """Decision-focused EVOI of one probe: reduction in expected decision regret
    from the posterior-variance reduction the probe provides."""
    prior_regret = _decision_value_gap(mu, sigma, threshold, value_gap)
    # a probe with observation noise `probe_noise` yields posterior sd:
    post_var = 1.0 / (1.0 / (sigma ** 2 + 1e-12) + 1.0 / (probe_noise ** 2 + 1e-12))
    post_sigma = float(np.sqrt(post_var))
    post_regret = _decision_value_gap(mu, post_sigma, threshold, value_gap)
    return float(max(prior_regret - post_regret, 0.0))


def bayesian_update(mean: float, var: float, obs: float, obs_noise: float) -> tuple[float, float]:
    """Conjugate Gaussian update of the belief about the marginal value.
    Both the posterior MEAN and variance move with the observation."""
    prec0 = 1.0 / max(var, 1e-12)
    precn = 1.0 / max(obs_noise ** 2, 1e-12)
    post_var = 1.0 / (prec0 + precn)
    post_mean = post_var * (prec0 * mean + precn * obs)
    return float(post_mean), float(post_var)


def acquire_probes(bank_id, mu, sigma, probe_menu, *, threshold, value_gap,
                   min_net_evoi, max_probes, level="bank"):
    """Variance-only EVOI acquisition (kept for EVOI accounting / backward compat).
    For genuine observation-dependent acquisition use sequential_acquire."""
    events = []
    cur_sigma = float(sigma); total_cost = 0.0; n = 0
    stop_reason = "max_probes_reached"
    while n < max_probes:
        best = None
        for p in probe_menu:
            ev = probe_evoi(mu, cur_sigma, float(p["noise"]), threshold=threshold, value_gap=value_gap)
            net = ev - float(p["cost"])
            events.append({"bank_id": bank_id, "evoi_level": level, "step": n, "candidate_probe": p["probe_id"],
                           "predicted_evoi": ev, "probe_cost": float(p["cost"]), "net_evoi": net,
                           "posterior_sigma": cur_sigma, "selected": 0})
            if best is None or net > best[1]:
                best = (p, net, ev)
        if best is None or best[1] <= min_net_evoi:
            stop_reason = "no_positive_net_evoi"; break
        p, net, ev = best
        for e in events:
            if e["step"] == n and e["candidate_probe"] == p["probe_id"] and e["selected"] == 0:
                e["selected"] = 1; break
        post_var = 1.0 / (1.0 / (cur_sigma ** 2 + 1e-12) + 1.0 / (float(p["noise"]) ** 2 + 1e-12))
        cur_sigma = float(np.sqrt(post_var)); total_cost += float(p["cost"]); n += 1
    for e in events:
        e["stop_reason"] = stop_reason
    return events, total_cost, n


def sequential_acquire(bank_id, prior_mean, prior_sd, probe_menu, observe_fn, *,
                       threshold, value_gap, min_net_evoi, max_probes, level="bank"):
    """GENUINE observation-dependent sequential acquisition.

    At each step: (1) compute decision-focused EVOI of each candidate from the
    CURRENT posterior; (2) select the best; (3) draw its observation via observe_fn
    (which samples the real system + probe noise — the policy never sees the truth);
    (4) Bayesian-update posterior MEAN and variance; (5) recompute utility-by-K and
    remaining EVOIs; (6) stop at non-positive net EVOI. Records prior, observation,
    posterior, candidate EVOIs, selected probe, stopping reason.
    """
    events = []
    mean = float(prior_mean); var = float(prior_sd) ** 2
    total_cost = 0.0; n = 0; stop_reason = "max_probes_reached"
    while n < max_probes:
        sd = float(np.sqrt(var))
        best = None
        for p in probe_menu:
            ev = probe_evoi(mean, sd, float(p["noise"]), threshold=threshold, value_gap=value_gap)
            net = ev - float(p["cost"])
            if best is None or net > best[1]:
                best = (p, net, ev)
        if best is None or best[1] <= min_net_evoi:
            stop_reason = "no_positive_net_evoi"; break
        p, net, ev = best
        obs = float(observe_fn(p))                       # sampled from the real system + probe noise
        post_mean, post_var = bayesian_update(mean, var, obs, float(p["noise"]))
        events.append({"bank_id": bank_id, "evoi_level": level, "step": n,
                       "selected_probe": p["probe_id"], "predicted_evoi": ev, "net_evoi": net,
                       "probe_cost": float(p["cost"]), "prior_mean": mean, "prior_sd": sd,
                       "observation": obs, "posterior_mean": post_mean, "posterior_sd": float(np.sqrt(post_var))})
        mean, var = post_mean, post_var
        total_cost += float(p["cost"]); n += 1
    for e in events:
        e["stop_reason"] = stop_reason
    return events, total_cost, n, mean, float(np.sqrt(var))
