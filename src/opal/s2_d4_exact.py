"""Exact finite-campaign inference and policy primitives for OPAL-S2/D4.

The implementation mirrors the frozen design certificate, but additionally exposes the covered
(M,H) pair set and the registered Bayes action for the deployment complement.
"""
from __future__ import annotations

import functools
import math

from . import d3_cost as COST


N = 16
J = 3
LEVELS = (0, 1, 2)
K0 = 2
Q_GRID = (2, 4, 6, 8, 10, 12, 14)
CHANNEL_P = (0.70, 0.80, 0.92)
ALPHA_COMPOSITION_SEQUENCE = 0.020
ALPHA_PAIR_PER_LOOK = ALPHA_COMPOSITION_SEQUENCE / len(Q_GRID)
ALPHA_M = ALPHA_PAIR_PER_LOOK / 2.0
ALPHA_H = ALPHA_PAIR_PER_LOOK / 2.0
TOL = 1e-14
VC = {
    "success_value": 1.0,
    "c_reserve": 0.02,
    "c_setup": 0.01,
    "c_decision": 0.005,
}


def compositions(total: int, parts: int = J):
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for tail in compositions(total - first, parts - 1):
            yield (first,) + tail


ALL_M = tuple(compositions(N))


def choose(n: int, k: int) -> int:
    return 0 if k < 0 or k > n else math.comb(n, k)


def hypergeom_prob(M: tuple[int, ...], H: tuple[int, ...], q: int) -> float:
    if sum(H) != q or any(h > m for h, m in zip(H, M)):
        return 0.0
    return math.prod(choose(m, h) for m, h in zip(M, H)) / choose(sum(M), q)


@functools.lru_cache(maxsize=None)
def emission_distribution(H: tuple[int, ...], p: float) -> dict[tuple[int, ...], float]:
    p = round(float(p), 12)
    dist: dict[tuple[int, ...], float] = {(0,) * J: 1.0}
    base = (1.0 - p) / J
    for latent, count in enumerate(H):
        probs = [base] * J
        probs[latent] += p
        for _ in range(count):
            nxt: dict[tuple[int, ...], float] = {}
            for state, mass in dist.items():
                for observed, prob in enumerate(probs):
                    row = list(state)
                    row[observed] += 1
                    key = tuple(row)
                    nxt[key] = nxt.get(key, 0.0) + mass * prob
            dist = nxt
    if abs(sum(dist.values()) - 1.0) > 1e-12:
        raise AssertionError("emission distribution does not sum to one")
    return dist


@functools.lru_cache(maxsize=None)
def joint_distribution(M: tuple[int, ...], q: int, p: float):
    p = round(float(p), 12)
    joint: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    marginal: dict[tuple[int, ...], float] = {}
    hs = []
    for H in compositions(q):
        ph = hypergeom_prob(M, H, q)
        if ph <= 0.0:
            continue
        hs.append(H)
        for S, ps in emission_distribution(H, p).items():
            mass = ph * ps
            joint[(H, S)] = mass
            marginal[S] = marginal.get(S, 0.0) + mass
    if abs(sum(marginal.values()) - 1.0) > 1e-12:
        raise AssertionError("joint distribution does not sum to one")
    return joint, marginal, tuple(hs)


def _probability_ordered_pvalue(marginal: dict[tuple[int, ...], float], S: tuple[int, ...]) -> float:
    observed = marginal.get(S, 0.0)
    return sum(v for v in marginal.values() if v <= observed + TOL)


def _h_prediction_set(
    joint: dict[tuple[tuple[int, ...], tuple[int, ...]], float],
    marginal_s: float,
    hs: tuple[tuple[int, ...], ...],
    S: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    posterior = [(H, joint.get((H, S), 0.0) / marginal_s) for H in hs]
    posterior.sort(key=lambda x: (-x[1], x[0]))
    selected = []
    cumulative = 0.0
    boundary = None
    for H, prob in posterior:
        if prob <= 0.0:
            continue
        if cumulative < 1.0 - ALPHA_H - TOL:
            selected.append(H)
            cumulative += prob
            boundary = prob
        elif boundary is not None and abs(prob - boundary) <= TOL:
            selected.append(H)
            cumulative += prob
        else:
            break
    if cumulative < 1.0 - ALPHA_H - 1e-12:
        raise AssertionError("conditional H prediction set undercovers")
    return tuple(selected)


@functools.lru_cache(maxsize=None)
def confidence_pairs(q: int, p: float, S: tuple[int, ...]):
    """Exact covered pair set C_q(S) for finite composition M and realised pilot composition H."""
    if q not in Q_GRID or sum(S) != q or len(S) != J:
        raise ValueError("unregistered q or malformed S")
    p = round(float(p), 12)
    if p not in CHANNEL_P:
        raise ValueError("unregistered channel p")
    pairs = []
    for M in ALL_M:
        joint, marginal, hs = joint_distribution(M, q, p)
        ps = marginal.get(S, 0.0)
        if ps <= 0.0:
            continue
        if _probability_ordered_pvalue(marginal, S) <= ALPHA_M:
            continue
        for H in _h_prediction_set(joint, ps, hs, S):
            pairs.append((M, H))
    if not pairs:
        raise AssertionError("exact pair set unexpectedly empty")
    return tuple(pairs)


def action_gain(R: tuple[int, ...], action: int, k0: int = K0) -> float:
    n = sum(R)
    if n <= 0:
        raise ValueError("deployment complement is empty")
    return sum(
        R[kstar] * (COST.value(action, kstar, VC) - COST.value(k0, kstar, VC))
        for kstar in LEVELS
    ) / n


def oracle_gain(R: tuple[int, ...], k0: int = K0) -> float:
    n = sum(R)
    if n <= 0:
        raise ValueError("deployment complement is empty")
    return sum(
        R[kstar] * (
            COST.value(COST.oracle_k(kstar, VC, LEVELS), kstar, VC)
            - COST.value(k0, kstar, VC)
        )
        for kstar in LEVELS
    ) / n


@functools.lru_cache(maxsize=None)
def bayes_action(
    q: int,
    p: float,
    S: tuple[int, ...],
    prior_support: tuple[tuple[int, ...], ...],
) -> int:
    """Registered equal-mass-prior Bayes action using only legal pilot information."""
    z = 0.0
    expected_R = [0.0] * J
    for M in prior_support:
        joint, marginal, _ = joint_distribution(M, q, p)
        z += marginal.get(S, 0.0)
        for (H, observed), mass in joint.items():
            if observed != S:
                continue
            for j in LEVELS:
                expected_R[j] += mass * (M[j] - H[j])
    if z <= 0.0:
        return K0
    expected_R = [v / z for v in expected_R]
    values = {
        action: sum(expected_R[j] * COST.value(action, j, VC) for j in LEVELS) / (N - q)
        for action in LEVELS
    }
    return max(LEVELS, key=lambda action: (values[action], -action))


def exact_decision(
    q: int,
    p: float,
    S: tuple[int, ...],
    prior_support: tuple[tuple[int, ...], ...],
    pilot_cost_per_bank: float = 0.5,
    diagnostic_cost: float = 0.1,
) -> dict:
    pairs = confidence_pairs(q, p, S)
    selected = bayes_action(q, p, S, prior_support)
    gains = []
    oracle = []
    complements = set()
    for M, H in pairs:
        R = tuple(m - h for m, h in zip(M, H))
        complements.add(R)
        gains.append(action_gain(R, selected))
        oracle.append(oracle_gain(R))
    ga_lo = max(0.0, min(gains))
    ga_hi = max(0.0, max(gains))
    gm_lo = min(oracle)
    gm_hi = max(oracle)
    eta_lo = ga_lo / gm_hi if gm_hi > 0 else 0.0
    eta_hi = min(1.0, ga_hi / gm_lo) if gm_lo > 0 else 1.0
    c_info = diagnostic_cost + pilot_cost_per_bank * q
    delta_lo = ((N - q) / N) * min(gains) - c_info / N
    delta_hi = ((N - q) / N) * max(gains) - c_info / N

    g0, g1 = 0.005, 0.020
    if gm_hi < g0:
        state = "NO_OPPORTUNITY"
    elif gm_lo >= g1 and ga_hi <= 0.20 * gm_lo + 1e-12:
        state = "NONACTIONABLE_OR_TOO_LATE"
    elif gm_lo >= g1 and ga_lo >= g1 and eta_lo >= 0.60:
        state = "ACTIONABLE_OPPORTUNITY"
    else:
        state = "INDETERMINATE"

    active = delta_lo > 0.0
    return {
        "selected_action": selected,
        "deployed_action": selected if active else K0,
        "active": active,
        "state": state,
        "n_pairs": len(pairs),
        "n_complements": len(complements),
        "gain_lcb": min(gains),
        "gain_ucb": max(gains),
        "G_A_lcb": ga_lo,
        "G_A_ucb": ga_hi,
        "G_M_lcb": gm_lo,
        "G_M_ucb": gm_hi,
        "eta_lcb": eta_lo,
        "eta_ucb": eta_hi,
        "C_info_total": c_info,
        "delta_lcb": delta_lo,
        "delta_ucb": delta_hi,
    }


def true_quantities(
    M: tuple[int, ...],
    H: tuple[int, ...],
    selected_action: int,
    g0: float = 0.005,
    g1: float = 0.020,
) -> dict:
    R = tuple(m - h for m, h in zip(M, H))
    gm = oracle_gain(R)
    signed_ga = action_gain(R, selected_action)
    ga = max(0.0, signed_ga)
    eta = ga / gm if gm > 1e-12 else None
    if gm < g0:
        stratum = "LATENT_NULL"
    elif gm < g1:
        stratum = "LATENT_WEAK"
    elif eta is not None and eta <= 0.20:
        stratum = "LATENT_POSITIVE_NONACTIONABLE"
    elif eta is not None and eta < 0.60:
        stratum = "LATENT_POSITIVE_TRANSITION"
    else:
        stratum = "LATENT_POSITIVE_ACTIONABLE"
    return {
        "R": R,
        "G_M_D_true": gm,
        "G_A_D_true": ga,
        "signed_policy_gain_true": signed_ga,
        "eta_D_true": eta,
        "truth_stratum_q": stratum,
    }


def expected_fixture_truth(
    M: tuple[int, ...],
    p: float,
    q: int,
    prior_support: tuple[tuple[int, ...], ...],
) -> dict:
    joint, _, _ = joint_distribution(M, q, p)
    gm_values = 0.0
    ga_values = 0.0
    for (H, S), mass in joint.items():
        action = bayes_action(q, p, S, prior_support)
        R = tuple(m - h for m, h in zip(M, H))
        gm_values += mass * oracle_gain(R)
        ga_values += mass * max(0.0, action_gain(R, action))
    eta = ga_values / gm_values if gm_values > 1e-12 else None
    if gm_values < 0.005:
        stratum = "LATENT_NULL"
    elif gm_values < 0.020:
        stratum = "LATENT_WEAK"
    elif eta is not None and eta <= 0.20:
        stratum = "LATENT_POSITIVE_NONACTIONABLE"
    elif eta is not None and eta < 0.60:
        stratum = "LATENT_POSITIVE_TRANSITION"
    else:
        stratum = "LATENT_POSITIVE_ACTIONABLE"
    return {"G_M_D_expected": gm_values, "G_A_D_expected": ga_values, "eta_expected": eta,
            "expected_stratum": stratum}
