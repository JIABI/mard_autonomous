#!/usr/bin/env python3
"""Exact finite-campaign/noisy-channel coverage certificate for OPAL-S2/D4.

Design-only. This script does not import or run the OPAL pipeline and writes no experiment output.

For each fixed finite composition M, registered pilot look q and known categorical observation
channel p, it enumerates:
  H | M       multivariate-hypergeometric pilot latent composition
  S | H,p     noisy categorical survey-count vector

It constructs:
  C_M(S)      exact probability-ordered test-inversion confidence set for M
  C_H(S,M)    exact highest-mass conditional prediction set for H | S,M

The deployment complement is R=M-H.  If (M,H) is covered, every lower bound formed by taking the
infimum of campaign value over the induced R set covers the realised deployment-complement value.
Per-look M/H risks are Bonferroni-split; sequential validity follows by a union bound over frozen
looks.  Ties at an acceptance boundary are included, making the certificate conservative.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import platform
from pathlib import Path


N = 16
J = 3
Q_GRID = (2, 4, 6, 8, 10, 12, 14)
CHANNEL_P = (0.70, 0.80, 0.92)
ALPHA_COMPOSITION_SEQUENCE = 0.020
ALPHA_PER_LOOK_PAIR = ALPHA_COMPOSITION_SEQUENCE / len(Q_GRID)
ALPHA_M = ALPHA_PER_LOOK_PAIR / 2.0
ALPHA_H = ALPHA_PER_LOOK_PAIR / 2.0
TOL = 1e-14


def compositions(total: int, parts: int = J):
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for tail in compositions(total - first, parts - 1):
            yield (first,) + tail


def choose(n: int, k: int) -> int:
    return 0 if k < 0 or k > n else math.comb(n, k)


def hypergeom_prob(M: tuple[int, ...], H: tuple[int, ...], q: int) -> float:
    if sum(H) != q or any(h > m for h, m in zip(H, M)):
        return 0.0
    num = math.prod(choose(m, h) for m, h in zip(M, H))
    return num / choose(sum(M), q)


@functools.lru_cache(maxsize=None)
def emission_distribution(H: tuple[int, ...], p: float) -> dict[tuple[int, ...], float]:
    """Distribution of categorical observed-count vector S given latent pilot counts H."""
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
    total = sum(dist.values())
    if abs(total - 1.0) > 1e-12:
        raise AssertionError(("emission mass", H, p, total))
    return dist


@functools.lru_cache(maxsize=None)
def joint_distribution(M: tuple[int, ...], q: int, p: float):
    """Return joint P(H,S|M), marginal P(S|M), and all feasible H."""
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
        raise AssertionError(("joint mass", M, q, p, sum(marginal.values())))
    return joint, marginal, tuple(hs)


def probability_ordered_pvalues(marginal: dict[tuple[int, ...], float]):
    """Exact discrete p-value: total probability of outcomes no more likely than observed."""
    return {
        s: sum(v for v in marginal.values() if v <= ps + TOL)
        for s, ps in marginal.items()
    }


def h_prediction_set(
    joint: dict[tuple[tuple[int, ...], tuple[int, ...]], float],
    marginal_s: float,
    hs: tuple[tuple[int, ...], ...],
    S: tuple[int, ...],
    alpha_h: float,
) -> set[tuple[int, ...]]:
    posterior = [(H, joint.get((H, S), 0.0) / marginal_s) for H in hs]
    posterior.sort(key=lambda x: (-x[1], x[0]))
    target = 1.0 - alpha_h
    selected: set[tuple[int, ...]] = set()
    cumulative = 0.0
    boundary = None
    for H, prob in posterior:
        if prob <= 0.0:
            continue
        if cumulative < target - TOL:
            selected.add(H)
            cumulative += prob
            boundary = prob
        elif boundary is not None and abs(prob - boundary) <= TOL:
            selected.add(H)
            cumulative += prob
        else:
            break
    if cumulative < target - 1e-12:
        raise AssertionError(("conditional prediction mass", S, cumulative, target))
    return selected


def certificate_for(q: int, p: float):
    all_M = tuple(compositions(N))
    model = {}
    for M in all_M:
        joint, marginal, hs = joint_distribution(M, q, p)
        model[M] = {
            "joint": joint,
            "marginal": marginal,
            "hs": hs,
            "pvalues": probability_ordered_pvalues(marginal),
        }

    min_m_coverage = 1.0
    min_h_conditional_coverage = 1.0
    min_pair_coverage = 1.0
    worst_M = None
    for M in all_M:
        item = model[M]
        marginal = item["marginal"]
        m_cov = sum(ps for S, ps in marginal.items() if item["pvalues"][S] > ALPHA_M)
        min_m_coverage = min(min_m_coverage, m_cov)

        h_cov = 0.0
        pair_cov = 0.0
        for S, ps in marginal.items():
            hset = h_prediction_set(item["joint"], ps, item["hs"], S, ALPHA_H)
            cond_h = sum(item["joint"].get((H, S), 0.0) for H in hset) / ps
            h_cov += ps * cond_h
            if item["pvalues"][S] > ALPHA_M:
                pair_cov += ps * cond_h
        min_h_conditional_coverage = min(min_h_conditional_coverage, h_cov)
        if pair_cov < min_pair_coverage:
            min_pair_coverage = pair_cov
            worst_M = M

    per_look_target = 1.0 - ALPHA_PER_LOOK_PAIR
    if min_m_coverage + 1e-12 < 1.0 - ALPHA_M:
        raise AssertionError(("M coverage", q, p, min_m_coverage))
    if min_h_conditional_coverage + 1e-12 < 1.0 - ALPHA_H:
        raise AssertionError(("H coverage", q, p, min_h_conditional_coverage))
    if min_pair_coverage + 1e-12 < per_look_target:
        raise AssertionError(("pair coverage", q, p, min_pair_coverage, per_look_target))
    return {
        "q": q,
        "channel_p": p,
        "n_finite_compositions": len(all_M),
        "n_observed_count_vectors": len(tuple(compositions(q))),
        "alpha_M": ALPHA_M,
        "alpha_H_prediction": ALPHA_H,
        "alpha_pair_per_look": ALPHA_PER_LOOK_PAIR,
        "required_pair_coverage": per_look_target,
        "minimum_exact_M_coverage": min_m_coverage,
        "minimum_exact_H_prediction_coverage": min_h_conditional_coverage,
        "minimum_exact_pair_coverage": min_pair_coverage,
        "worst_finite_composition": list(worst_M) if worst_M is not None else None,
        "pass": min_pair_coverage + 1e-12 >= per_look_target,
    }


def run():
    rows = [certificate_for(q, p) for q, p in itertools.product(Q_GRID, CHANNEL_P)]
    sequential_lower_bound = 1.0 - len(Q_GRID) * ALPHA_PER_LOOK_PAIR
    return {
        "schema": "OPAL_S2_D4_EXACT_COVERAGE_CERTIFICATE_V1",
        "design_only": True,
        "pipeline_imported": False,
        "scientific_run_executed": False,
        "N": N,
        "J": J,
        "q_grid": list(Q_GRID),
        "known_channel_p_grid": list(CHANNEL_P),
        "channel": "P(S=s|k)=p*1{s=k}+(1-p)/J",
        "target": "joint finite composition M and realised pilot latent composition H; deployment complement R=M-H",
        "alpha_composition_sequence": ALPHA_COMPOSITION_SEQUENCE,
        "alpha_pair_per_look": ALPHA_PER_LOOK_PAIR,
        "alpha_M_per_look": ALPHA_M,
        "alpha_H_prediction_per_look": ALPHA_H,
        "sequential_pair_coverage_lower_bound_union": sequential_lower_bound,
        "value_bound_corollary": "infimum of Delta_campaign over covered (M,H) pairs covers realised deployment-complement value when the value/cost table is fixed",
        "zero_sample_variance_used": False,
        "all_rows_pass": all(r["pass"] for r in rows),
        "minimum_pair_coverage_observed": min(r["minimum_exact_pair_coverage"] for r in rows),
        "rows": rows,
        "software": {"python": platform.python_version()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = run()
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)
    return 0 if result["all_rows_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
