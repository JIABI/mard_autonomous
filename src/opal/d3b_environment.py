"""OPAL-S / G3-D3B environment: oracle-only truth with the frozen actionability decomposition.

For each mechanism cell (a per-bank latent optimum mixture + an information-timing fidelity signal_p):

  G_M     = V(pi_oracle) - V(K0)                      latent routing opportunity (full information)
  G_X     = V(pi_X) - V(K0)                           deployable opportunity (Bayes-optimal on survey X)
  Omega   = mean max(0, V(pi_{X,Zq}) - V(pi_X) - Cprobe - Clatency)   net probe option value
  G_A     = G_X + max(0, Omega)                       actionable opportunity
  eta     = G_A / G_M   (G_M > 0)                     actionability ratio

pi_X is the Bayes-optimal policy using ONLY the observable survey (posterior over k* given the noisy
survey), so G_X rises smoothly with signal fidelity and eta spans the frozen bands (<=0.20 / 0.20-0.60
/ >=0.60). Truth is built ONLY from the generating mechanism (never OPAL-S outcomes) and hashed before
any training/evaluation. The registered identity 0 <= G_X <= G_A <= G_M is checked per cell.
"""
from __future__ import annotations

import hashlib
import json

from .governance import stable_seed
from . import d3_cost as C

# per-R-level latent optimum mixture (facility capacity-need heterogeneity)
R_KSTAR_MIX = {
    "R_NULL": [(2, 1.00)],
    "R_WEAK": [(1, 0.60), (2, 0.40)],
    "R_POSITIVE": [(0, 0.50), (2, 0.50)],
}


def _assign_kstar(mix, n):
    out = []
    for k, frac in mix:
        out += [k] * round(frac * n)
    while len(out) < n:
        out.append(mix[-1][0])
    return out[:n]


def _survey_likelihood(kstar, s, signal_p, levels):
    """P(survey = s | k*): reveals k* w.p. signal_p, else uniform over levels."""
    return (signal_p if s == kstar else 0.0) + (1.0 - signal_p) / len(levels)


def _bayes_action_by_survey(mix, signal_p, vc, levels):
    """Bayes-optimal deployable action a*(s) = argmax_a sum_k P(k*=k | survey=s) V(a|k), per survey s."""
    prior = {}
    for k, f in mix:
        prior[k] = prior.get(k, 0.0) + f
    act = {}
    for s in levels:
        post = {}
        z = 0.0
        for k in prior:
            w = prior[k] * _survey_likelihood(k, s, signal_p, levels)
            post[k] = w; z += w
        if z <= 0:
            act[s] = None; continue
        best, bv = levels[0], -1e18
        for a in levels:
            ev = sum((post[k] / z) * C.value(a, k, vc) for k in post)
            if ev > bv + 1e-12:
                bv, best = ev, a
        act[s] = best
    return act


def build_cell(cell_id, R_level, signal_p, vc, levels, g0, g1):
    """Construct one cell's oracle truth + actionability decomposition + stratum label."""
    mix = R_KSTAR_MIX[R_level]
    prior = {}
    for k, f in mix:
        prior[k] = prior.get(k, 0.0) + f
    K0 = None; bv = -1e18
    for k in levels:                                   # global fixed baseline for this cell
        m = sum(prior[j] * C.value(k, j, vc) for j in prior)
        if m > bv + 1e-12:
            bv, K0 = m, k
    G_M = sum(prior[k] * (C.value(C.oracle_k(k, vc, levels), k, vc) - C.value(K0, k, vc)) for k in prior)
    # deployable Bayes-optimal policy on the survey
    aX = _bayes_action_by_survey(mix, signal_p, vc, levels)
    G_X = 0.0
    for k in prior:
        for s in levels:
            if aX[s] is None:                          # survey level with zero probability -> skip
                continue
            p_s = _survey_likelihood(k, s, signal_p, levels)
            G_X += prior[k] * p_s * (C.value(aX[s], k, vc) - C.value(K0, k, vc))
    # net probe option value: a probe reveals k* (near-perfect) -> oracle action; net of probe+latency
    omega = 0.0
    for k in prior:
        v_survey = sum(_survey_likelihood(k, s, signal_p, levels) * C.value(aX[s], k, vc)
                       for s in levels if aX[s] is not None)
        gain = C.value(C.oracle_k(k, vc, levels), k, vc) - v_survey
        omega += prior[k] * (gain - vc["c_probe"] - vc["c_latency"])
    omega_net = omega
    G_A = G_X + max(0.0, omega_net)
    eta = (G_A / G_M) if G_M > 1e-12 else None
    stratum = _classify(G_M, eta, g0, g1)
    contract = "OK" if (-1e-9 <= G_X <= G_A + 1e-9 <= G_M + 1e-9) else "CONTRACT_OR_SIMULATOR_DEFECT"
    return {"cell_id": cell_id, "R_level": R_level, "signal_p": round(float(signal_p), 6),
            "K0": K0, "oracle_best_fixed_k_cell": K0, "G_M": G_M, "G_X": G_X,
            "Omega_net": omega_net, "G_A": G_A, "eta": eta, "stratum": stratum,
            "contract": contract, "kstar_mix": mix}


def _classify(G_M, eta, g0, g1):
    if G_M < g0:
        return "LATENT_NULL"
    if G_M < g1:
        return "LATENT_WEAK"
    e = 0.0 if eta is None else eta
    if e <= 0.20:
        return "LATENT_POSITIVE_NONACTIONABLE"
    if e < 0.60:
        return "LATENT_POSITIVE_TRANSITION"
    return "LATENT_POSITIVE_ACTIONABLE"


# development iteration-1 construction: the (R_level, signal_p) fixture that lands each stratum. These
# are FUTURE development outputs (null in the frozen template); constructed deterministically here by
# scanning the signal grid and verifying each fixture lands its target band + the G_X<=G_A<=G_M identity.
_FIXTURE_GRID = [round(0.02 * i, 2) for i in range(2, 51)]   # 0.04 .. 1.00


def calibrate_stratum_fixtures(vc, levels, g0, g1):
    """Return {stratum: (R_level, signal_p)} constructing every registered stratum. Fail-closed
    D3B_STRATUM_NOT_CONSTRUCTIBLE if any target band cannot be produced."""
    fixtures = {"LATENT_NULL": ("R_NULL", 0.80), "LATENT_WEAK": ("R_WEAK", 0.80)}
    # choose a representative (not extremal) signal_p inside each POSITIVE band for stability
    targets = {"LATENT_POSITIVE_NONACTIONABLE": 0.10, "LATENT_POSITIVE_TRANSITION": 0.40,
               "LATENT_POSITIVE_ACTIONABLE": 0.78}
    for target, eta_goal in targets.items():
        best = None
        for sp in _FIXTURE_GRID:
            c = build_cell("probe", "R_POSITIVE", sp, vc, levels, g0, g1)
            if c["stratum"] == target and c["contract"] == "OK" and c["eta"] is not None:
                d = abs(c["eta"] - eta_goal)
                if best is None or d < best[0]:
                    best = (d, sp)
        if best is None:
            raise SystemExit(f"D3B_STRATUM_NOT_CONSTRUCTIBLE: {target}")
        fixtures[target] = ("R_POSITIVE", best[1])
    for target, (R, sp) in fixtures.items():
        c = build_cell("verify", R, sp, vc, levels, g0, g1)
        if c["stratum"] != target or c["contract"] != "OK":
            raise SystemExit(f"D3B_STRATUM_NOT_CONSTRUCTIBLE: {target} fixture drifted")
    return fixtures


REGISTERED_CONTEXTS = ("CTX_EARLY", "CTX_PARTIAL", "CTX_LATE")


def context_label(signal_p):
    """KNOWN, observable facility information-timing context (a registered discrete covariate derived
    from the survey configuration; NOT the hidden eta/G_M)."""
    if signal_p >= 0.85:
        return "CTX_EARLY"
    if signal_p >= 0.65:
        return "CTX_PARTIAL"
    return "CTX_LATE"


def assign_banks(cell, bpc):
    """Materialise per-bank latent optima for a cell (deterministic mixture)."""
    return _assign_kstar(cell["kstar_mix"], bpc)


def truth_hash(cells):
    return hashlib.sha256(json.dumps(
        [[c["cell_id"], c["R_level"], c["signal_p"], c["K0"], round(c["G_M"], 9), round(c["G_A"], 9),
          (round(c["eta"], 9) if c["eta"] is not None else None), c["stratum"]] for c in cells],
        sort_keys=True).encode()).hexdigest()
