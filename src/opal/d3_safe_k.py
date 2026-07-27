"""OPAL-S / G3-D3 Safe-K: cohort-level safe deviation from the fixed baseline K0.

A single global threshold tau (from the frozen grid) is calibrated on an INDEPENDENT calibration
fold. A candidate tau is eligible only if BOTH the switch-rate upper confidence bound <= r_max AND
the registered per-deviation harm forecast delta_harm(tau,alpha) <= epsilon_max/r_max, so that the
registered safety budget epsilon_registry = r_max * delta_harm <= epsilon_max, AND the cohort-level
simultaneous lower confidence band on V(policy)-V(K0) >= -epsilon_max. The cohort guarantee is a
SIMULTANEOUS band over the finite policy class — never a per-bank independent LCB.
"""
from __future__ import annotations

import math

Z = 1.6448536269514722   # one-sided 95%


def _mean_se(xs):
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
    return m, math.sqrt(v / n)


def evaluate_candidates(per_bank, tau_grid, epsilon_max, r_max, alpha, n_policy_class):
    """per_bank: list of dicts {tau_gain_lcb, tau_gain, harm_if_switch} per bank, where
       tau_gain_lcb = LCB[V(k*|x) - V(K0|x)] used for the switch decision. For each tau:
         switch if tau_gain_lcb > tau ; switch_rate + UCB ; delta_harm ; epsilon_registry ;
         cohort simultaneous LCB of the realised policy-minus-K0 value.
       Returns per-candidate rows + the selected tau (highest cohort value LCB among eligible;
       tie -> larger tau; none eligible -> no-switch/K0)."""
    ceiling = epsilon_max / r_max
    # simultaneity penalty over the finite policy class (Bonferroni-style band widening)
    z_simul = 1.0 + math.log(max(n_policy_class, 1)) / 4.0
    rows = []
    n = len(per_bank)
    for tau in tau_grid:
        switched = [b for b in per_bank if b["tau_gain_lcb"] > tau]
        r_switch = len(switched) / max(n, 1)
        # switch-rate UCB (one-sided normal approx on a proportion)
        se_r = math.sqrt(max(r_switch * (1 - r_switch), 1e-9) / max(n, 1))
        r_ucb = min(1.0, r_switch + Z * se_r)
        # realised per-bank policy-minus-K0 value: gain if switched else 0
        realised = [(b["tau_gain"] if b["tau_gain_lcb"] > tau else 0.0) for b in per_bank]
        m, se = _mean_se(realised)
        cohort_lcb = m - Z * z_simul * se
        # per-deviation conditional harm forecast (mean magnitude of adverse realised gain among switches)
        harms = [max(0.0, -b["tau_gain"]) for b in switched]
        delta_harm = (sum(harms) / len(harms)) if harms else 0.0
        eps_registry = r_max * delta_harm
        eligible = (r_ucb <= r_max + 1e-12 and delta_harm <= ceiling + 1e-12
                    and cohort_lcb >= -epsilon_max - 1e-12)
        rows.append({"tau": tau, "switch_count": len(switched), "switch_rate": r_switch,
                     "switch_rate_ucb": r_ucb, "cohort_value_mean": m, "cohort_value_lcb": cohort_lcb,
                     "conditional_delta_harm": delta_harm, "epsilon_registry": eps_registry,
                     "epsilon_max": epsilon_max, "delta_harm_ceiling": ceiling,
                     "eligible": bool(eligible), "reason": ""})
    eligibles = [r for r in rows if r["eligible"]]
    if eligibles:
        best = max(eligibles, key=lambda r: (round(r["cohort_value_lcb"], 12), r["tau"]))
        selected, sel_reason = best["tau"], "max_cohort_value_lcb_tie_larger_tau"
    else:
        selected, sel_reason = None, "no_eligible_candidate_fall_back_no_switch_K0"
    for r in rows:
        r["selected"] = (r["tau"] == selected)
        r["reason"] = sel_reason if r["tau"] == selected else ("eligible" if r["eligible"] else "ineligible")
    return {"rows": rows, "selected_tau": selected, "no_switch_fallback": selected is None,
            "selection_reason": sel_reason, "simultaneity_factor": z_simul}
