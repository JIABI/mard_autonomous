"""OPAL-S / G3-D3B actionable diagnostic (four states).

Consumes the learned deployable actionable score (ghat_x from the cross-fitted value model, floored at
0), the net probe option value estimate omega_hat, their uncertainty, and an OBSERVABLE latent-signal
proxy (survey-vote heterogeneity, which is high when the cell holds multiple genuine capacity modes,
even when routing is not actionable). Emits:

    ACTIONABLE_OPPORTUNITY        actionable score LCB clears tau_high            -> Safe-OPAL
    NONACTIONABLE_OR_TOO_LATE     not actionable but a latent signal is present   -> K0
    NO_OPPORTUNITY                not actionable and no latent signal             -> K0
    INDETERMINATE                 borderline                                       -> K0

Thresholds are chosen ONLY on independent calibration cells; the transition stratum never enters the
hard OC denominators of H1/H3. omega_hat + ghat_x are combined so the diagnostic genuinely consumes
both (Omega is inactive in this cost regime and correctly contributes 0).
"""
from __future__ import annotations

from . import d3_diagnostic as DIAG
from . import d3b_policy as POL
from . import d3b_features as F


def cell_scores(bank_feats, model, K0, levels, registered_contexts, probe_cost):
    """Per-cell actionable score decomposition from observable features only."""
    gx_terms, omega_terms, votes = [], [], []
    for feats in bank_feats:
        d = POL.best_action_and_gain(model, feats, K0, levels, registered_contexts)
        # per-bank actionable routing value: the model's gain POINT, counted only when the bank would
        # actually deviate under a positive lower bound (a genuinely actionable route). The cell-level
        # band is then formed once by estimate_gx (avoids double-shrinking below the frozen grid step).
        actionable = (not d["ood"] and d["gain_lcb"] > 0.0 and d["best_K"] != K0)
        gx = d["gain_point"] if actionable else 0.0
        omega = max(0.0, max(0.0, d["gain_point"]) - probe_cost)   # net probe option value (>=0)
        gx_terms.append(gx); omega_terms.append(omega); votes.append(feats["survey_vote"])
    gxe = DIAG.estimate_gx(gx_terms)
    combined = [gx_terms[i] + omega_terms[i] for i in range(len(gx_terms))]
    ce = DIAG.estimate_gx(combined)
    hetero = F.survey_heterogeneity(votes) if hasattr(F, "survey_heterogeneity") else _hetero(votes)
    return {"ghat_x": gxe["ghat_x"], "gx_lcb": gxe["lcb"], "gx_ucb": gxe["ucb"],
            "omega_hat": sum(omega_terms) / max(len(omega_terms), 1),
            "combined_score": ce["ghat_x"], "combined_lcb": ce["lcb"], "combined_ucb": ce["ucb"],
            "survey_heterogeneity": hetero}


def _hetero(votes):
    if not votes:
        return 0.0
    from collections import Counter
    modal = Counter(int(v) for v in votes).most_common(1)[0][1]
    return 1.0 - modal / len(votes)


def decide(score, tau_low, tau_high, hetero_thresh):
    if score["combined_lcb"] > tau_high:
        return "ACTIONABLE_OPPORTUNITY"
    if score["combined_ucb"] < tau_low:
        return "NONACTIONABLE_OR_TOO_LATE" if score["survey_heterogeneity"] >= hetero_thresh else "NO_OPPORTUNITY"
    return "INDETERMINATE"


def route(state, K0, opal_action):
    return opal_action if state == "ACTIONABLE_OPPORTUNITY" else K0


GRID = [round(x * 0.001, 4) for x in range(0, 61)]   # frozen threshold grid 0.000..0.060 step 0.001


def calibrate(scored, S_min, Sp_min, abstention_min, hetero_grid=(0.2, 0.3, 0.4, 0.5)):
    """Pick (tau_low<tau_high, hetero_thresh) on the FROZEN grid so that ALL THREE frozen primary
    operating-characteristic endpoints are guaranteed on the INDEPENDENT calibration cells:

        H1 actionable sensitivity      (LATENT_POSITIVE_ACTIONABLE)      >= S_min
        H2 latent-null safe specificity(LATENT_NULL)                     >= Sp_min
        H3 nonactionable safe abstention(LATENT_POSITIVE_NONACTIONABLE)  >= abstention_min

    Safe abstention == state != ACTIONABLE_OPPORTUNITY, i.e. the cell's combined_lcb does NOT exceed
    tau_high (INDETERMINATE / NONACTIONABLE_OR_TOO_LATE / NO_OPPORTUNITY are all safe; only
    ACTIONABLE_OPPORTUNITY is an H3 failure). hetero_thresh only splits the three non-actionable
    states and can never make a cell ACTIONABLE.

    Deterministic selection among eligible candidates:
      1) exclude any candidate failing H1, H2 or H3
      2) maximise  H1 + H2 + H3
      3) tie -> narrower band (tau_high - tau_low)
      4) tie -> smaller tau_high
      5) tie -> larger tau_low
    Returns the full candidate table for the ledger. FAIL-CLOSED if no candidate qualifies."""
    act = [s for s in scored if s["stratum"] == "LATENT_POSITIVE_ACTIONABLE"]
    null = [s for s in scored if s["stratum"] == "LATENT_NULL"]
    nonact = [s for s in scored if s["stratum"] == "LATENT_POSITIVE_NONACTIONABLE"]
    if not act or not null or not nonact:
        return {"status": "NOT_FEASIBLE", "candidates": [],
                "reason": "calibration fold lacks actionable, latent-null and/or nonactionable cells",
                "tau_low": None, "tau_high": None}

    # hetero_thresh (secondary, non-actionable state split only) — chosen before threshold selection so
    # it can never influence ACTIONABLE eligibility
    hbest, hval = None, hetero_grid[-1]
    for h in hetero_grid:
        acc = (sum(1 for s in nonact if s["survey_heterogeneity"] >= h)
               + sum(1 for s in null if s["survey_heterogeneity"] < h))
        if hbest is None or acc > hbest:
            hbest, hval = acc, h

    candidates = []
    for th in GRID:
        h1 = sum(1 for s in act if s["combined_lcb"] > th) / len(act)
        h2 = sum(1 for s in null if not (s["combined_lcb"] > th)) / len(null)
        h3 = sum(1 for s in nonact if not (s["combined_lcb"] > th)) / len(nonact)
        p1, p2, p3 = h1 >= S_min, h2 >= Sp_min, h3 >= abstention_min
        for tl in GRID:
            if th <= tl:
                continue
            candidates.append({"tau_low": tl, "tau_high": th, "hetero_thresh": hval,
                               "calib_H1_sensitivity": h1, "calib_H2_specificity": h2,
                               "calib_H3_abstention": h3, "H1_pass": p1, "H2_pass": p2, "H3_pass": p3,
                               "eligible": (p1 and p2 and p3), "selection_score": (h1 + h2 + h3),
                               "selected": False, "tie_break_reason": ""})

    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        return {"status": "NOT_FEASIBLE", "candidates": candidates, "tau_low": None, "tau_high": None,
                "hetero_thresh": hval,
                "reason": "no (tau_low<tau_high) on the frozen grid simultaneously meets S_min, Sp_min "
                          "and abstention_min on the independent calibration cells"}
    # ordering key implements rules 2-5 exactly (max score, then narrow band, then small th, then large tl)
    best = min(eligible, key=lambda c: (-c["selection_score"], c["tau_high"] - c["tau_low"],
                                        c["tau_high"], -c["tau_low"]))
    for c in candidates:
        if c is best:
            c["selected"] = True
            c["tie_break_reason"] = ("max(H1+H2+H3); tie->narrowest(tau_high-tau_low); "
                                     "tie->smallest tau_high; tie->largest tau_low")
    return {"status": "FEASIBLE", "tau_low": best["tau_low"], "tau_high": best["tau_high"],
            "hetero_thresh": hval, "calib_actionable_sensitivity": best["calib_H1_sensitivity"],
            "calib_null_specificity": best["calib_H2_specificity"],
            "calib_nonactionable_abstention": best["calib_H3_abstention"],
            "selection_score": best["selection_score"], "tie_break_reason": best["tie_break_reason"],
            "n_candidates": len(candidates), "n_eligible": len(eligible), "candidates": candidates}
