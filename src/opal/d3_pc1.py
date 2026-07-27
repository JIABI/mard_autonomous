"""OPAL-S / G3-D3 corrective v2 PC1 / AXIS-T feasibility diagnostic (pre-evaluation).

Before any diagnostic-threshold freeze, this computes the deployable opportunity score for each
INDEPENDENT calibration cell from the learned model + observable surveys, decomposed into the
preregistered components the diagnostic must consume:

    ghat_x                 observable routing value the learned Safe-K policy can capture now
    omega_hat              probe option value = max(0, best-resolvable routing gain - probe cost)
    gx_uncertainty         one-sided SE band on ghat_x
    omega_uncertainty      one-sided SE band on omega_hat
    combined_diagnostic_score = ghat_x + omega_hat   (the score the threshold is applied to)

It then reports, overall AND per AXIS-T level, the achievable diagnostic operating characteristics on
the FROZEN registered threshold grid, and applies the feasibility rule: a registered (tau_low<tau_high)
pair with sensitivity>=S_min AND safe_specificity>=Sp_min freezes calibration; otherwise the run
fail-closes D3_PC1_AXIS_T_FEASIBILITY_CONFLICT with a predeclared reason. Thresholds are chosen only
on the independent calibration cells, never on evaluation.
"""
from __future__ import annotations

from . import d3_diagnostic as DIAG
from . import d3_policy_v2 as POL

GRID = [round(x * 0.001, 4) for x in range(0, 61)]   # 0.000..0.060 step 0.001 (FROZEN resolution)
PREDECLARED_REASONS = ("NO_OBSERVABLE_ROUTING_VALUE", "T_LATE_LIMITS_OVERALL_SENSITIVITY",
                       "POSITIVE_NULL_SCORE_OVERLAP", "OMEGA_INACTIVE", "LEARNED_POLICY_ALWAYS_K0",
                       "OTHER_PREDECLARED_REASON")


def cell_score(bank_rows, model, K0, levels, registered_contexts, probe_cost):
    """Per-cell diagnostic score decomposition from observable features only. `bank_rows` is a list of
    observable feature dicts (survey_vote, signal_context, freq_bucket) for the cell's banks."""
    gx_terms, omega_terms = [], []
    for feats in bank_rows:
        d = POL.best_action_and_gain(model, feats, K0, levels, registered_contexts)
        gx = d["gain_lcb"] if (not d["ood"] and d["gain_lcb"] > 0.0 and d["best_K"] != K0) else 0.0
        # probe option value: even a perfectly-resolved survey routes at most to the model's best gain
        best_possible = max(0.0, d["gain_point"])
        omega = max(0.0, best_possible - probe_cost)
        gx_terms.append(gx); omega_terms.append(omega)
    gxe = DIAG.estimate_gx(gx_terms)
    ome = DIAG.estimate_gx(omega_terms)
    combined = [gx_terms[i] + omega_terms[i] for i in range(len(gx_terms))]
    ce = DIAG.estimate_gx(combined)
    return {"ghat_x": gxe["ghat_x"], "gx_uncertainty": gxe["se"], "gx_lcb": gxe["lcb"],
            "omega_hat": ome["ghat_x"], "omega_uncertainty": ome["se"],
            "combined_diagnostic_score": ce["ghat_x"], "combined_lcb": ce["lcb"], "combined_ucb": ce["ucb"]}


def _oc_on_grid(pos_lcb, null_lcb, tau_low, tau_high):
    """sensitivity = P(POSITIVE cell combined_lcb > tau_high); safe_specificity = P(NULL cell not
    called POSITIVE, i.e. combined_lcb <= tau_high)."""
    sens = sum(1 for x in pos_lcb if x > tau_high) / len(pos_lcb) if pos_lcb else 0.0
    spec = sum(1 for x in null_lcb if not (x > tau_high)) / len(null_lcb) if null_lcb else 1.0
    return sens, spec


def _max_sens_at_spec(pos_lcb, null_lcb, Sp_min):
    best = (0.0, None)
    for th in GRID:
        for tl in GRID:
            if th <= tl:
                continue
            sens, spec = _oc_on_grid(pos_lcb, null_lcb, tl, th)
            if spec >= Sp_min and sens > best[0]:
                best = (sens, {"tau_low": tl, "tau_high": th, "sensitivity": sens, "safe_specificity": spec})
    return best[1] or {"tau_low": None, "tau_high": None, "sensitivity": 0.0, "safe_specificity": None}


def _max_spec_at_sens(pos_lcb, null_lcb, S_min):
    best = (-1.0, None)
    for th in GRID:
        for tl in GRID:
            if th <= tl:
                continue
            sens, spec = _oc_on_grid(pos_lcb, null_lcb, tl, th)
            if sens >= S_min and spec > best[0]:
                best = (spec, {"tau_low": tl, "tau_high": th, "sensitivity": sens, "safe_specificity": spec})
    return best[1] or {"tau_low": None, "tau_high": None, "sensitivity": None, "safe_specificity": 0.0}


def feasibility(scored, S_min, Sp_min):
    """scored: list of {stratum, T_level, combined_lcb, ghat_x, omega_hat}. Returns the overall +
    per-T feasibility analysis, the best registered-grid pair, and the verdict/reason."""
    def lcbs(stratum, T=None):
        return [s["combined_lcb"] for s in scored if s["stratum"] == stratum and (T is None or s["T_level"] == T)]

    pos, null = lcbs("POSITIVE"), lcbs("NULL")
    T_levels = sorted({s["T_level"] for s in scored})

    # best registered pair meeting BOTH targets (freeze candidate)
    feasible_pair = None
    for th in GRID:
        for tl in GRID:
            if th <= tl:
                continue
            sens, spec = _oc_on_grid(pos, null, tl, th)
            if sens >= S_min and spec >= Sp_min:
                score = (sens + spec, -(th - tl))
                if feasible_pair is None or score > feasible_pair[0]:
                    feasible_pair = (score, {"tau_low": tl, "tau_high": th, "sensitivity": sens, "safe_specificity": spec})

    per_T = {}
    for T in T_levels:
        posT, nullT = lcbs("POSITIVE", T), lcbs("NULL", T)
        max_detect = max((sum(1 for x in posT if x > th) / len(posT) if posT else 0.0) for th in GRID)
        per_T[T] = {"n_positive": len(posT), "n_null": len(nullT),
                    "max_positive_detect_rate": max_detect,
                    "positive_mean_combined_lcb": (sum(posT) / len(posT) if posT else 0.0),
                    "null_max_combined_lcb": (max(nullT) if nullT else 0.0),
                    "max_sens_at_spec95": _max_sens_at_spec(posT, nullT, Sp_min)["sensitivity"]}

    overall = {"n_positive": len(pos), "n_null": len(null),
               "max_sensitivity_at_specificity_ge_0.95": _max_sens_at_spec(pos, null, Sp_min),
               "max_specificity_at_sensitivity_ge_0.90": _max_spec_at_sens(pos, null, S_min),
               "positive_mean_combined_lcb": (sum(pos) / len(pos) if pos else 0.0),
               "null_max_combined_lcb": (max(null) if null else 0.0),
               # theoretical upper bound on sensitivity at spec>=0.95: fraction of POSITIVE cells strictly
               # above the highest NULL score (ties/overlap cannot be separated by any threshold)
               "sensitivity_upper_bound_given_overlap":
                   (sum(1 for x in pos if x > (max(null) if null else 0.0)) / len(pos)) if pos else 0.0}

    if feasible_pair is not None:
        return {"status": "FEASIBLE", "frozen_candidate": feasible_pair[1], "overall": overall,
                "per_T": per_T, "S_min": S_min, "Sp_min": Sp_min}

    # ---- classify the predeclared conflict reason ----
    omega_active = any(s["omega_hat"] > 1e-9 for s in scored)
    any_route = any(s["ghat_x"] > 1e-9 for s in scored)
    pos_detectable_T = [T for T in T_levels if per_T[T]["max_positive_detect_rate"] >= S_min]
    low_T_blocks = (len(pos_detectable_T) >= 1 and len(pos_detectable_T) < len(T_levels)
                    and overall["max_sensitivity_at_specificity_ge_0.95"]["sensitivity"] < S_min)
    ub = overall["sensitivity_upper_bound_given_overlap"]
    if not any_route:
        reason = "LEARNED_POLICY_ALWAYS_K0"
    elif low_T_blocks:
        reason = "T_LATE_LIMITS_OVERALL_SENSITIVITY"
    elif ub < S_min:
        reason = "POSITIVE_NULL_SCORE_OVERLAP"
    elif not omega_active:
        reason = "OMEGA_INACTIVE"
    else:
        reason = "NO_OBSERVABLE_ROUTING_VALUE"
    return {"status": "D3_PC1_AXIS_T_FEASIBILITY_CONFLICT", "reason": reason,
            "omega_active": omega_active, "positive_detectable_T_levels": pos_detectable_T,
            "overall": overall, "per_T": per_T, "S_min": S_min, "Sp_min": Sp_min}
