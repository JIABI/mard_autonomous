"""OPAL-G3 D2 equal-total-resource budget matching (registered primary estimand).

The equal-resource frontier compares policies at the SAME cohort-level total normalized adaptive
resource budget. A single comparator operating point cannot in general hit an arbitrary target
budget, so we form a deterministic RANDOMIZED MIXTURE between two registered comparator operating
points (a high-budget and a low-budget action) that BRACKET the target. Mixture membership is
resource-only (never outcome-informed) and deterministic via SHA-256 stable seeds.

If the target budget is not bracketed by the registered operating points, the comparison is
INFEASIBLE and the exact attainable interval is reported — never forced.
"""
from __future__ import annotations

from .governance import stable_seed


def match_cohort_budget(target_budget, hi_points, lo_points, phase, seed, tol):
    """Match a comparator cohort to `target_budget` by mixing a high-budget action (hi_points) and a
    low-budget action (lo_points) per bank.

    hi_points/lo_points: {bank_id: {"resource": R, "utility": U, "success": s, "tail": t}}.
    Returns (assignment_rows, achieved_mean_resource, feasible, attainable_interval, mixture_weight).
    """
    banks = sorted(set(hi_points) & set(lo_points))
    if not banks:
        return [], float("nan"), False, (float("nan"), float("nan")), float("nan")
    R_hi = sum(hi_points[b]["resource"] for b in banks) / len(banks)
    R_lo = sum(lo_points[b]["resource"] for b in banks) / len(banks)
    lo, hi = min(R_lo, R_hi), max(R_lo, R_hi)
    feasible = (lo - tol) <= target_budget <= (hi + tol)
    # mixture weight w = fraction assigned to the HIGH-budget action so cohort mean == target
    if abs(R_hi - R_lo) < 1e-12:
        w = 0.0
    else:
        w = (target_budget - R_lo) / (R_hi - R_lo)
    w = min(max(w, 0.0), 1.0)
    rows = []; res_sum = 0.0
    for b in banks:
        # deterministic bank membership from SHA-256 (resource-only decision, no outcomes)
        u = (stable_seed(seed, "mix", phase, b) % 10_000_000) / 10_000_000.0
        pick_hi = (u < w)
        pt = hi_points[b] if pick_hi else lo_points[b]
        res_sum += pt["resource"]
        rows.append({"bank_id": b, "assigned_endpoint": ("hi" if pick_hi else "lo"),
                     "mixture_weight_hi": w, "mixture_uniform": u, "resource": pt["resource"],
                     "utility": pt["utility"], "success": pt["success"], "tail": pt["tail"],
                     "R_hi": R_hi, "R_lo": R_lo, "target_budget": target_budget})
    achieved = res_sum / len(banks)
    return rows, achieved, feasible, (lo, hi), w


def cohort_target_from_policy(points):
    """Cohort mean resource of a policy's realized operating points -> the target budget."""
    banks = list(points)
    return (sum(points[b]["resource"] for b in banks) / len(banks)) if banks else float("nan")


def resource_interval(points):
    """Attainable cohort resource interval of a policy from the (outcome-independent) resource of its
    registered operating points: [min bank resource, max bank resource]."""
    rs = [points[b]["resource"] for b in points]
    return (min(rs), max(rs)) if rs else (float("nan"), float("nan"))


def common_support(opal_points, comparator_hi, comparator_lo, round_rule=6):
    """PRE-OUTCOME common-support analysis from resources only. The comparator's attainable cohort
    interval is bracketed by its low (one_look) and high (reserve_all) operating points; OPAL's by
    its per-bank resource range. Returns intervals, intersection and a midpoint target if non-empty.
    No success/utility/oracle information enters this analysis."""
    o_lo, o_hi = resource_interval(opal_points)
    import statistics
    c_lo = statistics.mean([comparator_lo[b]["resource"] for b in comparator_lo]) if comparator_lo else float("nan")
    c_hi = statistics.mean([comparator_hi[b]["resource"] for b in comparator_hi]) if comparator_hi else float("nan")
    comp_lo, comp_hi = min(c_lo, c_hi), max(c_lo, c_hi)
    inter_lo, inter_hi = max(o_lo, comp_lo), min(o_hi, comp_hi)
    nonempty = inter_lo <= inter_hi
    target = round((inter_lo + inter_hi) / 2.0, round_rule) if nonempty else None
    return {"opal_interval": [o_lo, o_hi], "comparator_interval": [comp_lo, comp_hi],
            "intersection": [inter_lo, inter_hi] if nonempty else None, "common_support_nonempty": nonempty,
            "proposed_target_budget": target,
            "structural_reason": ("" if nonempty else "OPAL resource support (incl. amortized training/characterization) does not overlap the comparator support")}
