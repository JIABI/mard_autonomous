"""OPAL-G3 D2 deterministic cross-fitted AIPW/DR evidence recycling.

V_AIPW = mean_i [ m^{-f(i)}(X_i, pi(X_i)) + 1{A_i=pi(X_i)}/e(A_i|X_i) * (Y_i - m^{-f(i)}(X_i, A_i)) ].

X uses only preregistered observable features. Outcome nuisance m(X,a) is a per-action ridge fit on
OTHER folds only (standardization fitted inside the training fold). No same-fold outcome, no
all-data fallback: an action with inadequate other-fold support is SUPPRESSED. Fold assignment uses
stable_seed; all keys are sorted before numerical aggregation (PYTHONHASHSEED-safe).
"""
from __future__ import annotations

import numpy as np

from .governance import stable_seed, stable_hash


def _fit_ridge(X, y, penalty):
    mu = X.mean(0); sd = X.std(0) + 1e-9          # standardization fitted INSIDE the training fold
    Z = (X - mu) / sd; Z1 = np.column_stack([np.ones(len(Z)), Z])
    R = np.eye(Z1.shape[1]) * penalty; R[0, 0] = 0
    beta = np.linalg.solve(Z1.T @ Z1 + R, Z1.T @ y)
    return {"mu": mu, "sd": sd, "beta": beta}


def _predict(model, x):
    z = (np.asarray(x, float) - model["mu"]) / model["sd"]
    return float(np.array([1.0, *z]) @ model["beta"])


def aipw(logged, target_action, X_by_bank, feature_names, master, n_folds=5,
         max_weight=20.0, min_overlap=0.1, min_ess_fraction=0.3, min_action_support=8, penalty=1.0):
    """logged: [{bank_id, cell, propensity, logged_action, utility}]. Returns (result, ledger_rows)."""
    banks = sorted(x["bank_id"] for x in logged)
    fold_of = {b: (stable_seed(master, "dr_fold", b) % n_folds) for b in banks}
    fold_map_hash = stable_hash(sorted(fold_of.items()))
    L = {x["bank_id"]: x for x in logged}
    actions = sorted(set(int(x["logged_action"]) for x in logged))

    def fit_fold_action(f, a):
        tr = [b for b in banks if fold_of[b] != f and int(L[b]["logged_action"]) == a and b in X_by_bank]
        if len(tr) < min_action_support:
            return None
        X = np.array([[X_by_bank[b][k] for k in feature_names] for b in tr], float)
        y = np.array([L[b]["utility"] for b in tr], float)
        return _fit_ridge(X, y, penalty)

    models = {(f, a): fit_fold_action(f, a) for f in range(n_folds) for a in actions}
    suppress_actions = {a for a in actions if any(models[(f, a)] is None for f in range(n_folds))}

    weights = []; ips_terms = []; naive = []; aipw_terms = []; rows = []; minp = 1.0; trunc = 0
    feat_hash = stable_hash(list(feature_names))
    for b in banks:
        x = L[b]; f = fold_of[b]; a = int(x["logged_action"]); pi = int(target_action.get(b, a))
        p = float(x["propensity"]); Xi = [X_by_bank[b][k] for k in feature_names] if b in X_by_bank else None
        m_pi = _predict(models[(f, pi)], Xi) if (models.get((f, pi)) and Xi is not None) else None
        m_a = _predict(models[(f, a)], Xi) if (models.get((f, a)) and Xi is not None) else None
        naive.append(x["utility"] if a == pi else 0.0)
        w = min(1.0 / p, max_weight) if p > 0 else 0.0
        if a == pi and p > 0 and (1.0 / p) > max_weight:
            trunc += 1
        if a == pi and p > 0:
            weights.append(w); ips_terms.append(w * x["utility"]); minp = min(minp, p)
        corr = (w * (x["utility"] - m_a)) if (a == pi and m_a is not None) else 0.0
        aipw_term = (m_pi + corr) if (m_pi is not None) else None
        aipw_terms.append(aipw_term)
        rows.append({"bank_id": b, "cell_id": x.get("cell", ""), "fold": f, "feature_hash": feat_hash,
                     "target_action": pi, "logged_action": a, "exact_action_propensity": p,
                     "inverse_weight": (1.0 / p if p > 0 else ""), "truncated_weight": w,
                     "truncation_indicator": int(a == pi and p > 0 and (1.0 / p) > max_weight),
                     "observed_utility": x["utility"], "m_X_A": m_a, "m_X_pi": m_pi,
                     "correction_term": corr, "aipw_term": aipw_term, "nuisance_model_hash": fold_map_hash})
    ess = (sum(weights) ** 2 / sum(w * w for w in weights)) if weights else 0.0
    ess_frac = ess / max(len(logged), 1)
    valid_aipw = [t for t in aipw_terms if t is not None]
    overlap_ok = (minp >= min_overlap) and (ess_frac >= min_ess_fraction) and bool(weights) and not suppress_actions and len(valid_aipw) == len(banks)
    ips = (sum(ips_terms) / len(logged)) if (overlap_ok and logged) else None
    dr = (sum(valid_aipw) / len(valid_aipw)) if (overlap_ok and valid_aipw) else None
    result = {"ips": ips, "aipw": dr, "min_propensity": minp, "ess": ess, "ess_fraction": ess_frac,
              "truncated_count": trunc, "truncated_fraction": trunc / max(len(banks), 1),
              "suppressed_actions": sorted(suppress_actions), "overlap_ok": overlap_ok,
              "fold_map_hash": fold_map_hash, "feature_contract_hash": feat_hash, "n_folds": n_folds,
              "suppression_reason": ("" if overlap_ok else f"overlap/ESS/support failed (min_p={minp:.3g}, ess_frac={ess_frac:.3g}, suppressed_actions={sorted(suppress_actions)})")}
    return result, rows


# =============================================================================
# DUAL-SCALE AIPW (cost-aligned v2). The estimator is run on OPERATIONAL utility
# (success*value - operational_resource_cost). The target policy's amortized
# shared model cost is subtracted EXACTLY ONCE at the policy level to form the
# lifecycle estimate — never inside any inverse-propensity correction term. The
# on-policy reference is built from the SAME operational utility so operational
# AIPW and operational on-policy are on the same estimand scale, and likewise for
# lifecycle. A non-learned target bears zero shared model cost. If the deployment
# horizon H is not frozen, every lifecycle quantity is fail-closed to the pending
# code (operational still reported).
# =============================================================================
HORIZON_PENDING_CODE = "UNEVALUABLE_DEPLOYMENT_HORIZON_NOT_FROZEN"


def aipw_dual(logged, target_action, X_by_bank, feature_names, master, *, n_folds=5,
              target_is_learned, total_shared_training_cost, total_shared_characterization_cost, H,
              on_policy_operational_by_bank=None,
              max_weight=20.0, min_overlap=0.1, min_ess_fraction=0.3, min_action_support=8, penalty=1.0):
    """logged rows carry `operational_utility` (NOT lifecycle). Returns (result, ledger_rows).

    on_policy_operational_by_bank: the TARGET policy's OWN operational utility per bank (from its real
    ledger). When provided, the on-policy reference is computed over the SAME bank population as the
    AIPW estimate — not a 'logged rows that happened to match' subset. `population_alignment_ok` and
    `on_policy_source` record which was used.

    result reports on_policy/ips/aipw on BOTH scales:
      *_operational  — from operational utility directly
      *_lifecycle    — operational minus the target policy's per-deployment shared model cost,
                       subtracted once; or HORIZON_PENDING_CODE when H is unfrozen.
    """
    # 1) run the core cross-fitted AIPW on OPERATIONAL utility.
    core = [{"bank_id": r["bank_id"], "cell": r.get("cell", ""), "propensity": r["propensity"],
             "logged_action": r["logged_action"], "utility": r["operational_utility"]} for r in logged]
    op_res, op_rows = aipw(core, target_action, X_by_bank, feature_names, master, n_folds=n_folds,
                           max_weight=max_weight, min_overlap=min_overlap, min_ess_fraction=min_ess_fraction,
                           min_action_support=min_action_support, penalty=penalty)
    banks = sorted(r["bank_id"] for r in logged)
    L = {r["bank_id"]: r for r in logged}

    # 2) on-policy of the TARGET on the operational scale (same estimand scale as AIPW).
    if on_policy_operational_by_bank is not None:
        aligned = [on_policy_operational_by_bank[b] for b in banks if b in on_policy_operational_by_bank]
        on_policy_op = (sum(aligned) / len(aligned)) if aligned else None
        population_alignment_ok = len(aligned) == len(banks)
        on_policy_source = "target_policy_ledger"
    else:
        matched = [L[b]["operational_utility"] for b in banks if int(L[b]["logged_action"]) == int(target_action.get(b, L[b]["logged_action"]))]
        on_policy_op = (sum(matched) / len(matched)) if matched else None
        population_alignment_ok = False
        on_policy_source = "logged_matched_subset"

    # 3) target policy's per-deployment shared model cost — subtracted ONCE at policy level.
    if not target_is_learned:
        target_shared_cost = 0.0                       # non-learned target bears no learned model cost
        horizon_ok = True
    elif H is None:
        target_shared_cost = None
        horizon_ok = False
    else:
        target_shared_cost = (float(total_shared_training_cost) + float(total_shared_characterization_cost)) / H
        horizon_ok = True

    def to_life(v):
        if v is None:
            return None
        if not horizon_ok:
            return HORIZON_PENDING_CODE
        return v - target_shared_cost

    result = dict(op_res)
    result.update({
        "estimand_note": "AIPW/IPS/on-policy on operational utility; lifecycle = operational - target shared model cost (once)",
        "target_is_learned": bool(target_is_learned),
        "deployment_horizon": H,
        "target_shared_model_cost_per_deployment": ("" if target_shared_cost is None else target_shared_cost),
        "on_policy_source": on_policy_source,
        "population_alignment_ok": population_alignment_ok,
        "utility_scale_alignment_ok": True,       # AIPW/IPS/on-policy all built from operational utility
        "target_cost_charged_once": True,         # shared cost subtracted once at policy level only
        "on_policy_operational": on_policy_op,
        "ips_operational": op_res["ips"],
        "aipw_operational": op_res["aipw"],
        "on_policy_lifecycle": to_life(on_policy_op),
        "ips_lifecycle": to_life(op_res["ips"]),
        "aipw_lifecycle": to_life(op_res["aipw"]),
        "aipw_minus_on_policy_operational": ((op_res["aipw"] - on_policy_op) if (op_res["aipw"] is not None and on_policy_op is not None) else None),
        "aipw_minus_on_policy_lifecycle": (
            (to_life(op_res["aipw"]) - to_life(on_policy_op))
            if (horizon_ok and op_res["aipw"] is not None and on_policy_op is not None) else
            (HORIZON_PENDING_CODE if not horizon_ok else None)),
    })
    # 4) dual-scale ledger: shared cost appears ONLY as a single policy-level column, never per-term.
    for r in op_rows:
        r["observed_operational_utility"] = L[r["bank_id"]]["operational_utility"]
        r["target_operational_cost"] = L[r["bank_id"]].get("target_operational_cost", "")
        r["target_shared_model_cost"] = ("" if target_shared_cost is None else target_shared_cost)
        r["aipw_operational_term"] = r["aipw_term"]
        r["aipw_lifecycle_term"] = (HORIZON_PENDING_CODE if (target_is_learned and not horizon_ok)
                                    else (r["aipw_term"] - target_shared_cost if (r["aipw_term"] is not None) else None))
        r["estimand_scale"] = "operational+lifecycle"
    return result, op_rows
