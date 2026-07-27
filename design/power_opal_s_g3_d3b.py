"""OPAL-S / G3-D3B design-only power + resource calculator.

Sizes the five-endpoint primary family F1_D3B (H1 actionable sensitivity, H2 latent-null specificity,
H3 nonactionable safe abstention, H4 safe-fallback non-inferiority, H5 actionable recovery) so that
each endpoint has marginal power >= 0.90 at the per-endpoint planning alpha 0.01 AND the outer-Holm
conjunctive (all-five-reject) power >= 0.80 at familywise alpha 0.05, using STRATIFIED provisioning of
the independent unit (mechanism cell / fleet replicate). Reports per-stratum cells, banks, episodes,
counterfactual rows, storage, and whether the design fits the frozen compute caps.

DESIGN-ONLY: this tool imports NO D3/D3B generator/reducer/model. The assumed_* inputs are design
forecasts (inherited from the frozen D3 author inputs); the tool never mutates a scientific threshold.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "opal_s_g3_d3b_author_selected_design_inputs.json"
VERSION = "opal_s_g3_d3b_power_design_only_v1"


# ---- design-only theoretical helpers (no experiment code) ----
def actionable_opportunity(G_X, Omega_net):
    """G_A = G_X + max(0, Omega_net)."""
    return G_X + max(0.0, Omega_net)


def eta_band(eta):
    """Frozen AXIS-T actionability bands (0.20 / 0.60)."""
    if eta is None:
        return "UNDEFINED"
    if eta <= 0.20:
        return "NONACTIONABLE_LATE"
    if eta < 0.60:
        return "TRANSITION_PARTIAL"
    return "ACTIONABLE_EARLY"


def classify_stratum(G_M, eta, g0=0.005, g1=0.020):
    """Mutually exclusive, exhaustive truth stratum over (G_M, eta)."""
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


def check_actionable_bound(G_X, Omega_net, G_M, tol=1e-9):
    """Structural identity 0 <= G_A <= G_M; returns 'OK' or 'CONTRACT_OR_SIMULATOR_DEFECT'."""
    g_a = actionable_opportunity(G_X, Omega_net)
    return "OK" if (-tol <= g_a <= G_M + tol) else "CONTRACT_OR_SIMULATOR_DEFECT"


# ---- Clopper-Pearson one-sided bounds ----
def cp_lower(k, n, conf=0.95):
    return 0.0 if (n == 0 or k == 0) else float(stats.beta.ppf(1 - conf, k, n - k + 1))


def cp_upper(k, n, conf=0.95):
    return 1.0 if (n == 0 or k == n) else float(stats.beta.ppf(conf, k + 1, n - k))


def oc_required_cells(p_true, limit, conf, assurance, n_max=6000):
    """Min #cells so the one-sided exact-binomial LOWER bound clears `limit` (sensitivity/abstention
    style, direction 'geq') with probability >= assurance at true rate p_true."""
    if not (0 < p_true < 1) or p_true <= limit:
        return {"n": None, "feasible": False, "note": "true_rate_not_above_limit"}
    for n in range(2, n_max + 1):
        ks = np.arange(0, n + 1)
        passing = np.array([cp_lower(int(k), n, conf) >= limit for k in ks])
        a = float(stats.binom.pmf(ks, n, p_true)[passing].sum())
        if a >= assurance:
            return {"n": int(n), "achieved_assurance": a, "feasible": True}
    return {"n": None, "feasible": False, "note": f"exceeds_n_max={n_max}"}


def ni_required_n(sd, margin, alpha, power, true_effect=0.0):
    slack = true_effect + margin
    if margin <= 0 or sd <= 0 or slack <= 0:
        return {"n": None, "feasible": False}
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    return {"n": int(math.ceil((z * sd / slack) ** 2)), "feasible": True}


def ratio_required_n(rho_min, denom_mean, denom_sd, num_sd, rho_true, alpha, power, corr=0.0, n_max=40000):
    if denom_mean <= 0 or not (0 <= rho_min < rho_true <= 2.0):
        return {"n": None, "feasible": False}
    num_mean = rho_true * denom_mean
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    for n in range(3, n_max + 1):
        se_num = num_sd / math.sqrt(n); se_den = denom_sd / math.sqrt(n); cov = corr * se_num * se_den
        se_rho = math.sqrt(max((se_num ** 2) / denom_mean ** 2
                               + (num_mean ** 2 * se_den ** 2) / denom_mean ** 4
                               - 2 * num_mean * cov / denom_mean ** 3, 0.0))
        if se_rho > 0 and (rho_true - z * se_rho) >= rho_min:
            return {"n": int(n), "feasible": True}
    return {"n": None, "feasible": False}


def conjunctive_power(n_scale, z_true, alpha, corr, reps, seed):
    """Outer-Holm conjunctive (all-five-reject) power under an exchangeable Gaussian copula. z_true is
    the per-endpoint standardized true effect at the planned n; n_scale rescales it by sqrt(mult)."""
    m = len(z_true); rng = np.random.default_rng(seed)
    L = np.linalg.cholesky((1 - corr) * np.eye(m) + corr * np.ones((m, m)))
    zt = np.array(z_true) * math.sqrt(n_scale)
    reject_all = 0; marg = np.zeros(m); a_bonf = alpha / m
    for _ in range(reps):
        z = zt + L @ rng.standard_normal(m)
        p = 1 - stats.norm.cdf(z)
        order = np.argsort(p); rej = [False] * m
        for rank, idx in enumerate(order):
            if p[idx] <= alpha / (m - rank):
                rej[idx] = True
            else:
                break
        for j in range(m):
            if p[j] <= a_bonf:
                marg[j] += 1
        if all(rej):
            reject_all += 1
    return {"conjunctive_power": reject_all / reps,
            "marginal_power_bonferroni": [float(x / reps) for x in marg], "corr": corr}


def run():
    a = json.loads(INPUTS.read_text())
    pa = float(a["planning_alpha_per_endpoint"]); pw = float(a["marginal_power_target"])
    conf = float(a["oc_confidence"]); assur = float(a["oc_assurance"])
    worst_sd = max(a["cell_sd_scenarios"]); denom = min(a["oracle_headroom_scenarios"])

    base = {
        "H1_actionable_sensitivity": oc_required_cells(a["assumed_actionable_sensitivity"], a["S_min_actionable_sensitivity"], conf, assur),
        "H2_latent_null_specificity": oc_required_cells(a["assumed_latent_null_specificity"], a["Sp_min_latent_null"], conf, assur),
        "H3_nonactionable_abstention": oc_required_cells(a["assumed_nonactionable_abstention"], a["abstention_min_nonactionable"], conf, assur),
        "H4_safe_fallback_NI": ni_required_n(worst_sd, a["epsilon_max"], pa, pw),
        "H5_actionable_recovery": ratio_required_n(a["rho_actionable_min"], denom, a["ratio_denom_sd"], a["ratio_num_sd"], a["rho_actionable_true_scenario"], pa, pw, a["ratio_corr"]),
    }
    if not all(v.get("feasible") for v in base.values()):
        return _blocked(a, base, "one or more endpoints infeasible at n_max (assumed effect not above threshold)")
    base_n = {k: v["n"] for k, v in base.items()}

    # ---- conjunctive fleet multiplier ----
    hs = a["holm_sim"]
    z_true = [(hs["true_effects"][i] - hs["margins"][i]) / hs["ses"][i] for i in range(5)]
    corr_grid = [0.0, 0.3, 0.6]; reps = int(hs["reps"]); mult = None; per_corr = None
    for m_try in range(1, 21):
        pcs = [conjunctive_power(m_try, z_true, a["alpha_familywise"], c, reps, a["seed"] + m_try) for c in corr_grid]
        worst = min(pc["conjunctive_power"] for pc in pcs)
        marg_ok = all(min(pc["marginal_power_bonferroni"][j] for pc in pcs) >= pw - 1e-9 for j in range(5))
        if worst >= float(a["conjunctive_power_target"]) and marg_ok:
            mult = m_try; per_corr = pcs; break
    if mult is None:
        return _blocked(a, base, "no integer fleet multiplier in [1,20] reaches conjunctive>=0.80 without relaxing a margin")

    per_endpoint_n = {k: base_n[k] * mult for k in base_n}

    # ---- STRATIFIED evaluation-cell provisioning (independent unit = cell) ----
    # H4 (safe-fallback NI) is measured on the UNION of all K0-routed cells (LATENT_NULL +
    # LATENT_POSITIVE_NONACTIONABLE + LATENT_POSITIVE_TRANSITION + LATENT_WEAK + INDETERMINATE), so the
    # K0-routed cohort is provisioned to H4's requirement while each stratum still clears its own minimum.
    n_act = max(per_endpoint_n["H1_actionable_sensitivity"], per_endpoint_n["H5_actionable_recovery"])
    n_h4 = per_endpoint_n["H4_safe_fallback_NI"]
    n_transition = per_endpoint_n["H1_actionable_sensitivity"]          # descriptive, matched to actionable
    # split the K0-routed cohort across NULL and NONACTIONABLE, each >= its own endpoint minimum, and let
    # TRANSITION + a WEAK descriptive band top the cohort up to H4.
    half = math.ceil(n_h4 / 2)
    n_null = max(per_endpoint_n["H2_latent_null_specificity"], half)
    n_nonact = max(per_endpoint_n["H3_nonactionable_abstention"], n_h4 - n_null)
    n_weak = max(per_endpoint_n["H2_latent_null_specificity"] // 2,
                 n_h4 - (n_null + n_nonact + n_transition))            # descriptive g0..g1 coverage + H4 top-up
    n_h4_available = n_null + n_nonact + n_transition + n_weak          # all route to K0 in expectation
    h4_ok = n_h4_available >= n_h4

    eval_cells = {"LATENT_POSITIVE_ACTIONABLE": n_act, "LATENT_NULL": n_null,
                  "LATENT_POSITIVE_NONACTIONABLE": n_nonact, "LATENT_POSITIVE_TRANSITION": n_transition,
                  "LATENT_WEAK": n_weak}
    total_eval_cells = sum(eval_cells.values())
    dcc = a["development_calibration_cells"]; dev_cells = sum(dcc.values())
    total_cells = total_eval_cells + dev_cells

    bpc = int(a["banks_per_cell"]); ep = int(a["episodes"]); paths = int(a["eval_paths"])
    total_banks = total_cells * bpc
    total_eval_episodes = total_banks * ep
    counterfactual_rows = total_eval_episodes * paths
    storage_gib = counterfactual_rows * float(a["storage_gib_per_counterfactual_row"])
    cap = a["compute_cap"]
    within_ep = total_eval_episodes <= cap["max_eval_episodes"]
    within_store = storage_gib <= cap["max_storage_gib"]

    # forced-exploration / probe planning (Safe-Probe)
    zc = stats.norm.ppf(1 - pa) + stats.norm.ppf(pw)
    ac_banks = int(math.ceil((zc / (a["min_action_change"] - 0)) ** 2 * 0.25)) if a["min_action_change"] > 0 else None
    ng_banks = int(math.ceil((zc * a["net_gain_sd"] / a["min_net_gain"]) ** 2))
    explored_banks = max(x for x in (ac_banks, ng_banks) if x)
    pilot_banks = int(math.ceil(explored_banks / a["propensity_floor"]))
    probe_count_cap = int(math.ceil((1 + a["probe_safety_margin"]) * explored_banks))

    feasible = bool(within_ep and within_store and h4_ok)
    status = "AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE" if feasible else "D3B_AUTHOR_SPECIFIED_DESIGN_POWER_BLOCKED"
    result = {
        "schema": "opal_s_g3_d3b_power_report_conjunctive_v1", "version": VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(), "status": status,
        "thresholds_selected_by_tool": False,
        "targets": {"marginal_power": pw, "conjunctive_power": float(a["conjunctive_power_target"]),
                    "familywise_alpha": a["alpha_familywise"], "planning_alpha_per_endpoint": pa,
                    "corr_grid": corr_grid, "reps": reps},
        "base_per_endpoint_n": base_n, "fleet_multiplier": mult, "per_endpoint_n": per_endpoint_n,
        "conjunctive_per_corr": per_corr, "z_true_at_base_n": z_true,
        "endpoint_to_stratum": {"H1": "LATENT_POSITIVE_ACTIONABLE", "H2": "LATENT_NULL",
                                "H3": "LATENT_POSITIVE_NONACTIONABLE",
                                "H4": "K0_routed(LATENT_NULL+NONACTIONABLE+INDETERMINATE)",
                                "H5": "LATENT_POSITIVE_ACTIONABLE"},
        "evaluation_cells_by_stratum": eval_cells, "total_evaluation_cells": total_eval_cells,
        "development_calibration_cells": dcc, "total_development_cells": dev_cells,
        "h4_paired_cells_available": n_h4_available, "h4_required": per_endpoint_n["H4_safe_fallback_NI"],
        "h4_sufficient": h4_ok,
        "forced_exploration": {"binding_explored_banks": explored_banks, "implied_min_pilot_banks": pilot_banks,
                               "probe_count_cap": probe_count_cap, "exploration_fraction": a["propensity_floor"]},
        "compute": {"banks_per_cell": bpc, "episodes_per_bank": ep, "counterfactual_paths": paths,
                    "total_cells": total_cells, "total_banks": total_banks,
                    "total_eval_episodes": total_eval_episodes, "counterfactual_rows": counterfactual_rows,
                    "approx_storage_gib": round(storage_gib, 4), "within_episode_cap": within_ep,
                    "within_storage_cap": within_store,
                    "max_eval_episodes": cap["max_eval_episodes"], "max_storage_gib": cap["max_storage_gib"]},
        "arithmetic": {"banks = cells * banks_per_cell": f"{total_cells}*{bpc}={total_banks}",
                       "eval_episodes = banks * episodes": f"{total_banks}*{ep}={total_eval_episodes}",
                       "counterfactual_rows = eval_episodes * paths": f"{total_eval_episodes}*{paths}={counterfactual_rows}"},
        "provenance": {"inputs_sha256": hashlib.sha256(INPUTS.read_bytes()).hexdigest(),
                       "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "note": "No scientific margin relaxed; STRATIFIED cell provisioning meets each endpoint minimum.",
    }
    if not feasible:
        result["minimum_resource_expansion"] = _min_expansion(total_eval_episodes, storage_gib, cap, h4_ok,
                                                              per_endpoint_n["H4_safe_fallback_NI"], n_h4_available)
    return result


def _blocked(a, base, why):
    return {"schema": "opal_s_g3_d3b_power_report_conjunctive_v1", "version": VERSION,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "status": "D3B_AUTHOR_SPECIFIED_DESIGN_POWER_BLOCKED", "reason": why,
            "base_per_endpoint": base}


def _min_expansion(eps, store, cap, h4_ok, h4_req, h4_avail):
    out = {}
    if eps > cap["max_eval_episodes"]:
        out["episode_cap_shortfall_factor"] = round(eps / cap["max_eval_episodes"], 3)
    if store > cap["max_storage_gib"]:
        out["storage_cap_shortfall_gib"] = round(store - cap["max_storage_gib"], 3)
    if not h4_ok:
        out["h4_additional_k0_routed_cells"] = h4_req - h4_avail
    return out


def main():
    res = run()
    (HERE / "opal_s_g3_d3b_power_scenarios_v1.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({"status": res["status"], "per_endpoint_n": res.get("per_endpoint_n"),
                      "fleet_multiplier": res.get("fleet_multiplier"),
                      "compute": {k: res.get("compute", {}).get(k) for k in
                                  ("total_cells", "total_eval_episodes", "counterfactual_rows",
                                   "approx_storage_gib", "within_episode_cap", "within_storage_cap")} if res.get("compute") else None},
                     indent=2))


if __name__ == "__main__":
    main()
