#!/usr/bin/env python3
"""OPAL-S / G3-D3 DESIGN-ONLY power & feasibility calculator.

STRICT SCOPE (pre-freeze, design stage):
  * deterministic, explicitly seeded, analytic + light-simulation power/feasibility ONLY;
  * imports NO D3 generator / Safe-K / Safe-Probe policy / reducer / validator;
  * writes NOTHING into any D2 output directory and produces NO experimental results;
  * may read D2 summaries READ-ONLY for variance / bounded-outcome-range calibration, recording
    the exact source path + sha256 (variance/compute calibration only — NEVER to choose a
    scientific threshold g0/g1/epsilon/rho_min, which are author decisions);
  * NEVER selects a scientific threshold. For each AUTHOR-candidate threshold it reports the
    required n / MDE / band width / cost and a feasible/infeasible flag.

This module is design-only tooling. It does not count as a D3 development iteration and must not
be imported by any future formal D3 runner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

VERSION = "opal_s_g3_d3_power_design_only_v1"
HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- exact binomial (CP)
def cp_lower(k: int, n: int, conf: float) -> float:
    """One-sided Clopper–Pearson LOWER bound for a Binomial(n, p) proportion at level `conf`."""
    if n <= 0:
        return 0.0
    if k <= 0:
        return 0.0
    return float(stats.beta.ppf(1.0 - conf, k, n - k + 1))


def cp_upper(k: int, n: int, conf: float) -> float:
    """One-sided Clopper–Pearson UPPER bound for a Binomial(n, p) proportion at level `conf`."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(conf, k + 1, n - k))


def oc_required_cells(p_true: float, limit: float, direction: str, conf: float, assurance: float,
                      n_max: int = 4000) -> dict:
    """Minimum #cells so that, at true rate `p_true`, the one-sided exact-binomial bound clears
    `limit` with probability >= `assurance`.
      direction='geq'  (e.g. sensitivity>=S_min): PASS when cp_lower(X,n) >= limit
      direction='leq'  (e.g. false-positive<=F_max): PASS when cp_upper(X,n) <= limit
    Returns {n, achieved_assurance, feasible}. Exact binomial over X (no normal approx)."""
    if not (0.0 < p_true < 1.0) or not (0.0 <= limit <= 1.0):
        return {"n": None, "achieved_assurance": None, "feasible": False, "note": "bad_inputs"}
    if direction == "geq" and p_true <= limit:
        return {"n": None, "achieved_assurance": 0.0, "feasible": False, "note": "true_rate_not_above_limit"}
    if direction == "leq" and p_true >= limit:
        return {"n": None, "achieved_assurance": 0.0, "feasible": False, "note": "true_rate_not_below_limit"}
    for n in range(2, n_max + 1):
        ks = np.arange(0, n + 1)
        if direction == "geq":
            passing = np.array([cp_lower(int(k), n, conf) >= limit for k in ks])
        else:
            passing = np.array([cp_upper(int(k), n, conf) <= limit for k in ks])
        pmf = stats.binom.pmf(ks, n, p_true)
        a = float(pmf[passing].sum())
        if a >= assurance:
            return {"n": int(n), "achieved_assurance": a, "feasible": True}
    return {"n": None, "achieved_assurance": None, "feasible": False, "note": f"exceeds_n_max={n_max}"}


# ------------------------------------------------------------------ paired non-inferiority (PC2)
def ni_required_n(sd: float, margin: float, alpha: float, power: float, true_effect: float = 0.0) -> dict:
    """One-sided non-inferiority sample size (independent unit = cell). Testing
    H0: effect <= -margin vs H1: effect > -margin, at a true effect `true_effect` (default 0).
    n = ((z_{1-alpha}+z_{1-power}) * sd / (true_effect + margin))^2."""
    if margin <= 0 or sd <= 0:
        return {"n": None, "feasible": False, "note": "margin_and_sd_must_be_positive"}
    slack = true_effect + margin
    if slack <= 0:
        return {"n": None, "feasible": False, "note": "true_effect_below_minus_margin"}
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    n = (z * sd / slack) ** 2
    return {"n": int(np.ceil(n)), "z_sum": float(z), "slack": float(slack), "feasible": True}


def ni_mde(sd: float, n: int, alpha: float, power: float) -> float:
    """Minimum detectable NI margin at fixed n (the smallest margin the design can certify)."""
    if n <= 0 or sd <= 0:
        return float("nan")
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    return float(z * sd / np.sqrt(n))


# ------------------------------------------------------------------- ratio recovery (PC3, Fieller)
def ratio_required_n(rho_min: float, denom_mean: float, denom_sd: float, num_sd: float,
                     rho_true: float, alpha: float, power: float, corr: float = 0.0,
                     n_max: int = 20000) -> dict:
    """Required #cells so the Fieller/delta ρ lower confidence bound exceeds ρ_min with `power`,
    under a scenario (denominator oracle headroom `denom_mean`, true recovery `rho_true`).
    Uses a delta-method ρ SE (adequate for design forecasting; the actual analysis uses joint
    Fieller inversion). Denominator must clear a headroom gate (denom_mean>0)."""
    if denom_mean <= 0:
        return {"n": None, "feasible": False, "note": "UNDEFINED_INSUFFICIENT_ORACLE_HEADROOM"}
    if not (0.0 <= rho_min < rho_true <= 2.0):
        return {"n": None, "feasible": False, "note": "need rho_min < rho_true"}
    num_mean = rho_true * denom_mean
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    for n in range(3, n_max + 1):
        se_num = num_sd / np.sqrt(n); se_den = denom_sd / np.sqrt(n)
        cov = corr * se_num * se_den
        # delta-method SE of ratio num/den
        se_rho = np.sqrt(max((se_num**2)/denom_mean**2
                             + (num_mean**2 * se_den**2)/denom_mean**4
                             - 2*num_mean*cov/denom_mean**3, 0.0))
        if se_rho <= 0:
            continue
        if (rho_true - z * se_rho) >= rho_min:
            return {"n": int(n), "rho_se_at_n": float(se_rho), "feasible": True}
    return {"n": None, "feasible": False, "note": f"exceeds_n_max={n_max}"}


# ---------------------------------------------------------------- forced exploration (Safe-Probe)
def exploration_design(min_action_change: float, min_net_gain: float, net_gain_sd: float,
                       propensity_floor: float, alpha: float, power: float) -> dict:
    """Pilot design for BOTH a Bernoulli action-change-rate detection and a continuous
    minimum-net-gain detection. Returns the binding (larger) exploration bank count and the
    implied exploration fraction (fraction of eligible banks force-explored at propensity_floor)."""
    out = {}
    # Bernoulli: detect action-change rate >= min_action_change vs a 0 null, one-sided normal approx
    if 0 < min_action_change < 1:
        p = min_action_change
        z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
        n_ac = (z**2 * p * (1 - p)) / (p**2)
        out["action_change_banks"] = int(np.ceil(n_ac))
    else:
        out["action_change_banks"] = None
    # Continuous bounded net gain: one-sided detection of mean >= min_net_gain vs 0
    if min_net_gain > 0 and net_gain_sd > 0:
        z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
        n_ng = (z * net_gain_sd / min_net_gain) ** 2
        out["net_gain_banks"] = int(np.ceil(n_ng))
    else:
        out["net_gain_banks"] = None
    binding = [v for v in (out.get("action_change_banks"), out.get("net_gain_banks")) if v]
    out["binding_explored_banks"] = max(binding) if binding else None
    # exploration fraction: explored banks are a `propensity_floor` slice of the eligible pool
    if out["binding_explored_banks"] and 0 < propensity_floor <= 1:
        out["implied_min_pilot_banks"] = int(np.ceil(out["binding_explored_banks"] / propensity_floor))
        out["exploration_fraction"] = float(propensity_floor)
    else:
        out["implied_min_pilot_banks"] = None; out["exploration_fraction"] = None
    out["feasible"] = out["binding_explored_banks"] is not None
    return out


# ---------------------------------------------------------------------------- H* band forecast
def hstar_band_forecast(delta_v_per_deploy: float, delta_v_se: float, cost_diff: float,
                        n_cells: int, alpha: float) -> dict:
    """Delta-method simultaneous relative-width forecast for H* = cost_diff / ΔV_per_deploy.
    If ΔV <= 0 -> NO_FINITE_ADOPTION_H (no negative H, no truncation)."""
    if delta_v_per_deploy <= 0:
        return {"h_star": None, "status": "NO_FINITE_ADOPTION_H", "relative_width": None}
    se = delta_v_se / np.sqrt(max(n_cells, 1))
    z = stats.norm.ppf(1 - alpha / 2)
    h = cost_diff / delta_v_per_deploy
    # delta method: Var(H) ~ (cost_diff/ΔV^2)^2 Var(ΔV)
    h_se = abs(cost_diff) / (delta_v_per_deploy**2) * se
    rel = float(2 * z * h_se / h) if h != 0 else None
    return {"h_star": float(h), "h_star_se": float(h_se), "relative_width": rel, "status": "FINITE_FORECAST"}


# ---------------------------------------------------------------- Holm-aware joint power (F1)
def holm_joint_power(true_effects: list, ses: list, margins: list, directions: list, alpha: float,
                     corr: float, reps: int, seed: int) -> dict:
    """Simulate the 4-endpoint one-sided z-tests with an exchangeable correlation `corr`, apply
    Holm at family alpha, and report P(reject ALL) — the joint F1 power. Conservative Bonferroni
    per-endpoint alpha = alpha/len is reported alongside; the design NEVER shrinks below Bonferroni."""
    m = len(true_effects)
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky((1 - corr) * np.eye(m) + corr * np.ones((m, m)))
    z_all = np.zeros(m); reject_all = 0
    for _ in range(reps):
        e = L @ rng.standard_normal(m)
        pvals = []
        for j in range(m):
            # observed = true_effect + noise; one-sided z toward the registered direction
            obs = true_effects[j] + ses[j] * e[j]
            if directions[j] in ("greater", "non_inferior"):
                z = (obs - margins[j]) / ses[j]
                p = 1 - stats.norm.cdf(z)
            else:  # leq
                z = (margins[j] - obs) / ses[j]
                p = 1 - stats.norm.cdf(z)
            pvals.append(p)
        # Holm
        order = np.argsort(pvals)
        rejected = [False] * m
        for rank, idx in enumerate(order):
            thresh = alpha / (m - rank)
            if pvals[idx] <= thresh:
                rejected[idx] = True
            else:
                break
        if all(rejected):
            reject_all += 1
    return {"joint_holm_power": reject_all / reps, "bonferroni_endpoint_alpha": alpha / m,
            "corr": corr, "reps": reps, "note": "design never shrinks below Bonferroni-planned n"}


# ------------------------------------------------------------------- Safe-K delta_harm forecast
def safe_k_delta_harm_table(tau_grid: list, epsilon_max: float, r_max: float,
                            delta_harm_of_tau: dict) -> dict:
    """For each candidate tau, forecast delta_harm(tau,alpha) and epsilon_registry = r_max*delta_harm,
    and flag feasibility vs epsilon_max. delta_harm_of_tau maps tau->forecast (design assumption).
    Registered rule: epsilon_registry <= epsilon_max requires delta_harm <= epsilon_max/r_max."""
    ceiling = epsilon_max / r_max
    rows = []
    any_feasible = False
    for tau in tau_grid:
        dh = float(delta_harm_of_tau.get(str(tau), delta_harm_of_tau.get(tau, float("nan"))))
        eps_reg = r_max * dh
        feas = (dh <= ceiling + 1e-12) and (eps_reg <= epsilon_max + 1e-12)
        any_feasible = any_feasible or feas
        rows.append({"tau": tau, "delta_harm_forecast": dh, "epsilon_registry": eps_reg,
                     "meets_epsilon_max": feas})
    return {"required_delta_harm_ceiling": ceiling, "epsilon_max": epsilon_max, "r_max": r_max,
            "rows": rows, "any_tau_feasible": any_feasible,
            "fallback_if_none": "GLOBAL_FIXED_K0_NO_SWITCH_never_raise_epsilon_or_r_max"}


# --------------------------------------------------------------------------- probe cost cap
def probe_cost_cap(required_explored_banks: int, per_probe_resource_cost: float,
                   safety_margin_fraction: float = 0.10) -> dict:
    """probe_cost_cap = (1+margin) * required_explored_banks * per_probe_cost, rounded UP to the
    minimum auditable integer probe count. The margin is design-only and never result-dependent."""
    if not required_explored_banks or per_probe_resource_cost <= 0:
        return {"probe_count_cap": None, "cost_cap": None}
    count = int(np.ceil((1.0 + safety_margin_fraction) * required_explored_banks))
    return {"probe_count_cap": count, "per_probe_resource_cost": per_probe_resource_cost,
            "cost_cap": float(count * per_probe_resource_cost),
            "safety_margin_fraction": safety_margin_fraction}


# ---------------------------------------------------------------------------- compute budget
def compute_budget(n_cells: int, banks_per_cell: int, episodes: int, eval_paths: int,
                   bytes_per_episode_row: int = 256) -> dict:
    banks = n_cells * banks_per_cell
    total_episodes = banks * episodes
    cf_rows = total_episodes * eval_paths
    return {"banks": int(banks), "total_eval_episodes": int(total_episodes),
            "counterfactual_rows": int(cf_rows),
            "approx_storage_gib": round(cf_rows * bytes_per_episode_row / (1024**3), 3)}


# --------------------------------------------------------------------------- provenance helpers
def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(inputs: dict) -> dict:
    seed = int(inputs.get("seed", 20260901))
    np.random.seed(seed)  # determinism for any light simulation (none stochastic here, but fixed)
    conf = float(inputs["oc_confidence"]); assurance = float(inputs["oc_assurance"])
    alpha = float(inputs["alpha"]); power = float(inputs["target_power"])

    # variance inputs (read-only D2 provenance recorded, used ONLY for variance calibration)
    vin = inputs["variance_inputs"]

    results = {"pc1_oc": [], "pc2_ni": [], "pc3_ratio": [], "exploration": [], "hstar": [],
               "compute": [], "trade_off": []}

    # --- PC1 OC: exact-binomial cell counts for candidate targets & assumed true rates ---
    for sc in inputs["pc1_oc_scenarios"]:
        row = {"label": sc["label"], "endpoint": sc["endpoint"], "limit": sc["limit"],
               "true_rate": sc["true_rate"], "direction": sc["direction"]}
        row.update(oc_required_cells(sc["true_rate"], sc["limit"], sc["direction"], conf, assurance))
        results["pc1_oc"].append(row)

    # --- PC2 NI: required cells for candidate epsilon_max x variance x true-effect ---
    for sc in inputs["pc2_ni_scenarios"]:
        row = {"label": sc["label"], "epsilon_max": sc["epsilon_max"], "sd": sc["sd"],
               "true_effect": sc.get("true_effect", 0.0)}
        row.update(ni_required_n(sc["sd"], sc["epsilon_max"], alpha, power, sc.get("true_effect", 0.0)))
        results["pc2_ni"].append(row)

    # --- PC3 ratio: required cells for candidate rho_min x oracle-headroom scenario ---
    for sc in inputs["pc3_ratio_scenarios"]:
        row = {"label": sc["label"], "rho_min": sc["rho_min"], "rho_true": sc["rho_true"],
               "denom_mean_G_M": sc["denom_mean"], "denom_sd": sc["denom_sd"], "num_sd": sc["num_sd"]}
        row.update(ratio_required_n(sc["rho_min"], sc["denom_mean"], sc["denom_sd"], sc["num_sd"],
                                    sc["rho_true"], alpha, power, sc.get("corr", 0.0)))
        results["pc3_ratio"].append(row)

    # --- forced exploration ---
    for sc in inputs["exploration_scenarios"]:
        row = {"label": sc["label"], "min_action_change": sc["min_action_change"],
               "min_net_gain": sc["min_net_gain"], "net_gain_sd": sc["net_gain_sd"],
               "propensity_floor": sc["propensity_floor"]}
        row.update(exploration_design(sc["min_action_change"], sc["min_net_gain"], sc["net_gain_sd"],
                                      sc["propensity_floor"], alpha, power))
        results["exploration"].append(row)

    # --- H* band forecast ---
    for sc in inputs["hstar_scenarios"]:
        row = {"label": sc["label"], "delta_v_per_deploy": sc["delta_v_per_deploy"],
               "cost_diff": sc["cost_diff"], "n_cells": sc["n_cells"]}
        row.update(hstar_band_forecast(sc["delta_v_per_deploy"], sc["delta_v_se"], sc["cost_diff"],
                                       sc["n_cells"], alpha))
        results["hstar"].append(row)

    # --- compute budget for candidate grids ---
    cap = inputs["compute_cap"]
    for sc in inputs["compute_scenarios"]:
        row = {"label": sc["label"], **compute_budget(sc["n_cells"], sc["banks_per_cell"],
                                                       sc["episodes"], sc["eval_paths"])}
        row["within_storage_cap_gib"] = (row["approx_storage_gib"] <= cap["max_storage_gib"])
        row["within_episode_cap"] = (row["total_eval_episodes"] <= cap["max_eval_episodes"])
        row["feasible"] = bool(row["within_storage_cap_gib"] and row["within_episode_cap"])
        results["compute"].append(row)

    # --- trade-off table: pair OC cell counts with compute feasibility (design region, NOT frozen) ---
    for oc in results["pc1_oc"]:
        if oc.get("n"):
            for cp in results["compute"]:
                results["trade_off"].append({
                    "oc_label": oc["label"], "oc_cells": oc["n"], "compute_label": cp["label"],
                    "compute_feasible": cp["feasible"],
                    "jointly_feasible": bool(oc.get("feasible") and cp["feasible"] and oc["n"] <= cp["banks"] // 1)})

    any_joint = any(t.get("jointly_feasible") for t in results["trade_off"]) if results["trade_off"] else False
    status = "DESIGN_SCENARIOS_COMPUTED_AUTHOR_SELECTION_REQUIRED" if any_joint else "D3_PREREG_POWER_DESIGN_BLOCKED"

    return {
        "schema": "opal_s_g3_d3_power_report_design_only",
        "version": VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "seed": seed,
        "status": status,
        "thresholds_selected_by_tool": False,
        "note": "Design-only. No scientific threshold is selected here; all such fields remain author decisions.",
        "provenance": {
            "variance_inputs": vin,
            "inputs_sha256": _sha_text(json.dumps(inputs, sort_keys=True)),
            "code_sha256": _sha_file(Path(__file__)),
        },
        "results": results,
    }


def run_author_selected(a: dict) -> dict:
    """Design at the AUTHOR-SPECIFIED thresholds (2026-07-23), with the conservative Bonferroni
    per-endpoint alpha = alpha/4 for F1 planning, plus the Safe-K delta_harm table, probe cost cap,
    and Holm joint-power simulation. Reports AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE or
    D3_AUTHOR_SPECIFIED_DESIGN_POWER_BLOCKED. Never mutates the author thresholds."""
    seed = int(a.get("seed", 20260901))
    alpha = float(a["alpha"]); power = float(a["target_power"]); m = 4
    a_endpoint = alpha / m                                  # Bonferroni planning alpha (0.0125)
    conf = 1.0 - a_endpoint                                 # one-sided CP confidence for OC
    assurance = float(a["oc_assurance"])
    S_min = float(a["S_min"]); Sp_min = float(a["Sp_min"])
    eps_max = float(a["epsilon_max"]); r_max = float(a["r_max"]); rho_min = float(a["rho_min"])
    res = {"author_thresholds": {"g0": a["g0"], "g1": a["g1"], "S_min": S_min, "Sp_min": Sp_min,
                                 "epsilon_max": eps_max, "r_max": r_max, "rho_min": rho_min,
                                 "alpha": alpha, "F_max_derived": 1 - Sp_min, "M_max_derived": 1 - S_min}}

    # --- H1/H2 OC required cells at Bonferroni endpoint alpha ---
    res["oc"] = {
        "H1_sensitivity": oc_required_cells(a["assumed_true_sensitivity"], S_min, "geq", conf, assurance),
        "H2_safe_specificity": oc_required_cells(a["assumed_true_specificity"], Sp_min, "geq", conf, assurance),
        "endpoint_alpha_bonferroni": a_endpoint, "cp_confidence": conf}

    # --- H3 PC2 NI required cells at Bonferroni endpoint alpha ---
    res["pc2_ni"] = [{"cell_sd": sd, **ni_required_n(sd, eps_max, a_endpoint, power)}
                     for sd in a["cell_sd_scenarios"]]

    # --- H4 PC3 ratio required cells (headroom >= g1) ---
    res["pc3_ratio"] = [{"denom_mean_G_M": gm, "rho_true": a["rho_true_scenario"],
                         **ratio_required_n(rho_min, gm, a["ratio_denom_sd"], a["ratio_num_sd"],
                                            a["rho_true_scenario"], a_endpoint, power, a.get("ratio_corr", 0.3))}
                        for gm in a["oracle_headroom_scenarios"]]

    # --- forced exploration + probe cost cap ---
    expl = exploration_design(a["min_action_change"], a["min_net_gain"], a["net_gain_sd"],
                              a["propensity_floor"], a_endpoint, power)
    res["exploration"] = expl
    res["probe_cost_cap"] = probe_cost_cap(expl.get("binding_explored_banks"),
                                           a["per_probe_resource_cost"], a.get("probe_safety_margin", 0.10))

    # --- Safe-K delta_harm table ---
    res["safe_k"] = safe_k_delta_harm_table(a["tau_grid"], eps_max, r_max, a["delta_harm_forecast_of_tau"])

    # --- Holm joint power at author targets ---
    hs = a["holm_sim"]
    res["holm_joint_power"] = holm_joint_power(hs["true_effects"], hs["ses"], hs["margins"],
                                               hs["directions"], alpha, hs["corr"], int(hs["reps"]), seed)

    # --- H* forecast ---
    res["hstar"] = [{"label": s["label"], **hstar_band_forecast(s["delta_v_per_deploy"], s["delta_v_se"],
                     s["cost_diff"], s["n_cells"], alpha)} for s in a["hstar_scenarios"]]

    # --- compute budget: replicate a 3x3 grid to reach the binding required independent cells ---
    cap = a["compute_cap"]
    binding_cells = max([r["n"] for r in [res["oc"]["H1_sensitivity"], res["oc"]["H2_safe_specificity"]] if r.get("n")]
                        + [r["n"] for r in res["pc2_ni"] if r.get("n")]
                        + [r["n"] for r in res["pc3_ratio"] if r.get("n")] + [1])
    grid_cells = int(a["grid_cells"])
    reps_needed = int(np.ceil(binding_cells / grid_cells))
    cb = compute_budget(grid_cells * reps_needed, a["banks_per_cell"], a["episodes"], a["eval_paths"])
    cb["fleet_replicates_needed"] = reps_needed; cb["binding_required_cells"] = binding_cells
    cb["within_storage_cap"] = cb["approx_storage_gib"] <= cap["max_storage_gib"]
    cb["within_episode_cap"] = cb["total_eval_episodes"] <= cap["max_eval_episodes"]
    res["compute"] = cb

    feasible = bool(cb["within_storage_cap"] and cb["within_episode_cap"]
                    and res["oc"]["H1_sensitivity"].get("feasible") and res["oc"]["H2_safe_specificity"].get("feasible")
                    and any(r.get("feasible") for r in res["pc2_ni"])
                    and any(r.get("feasible") for r in res["pc3_ratio"])
                    and expl.get("feasible") and res["safe_k"]["any_tau_feasible"])
    status = "AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE" if feasible else "D3_AUTHOR_SPECIFIED_DESIGN_POWER_BLOCKED"
    return {"schema": "opal_s_g3_d3_power_report_author_selected_v2", "version": VERSION,
            "generated_utc": datetime.now(timezone.utc).isoformat(), "seed": seed,
            "status": status, "thresholds_selected_by_tool": False,
            "note": "Author thresholds are fixed inputs; the tool only reports feasibility and never loosens a margin.",
            "provenance": {"variance_inputs": a.get("variance_inputs"),
                           "inputs_sha256": _sha_text(json.dumps(a, sort_keys=True)),
                           "code_sha256": _sha_file(Path(__file__))},
            "results": res}


def conjunctive_power(n_per_endpoint: list, true_z: list, alpha: float, corr: float,
                      reps: int, seed: int) -> dict:
    """Joint Holm power that ALL endpoints reject, given per-endpoint standardized true effect
    z_true[j] = (true_effect - margin)/SE_j at the planned n. Exchangeable Gaussian copula with
    correlation `corr`. Returns marginal powers + conjunctive (all-reject) probability."""
    m = len(true_z)
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky((1 - corr) * np.eye(m) + corr * np.ones((m, m)))
    reject_all = 0; marg = np.zeros(m)
    for _ in range(reps):
        e = L @ rng.standard_normal(m)
        z = np.array(true_z) + e                      # observed z per endpoint
        pvals = 1 - stats.norm.cdf(z)                 # one-sided
        # Holm at family alpha
        order = np.argsort(pvals); rej = [False] * m
        for rank, idx in enumerate(order):
            if pvals[idx] <= alpha / (m - rank):
                rej[idx] = True
            else:
                break
        for j in range(m):                            # marginal power at Bonferroni endpoint alpha
            if pvals[j] <= alpha / m:
                marg[j] += 1
        if all(rej):
            reject_all += 1
    return {"conjunctive_power": reject_all / reps,
            "marginal_power_bonferroni_alpha": [float(x / reps) for x in marg], "corr": corr}


def run_v3_conjunctive(a: dict) -> dict:
    """V3: size the design so EVERY F1 endpoint has marginal power >= 0.90 AND the worst-correlation
    conjunctive (all-four-pass) power >= 0.80, at familywise alpha=0.05, WITHOUT relaxing any
    scientific margin. Searches an integer fleet-replicate multiplier on the base per-endpoint n."""
    alpha = float(a["alpha"]); power_marg = 0.90; conj_target = 0.80; m = 4
    reps = int(a.get("v3_reps", 50000)); corr_grid = a.get("corr_grid", [0.0, 0.3, 0.6])
    a_bonf = alpha / m; zc = stats.norm.ppf(1 - a_bonf)         # per-endpoint Bonferroni crit z
    # base per-endpoint n from the author-selected run (marginal power 0.90 at alpha/4)
    base = run_author_selected(a)["results"]
    base_n = {
        "H1": base["oc"]["H1_sensitivity"]["n"], "H2": base["oc"]["H2_safe_specificity"]["n"],
        "H3": max([r["n"] for r in base["pc2_ni"] if r.get("n")]),   # conservative worst cell SD
        "H4": max([r["n"] for r in base["pc3_ratio"] if r.get("n")]),
    }
    # standardized true effect at n: z_true = (true-margin)/(sd/sqrt(n)); calibrate so that at the
    # base n each marginal power ~0.90 => z_true ~ zc + z_{0.90}. We recompute z_true from effect/sd.
    eff = {  # (true_effect - margin, sd) per endpoint on its natural scale
        "H1": (a["assumed_true_sensitivity"] - a["S_min"], (a["S_min"] * (1 - a["S_min"])) ** 0.5),
        "H2": (a["assumed_true_specificity"] - a["Sp_min"], (a["Sp_min"] * (1 - a["Sp_min"])) ** 0.5),
        "H3": (a["epsilon_max"] - 0.0, max(a["cell_sd_scenarios"])),       # NI slack vs worst sd
        "H4": (a["rho_true_scenario"] - a["rho_min"], a["ratio_num_sd"]),
    }
    def ztrue(mult):
        out = []
        for k in ("H1", "H2", "H3", "H4"):
            d, sd = eff[k]; n = base_n[k] * mult
            out.append(d / (sd / (n ** 0.5)))
        return out
    result = None
    for mult in range(1, 21):
        zt = ztrue(mult)
        per_corr = [conjunctive_power([base_n[k] * mult for k in base_n], zt, alpha, c, reps, 20260901 + mult) for c in corr_grid]
        worst = min(pc["conjunctive_power"] for pc in per_corr)
        # marginal power at Bonferroni endpoint alpha = P(z_obs >= zc) = Phi(z_true - zc)
        marg_ok = all(stats.norm.cdf(z - zc) >= power_marg - 1e-9 for z in zt)
        if marg_ok and worst >= conj_target:
            result = {"fleet_multiplier": mult, "per_endpoint_n": {k: base_n[k] * mult for k in base_n},
                      "worst_conjunctive_power": worst, "per_corr": per_corr, "z_true": zt,
                      "marginal_power_ge_0.90": marg_ok}
            break
    status = "AUTHOR_DESIGN_INPUTS_POWER_FEASIBLE" if result else "D3_AUTHOR_SPECIFIED_DESIGN_POWER_BLOCKED"
    # compute budget at the chosen multiplier
    budget = None
    if result:
        binding = max(result["per_endpoint_n"].values())
        grid = int(a["grid_cells"]); reps_needed = int(np.ceil(binding / grid))
        cb = compute_budget(grid * reps_needed, a["banks_per_cell"], a["episodes"], a["eval_paths"])
        cb["fleet_replicates_needed"] = reps_needed; cb["binding_cells"] = binding
        cap = a["compute_cap"]
        cb["within_storage_cap"] = cb["approx_storage_gib"] <= cap["max_storage_gib"]
        cb["within_episode_cap"] = cb["total_eval_episodes"] <= cap["max_eval_episodes"]
        if not (cb["within_storage_cap"] and cb["within_episode_cap"]):
            status = "D3_AUTHOR_SPECIFIED_DESIGN_POWER_BLOCKED"
        budget = cb
    return {"schema": "opal_s_g3_d3_power_report_conjunctive_v3", "version": VERSION,
            "generated_utc": datetime.now(timezone.utc).isoformat(), "seed": 20260901,
            "status": status, "thresholds_selected_by_tool": False,
            "targets": {"marginal_power": power_marg, "conjunctive_power": conj_target, "alpha": alpha,
                        "corr_grid": corr_grid, "reps": reps},
            "base_per_endpoint_n": base_n, "solution": result, "compute": budget,
            "note": "No scientific margin relaxed; only integer fleet replicates increased to meet conjunctive>=0.80."}


def main() -> int:
    ap = argparse.ArgumentParser(description="OPAL-S G3-D3 DESIGN-ONLY power calculator")
    ap.add_argument("--inputs", default=str(HERE / "opal_s_g3_d3_power_inputs.template.json"))
    ap.add_argument("--out", default=str(HERE / "opal_s_g3_d3_power_scenarios.json"))
    ap.add_argument("--author-selected", action="store_true",
                    help="compute the design at the author-specified thresholds (V2)")
    ap.add_argument("--v3-conjunctive", action="store_true",
                    help="size for marginal>=0.90 AND worst-corr conjunctive>=0.80 (V3)")
    args = ap.parse_args()
    inputs = json.loads(Path(args.inputs).read_text())
    if args.v3_conjunctive:
        report = run_v3_conjunctive(inputs)
    elif args.author_selected:
        report = run_author_selected(inputs)
    else:
        report = run(inputs)
    # hard guard: never write into any outputs/ (D2) directory
    outp = Path(args.out).resolve()
    assert "outputs" not in outp.parts, "design tooling must not write into D2 outputs/"
    outp.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "thresholds_selected_by_tool": report["thresholds_selected_by_tool"],
                      "out": str(outp)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
