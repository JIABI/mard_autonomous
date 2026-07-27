"""OPAL-S / G3-D3B reducer: 14 summaries + REAL five-endpoint F1_D3B inference from raw ledgers.

H1/H2/H3 exact binomial, H4 paired-cohort bootstrap NI, H5 joint-inversion recovery, outer Holm. F2
mechanistic (registered FDR) and F3 estimation summaries are produced but never upgraded to F1. In a
development run no primary p-value is blank or NOT_EVALUATED_SMOKE; a smoke run marks conclusions
NOT_EVALUATED_SMOKE.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .governance import stable_seed
from . import d3b_cost as C
from . import d3b_inference as INF

SM = "NOT_EVALUATED_SMOKE"


def _rd(p):
    return list(csv.DictReader(open(p))) if Path(p).is_file() else []


def _w(p, rows):
    rows = rows or [{"note": "empty"}]
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(p, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in fields})


def _f(x, d=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def _fdr(pvals, alpha):
    """Benjamini-Hochberg adjusted p-values."""
    m = len(pvals); order = sorted(range(m), key=lambda i: pvals[i]); adj = [0.0] * m; prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]; val = min(prev, pvals[i] * m / (rank + 1)); adj[i] = val; prev = val
    return adj


def run(cfg, out: Path, smoke: bool):
    raw = out / "raw"; summ = out / "summaries"; rep = out / "reports"; summ.mkdir(parents=True, exist_ok=True)
    man = json.loads((rep / "generation_manifest.json").read_text())
    truth = _rd(raw / "environment_truth_registry.csv")
    ev = _rd(raw / "evaluation_cell_ledger.csv")
    ng = []
    for part in sorted((raw / "probe_candidate_ledger").glob("part-*.csv")) if (raw / "probe_candidate_ledger").is_dir() else []:
        ng += _rd(part)
    skc = _rd(raw / "safe_k_candidate_ledger.csv")
    S_min = float(cfg["diagnostic"]["S_min"]); Sp_min = float(cfg["diagnostic"]["Sp_min"])
    abst_min = float(cfg["diagnostic"]["abstention_min"]); rho_min = float(cfg["rho"]["rho_min"])
    eps_max = float(cfg["safe_k"]["epsilon_max"]); alpha = float(cfg["inference"]["familywise_alpha"])
    reps = int(cfg["inference"]["smoke_bootstrap_replicates"] if smoke else cfg["inference"]["bootstrap_replicates"])
    bseed = stable_seed(man["master_seed"], "bootstrap")

    def cells(stratum):
        return [r for r in ev if r["stratum"] == stratum]
    act = cells("LATENT_POSITIVE_ACTIONABLE"); null = cells("LATENT_NULL"); nonact = cells("LATENT_POSITIVE_NONACTIONABLE")
    k0routed = [r for r in ev if str(r.get("routed_to_K0")) == "1"]

    # 01 truth strata
    strat = defaultdict(int)
    for r in truth:
        if r["stage"] == "evaluation":
            strat[r["stratum"]] += 1
    _w(summ / "01_truth_strata.csv", [{"stratum": s, "n_evaluation_cells": n} for s, n in sorted(strat.items())])

    # 02 actionability decomposition
    dec = defaultdict(lambda: defaultdict(list))
    for r in truth:
        for col in ("G_M", "G_X", "G_A", "Omega_net", "eta"):
            if r.get(col) not in ("", None):
                dec[r["stratum"]][col].append(_f(r[col]))
    _w(summ / "02_actionability_decomposition.csv", [{"stratum": s,
        "mean_G_M": _mean(dec[s]["G_M"]), "mean_G_X": _mean(dec[s]["G_X"]), "mean_G_A": _mean(dec[s]["G_A"]),
        "mean_Omega_net": _mean(dec[s]["Omega_net"]), "mean_eta": _mean(dec[s]["eta"]),
        "identity_0_le_GX_le_GA_le_GM": all(0 - 1e-9 <= gx <= ga + 1e-9 for gx, ga in zip(dec[s]["G_X"], dec[s]["G_A"]))}
        for s in sorted(dec)])

    # 03 diagnostic OC
    k1 = sum(1 for r in act if r["state"] == "ACTIONABLE_OPPORTUNITY")
    k2 = sum(1 for r in null if r["state"] != "ACTIONABLE_OPPORTUNITY")
    k3 = sum(1 for r in nonact if r["state"] != "ACTIONABLE_OPPORTUNITY")
    from collections import Counter as _C
    _w(summ / "03b_h3_state_breakdown.csv",
       [{"stratum": "LATENT_POSITIVE_NONACTIONABLE", "state": s, "n": c,
         "rate": (c / len(nonact) if nonact else 0.0)} for s, c in sorted(_C(r["state"] for r in nonact).items())]
       or [{"note": "empty"}])
    _w(summ / "03_diagnostic_oc.csv", [
        {"endpoint": "H1_actionable_sensitivity", "stratum": "LATENT_POSITIVE_ACTIONABLE", "n": len(act), "count": k1, "target": S_min},
        {"endpoint": "H2_latent_null_specificity", "stratum": "LATENT_NULL", "n": len(null), "count": k2, "target": Sp_min},
        {"endpoint": "H3_nonactionable_abstention", "stratum": "LATENT_POSITIVE_NONACTIONABLE", "n": len(nonact),
         "count": k3, "target": abst_min, "point_rate": (k3 / len(nonact) if nonact else 0.0),
         "exact_lower_bound": INF.exact_lower_bound(k3, len(nonact)),
         "false_activation_rate": ((len(nonact) - k3) / len(nonact) if nonact else 0.0)},
        {"endpoint": "transition_actionable_call_rate_DESCRIPTIVE", "stratum": "LATENT_POSITIVE_TRANSITION",
         "n": len(cells("LATENT_POSITIVE_TRANSITION")), "count": sum(1 for r in cells("LATENT_POSITIVE_TRANSITION") if r["state"] == "ACTIONABLE_OPPORTUNITY"), "target": "DESCRIPTIVE"}])

    # 04 safe-k calibration
    _w(summ / "04_safe_k_calibration.csv", skc or [{"tau": "none", "selected": "no_switch_fallback"}])
    # 05 probe option value
    net_ok = sum(1 for r in ng if str(r.get("net_identity_ok")) == "1")
    _w(summ / "05_probe_option_value.csv", [{"n_probe_rows": len(ng), "net_identity_ok": net_ok, "identity_holds": net_ok == len(ng)}])

    # F1 endpoints
    h1 = INF.exact_binomial(k1, len(act), S_min, "BINOMIAL")
    h2 = INF.exact_binomial(k2, len(null), Sp_min, "BINOMIAL")
    h3 = INF.exact_binomial(k3, len(nonact), abst_min, "BINOMIAL")
    # H4 on the ACTUALLY-K0-routed cohort, with the frozen sample-size contract enforced first
    deltas = [_f(r["delta_operational"]) for r in k0routed]
    h4 = INF.h4_with_power_gate(deltas, -eps_max, reps, stable_seed(bseed, "H4"))
    num = [_f(r["rho_numerator"]) for r in act]; den = [_f(r["rho_denominator"]) for r in act]
    h5 = INF.recovery_bootstrap_pvalue(num, den, rho_min, reps, stable_seed(bseed, "H5"))

    # 06 safe fallback NI
    _w(summ / "06_safe_fallback_noninferiority.csv", [{"cohort": "actually_K0_routed",
        "actual_K0_routed_n": h4["actual_K0_routed_n"], "required_n": h4["required_n"],
        "meets_power": h4["meets_power"], "mean_delta": h4["mean_delta"], "SE": h4["SE"], "LCB": h4["LCB"],
        "margin": h4["margin"], "bootstrap_p_value": h4["bootstrap_p_value"], "p_value": h4["p_value"],
        "status": h4["status"], "reps": h4["reps"], "bootstrap_hash": h4["bootstrap_hash"]}])
    # 07 actionable recovery
    _w(summ / "07_actionable_recovery.csv", [{"stratum": "LATENT_POSITIVE_ACTIONABLE", "n": h5["n"],
        "rho_point": h5["rho_point"], "rho_min": rho_min, "p_value": h5["p_value"], "endpoint_status": h5["status"], "bootstrap_hash": h5["bootstrap_hash"]}])
    # 08 primary Holm family. p-values / Holm adjustment are ALWAYS computed (so the inference
    # machinery is exercised and independently re-checkable), but in a NON-EVIDENTIARY smoke every
    # scientific CONCLUSION is reported as NOT_EVALUATED_SMOKE.
    fam = INF.primary_family(h1, h2, h3, h4, h5, alpha)
    if smoke:
        for r in fam:
            r["status"] = SM
    _w(summ / "08_primary_holm_family.csv", fam)

    # 09 mechanistic FDR family (F2) — descriptive mechanistic p-values under BH
    f2 = _f2_family(ev, truth, act, nonact, alpha)
    _w(summ / "09_mechanistic_fdr_family.csv", f2)

    # 10-12 F3 estimation
    _w(summ / "10_hstar_by_phi_eta.csv", _hstar(cfg, act))
    _w(summ / "11_h_scenario_lifecycle.csv", _h_lifecycle(cfg, ev))
    v_d3b = _mean([_f(r["V_D3B"]) for r in ev]); v_k0 = _mean([_f(r["V_K0"]) for r in ev]); v_or = _mean([_f(r["V_oracle"]) for r in ev])
    _w(summ / "12_c2_decomposition.csv", [
        {"quantity": "structural_oracle_value", "value": v_or - v_k0, "nested_action_set_check": ("OK_NONNEG" if v_or - v_k0 >= -1e-9 else "CONTRACT_OR_SIMULATOR_DEFECT")},
        {"quantity": "learned_policy_value", "value": v_d3b - v_k0, "nested_action_set_check": ""},
        {"quantity": "diagnostic_information_value", "value": _mean([_f(r["V_d3b_no_probe"]) for r in ev]) - v_k0, "nested_action_set_check": ""},
        {"quantity": "safe_k_no_diagnostic_value", "value": _mean([_f(r["V_safe_k_no_diag"]) for r in ev]) - v_k0, "nested_action_set_check": ""}])

    # 13 registered claim checks
    _w(summ / "13_registered_claim_checks.csv", [
        {"claim": "PC1_actionable_diagnostic", "family": "F1",
         "verdict": SM if smoke else _v(fam, ("H1_actionable_sensitivity", "H2_latent_null_specificity", "H3_nonactionable_abstention"))},
        {"claim": "PC2_safe_fallback", "family": "F1",
         "verdict": SM if smoke else _v(fam, ("H4_safe_fallback_NI",))},
        {"claim": "PC3_actionable_recovery", "family": "F1",
         "verdict": SM if smoke else _v(fam, ("H5_actionable_recovery",))}])

    # 14 integrity
    _w(summ / "14_integrity_checks.csv", [
        {"check": "net_evoi_identity", "violations": len(ng) - net_ok, "ok": net_ok == len(ng)},
        {"check": "primary_family_five_members", "violations": 0 if len(fam) == 5 else 1, "ok": len(fam) == 5},
        {"check": "no_blank_primary_p", "violations": sum(1 for r in fam if r["p_value"] in ("", None)), "ok": all(r["p_value"] not in ("", None) for r in fam)},
        {"check": "actionability_identity_holds", "violations": sum(1 for r in truth if r.get("contract") not in ("OK", "", None)), "ok": all(r.get("contract") in ("OK", "", None) for r in truth)}])

    # achieved sample size vs frozen power
    fr = json.loads((Path(__file__).resolve().parents[2] / "design" / "opal_s_g3_d3b_power_scenarios_v1.json").read_text())["per_endpoint_n"]
    _w(summ / "15_achieved_sample_size.csv", [
        {"endpoint": "H1", "achieved_n": len(act), "required_n": fr["H1_actionable_sensitivity"], "meets": len(act) >= fr["H1_actionable_sensitivity"]},
        {"endpoint": "H2", "achieved_n": len(null), "required_n": fr["H2_latent_null_specificity"], "meets": len(null) >= fr["H2_latent_null_specificity"]},
        {"endpoint": "H3", "achieved_n": len(nonact), "required_n": fr["H3_nonactionable_abstention"], "meets": len(nonact) >= fr["H3_nonactionable_abstention"]},
        {"endpoint": "H4", "achieved_n": h4["n"], "required_n": fr["H4_safe_fallback_NI"], "meets": h4["n"] >= fr["H4_safe_fallback_NI"]},
        {"endpoint": "H5", "achieved_n": h5["n"], "required_n": fr["H5_actionable_recovery"], "meets": h5["n"] >= fr["H5_actionable_recovery"]}])
    res = {"n_cells": len(ev), "smoke": smoke, "F1": {r["member"]: r["p_value"] for r in fam}}
    (rep / "d3b_reduction.json").write_text(json.dumps(res, indent=2))
    return res


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _v(fam, members):
    return "SUPPORT" if all(r["status"] == "SUPPORT" for r in fam if r["member"] in members) else "FAIL"


def _f2_family(ev, truth, act, nonact, alpha):
    import math
    # mechanistic descriptive statistics with simple normal p-values, controlled by BH
    def mean_ci(vals):
        n = len(vals)
        if n < 2:
            return (_mean(vals), 1.0)
        m = _mean(vals); v = sum((x - m) ** 2 for x in vals) / (n - 1); se = math.sqrt(v / n)
        from scipy import stats
        p = float(1 - stats.norm.cdf(m / se)) if se > 0 else (0.0 if m > 0 else 1.0)
        return (m, p)
    rows = []
    m_gain, p_gain = mean_ci([_f(r["delta_operational"]) for r in act])
    rows.append({"member": "actionable_delta_operational", "value": m_gain, "p_value": p_gain})
    m_def, p_def = mean_ci([_f(r["G_M"]) - _f(r["G_A"]) for r in truth if r.get("G_M") not in ("", None)])
    rows.append({"member": "information_deficit_GM_minus_GA", "value": m_def, "p_value": p_def})
    m_sw, p_sw = mean_ci([_f(r["delta_operational"]) for r in ev if r["state"] == "ACTIONABLE_OPPORTUNITY"])
    rows.append({"member": "safe_k_switch_gain", "value": m_sw, "p_value": p_sw})
    ps = [r["p_value"] for r in rows]; adj = _fdr(ps, alpha)
    for i, r in enumerate(rows):
        r["bh_adjusted"] = adj[i]; r["status"] = "SUPPORT_MECHANISTIC" if adj[i] <= alpha else "NS"
    return rows


def _hstar(cfg, act):
    shared = float(cfg["cost"]["shared_training_cost"]); pilot = float(cfg["cost"]["pilot_cost_per_bank"]) * int(cfg["banks_per_cell"])
    dm = _mean([_f(r["delta_operational"]) for r in act])
    hs = C.h_star_d3b(shared, pilot, dm)
    return [{"stratum": "LATENT_POSITIVE_ACTIONABLE", "delta_operational": dm, "shared_cost": shared, "pilot_cost": pilot, **hs}]


def _h_lifecycle(cfg, ev):
    shared = float(cfg["cost"]["shared_training_cost"]); pilot = float(cfg["cost"]["pilot_cost_per_bank"]) * int(cfg["banks_per_cell"])
    vop = _mean([_f(r["V_D3B"]) for r in ev])
    return [{"H": H, "lifecycle_utility": C.lifecycle_utility(vop, shared, pilot, H)} for H in cfg["cost"]["H_scenarios"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path); ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(); cfg = json.loads(args.config.read_text())
    smoke = args.smoke or cfg.get("run_role") == "NON_EVIDENTIARY_SMOKE"
    r = run(cfg, args.output.resolve(), smoke); print(json.dumps({"status": "REDUCED_D3B", **r}, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
