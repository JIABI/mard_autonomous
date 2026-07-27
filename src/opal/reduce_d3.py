"""OPAL-S / G3-D3 reducer: builds summaries 01-11 from the raw ledgers.

Every summary is independently reconstructable from raw. In smoke runs, all scientific conclusions
are `NOT_EVALUATED_SMOKE`; only a development run may carry SUPPORT/FAIL/NOT_DEFINED verdicts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from . import d3_cost as C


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


def _cp_lower(k, n, conf=0.95):
    if n == 0 or k == 0:
        return 0.0
    from scipy import stats
    return float(stats.beta.ppf(1 - conf, k, n - k + 1))


def _cp_upper(k, n, conf=0.95):
    if n == 0 or k == n:
        return 1.0
    from scipy import stats
    return float(stats.beta.ppf(conf, k + 1, n - k))


def _mean_lcb(xs, z=1.6448536269514722):
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
    se = math.sqrt(v / n)
    return m, se, m - z * se


def run(cfg, out: Path, smoke: bool):
    raw = out / "raw"; summ = out / "summaries"; summ.mkdir(parents=True, exist_ok=True)
    SM = "NOT_EVALUATED_SMOKE"
    env = _rd(raw / "environment_truth_registry.csv")
    diag = _rd(raw / "diagnostic_decision_ledger.csv")
    cost = _rd(raw / "resource_cost_ledger.csv")
    skc = _rd(raw / "safe_k_candidate_ledger.csv")
    sksw = _rd(raw / "safe_k_switch_ledger.csv")
    ng = _rd(raw / "probe_net_gain_ledger.csv")
    ev = _rd(raw / "evaluation_episode_ledger.csv")
    g0 = float(cfg["environment"]["g0"]); g1 = float(cfg["environment"]["g1"])
    rho_min = float(cfg["rho"]["rho_min"]); eps_max = float(cfg["safe_k"]["epsilon_max"])
    S_min = float(cfg["diagnostic"]["S_min"]); Sp_min = float(cfg["diagnostic"]["Sp_min"])

    # 01 environment truth strata
    strat = defaultdict(int); tcnt = defaultdict(int)
    for r in env:
        strat[r["stratum"]] += 1; tcnt[r["T_label"]] += 1
    _w(summ / "01_environment_truth_strata.csv",
       [{"stratum": s, "n_fleet_cells": n} for s, n in sorted(strat.items())]
       + [{"stratum": "T:" + t, "n_fleet_cells": n} for t, n in sorted(tcnt.items())])

    # 02 diagnostic OC (binding on NULL + POSITIVE; WEAK descriptive)
    def oc(stratum, success_pred):
        cells = [r for r in diag if r["stratum"] == stratum]
        n = len(cells); k = sum(1 for r in cells if success_pred(r))
        return n, k, _cp_lower(k, n), _cp_upper(k, n)
    n_pos, k_sens, sens_lcb, _ = oc("POSITIVE", lambda r: r["decision"] == "POSITIVE_OPPORTUNITY")
    n_null, k_safe, safe_lcb, _ = oc("NULL", lambda r: r["decision"] in ("NO_OPPORTUNITY", "INDETERMINATE"))
    _, k_fp, _, fp_ucb = oc("NULL", lambda r: r["decision"] == "POSITIVE_OPPORTUNITY")
    _, k_mo, _, mo_ucb = oc("POSITIVE", lambda r: r["decision"] != "POSITIVE_OPPORTUNITY")
    indec = sum(1 for r in diag if r["decision"] == "INDETERMINATE"); fb = sum(1 for r in diag if r["decision"] != "POSITIVE_OPPORTUNITY")
    _w(summ / "02_diagnostic_operating_characteristics.csv", [
        {"endpoint": "sensitivity", "stratum": "POSITIVE", "n": n_pos, "count": k_sens, "lcb": sens_lcb,
         "target": S_min, "status": (SM if smoke else ("SUPPORT" if sens_lcb >= S_min else "FAIL"))},
        {"endpoint": "safe_routing_specificity", "stratum": "NULL", "n": n_null, "count": k_safe, "lcb": safe_lcb,
         "target": Sp_min, "status": (SM if smoke else ("SUPPORT" if safe_lcb >= Sp_min else "FAIL"))},
        {"endpoint": "false_positive_rate_derived", "stratum": "NULL", "n": n_null, "count": k_fp, "ucb": fp_ucb,
         "target": round(1 - Sp_min, 4), "status": "DERIVED_CONSISTENCY"},
        {"endpoint": "missed_opportunity_rate_derived", "stratum": "POSITIVE", "n": n_pos, "count": k_mo, "ucb": mo_ucb,
         "target": round(1 - S_min, 4), "status": "DERIVED_CONSISTENCY"},
        {"endpoint": "indecision_rate", "stratum": "all", "n": len(diag), "count": indec, "lcb": "",
         "target": "", "status": "DESCRIPTIVE"},
        {"endpoint": "route_to_fallback_rate", "stratum": "all", "n": len(diag), "count": fb, "lcb": "",
         "target": "", "status": "DESCRIPTIVE"}])

    # 03 safe fallback non-inferiority (NULL stratum cohort)
    null_delta = [float(c["delta_operational"]) for c in cost if c["stratum"] == "NULL"]
    m, se, lcb = _mean_lcb(null_delta)
    _w(summ / "03_safe_fallback_noninferiority.csv", [{"stratum": "NULL", "n_cells": len(null_delta),
        "mean_delta_V_opal_minus_K0": m, "se": se, "cohort_lcb": lcb, "margin": -eps_max,
        "status": (SM if smoke else ("SUPPORT" if lcb >= -eps_max else "FAIL"))}])

    # 04 opportunity recovery rho (POSITIVE, domain-gated)
    rho_rows = []
    for c in cost:
        if c["stratum"] != "POSITIVE":
            continue
        gm = next((float(r["G_M"]) for r in env if r["fleet_cell_id"] == c["fleet_cell_id"]), 0.0)
        den = float(c["rho_denominator"])
        if gm <= g0 or den <= 1e-6:
            rho_rows.append({"fleet_cell_id": c["fleet_cell_id"], "G_M": gm, "rho": "",
                             "status": "NOT_DEFINED_LOW_ORACLE_MARGIN"})
        else:
            rho = float(c["rho_numerator"]) / den
            rho_rows.append({"fleet_cell_id": c["fleet_cell_id"], "G_M": gm, "rho": rho,
                             "status": (SM if smoke else ("SUPPORT" if rho >= rho_min else "FAIL"))})
    _w(summ / "04_opportunity_recovery_rho.csv", rho_rows or [{"fleet_cell_id": "none", "G_M": "", "rho": "", "status": "NO_POSITIVE_CELLS"}])

    # 05 cost-aware H*
    pos_delta = [float(c["delta_operational"]) for c in cost if c["stratum"] == "POSITIVE"]
    dm, dse, dlcb = _mean_lcb(pos_delta) if pos_delta else (0.0, 0.0, 0.0)
    shared = float(cfg["cost"]["shared_training_cost"]); pilot = float(cfg["cost"]["pilot_cost_per_bank"]) * int(cfg["banks_per_cell"])
    hs = C.h_star(shared, pilot, dm, dm - 1.6448536269514722 * dse, dm + 1.6448536269514722 * dse)
    _w(summ / "05_cost_aware_hstar.csv", [{"stratum": "POSITIVE", "delta_operational": dm, "delta_lcb": dlcb,
        "shared_cost": shared, "pilot_cost": pilot, **hs, "status": (SM if smoke else hs["status"])}])

    # 06 probe calibration
    net_ident = sum(1 for r in ng if str(r.get("net_identity_ok")) == "1"); n_ng = len(ng)
    _w(summ / "06_probe_calibration.csv", [{"n_net_gain_rows": n_ng, "net_identity_ok": net_ident,
        "identity_holds": net_ident == n_ng, "status": (SM if smoke else "DESCRIPTIVE")}])

    # 07 Safe-K calibration
    sel = [r for r in skc if str(r.get("selected")) == "True"]
    _w(summ / "07_safe_k_calibration.csv", [{"tau": r["tau"], "switch_rate": r["switch_rate"],
        "switch_rate_ucb": r["switch_rate_ucb"], "epsilon_registry": r["epsilon_registry"],
        "delta_harm_ceiling": r["delta_harm_ceiling"], "cohort_value_lcb": r["cohort_value_lcb"],
        "eligible": r["eligible"], "selected": r["selected"]} for r in skc]
       or [{"tau": "none", "selected": "no_switch_fallback"}])

    # 08 C2-style decomposition (OPAL-S structural/info/policy/mediation) — descriptive
    v_opal = sum(float(c["V_opal"]) for c in cost) / max(len(cost), 1)
    v_k0 = sum(float(c["V_K0"]) for c in cost) / max(len(cost), 1)
    v_oracle = sum(float(c["V_oracle"]) for c in cost) / max(len(cost), 1)
    structural_oracle = v_oracle - v_k0
    _w(summ / "08_c2_decomposition.csv", [
        {"quantity": "structural_oracle_value", "value": structural_oracle,
         "nested_action_set_check": ("OK_NONNEG" if structural_oracle >= -1e-9 else "CONTRACT_OR_SIMULATOR_DEFECT")},
        {"quantity": "learned_policy_value", "value": v_opal - v_k0, "nested_action_set_check": ""},
        {"quantity": "information_value", "value": v_opal - v_k0, "nested_action_set_check": ""},
        {"quantity": "mediation", "value": (v_opal - v_k0) - structural_oracle, "nested_action_set_check": ""}])

    # 09 primary Holm family (F1) — 4 endpoints; smoke -> not evaluated
    from scipy import stats
    def binom_p(k, n, p0, greater=True):
        if n == 0:
            return 1.0
        return float(stats.binomtest(k, n, p0, alternative=("greater" if greater else "less")).pvalue)
    p_sens = binom_p(k_sens, n_pos, S_min) if not smoke else None
    p_spec = binom_p(k_safe, n_null, Sp_min) if not smoke else None
    _, _, ni_lcb = _mean_lcb(null_delta)
    p_ni = (1 - stats.norm.cdf((m + eps_max) / se)) if (not smoke and se > 0) else None
    pos_rho = [float(r["rho"]) for r in rho_rows if r.get("rho") not in ("", None)]
    rm, rse, rlcb = _mean_lcb(pos_rho) if pos_rho else (0.0, 0.0, 0.0)
    p_rho = (1 - stats.norm.cdf((rm - rho_min) / rse)) if (not smoke and rse > 0 and pos_rho) else None
    endpoints = [("H1_sensitivity", p_sens), ("H2_safe_specificity", p_spec),
                 ("H3_safe_fallback_NI", p_ni), ("H4_recovery_rho", p_rho)]
    # outer Holm
    holm_rows = []
    if smoke or any(p is None for _, p in endpoints):
        for name, _ in endpoints:
            holm_rows.append({"member": name, "p_value": "", "holm_adjusted": "", "status": SM})
    else:
        order = sorted(range(4), key=lambda i: endpoints[i][1]); m4 = 4
        adj = [None] * 4; running = 0.0
        for rank, idx in enumerate(order):
            a = endpoints[idx][1] * (m4 - rank); running = max(running, a); adj[idx] = min(running, 1.0)
        for i, (name, p) in enumerate(endpoints):
            holm_rows.append({"member": name, "p_value": p, "holm_adjusted": adj[i],
                              "status": ("SUPPORT" if adj[i] <= 0.05 else "FAIL")})
    _w(summ / "09_primary_holm_family.csv", holm_rows)

    # 10 registered claim checks
    _w(summ / "10_registered_claim_checks.csv", [
        {"claim": "PC1_diagnostic_validity", "family": "F1", "status": SM if smoke else "SEE_02"},
        {"claim": "PC2_safe_fallback", "family": "F1", "status": SM if smoke else "SEE_03"},
        {"claim": "PC3_opportunity_recovery", "family": "F1", "status": SM if smoke else "SEE_04"},
        {"claim": "PC4_cost_aware_adoption", "family": "F3_estimation", "status": SM if smoke else "SEE_05"}])

    # 11 integrity checks (reconstruction identities)
    # cost ledger V_opal reconstructs from evaluation episode ledger
    ev_by = defaultdict(dict)
    for r in ev:
        ev_by[r["bank_id"]][r["policy"]] = float(r["op_utility"])
    recon_bad = 0
    cell_opal = defaultdict(list)
    for r in ev:
        if r["policy"] == "opal":
            cell_opal[r["fleet_cell_id"]].append(float(r["op_utility"]))
    for c in cost:
        want = float(c["V_opal"]); got = (sum(cell_opal[c["fleet_cell_id"]]) / len(cell_opal[c["fleet_cell_id"]])) if cell_opal[c["fleet_cell_id"]] else 0.0
        if abs(want - got) > 1e-9:
            recon_bad += 1
    _w(summ / "11_integrity_checks.csv", [
        {"check": "net_evoi_identity", "violations": n_ng - net_ident, "ok": net_ident == n_ng},
        {"check": "cost_ledger_reconstructs_from_episodes", "violations": recon_bad, "ok": recon_bad == 0},
        {"check": "environment_strata_present", "violations": 0, "ok": len(strat) >= 1}])
    return {"n_cells": len(env), "smoke": smoke}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    smoke = args.smoke or cfg.get("run_role") == "NON_EVIDENTIARY_SMOKE"
    r = run(cfg, args.output.resolve(), smoke)
    print(json.dumps({"status": "REDUCED_D3", **r}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
