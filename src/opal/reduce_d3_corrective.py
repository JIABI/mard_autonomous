"""OPAL-S / G3-D3 CORRECTIVE reducer: summaries + REAL F1 primary inference from raw ledgers.

Every summary reconstructs from the raw per-cell evaluation ledger. The F1 primary family carries
genuine p-values (H1/H2 exact binomial, H3 bootstrap NI, H4 joint-inversion recovery) via
d3_inference and outer Holm at the frozen familywise alpha. NOT_EVALUATED_SMOKE is NEVER emitted for
a primary p-value; an unevaluable endpoint is conservatively p=1 with an explicit status.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .governance import stable_seed
from . import d3_cost as C
from . import d3_inference as INF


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


def run(cfg, out: Path, smoke: bool):
    raw = out / "raw"; summ = out / "summaries"; rep = out / "reports"; summ.mkdir(parents=True, exist_ok=True)
    ev = _rd(raw / "evaluation_cell_ledger.csv")
    skc = _rd(raw / "safe_k_candidate_ledger.csv")
    ng = _rd(raw / "probe_net_gain_ledger.csv")
    man = json.loads((rep / "generation_manifest.json").read_text())
    g0 = float(cfg["environment"]["g0"]); eps_max = float(cfg["safe_k"]["epsilon_max"])
    S_min = float(cfg["diagnostic"]["S_min"]); Sp_min = float(cfg["diagnostic"]["Sp_min"])
    rho_min = float(cfg["rho"]["rho_min"]); alpha = float(cfg["inference"]["familywise_alpha"])
    reps = int(cfg["inference"]["smoke_bootstrap_replicates"] if smoke else cfg["inference"]["bootstrap_replicates"])
    bseed = stable_seed(man["master_seed"], "bootstrap")

    null_cells = [r for r in ev if r["stratum"] == "NULL"]
    pos_cells = [r for r in ev if r["stratum"] == "POSITIVE"]
    weak_cells = [r for r in ev if r["stratum"] == "WEAK"]

    # 01 strata
    strat = defaultdict(int)
    for r in ev:
        strat[r["stratum"]] += 1
    _w(summ / "01_environment_truth_strata.csv", [{"stratum": s, "n_evaluation_cells": n} for s, n in sorted(strat.items())])

    # 02 diagnostic OC (binding NULL + POSITIVE)
    k_sens = sum(1 for r in pos_cells if r["decision"] == "POSITIVE_OPPORTUNITY")
    k_safe = sum(1 for r in null_cells if r["decision"] != "POSITIVE_OPPORTUNITY")
    n_pos, n_null = len(pos_cells), len(null_cells)
    _w(summ / "02_diagnostic_operating_characteristics.csv", [
        {"endpoint": "sensitivity", "stratum": "POSITIVE", "n": n_pos, "count": k_sens,
         "rate": (k_sens / n_pos if n_pos else 0.0), "target": S_min},
        {"endpoint": "safe_routing_specificity", "stratum": "NULL", "n": n_null, "count": k_safe,
         "rate": (k_safe / n_null if n_null else 0.0), "target": Sp_min},
        {"endpoint": "weak_descriptive_detected", "stratum": "WEAK", "n": len(weak_cells),
         "count": sum(1 for r in weak_cells if r["decision"] == "POSITIVE_OPPORTUNITY"),
         "rate": "", "target": "DESCRIPTIVE"}])

    # H1 / H2 exact binomial
    h1 = {"p_value": INF.exact_binomial_greater(k_sens, n_pos, S_min), "n": n_pos, "count": k_sens,
          "status": ("BINOMIAL" if n_pos else "NOT_EVALUABLE_NO_CELLS")}
    h2 = {"p_value": INF.exact_binomial_greater(k_safe, n_null, Sp_min), "n": n_null, "count": k_safe,
          "status": ("BINOMIAL" if n_null else "NOT_EVALUABLE_NO_CELLS")}
    # H3 safe-fallback NI on NULL delta
    null_delta = [_f(r["delta_operational"]) for r in null_cells]
    h3 = INF.ni_bootstrap_pvalue(null_delta, -eps_max, reps, stable_seed(bseed, "H3"))
    # H4 recovery rho on POSITIVE cells (domain-gated by oracle denominator)
    num = [_f(r["rho_numerator"]) for r in pos_cells]; den = [_f(r["rho_denominator"]) for r in pos_cells]
    h4 = INF.recovery_bootstrap_pvalue(num, den, rho_min, reps, stable_seed(bseed, "H4"))

    # 03 safe fallback NI
    _w(summ / "03_safe_fallback_noninferiority.csv", [{"stratum": "NULL", "n": h3["n"], "mean_delta": h3["mean"],
        "margin": -eps_max, "p_value": h3["p_value"], "endpoint_status": h3["status"], "reps": h3["reps"],
        "bootstrap_hash": h3["bootstrap_hash"]}])
    # 04 recovery rho (domain-gated)
    rho_rows = []
    for r in pos_cells:
        d = _f(r["rho_denominator"]); gm = _f(r["G_M"])
        if d <= INF.DEN_FLOOR or gm <= g0:
            rho_rows.append({"fleet_cell_id": r["fleet_cell_id"], "G_M": gm, "rho": "",
                             "status": "NOT_DEFINED_LOW_ORACLE_MARGIN"})
        else:
            rho_rows.append({"fleet_cell_id": r["fleet_cell_id"], "G_M": gm, "rho": _f(r["rho_numerator"]) / d,
                             "status": "DEFINED"})
    _w(summ / "04_opportunity_recovery_rho.csv", rho_rows or [{"fleet_cell_id": "none", "G_M": "", "rho": "", "status": "NO_POSITIVE_CELLS"}])

    # 05 cost-aware H*
    pos_delta = [_f(r["delta_operational"]) for r in pos_cells]
    dm = sum(pos_delta) / len(pos_delta) if pos_delta else 0.0
    shared = float(cfg["cost"]["shared_training_cost"]); pilot = float(cfg["cost"]["pilot_cost_per_bank"]) * int(cfg["banks_per_cell"])
    hs = C.h_star(shared, pilot, dm)
    _w(summ / "05_cost_aware_hstar.csv", [{"stratum": "POSITIVE", "delta_operational": dm, "shared_cost": shared,
        "pilot_cost": pilot, **hs}])

    # 06 probe calibration
    net_ident = sum(1 for r in ng if str(r.get("net_identity_ok")) == "1")
    _w(summ / "06_probe_calibration.csv", [{"n_net_gain_rows": len(ng), "net_identity_ok": net_ident,
        "identity_holds": (net_ident == len(ng))}])

    # 07 Safe-K calibration
    _w(summ / "07_safe_k_calibration.csv", skc or [{"tau": "none", "selected": "no_switch_fallback"}])

    # 08 ablation decomposition (learned-policy value chain)
    def mean(col, cells):
        xs = [_f(r[col]) for r in cells]
        return sum(xs) / len(xs) if xs else 0.0
    v_opal = mean("V_opal", ev); v_k0 = mean("V_K0", ev); v_oracle = mean("V_oracle", ev)
    structural = v_oracle - v_k0
    _w(summ / "08_c2_decomposition.csv", [
        {"quantity": "structural_oracle_value", "value": structural,
         "nested_action_set_check": ("OK_NONNEG" if structural >= -1e-9 else "CONTRACT_OR_SIMULATOR_DEFECT")},
        {"quantity": "learned_policy_value", "value": v_opal - v_k0, "nested_action_set_check": ""},
        {"quantity": "ablation_no_diagnostic", "value": mean("V_abl_no_diagnostic", ev) - v_k0, "nested_action_set_check": ""},
        {"quantity": "ablation_no_safe_k", "value": mean("V_abl_no_safe_k", ev) - v_k0, "nested_action_set_check": ""},
        {"quantity": "ablation_no_probe", "value": mean("V_abl_no_probe", ev) - v_k0, "nested_action_set_check": ""}])

    # 09 F1 primary Holm family — REAL p-values (never NOT_EVALUATED_SMOKE)
    fam = INF.primary_family(h1, h2, h3, h4, alpha)
    _w(summ / "09_primary_holm_family.csv", fam)

    # 10 registered claim checks
    _w(summ / "10_registered_claim_checks.csv", [
        {"claim": "PC1_diagnostic_validity", "family": "F1", "verdict": _verdict(fam, ("H1_sensitivity", "H2_safe_specificity"))},
        {"claim": "PC2_safe_fallback", "family": "F1", "verdict": _verdict(fam, ("H3_safe_fallback_NI",))},
        {"claim": "PC3_opportunity_recovery", "family": "F1", "verdict": _verdict(fam, ("H4_recovery_rho",))},
        {"claim": "PC4_cost_aware_adoption", "family": "F3_estimation", "verdict": hs["status"]}])

    # 11 integrity
    _w(summ / "11_integrity_checks.csv", [
        {"check": "net_evoi_identity", "violations": len(ng) - net_ident, "ok": (net_ident == len(ng))},
        {"check": "primary_family_four_members", "violations": 0 if len(fam) == 4 else 1, "ok": len(fam) == 4},
        {"check": "no_blank_primary_pvalue", "violations": sum(1 for r in fam if r["p_value"] in ("", None)),
         "ok": all(r["p_value"] not in ("", None) for r in fam)},
        {"check": "environment_strata_present", "violations": 0, "ok": len(strat) >= 1}])

    # 12 achieved sample size vs power V3
    v3 = json.loads((Path(__file__).resolve().parents[2] / "design" / "opal_s_g3_d3_power_scenarios_v3.json").read_text())
    mins = v3["solution"]["per_endpoint_n"]
    _w(summ / "12_achieved_sample_size.csv", [
        {"endpoint": "H1", "achieved_n": n_pos, "required_n": mins["H1"], "meets": n_pos >= mins["H1"]},
        {"endpoint": "H2", "achieved_n": n_null, "required_n": mins["H2"], "meets": n_null >= mins["H2"]},
        {"endpoint": "H3", "achieved_n": h3["n"], "required_n": mins["H3"], "meets": h3["n"] >= mins["H3"]},
        {"endpoint": "H4", "achieved_n": h4["n"], "required_n": mins["H4"], "meets": h4["n"] >= mins["H4"]}])
    return {"n_cells": len(ev), "smoke": smoke, "F1": {r["member"]: r["p_value"] for r in fam}}


def _verdict(fam, members):
    rows = [r for r in fam if r["member"] in members]
    if all(r["status"] == "SUPPORT" for r in rows):
        return "SUPPORT"
    return "FAIL"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    smoke = args.smoke or cfg.get("run_role") == "NON_EVIDENTIARY_SMOKE"
    r = run(cfg, args.output.resolve(), smoke)
    print(json.dumps({"status": "REDUCED_D3_CORRECTIVE", **r}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
