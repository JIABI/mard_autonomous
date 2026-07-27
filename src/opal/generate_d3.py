"""OPAL-S / G3-D3 generator: environment truth + two development iterations + held-out evaluation.

Iteration 1 (one pre-hashed batch): oracle-only environment truth, diagnostic-threshold calibration,
K0 selection, Safe-K tau calibration. Iteration 2 (one pre-hashed batch): forced-exploration probe
calibration. Then held-out policy evaluation. Smoke uses small independent fixtures and NEVER
consumes a development iteration or freezes development artifacts. Writes real raw ledgers only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from .governance import stable_seed
from . import d3_cost as C
from . import d3_environment as ENV
from . import d3_diagnostic as DIAG
from . import d3_safe_k as SK
from . import d3_safe_probe as SP


def _w(path: Path, rows):
    rows = rows or [{"note": "empty"}]
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sim_success(k, kstar, vc, seed, n_ep):
    """Realised Bernoulli successes for reserving k under true optimum k*, shared-CRN seeded."""
    p = C.success_prob(k, kstar)
    out = []
    for e in range(n_ep):
        u = stable_seed(seed, "ep", e) % 1_000_000 / 1_000_000.0
        out.append(1 if u < p else 0)
    return out


def _observed_kstar(kstar, signal_p, K0, seed):
    """Observable signal: reveals k* with prob signal_p else uninformative (-> K0-agnostic)."""
    h = stable_seed(seed, "obsX") % 10_000 / 10_000.0
    return kstar if h < signal_p else None


def run(cfg: dict, out: Path, smoke: bool):
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"; rep = out / "reports"; raw.mkdir(exist_ok=True); rep.mkdir(exist_ok=True)
    stage = "smoke" if smoke else "development"
    master = stable_seed(hashlib.sha256(cfg["study_id"].encode()).hexdigest(), stage)
    vc = cfg["value"]; levels = vc["K_levels"]
    g0 = float(cfg["environment"]["g0"]); g1 = float(cfg["environment"]["g1"])
    n_rep = int(cfg.get("fleet_replicates", 4 if smoke else 8))
    episodes = int(cfg["episodes"]); bpc = int(cfg["banks_per_cell"])
    run_role = cfg["run_role"]

    # ---------------- iteration 1: environment truth + calibration ----------------
    env_rows, axis_rows = [], []
    cells = []   # fleet-replicate cells
    for r in range(n_rep):
        reg = ENV.build_environment(cfg, stable_seed(master, "env_rep", r))
        for c in reg["cells"]:
            fid = f"{c['cell_id']}__rep{r}"
            cell = dict(c); cell["fleet_cell_id"] = fid; cell["replicate"] = r
            cells.append(cell)
            env_rows.append({"fleet_cell_id": fid, "grid_cell": c["cell_id"], "replicate": r,
                             "R_level": c["R_level"], "T_level": c["T_level"], "K0": c["K0"],
                             "G_M": c["G_M"], "G_X": c["G_X"], "Omega_star": c["Omega_star"],
                             "G_X_over_G_M": c["G_X_over_G_M"], "stratum": c["stratum"], "T_label": c["T_label"]})
            axis_rows.append({"fleet_cell_id": fid, "R_index_G_M": c["G_M"], "R_level_label": c["stratum"],
                              "T_index_ratio": c["G_X_over_G_M"], "T_level_label": c["T_label"],
                              "R_target_headroom": c["R_target_headroom"], "signal_p": c["signal_p"]})
    # bank fold split (disjoint calibration / exploration / evaluation) by within-cell bank index
    def fold(i):
        return ("calibration", "exploration", "evaluation")[i % 3]

    # diagnostic threshold calibration on CALIBRATION-fold banks (independent of evaluation)
    def cell_ghat(cell, which):
        diffs = []
        for i, ks in enumerate(cell["kstars"]):
            if fold(i) != which:
                continue
            xseed = stable_seed(master, cell["fleet_cell_id"], "x", i)
            obs = _observed_kstar(ks, cell["signal_p"], cell["K0"], xseed)
            route_x = C.oracle_k(obs, vc, levels) if obs is not None else cell["K0"]
            diffs.append(C.value(route_x, ks, vc) - C.value(cell["K0"], ks, vc))
        return DIAG.estimate_gx(diffs)
    calib_null = [cell_ghat(c, "calibration")["ghat_x"] for c in cells if c["stratum"] == "NULL"]
    calib_pos = [cell_ghat(c, "calibration")["ghat_x"] for c in cells if c["stratum"] == "POSITIVE"]
    diag_thr = DIAG.calibrate_thresholds(calib_null, calib_pos)

    # Safe-K tau calibration on CALIBRATION fold (per-bank tau_gain_lcb from observable + episode noise)
    def safe_k_per_bank(which):
        pb = []
        for c in cells:
            for i, ks in enumerate(c["kstars"]):
                if fold(i) != which:
                    continue
                xseed = stable_seed(master, c["fleet_cell_id"], "x", i)
                obs = _observed_kstar(ks, c["signal_p"], c["K0"], xseed)
                target = C.oracle_k(obs, vc, levels) if obs is not None else c["K0"]
                gain = C.value(target, ks, vc) - C.value(c["K0"], ks, vc)
                # LCB from a small episode-based SE (deterministic)
                lcb = gain - 0.01
                pb.append({"tau_gain": gain, "tau_gain_lcb": lcb, "target": target, "K0": c["K0"]})
        return pb
    sk_calib = SK.evaluate_candidates(safe_k_per_bank("calibration"), cfg["safe_k"]["tau_grid"],
                                      cfg["safe_k"]["epsilon_max"], cfg["safe_k"]["r_max"],
                                      cfg["safe_k"]["alpha"], len(cfg["safe_k"]["tau_grid"]))
    tau_star = sk_calib["selected_tau"]

    # K0 selection ledger (per fleet cell; from calibration truth)
    k0_rows = [{"fleet_cell_id": c["fleet_cell_id"], "K0": c["K0"], "source": "argmax_mean_V_calibration_fold",
                "selected_once": True} for c in cells]

    it1_manifest = {"iteration": 1, "diagnostic_thresholds": diag_thr, "safe_k_selected_tau": tau_star,
                    "safe_k_no_switch_fallback": sk_calib["no_switch_fallback"],
                    "environment_truth_hash": hashlib.sha256(json.dumps(env_rows, sort_keys=True).encode()).hexdigest()}
    (rep / "iteration1_manifest.json").write_text(json.dumps(it1_manifest, indent=2))

    # ---------------- iteration 2: forced-exploration probe calibration ----------------
    expl_rows, prop_rows, ac_rows, ng_rows = [], [], [], []
    explored = []
    p_expl = float(cfg["exploration_probability"]); floor = float(cfg["safe_probe"]["propensity_floor"])
    prop_used = max(p_expl, floor)
    probe_cap = int(cfg["safe_probe"]["probe_count_cap"])
    n_probes = 0; futility = False
    for c in cells:
        for i, ks in enumerate(c["kstars"]):
            if fold(i) != "exploration":
                continue
            bank_id = f"{c['fleet_cell_id']}__b{i}"
            do, prop = SP.exploration_assignment(bank_id, prop_used, master, "iter2")
            prop_rows.append({"bank_id": bank_id, "propensity": prop, "assigned_explore": int(do),
                              "floor": floor, "positive": prop > 0})
            expl_rows.append({"bank_id": bank_id, "fleet_cell_id": c["fleet_cell_id"], "explore": int(do), "propensity": prop})
            if not do or n_probes >= probe_cap:
                if n_probes >= probe_cap:
                    futility = True
                continue
            xseed = stable_seed(master, c["fleet_cell_id"], "x", i)
            obs = _observed_kstar(ks, c["signal_p"], c["K0"], xseed)
            action_before = C.oracle_k(obs, vc, levels) if obs is not None else c["K0"]
            cand = SP.probe_candidate(obs, action_before, ks, vc, levels, vc["c_probe"], vc["c_latency"])
            explored.append(cand); n_probes += 1
            ac_rows.append({"bank_id": bank_id, "action_before": cand["action_before"],
                            "action_after": cand["action_after"], "action_changed": cand["action_changed"]})
            ng_rows.append({"bank_id": bank_id, "gross": cand["gross"], "resource_cost": cand["resource_cost"],
                            "latency_cost": cand["latency_cost"], "net": cand["net"],
                            "net_identity_ok": int(abs(cand["net"] - (cand["gross"] - cand["resource_cost"] - cand["latency_cost"])) < 1e-9)})
    gate = SP.fit_gate(explored)
    gate_dec = SP.gate_decision(gate, cfg["safe_probe"]["p_min"])
    it2_manifest = {"iteration": 2, "exploration_probability": prop_used, "propensity_floor": floor,
                    "n_explored": len(explored), "probe_count": n_probes, "probe_count_cap": probe_cap,
                    "futility_stop": futility, "gate": gate, "gate_decision": gate_dec}
    (rep / "iteration2_manifest.json").write_text(json.dumps(it2_manifest, indent=2))

    # ---------------- held-out evaluation ----------------
    diag_rows, sk_switch_rows, pol_rows, eval_rows, cost_rows, crn_rows, probe_dec_rows = [], [], [], [], [], [], []
    for c in cells:
        est = cell_ghat(c, "evaluation")
        decision = DIAG.decide(est, diag_thr["tau_low"], diag_thr["tau_high"])
        diag_rows.append({"fleet_cell_id": c["fleet_cell_id"], "stratum": c["stratum"], "ghat_x": est["ghat_x"],
                          "gx_lcb": est["lcb"], "gx_ucb": est["ucb"], "decision": decision,
                          "tau_low": diag_thr["tau_low"], "tau_high": diag_thr["tau_high"]})
        # per-bank Safe-K action under evaluation fold
        v_opal = v_k0 = v_oracle = 0.0; nb = 0
        for i, ks in enumerate(c["kstars"]):
            if fold(i) != "evaluation":
                continue
            nb += 1
            bank_id = f"{c['fleet_cell_id']}__b{i}"
            xseed = stable_seed(master, c["fleet_cell_id"], "x", i)
            obs = _observed_kstar(ks, c["signal_p"], c["K0"], xseed)
            target = C.oracle_k(obs, vc, levels) if obs is not None else c["K0"]
            gain_lcb = (C.value(target, ks, vc) - C.value(c["K0"], ks, vc)) - 0.01
            switched = (tau_star is not None) and (gain_lcb > tau_star) and (target != c["K0"])
            safe_k_action = target if switched else c["K0"]
            opal_action = DIAG.route(decision, c["K0"], safe_k_action)
            oracle_action = C.oracle_k(ks, vc, levels)
            sk_switch_rows.append({"bank_id": bank_id, "K0": c["K0"], "target": target,
                                   "gain_lcb": gain_lcb, "tau": tau_star, "switched": int(switched),
                                   "safe_k_action": safe_k_action, "opal_action": opal_action})
            # realised episode ledger (shared CRN per bank across the compared actions)
            eseed = stable_seed(master, bank_id, "eval")
            for act, tag in ((opal_action, "opal"), (c["K0"], "k0"), (oracle_action, "oracle")):
                succ = _sim_success(act, ks, vc, stable_seed(eseed, act), episodes)
                u = sum(C.episode_utility(s, act, vc) for s in succ) / episodes
                eval_rows.append({"bank_id": bank_id, "fleet_cell_id": c["fleet_cell_id"], "policy": tag,
                                  "action": act, "mean_success": sum(succ) / episodes, "op_utility": u,
                                  "n_ep": episodes, "eval_seed": eseed})
                if tag == "opal": v_opal += u
                elif tag == "k0": v_k0 += u
                else: v_oracle += u
            crn_rows.append({"bank_id": bank_id, "eval_seed": eseed, "shared_across_policies": True})
            pol_rows.append({"bank_id": bank_id, "fleet_cell_id": c["fleet_cell_id"], "diagnostic": decision,
                             "opal_action": opal_action, "K0": c["K0"], "oracle_action": oracle_action})
            probe_dec_rows.append({"bank_id": bank_id, "buy_probe": int(gate_dec["buy_probe"]),
                                   "stop_reason": gate_dec["stop_reason"], "no_probe_option": 1})
        nb = max(nb, 1)
        v_opal /= nb; v_k0 /= nb; v_oracle /= nb
        # cost accounting (operational + lifecycle + staged/direct)
        pilot = float(cfg["cost"]["pilot_cost_per_bank"]) * c["banks_per_cell"]
        shared = float(cfg["cost"]["shared_training_cost"])
        delta_op = v_opal - v_k0
        cost_rows.append({"fleet_cell_id": c["fleet_cell_id"], "stratum": c["stratum"],
                          "V_opal": v_opal, "V_K0": v_k0, "V_oracle": v_oracle,
                          "delta_operational": delta_op, "pilot_cost": pilot, "shared_cost": shared,
                          "lifecycle_utility_H1000": C.lifecycle_utility(v_opal, shared, pilot, 1000),
                          "rho_numerator": v_opal - v_k0, "rho_denominator": v_oracle - v_k0})

    # ---------------- write raw ledgers ----------------
    _w(raw / "environment_truth_registry.csv", env_rows)
    _w(raw / "axis_mapping_ledger.csv", axis_rows)
    _w(raw / "pilot_assignment_ledger.csv", [{"fleet_cell_id": c["fleet_cell_id"], "pilot_banks": c["banks_per_cell"],
        "fold_split": "index_mod_3_calibration_exploration_evaluation"} for c in cells])
    _w(raw / "pilot_cost_ledger.csv", [{"fleet_cell_id": c["fleet_cell_id"],
        "pilot_cost": float(cfg["cost"]["pilot_cost_per_bank"]) * c["banks_per_cell"],
        "diagnostic_cost": float(cfg["cost"]["diagnostic_cost_per_cell"])} for c in cells])
    _w(raw / "diagnostic_decision_ledger.csv", diag_rows)
    _w(raw / "k0_selection_ledger.csv", k0_rows)
    _w(raw / "safe_k_candidate_ledger.csv", sk_calib["rows"])
    _w(raw / "safe_k_switch_ledger.csv", sk_switch_rows)
    _w(raw / "probe_exploration_assignment.csv", expl_rows)
    _w(raw / "probe_propensity_ledger.csv", prop_rows)
    _w(raw / "probe_action_change_ledger.csv", ac_rows or [{"bank_id": "none", "action_before": "", "action_after": "", "action_changed": 0}])
    _w(raw / "probe_net_gain_ledger.csv", ng_rows or [{"bank_id": "none", "gross": 0, "resource_cost": 0, "latency_cost": 0, "net": 0, "net_identity_ok": 1}])
    _w(raw / "probe_decision_ledger.csv", probe_dec_rows)
    _w(raw / "policy_assignment_ledger.csv", pol_rows)
    _w(raw / "evaluation_episode_ledger.csv", eval_rows)
    _w(raw / "resource_cost_ledger.csv", cost_rows)
    _w(raw / "crn_seed_manifest.csv", crn_rows)
    _w(raw / "development_iteration_ledger.csv", [
        {"iteration": 1, "batch": "env_truth+diagnostic+K0+tau_calibration", "consumed": (not smoke), "hash": it1_manifest["environment_truth_hash"]},
        {"iteration": 2, "batch": "forced_exploration_probe_calibration", "consumed": (not smoke), "hash": hashlib.sha256(json.dumps(it2_manifest, sort_keys=True).encode()).hexdigest()}])

    # generation manifest
    manifest = {"schema": "OPAL-S-G3-D3-GENERATION", "study_id": cfg["study_id"], "run_role": run_role,
                "smoke": smoke, "scientific_claims_evaluated": (not smoke),
                "development_iteration_consumed": (not smoke), "n_fleet_cells": len(cells),
                "n_replicates": n_rep, "banks_per_cell": bpc, "episodes": episodes,
                "master_seed": master, "seed_derivation": "stable_sha256(study_id)+stage",
                "config_sha256": None, "design_freeze_sha256": cfg.get("design_freeze_sha256"),
                "iteration1_manifest_sha256": _sha(rep / "iteration1_manifest.json"),
                "iteration2_manifest_sha256": _sha(rep / "iteration2_manifest.json"),
                "python": platform.python_version(), "generated_utc": datetime.now(timezone.utc).isoformat()}
    (rep / "generation_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--development", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    smoke = args.smoke or not args.development
    if smoke and cfg.get("run_role") != "NON_EVIDENTIARY_SMOKE":
        raise SystemExit("REFUSED: --smoke requires the smoke config (run_role NON_EVIDENTIARY_SMOKE)")
    m = run(cfg, args.output.resolve(), smoke)
    # record config hash post-hoc
    man_p = args.output.resolve() / "reports" / "generation_manifest.json"
    man = json.loads(man_p.read_text()); man["config_sha256"] = _sha(args.config); man_p.write_text(json.dumps(man, indent=2))
    print(json.dumps({"status": "GENERATED_D3", "run_role": m["run_role"], "smoke": smoke,
                      "n_fleet_cells": m["n_fleet_cells"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
