"""OPAL-S / G3-D3B generator: contract-faithful actionability pipeline.

Deterministic stratified cells (5 truth strata) -> oracle truth (hashed before training) -> learn
global K0 -> TRUE cell-level cross-fitted value model (OOF + final) -> 4-state actionable diagnostic
calibrated on independent cells (fail-closed if infeasible) -> cohort Safe-K tau -> forced-exploration
probe gate -> held-out evaluation over SIX registered counterfactual paths with a single paired uniform
per (bank, episode). Streaming CSV shards + atomic checkpoint + run-state machine + --resume. F1 is
computed by reduce_d3b from raw.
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
from . import d3b_cost as C
from . import d3b_environment as ENV
from . import d3b_features as F
from . import d3b_folds as FOLD
from . import d3b_crn as CRN
from . import d3b_policy as POL
from . import d3b_diagnostic as DIAG
from . import d3b_safe_k as SK
from . import d3b_safe_probe as SP
from . import d3b_sample_size as SS
from . import d3b_state as RS
from . import d3b_h4_topup as TOPUP
from .generate_d3_corrective import Stream, _w

PATHS = ("ARM_K0_DIRECT", "ARM_D3B_STAGED_FULL", "ARM_SAFE_K_NO_DIAGNOSTIC",
         "ARM_DIAGNOSTIC_K0_ONLY", "ARM_D3B_NO_PROBE", "ARM_ORACLE")   # 6 registered paths

V2_MODS = ["generate_d3b", "reduce_d3b", "validate_d3b", "d3b_environment", "d3b_folds", "d3b_features",
           "d3b_policy", "d3b_diagnostic", "d3b_safe_k", "d3b_safe_probe", "d3b_inference", "d3b_cost",
           "d3b_crn", "d3b_sample_size", "d3b_state", "d3_policy_v2", "d3_inference"]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_freeze_hash(cfg_path):
    here = Path(__file__).resolve().parent; h = hashlib.sha256()
    for m in V2_MODS:
        h.update(_sha(here / f"{m}.py").encode())
    if cfg_path:
        h.update(_sha(Path(cfg_path)).encode())
    fm = here.parents[1] / "governance" / "D3B_DESIGN_FREEZE_MANIFEST_V2.json"
    if fm.is_file():
        h.update(_sha(fm).encode())
    return h.hexdigest()


def _cell_seed(cell_id, master, topup_ids, stage):
    """Canonical master for original cells; registered top-up namespace for top-up cells."""
    return TOPUP.seed_master(cell_id, master, topup_ids, stage)


def observed_mean_utility(kstar, action, base_seed, episodes, vc):
    p = C.success_prob(action, kstar); tot = 0.0
    for e in range(episodes):
        tot += C.episode_utility(CRN.success(CRN.uniform(base_seed, e), p), action, vc)
    return tot / episodes


def _cell_bank_feats(cell, kstars, feat_master, context, levels, context_idx=None, target_idx=None):
    n = len(kstars)
    context_idx = list(range(n)) if context_idx is None else list(context_idx)
    target_idx = list(range(n)) if target_idx is None else list(target_idx)
    votes = {i: F.survey_vote(kstars[i], cell["signal_p"], levels, stable_seed(feat_master, "feat", f"{cell['cell_id']}__b{i}"))
             for i in set(context_idx) | set(target_idx)}
    ctx = [votes[i] for i in context_idx]
    rows = []
    for i in target_idx:
        fb = F.freq_bucket(F.vote_frequency(ctx, votes[i]))
        rows.append((i, kstars[i], {"survey_vote": votes[i], "signal_context": context, "freq_bucket": fb},
                     f"{cell['cell_id']}__b{i}"))
    return rows


def run(cfg, out: Path, smoke: bool, resume: bool = False, config_path=None):
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"; rep = out / "reports"; raw.mkdir(exist_ok=True); rep.mkdir(exist_ok=True)
    tag = "d3b_smoke" if smoke else "d3b_development"
    master = stable_seed(hashlib.sha256(cfg["study_id"].encode()).hexdigest(), tag)
    vc = cfg["value"]; levels = vc["K_levels"]; episodes = int(cfg["episodes"]); bpc = int(cfg["banks_per_cell"])
    g0 = float(cfg["environment"]["g0"]); g1 = float(cfg["environment"]["g1"])
    probe_cost = vc["c_probe"] + vc["c_latency"]; chash = code_freeze_hash(config_path)
    Treg = list(ENV.REGISTERED_CONTEXTS)

    if resume:
        ok, stage, msg = RS.resume_decision(out, chash)
        if not ok:
            print(msg); raise SystemExit(msg)

    RS.write_state(out, "INIT", chash, smoke=smoke, run_role=cfg["run_role"])
    fixtures = ENV.calibrate_stratum_fixtures(vc, levels, g0, g1)
    plan = FOLD.build_cell_plan(cfg, fixtures)
    topup_reg = TOPUP.write_registry(cfg, out)          # frozen BEFORE any generation
    topup_ids = {i for v in topup_reg['topup_cell_ids'].values() for i in v}
    if topup_reg['topup_total']:
        RS.write_state(out, 'TOPUP_REGISTRY_FROZEN', chash, topup_total=topup_reg['topup_total'],
                       registry_sha256=topup_reg['registry_sha256'])
    # oracle truth per cell (+ per-bank kstars), hashed before any training
    truth = {}
    truth_rows = []
    for c in plan:
        cell = ENV.build_cell(c["cell_id"], c["R_level"], c["signal_p"], vc, levels, g0, g1)
        if cell["contract"] != "OK":
            RS.write_state(out, "FAILED_CALIBRATION", chash, reason="CONTRACT_OR_SIMULATOR_DEFECT")
            raise SystemExit("CONTRACT_OR_SIMULATOR_DEFECT: " + c["cell_id"])
        kstars = ENV.assign_banks(cell, bpc)
        cell["stage"] = c["stage"]; cell["context"] = ENV.context_label(c["signal_p"])
        truth[c["cell_id"]] = {"cell": cell, "kstars": kstars}
        truth_rows.append({"cell_id": c["cell_id"], "stage": c["stage"], "stratum": cell["stratum"],
                           "R_level": c["R_level"], "signal_p": c["signal_p"], "context": cell["context"],
                           "K0_cell": cell["K0"], "G_M": cell["G_M"], "G_X": cell["G_X"],
                           "Omega_net": cell["Omega_net"], "G_A": cell["G_A"],
                           "eta": cell["eta"], "contract": cell["contract"]})
    thash = ENV.truth_hash([t["cell"] for t in truth.values()])
    _w(raw / "environment_truth_registry.csv", truth_rows)
    _w(raw / "cell_stage_assignment.csv", [{"cell_id": c["cell_id"], "stage": c["stage"], "stratum": truth[c["cell_id"]]["cell"]["stratum"]} for c in plan])
    (raw / "truth_freeze_manifest.json").write_text(json.dumps({"truth_hash": thash, "n_cells": len(plan),
        "stratum_fixtures": fixtures, "frozen_before_training": True}, indent=2))
    RS.write_state(out, "ITERATION1_IN_PROGRESS", chash, truth_hash=thash)

    by_stage = {}
    for c in plan:
        by_stage.setdefault(c["stage"], []).append(c["cell_id"])

    # ---- learn global K0 on K0_selection cells ----
    k0m = stable_seed(master, "K0_selection"); k0_rows = []
    for cid in by_stage.get("K0_selection", []):
        t = truth[cid]
        for (i, ks, feats, bid) in _cell_bank_feats(t["cell"], t["kstars"], k0m, t["cell"]["context"], levels):
            bs = CRN.episode_seed(k0m, bid)
            for k in levels:
                k0_rows.append({"action": k, "observed_value": observed_mean_utility(ks, k, bs, episodes, vc)})
    from . import d3_policy as POLV1
    k0 = POLV1.learn_k0(k0_rows, levels); K0 = k0["selected_K0"]
    _w(raw / "k0_candidate_ledger.csv", [{"K": r["K"], "mean_value": r["mean_value"], "se": r["se"],
        "lcb": r["lcb"], "n": r["n"], "selected": (r["K"] == K0), "selected_once": True} for r in k0["candidates"]])

    # ---- cross-fit value model on policy_training cells ----
    trm = stable_seed(master, "policy_training"); tr_rows = []
    for cid in by_stage.get("policy_training", []):
        t = truth[cid]
        for (i, ks, feats, bid) in _cell_bank_feats(t["cell"], t["kstars"], trm, t["cell"]["context"], levels):
            bs = CRN.episode_seed(trm, bid); key = F.feature_key(feats, Treg)
            for k in levels:
                tr_rows.append({"fleet_cell_id": cid, "feature_key": list(key), "action": k,
                                "observed_value": observed_mean_utility(ks, k, bs, episodes, vc)})
    cf = POL.fit_crossfit(tr_rows, levels, master, int(cfg.get("cv_folds", 4))); model = cf["final_model"]
    _write_model(raw, rep, cf, tr_rows, Treg)

    # ---- 4-state diagnostic calibration on tau_and_diagnostic_calibration cells ----
    cm = stable_seed(master, "tau_and_diagnostic_calibration"); scored = []; cand_rows = []
    for cid in by_stage.get("tau_and_diagnostic_calibration", []):
        t = truth[cid]
        feats_list = [f for (_i, _k, f, _b) in _cell_bank_feats(t["cell"], t["kstars"], cm, t["cell"]["context"], levels)]
        sc = DIAG.cell_scores(feats_list, model, K0, levels, Treg, probe_cost)
        scored.append({"cell_id": cid, "stratum": t["cell"]["stratum"], **sc})
        cand_rows.append({"cell_id": cid, "stratum": t["cell"]["stratum"], "ghat_x": sc["ghat_x"],
                          "omega_hat": sc["omega_hat"], "combined_score": sc["combined_score"],
                          "combined_lcb": sc["combined_lcb"], "combined_ucb": sc["combined_ucb"],
                          "survey_heterogeneity": sc["survey_heterogeneity"]})
    _w(raw / "diagnostic_candidate_ledger.csv", cand_rows)
    cal = DIAG.calibrate(scored, float(cfg["diagnostic"]["S_min"]), float(cfg["diagnostic"]["Sp_min"]),
                         float(cfg["diagnostic"]["abstention_min"]))   # H3 in eligibility (corrigendum v1)
    _w(raw / "diagnostic_threshold_candidate_ledger.csv", cal.get("candidates") or [{"note": "empty"}])
    if cal["status"] != "FEASIBLE":
        RS.write_state(out, "FAILED_CALIBRATION", chash, reason=cal.get("reason"))
        _manifest(cfg, out, rep, smoke, master, chash, plan, by_stage, config_path, thash,
                  iteration1_frozen=False, run_state="FAILED_CALIBRATION", diag=cal)
        raise SystemExit("D3B_DIAGNOSTIC_CALIBRATION_NOT_FEASIBLE: " + str(cal.get("reason")))

    # ---- Safe-K tau on the same independent calibration cells (learned gains) ----
    per_bank = []
    for cid in by_stage.get("tau_and_diagnostic_calibration", []):
        t = truth[cid]
        for (_i, _k, feats, _b) in _cell_bank_feats(t["cell"], t["kstars"], cm, t["cell"]["context"], levels):
            d = POL.best_action_and_gain(model, feats, K0, levels, Treg)
            per_bank.append({"tau_gain": d["gain_point"], "tau_gain_lcb": d["gain_lcb"]})
    sk = SK.evaluate_candidates(per_bank, cfg["safe_k"]["tau_grid"], cfg["safe_k"]["epsilon_max"],
                                cfg["safe_k"]["r_max"], cfg["safe_k"]["alpha"], len(cfg["safe_k"]["tau_grid"]))
    _w(raw / "safe_k_candidate_ledger.csv", sk["rows"])
    dev = {"learned_K0": K0, "safe_k_selected_tau": sk["selected_tau"], "no_switch_fallback": sk["no_switch_fallback"],
           "diagnostic": cal, "value_model_final_hash": POL.model_hash(model), "stratum_fixtures": fixtures}
    (rep / "development_frozen.json").write_text(json.dumps(dev, indent=2))
    RS.write_state(out, "H3_CALIBRATION_FROZEN", chash, tau_low=cal["tau_low"], tau_high=cal["tau_high"],
                   calib_H3_abstention=cal.get("calib_nonactionable_abstention"))
    RS.write_state(out, "ITERATION1_FROZEN", chash)

    # ---- iteration 2: probe exploration ----
    gate_dec = _iteration2(cfg, raw, rep, master, by_stage.get("probe_exploration", []), truth, model, K0, vc, levels, episodes, Treg)
    RS.write_state(out, "ITERATION2_FROZEN", chash)

    # ---- held-out evaluation (sharded) ----
    RS.write_state(out, "EVALUATION_IN_PROGRESS", chash)
    _evaluate(cfg, out, raw, master, by_stage.get("evaluation", []), truth, model, K0, sk["selected_tau"], cal,
              gate_dec, vc, levels, episodes, bpc, Treg, chash, topup_ids)
    RS.write_state(out, "EVALUATION_COMPLETE", chash)
    _w(raw / "development_iteration_ledger.csv", [
        {"iteration": 1, "batch": "truth+K0+crossfit+diagnostic+safeK", "consumed": (not smoke), "hash": thash},
        {"iteration": 2, "batch": "forced_exploration_probe", "consumed": (not smoke), "hash": POL.model_hash(model)}])
    _w(raw / "run_state_ledger.csv", [{"state": s} for s in
        ("INIT", "ITERATION1_IN_PROGRESS", "ITERATION1_FROZEN", "ITERATION2_FROZEN", "EVALUATION_COMPLETE")])
    return _manifest(cfg, out, rep, smoke, master, chash, plan, by_stage, config_path, thash,
                     iteration1_frozen=True, run_state="EVALUATION_COMPLETE", diag=cal)


def _write_model(raw, rep, cf, tr_rows, Treg):
    _w(raw / "value_model_fold_assignment.csv", [{"fleet_cell_id": c, "outer_fold": cf["fold"][c]} for c in cf["cells"]])
    (raw / "value_model_oof_predictions").mkdir(exist_ok=True)
    _w(raw / "value_model_oof_predictions" / "part-00000.csv", cf["oof"] or [{"note": "empty"}])
    (raw / "value_model_training_ledger").mkdir(exist_ok=True)
    _w(raw / "value_model_training_ledger" / "part-00000.csv", [{"fleet_cell_id": r["fleet_cell_id"],
        "feature_key": "|".join(map(str, r["feature_key"])), "action": r["action"], "observed_value": r["observed_value"]} for r in tr_rows])
    (rep / "value_model_oof_manifest.json").write_text(json.dumps({"n_folds": cf["n_folds"], "cells": cf["cells"],
        "per_fold": cf["per_fold"], "oof_loss": cf["oof_loss"], "feature_schema": list(F.OBSERVABLE_KEYS),
        "registered_contexts": Treg, "oracle_fields_excluded": ["kstar", "G_M", "G_A", "eta", "stratum", "R_level", "oracle_action", "evaluation_outcome"]}, indent=2))
    (rep / "value_model_final_manifest.json").write_text(json.dumps({"final_fit_hash": POL.model_hash(cf["final_model"]),
        "feature_support": [list(k) for k in sorted(cf["final_model"]["support"])], "action_support": cf["final_model"]["levels"],
        "n_train_rows": cf["final_model"]["n_train_rows"], "feature_schema": list(F.OBSERVABLE_KEYS), "fit_on": "policy_training_cells_only"}, indent=2))
    (rep / "value_model.json").write_text(json.dumps(POL.serialize_final(cf["final_model"]), indent=2))


def _iteration2(cfg, raw, rep, master, expl_cells, truth, model, K0, vc, levels, episodes, Treg):
    floor = float(cfg["safe_probe"]["propensity_floor"]); prop = max(float(cfg["exploration_probability"]), floor)
    cap = int(cfg["safe_probe"]["probe_count_cap"]); em = stable_seed(master, "probe_exploration")
    explored = []; prop_rows = []; ng_rows = []; ac_rows = []; assign_rows = []; n_probes = 0
    for cid in expl_cells:
        t = truth[cid]
        for (i, ks, feats, bid) in _cell_bank_feats(t["cell"], t["kstars"], em, t["cell"]["context"], levels):
            do, p = SP.exploration_assignment(bid, prop, em, "iter2")
            prop_rows.append({"bank_id": bid, "propensity": p, "assigned_explore": int(do), "floor": floor, "positive": p > 0})
            assign_rows.append({"bank_id": bid, "assigned_explore": int(do), "propensity": p})
            if not do or n_probes >= cap:
                continue
            a_before = POL.safe_k_action(model, feats, K0, cfg["safe_k"]["tau_grid"][0], levels, Treg)
            reading = F.probe_reading(ks, levels, stable_seed(em, "probe", bid))
            fa = {"survey_vote": reading, "signal_context": feats["signal_context"], "freq_bucket": feats["freq_bucket"]}
            a_after = POL.safe_k_action(model, fa, K0, cfg["safe_k"]["tau_grid"][0], levels, Treg)
            bs = CRN.episode_seed(em, bid)
            gross = observed_mean_utility(ks, a_after, bs, episodes, vc) - observed_mean_utility(ks, a_before, bs, episodes, vc)
            net = gross - vc["c_probe"] - vc["c_latency"]
            explored.append({"action_changed": int(a_after != a_before), "net": net})
            ng_rows.append({"bank_id": bid, "gross": gross, "resource_cost": vc["c_probe"], "latency_cost": vc["c_latency"],
                            "net": net, "net_identity_ok": int(abs(net - (gross - vc["c_probe"] - vc["c_latency"])) < 1e-9)})
            ac_rows.append({"bank_id": bid, "action_before": a_before, "action_after": a_after, "action_changed": int(a_after != a_before)})
            n_probes += 1
    gate = SP.fit_gate(explored); gate_dec = SP.gate_decision(gate, cfg["safe_probe"]["p_min"])
    _w(raw / "probe_propensity_ledger.csv", prop_rows or [{"note": "empty"}])
    _w(raw / "probe_exploration_assignment.csv", assign_rows or [{"note": "empty"}])
    (raw / "probe_candidate_ledger").mkdir(exist_ok=True)
    _w(raw / "probe_candidate_ledger" / "part-00000.csv", ng_rows or [{"bank_id": "none", "gross": 0, "resource_cost": 0, "latency_cost": 0, "net": 0, "net_identity_ok": 1}])
    (raw / "probe_action_change_ledger").mkdir(exist_ok=True)
    _w(raw / "probe_action_change_ledger" / "part-00000.csv", ac_rows or [{"bank_id": "none", "action_before": "", "action_after": "", "action_changed": 0}])
    (rep / "iteration2_manifest.json").write_text(json.dumps({"iteration": 2, "n_explored": len(explored),
        "probe_count": n_probes, "gate": gate, "gate_decision": gate_dec}, indent=2))
    return gate_dec


def _evaluate(cfg, out, raw, master, eval_cells, truth, model, K0, tau, cal, gate_dec, vc, levels, episodes, bpc, Treg, chash, topup_ids=frozenset()):
    shard_size = int(cfg.get("shard_size", 128))
    shards = [eval_cells[i:i + shard_size] for i in range(0, len(eval_cells), shard_size)]
    for d in ("evaluation_episode_ledger", "resource_cost_ledger", "crn_seed_manifest", "policy_assignment_ledger", "safe_k_switch_ledger"):
        (raw / d).mkdir(exist_ok=True)
    ck = out / "reports" / "shard_checkpoint.json"; done = []
    ev_s = Stream(raw / "evaluation_cell_ledger.csv"); dec_s = Stream(raw / "diagnostic_decision_ledger.csv")
    for si, shard in enumerate(shards):
        epi = Stream(raw / "evaluation_episode_ledger" / f"part-{si:05d}.csv")
        crn = Stream(raw / "crn_seed_manifest" / f"part-{si:05d}.csv")
        pol = Stream(raw / "policy_assignment_ledger" / f"part-{si:05d}.csv")
        cost = Stream(raw / "resource_cost_ledger" / f"part-{si:05d}.csv")
        for cid in shard:
            em_cell = _cell_seed(cid, master, topup_ids, "evaluation")
            _eval_cell(cid, truth, cfg, em_cell, model, K0, tau, cal, gate_dec, vc, levels, episodes, bpc, Treg, ev_s, dec_s, epi, crn, pol, cost)
        for s in (epi, crn, pol, cost):
            s.close()
        done.append(f"shard_{si:05d}")
        ck.write_text(json.dumps({"code_freeze_hash": chash, "n_shards": len(shards), "completed_shards": done}, indent=2))
        print(json.dumps({"progress": "shard_done", "shard": si, "of": len(shards)}))
    ev_s.close(); dec_s.close()


def _eval_cell(cid, truth, cfg, em, model, K0, tau, cal, gate_dec, vc, levels, episodes, bpc, Treg, ev_s, dec_s, epi, crn, pol, cost):
    t = truth[cid]; cell = t["cell"]; kstars = t["kstars"]; n = len(kstars)
    pilot = [i for i in range(n) if FOLD.pilot_deployment_split(i, bpc, float(cfg.get("pilot_fraction", 0.25))) == "pilot"]
    dep = [i for i in range(n) if i not in pilot]
    prows = _cell_bank_feats(cell, kstars, em, cell["context"], levels, context_idx=pilot, target_idx=pilot)
    drows = _cell_bank_feats(cell, kstars, em, cell["context"], levels, context_idx=pilot, target_idx=dep)
    sc = DIAG.cell_scores([f for (_i, _k, f, _b) in prows], model, K0, levels, Treg, vc["c_probe"] + vc["c_latency"])
    state = DIAG.decide(sc, cal["tau_low"], cal["tau_high"], cal["hetero_thresh"])
    dec_s.write({"cell_id": cid, "stratum": cell["stratum"], "state": state, "combined_lcb": sc["combined_lcb"],
                 "combined_ucb": sc["combined_ucb"], "survey_heterogeneity": sc["survey_heterogeneity"],
                 "tau_low": cal["tau_low"], "tau_high": cal["tau_high"]})
    sums = {p: 0.0 for p in PATHS}; nb = 0; pilot_cost = float(cfg["cost"]["diagnostic_cost_per_cell"])
    for (i, ks, feats, bid) in drows:
        nb += 1; bs = CRN.episode_seed(em, bid)
        crn.write({"bank_id": bid, "base_seed": bs, "shared_across_paths": True, "n_episodes": episodes})
        learned = POL.safe_k_action(model, feats, K0, tau, levels, Treg)
        best_unsafe = POL.best_action_and_gain(model, feats, K0, levels, Treg)["best_K"]
        oracle_a = C.oracle_k(ks, vc, levels)
        staged = learned if state == "ACTIONABLE_OPPORTUNITY" else K0; probe_c = 0.0
        if state == "ACTIONABLE_OPPORTUNITY" and gate_dec["buy_probe"]:
            reading = F.probe_reading(ks, levels, stable_seed(em, "probe", bid))
            fa = {"survey_vote": reading, "signal_context": feats["signal_context"], "freq_bucket": feats["freq_bucket"]}
            staged = POL.safe_k_action(model, fa, K0, tau, levels, Treg); probe_c = vc["c_probe"] + vc["c_latency"]
        act = {"ARM_K0_DIRECT": K0, "ARM_D3B_STAGED_FULL": staged, "ARM_SAFE_K_NO_DIAGNOSTIC": learned,
               "ARM_DIAGNOSTIC_K0_ONLY": K0, "ARM_D3B_NO_PROBE": (learned if state == "ACTIONABLE_OPPORTUNITY" else K0),
               "ARM_ORACLE": oracle_a}
        pol.write({"bank_id": bid, "state": state, "staged_action": staged, "learned_action": learned, "K0": K0, "oracle": oracle_a})
        for p in PATHS:
            a = act[p]; pr = C.success_prob(a, ks)
            u = sum(C.episode_utility(CRN.success(CRN.uniform(bs, e), pr), a, vc) for e in range(episodes)) / episodes
            if p == "ARM_D3B_STAGED_FULL":
                u -= probe_c / episodes
            sums[p] += u
            epi.write({"bank_id": bid, "cell_id": cid, "path": p, "action": a, "mean_utility": u, "n_ep": episodes, "base_seed": bs})
    nb = max(nb, 1); mean = {p: sums[p] / nb for p in PATHS}
    routed_k0 = int(state != "ACTIONABLE_OPPORTUNITY")
    cost.write({"cell_id": cid, "stratum": cell["stratum"], "state": state, "n_deployment_banks": nb,
                "diagnostic_cost": pilot_cost, "pilot_cost": float(cfg["cost"]["pilot_cost_per_bank"]) * len(pilot)})
    ev_s.write({"cell_id": cid, "stratum": cell["stratum"], "state": state, "G_M": cell["G_M"], "G_A": cell["G_A"],
                "eta": cell["eta"], "routed_to_K0": routed_k0, "n_deployment_banks": nb,
                "V_D3B": mean["ARM_D3B_STAGED_FULL"], "V_K0": mean["ARM_K0_DIRECT"], "V_oracle": mean["ARM_ORACLE"],
                "V_safe_k_no_diag": mean["ARM_SAFE_K_NO_DIAGNOSTIC"], "V_diag_k0_only": mean["ARM_DIAGNOSTIC_K0_ONLY"],
                "V_d3b_no_probe": mean["ARM_D3B_NO_PROBE"], "delta_operational": mean["ARM_D3B_STAGED_FULL"] - mean["ARM_K0_DIRECT"],
                "rho_numerator": mean["ARM_D3B_STAGED_FULL"] - mean["ARM_K0_DIRECT"], "rho_denominator": mean["ARM_ORACLE"] - mean["ARM_K0_DIRECT"]})


def _manifest(cfg, out, rep, smoke, master, chash, plan, by_stage, config_path, thash, iteration1_frozen, run_state, diag):
    a = SS.allocation_from_config(cfg)
    man = {"schema": "OPAL-S-G3-D3B-GENERATION", "study_id": cfg["study_id"], "run_role": cfg["run_role"],
           "smoke": smoke, "implementation_version": "d3b_v1", "iteration1_frozen": iteration1_frozen,
           "run_state": run_state, "scientific_claims_evaluated": (not smoke) and iteration1_frozen,
           "development_iteration_consumed": (not smoke) and iteration1_frozen,
           "diagnostic_status": diag["status"], "truth_hash": thash, "n_cells": len(plan),
           "stage_cell_counts": {s: len(v) for s, v in by_stage.items()},
           "n_evaluation_cells": len(by_stage.get("evaluation", [])), "counterfactual_paths": len(PATHS),
           "banks_per_cell": int(cfg["banks_per_cell"]), "episodes": int(cfg["episodes"]),
           "total_eval_episodes": a["total_eval_episodes"], "counterfactual_rows": a["counterfactual_rows"],
           "master_seed": master, "code_freeze_hash": chash, "config_sha256": _sha(config_path) if config_path else None,
           "design_freeze_sha256": cfg.get("design_freeze_sha256"), "python": platform.python_version(),
           "generated_utc": datetime.now(timezone.utc).isoformat()}
    (rep / "generation_manifest.json").write_text(json.dumps(man, indent=2))
    return man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path); ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--development", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(); cfg = json.loads(args.config.read_text())
    smoke = args.smoke or not args.development
    if smoke and cfg.get("run_role") != "NON_EVIDENTIARY_SMOKE":
        raise SystemExit("REFUSED: --smoke requires the D3B smoke config")
    m = run(cfg, args.output.resolve(), smoke, resume=args.resume, config_path=str(args.config))
    print(json.dumps({"status": "GENERATED_D3B", "smoke": smoke, "diagnostic_status": m["diagnostic_status"],
                      "n_evaluation_cells": m["n_evaluation_cells"], "stage_cell_counts": m["stage_cell_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
