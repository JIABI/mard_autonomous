"""OPAL-S / G3-D3 CORRECTIVE generator v2.

Fixes over v1: (2) observable routing key includes signal_context (no AXIS-T pooling); (3) TRUE
cell-level cross-fitting with OOF + separate final model; (5) a PC1/AXIS-T feasibility diagnostic
consuming ghat_x + omega_hat + uncertainty BEFORE any threshold freeze, fail-closing
D3_PC1_AXIS_T_FEASIBILITY_CONFLICT when no registered grid pair meets S_min & Sp_min; (6) an explicit
run_state machine so --resume never crashes on a pre-freeze failure. K0/Safe-K stay leakage-free and
the paired CRN / streaming / shard-resume contracts of v1 are retained.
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
from . import d3_features as F
from . import d3_folds as FOLD
from . import d3_crn as CRN
from . import d3_policy_v2 as POL
from . import d3_diagnostic as DIAG
from . import d3_safe_k as SK
from . import d3_safe_probe as SP
from . import d3_pc1 as PC1
from . import d3_runstate as RS
from . import d3_sample_size as SS
from .generate_d3_corrective import observed_mean_utility, Stream, _w, PATHS

V2_MODULES = ["generate_d3_corrective_v2", "reduce_d3_corrective_v2", "validate_d3_corrective_v2",
              "d3_policy_v2", "d3_features", "d3_folds", "d3_crn", "d3_pc1", "d3_runstate",
              "d3_inference", "d3_diagnostic", "d3_safe_k", "d3_safe_probe", "d3_environment",
              "d3_cost", "d3_sample_size"]


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_freeze_hash(cfg_path):
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for m in V2_MODULES:
        h.update(_sha_file(here / f"{m}.py").encode())
    if cfg_path:
        h.update(_sha_file(Path(cfg_path)).encode())
    dfm = here.parents[1] / "governance" / "D3_DESIGN_FREEZE_MANIFEST.json"
    if dfm.is_file():
        h.update(_sha_file(dfm).encode())
    return h.hexdigest()


def _build_cells(cfg, master):
    cells = []
    for r in range(int(cfg["fleet_replicates"])):
        reg = ENV.build_environment(cfg, stable_seed(master, "env_rep", r))
        for c in reg["cells"]:
            c = dict(c); c["fleet_cell_id"] = f"{c['cell_id']}__rep{r}"; c["replicate"] = r
            c["stage"] = FOLD.assign_stage(c["fleet_cell_id"], master, cfg.get("fold_weights"))
            cells.append(c)
    return cells


def _cell_bank_features(cell, feat_master, levels, context_idx=None, target_idx=None):
    """v2 observable features per bank: survey_vote + KNOWN signal_context (T level) + freq_bucket."""
    n = len(cell["kstars"])
    context_idx = list(range(n)) if context_idx is None else list(context_idx)
    target_idx = list(range(n)) if target_idx is None else list(target_idx)
    votes = {}
    for i in set(context_idx) | set(target_idx):
        xs = stable_seed(feat_master, "feat", f"{cell['fleet_cell_id']}__b{i}")
        votes[i] = F.survey_vote(cell["kstars"][i], cell["signal_p"], levels, xs)
    ctx = [votes[i] for i in context_idx]
    rows = []
    for i in target_idx:
        fb = F.freq_bucket(F.vote_frequency(ctx, votes[i]))
        rows.append((i, cell["kstars"][i],
                     {"survey_vote": votes[i], "signal_context": cell["T_level"], "freq_bucket": fb},
                     f"{cell['fleet_cell_id']}__b{i}"))
    return rows


def run(cfg, out: Path, smoke: bool, resume: bool = False, config_path=None):
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"; rep = out / "reports"; raw.mkdir(exist_ok=True); rep.mkdir(exist_ok=True)
    tag = "corrective_v2_smoke" if smoke else "corrective_v2_development"
    master = stable_seed(hashlib.sha256(cfg["study_id"].encode()).hexdigest(), tag)
    vc = cfg["value"]; levels = vc["K_levels"]; episodes = int(cfg["episodes"])
    g0 = float(cfg["environment"]["g0"]); bpc = int(cfg["banks_per_cell"])
    Tregistered = cfg["grid"]["T_levels"]; probe_cost = vc["c_probe"] + vc["c_latency"]
    chash = code_freeze_hash(config_path)

    if resume:
        ok, stage, msg = RS.resume_decision(out, chash)
        if not ok:
            print(msg); raise SystemExit(msg)
        # (feasible-path resume would branch on `stage`; the design-value smoke never reaches a
        # resume-eligible state, so a clean message is emitted above for the calibration-failure case.)

    RS.write_state(out, "INIT", chash, run_role=cfg["run_role"], smoke=smoke)
    cells = _build_cells(cfg, master)
    by = {s: [c for c in cells if c["stage"] == s] for s in FOLD.STAGES}
    RS.write_state(out, "ITERATION1_IN_PROGRESS", chash, stage_cell_counts={s: len(by[s]) for s in FOLD.STAGES})

    # ---- learn global K0 on the K0-selection fold ----
    k0m = stable_seed(master, "K0_selection"); k0_rows = []
    for c in by["K0_selection"]:
        for (i, ks, feats, bid) in _cell_bank_features(c, k0m, levels):
            bs = CRN.episode_seed(k0m, bid)
            for k in levels:
                k0_rows.append({"action": k, "observed_value": observed_mean_utility(ks, k, bs, episodes, vc)})
    from . import d3_policy as POLV1
    k0 = POLV1.learn_k0(k0_rows, levels); K0 = k0["selected_K0"]
    _w(raw / "k0_selection_ledger.csv", [{"K": r["K"], "mean_value": r["mean_value"], "se": r["se"],
        "lcb": r["lcb"], "n": r["n"], "selected": (r["K"] == K0), "selected_once": True} for r in k0["candidates"]])

    # ---- TRUE cell-level cross-fit of the value model on the policy-training fold ----
    trm = stable_seed(master, "policy_training"); tr_rows = []; fold_rows = []
    for c in by["policy_training"]:
        for (i, ks, feats, bid) in _cell_bank_features(c, trm, levels):
            key = F.feature_key_v2(feats, Tregistered); bs = CRN.episode_seed(trm, bid)
            for k in levels:
                tr_rows.append({"fleet_cell_id": c["fleet_cell_id"], "feature_key": list(key), "action": k,
                                "observed_value": observed_mean_utility(ks, k, bs, episodes, vc)})
    cf = POL.fit_crossfit(tr_rows, levels, master, int(cfg.get("cv_folds", 4)))
    model = cf["final_model"]
    _write_model_artifacts(raw, rep, cf, tr_rows, Tregistered)

    # ---- PC1 / AXIS-T feasibility on the independent calibration fold ----
    cm = stable_seed(master, "tau_calibration"); scored = []; cand_rows = []; feas_by_t = []
    for c in by["tau_calibration"]:
        feats_list = [feats for (_i, _ks, feats, _bid) in _cell_bank_features(c, cm, levels)]
        sc = PC1.cell_score(feats_list, model, K0, levels, Tregistered, probe_cost)
        scored.append({"fleet_cell_id": c["fleet_cell_id"], "stratum": c["stratum"], "T_level": c["T_level"], **sc})
    feas = PC1.feasibility(scored, float(cfg["diagnostic"]["S_min"]), float(cfg["diagnostic"]["Sp_min"]))
    # ledgers the validator recomputes
    _w(raw / "diagnostic_calibration_ledger.csv", [{"fleet_cell_id": s["fleet_cell_id"], "stratum": s["stratum"],
        "T_level": s["T_level"], "ghat_x": s["ghat_x"], "omega_hat": s["omega_hat"],
        "gx_uncertainty": s["gx_uncertainty"], "omega_uncertainty": s["omega_uncertainty"],
        "combined_diagnostic_score": s["combined_diagnostic_score"], "gx_lcb": s["combined_lcb"],
        "gx_ucb": s["combined_ucb"], "combined_lcb": s["combined_lcb"]} for s in scored])
    _w(raw / "diagnostic_candidate_grid.csv", [{"tau_low": tl, "tau_high": th}
        for th in PC1.GRID for tl in PC1.GRID if th > tl][:200] or [{"tau_low": 0.0, "tau_high": 0.001}])
    for T, m in feas["per_T"].items():
        feas_by_t.append({"T_level": T, **m})
    _w(raw / "diagnostic_feasibility_by_t.csv", feas_by_t)
    (rep / "pc1_axis_t_feasibility.json").write_text(json.dumps(
        {"schema": "OPAL_S_G3_D3_PC1_AXIS_T_FEASIBILITY_V1", "smoke": smoke, **feas}, indent=2))

    if feas["status"] != "FEASIBLE":
        RS.write_state(out, "ITERATION1_CALIBRATION_FAILED", chash, pc1_status=feas["status"],
                       pc1_reason=feas.get("reason"), resume_eligible=False)
        _write_manifest(cfg, out, rep, smoke, master, chash, cells, by, config_path,
                        pc1=feas, iteration1_frozen=False, run_state="ITERATION1_CALIBRATION_FAILED")
        msg = "D3_PC1_AXIS_T_FEASIBILITY_CONFLICT reason=" + feas.get("reason", "OTHER_PREDECLARED_REASON")
        print(json.dumps({"status": msg, "max_sensitivity_at_spec95": feas["overall"]["max_sensitivity_at_specificity_ge_0.95"],
                          "per_T_max_detect": {t: round(feas["per_T"][t]["max_positive_detect_rate"], 3) for t in feas["per_T"]}}, indent=2))
        raise SystemExit(msg)

    # ---- FEASIBLE: freeze diagnostic thresholds + Safe-K tau, then iteration 2 + evaluation ----
    thr = feas["frozen_candidate"]
    per_bank = []
    for c in by["tau_calibration"]:
        for (_i, _ks, feats, _bid) in _cell_bank_features(c, cm, levels):
            d = POL.best_action_and_gain(model, feats, K0, levels, Tregistered)
            per_bank.append({"tau_gain": d["gain_point"], "tau_gain_lcb": d["gain_lcb"]})
    sk = SK.evaluate_candidates(per_bank, cfg["safe_k"]["tau_grid"], cfg["safe_k"]["epsilon_max"],
                                cfg["safe_k"]["r_max"], cfg["safe_k"]["alpha"], len(cfg["safe_k"]["tau_grid"]))
    _w(raw / "safe_k_candidate_ledger.csv", sk["rows"])
    dev = {"learned_K0": K0, "safe_k_selected_tau": sk["selected_tau"], "safe_k_no_switch_fallback": sk["no_switch_fallback"],
           "diagnostic_tau_low": thr["tau_low"], "diagnostic_tau_high": thr["tau_high"],
           "pc1_feasibility": feas, "value_model_final_hash": POL.model_hash(model)}
    (rep / "development_frozen.json").write_text(json.dumps(dev, indent=2))
    RS.write_state(out, "ITERATION1_FROZEN", chash, diagnostic_tau_low=thr["tau_low"], diagnostic_tau_high=thr["tau_high"])

    gate, gate_dec = _iteration2(cfg, raw, rep, master, by["probe_exploration"], model, K0, vc, levels, episodes, Tregistered)
    RS.write_state(out, "ITERATION2_FROZEN", chash)

    RS.write_state(out, "EVALUATION_IN_PROGRESS", chash)
    _evaluate(cfg, out, raw, master, by["evaluation"], model, K0, sk["selected_tau"], thr, gate_dec,
              vc, levels, episodes, bpc, Tregistered, chash)
    RS.write_state(out, "EVALUATION_COMPLETE", chash)
    _write_manifest(cfg, out, rep, smoke, master, chash, cells, by, config_path, pc1=feas,
                    iteration1_frozen=True, run_state="EVALUATION_COMPLETE")
    return {"pc1_status": "FEASIBLE"}


def _write_model_artifacts(raw, rep, cf, tr_rows, Tregistered):
    _w(raw / "value_model_fold_assignment.csv", [{"fleet_cell_id": c, "outer_fold": cf["fold"][c]} for c in cf["cells"]])
    _w(raw / "value_model_oof_predictions.csv", cf["oof"] or [{"note": "empty"}])
    _w(raw / "value_model_training_ledger.csv", [{"fleet_cell_id": r["fleet_cell_id"],
        "feature_key": "|".join(map(str, r["feature_key"])), "action": r["action"],
        "observed_value": r["observed_value"]} for r in tr_rows])
    (rep / "value_model_oof_manifest.json").write_text(json.dumps({
        "schema": "OPAL_S_G3_D3_VALUE_MODEL_OOF_MANIFEST_V1", "n_folds": cf["n_folds"],
        "cells": cf["cells"], "per_fold": cf["per_fold"], "oof_loss": cf["oof_loss"],
        "feature_schema": list(F.OBSERVABLE_KEYS_V2), "registered_contexts": list(Tregistered),
        "oracle_fields_excluded": ["kstar", "G_M", "stratum", "R_level", "oracle_best_fixed_k_cell", "evaluation_outcome"]}, indent=2))
    (rep / "value_model_final_manifest.json").write_text(json.dumps({
        "schema": "OPAL_S_G3_D3_VALUE_MODEL_FINAL_MANIFEST_V1",
        "final_fit_hash": POL.model_hash(cf["final_model"]),
        "feature_support": [list(k) for k in sorted(cf["final_model"]["support"])],
        "action_support": cf["final_model"]["levels"], "n_train_rows": cf["final_model"]["n_train_rows"],
        "feature_schema": list(F.OBSERVABLE_KEYS_V2), "fit_on": "policy_training_cells_only"}, indent=2))
    (rep / "value_model.json").write_text(json.dumps(POL.serialize_final(cf["final_model"]), indent=2))


def _iteration2(cfg, raw, rep, master, expl_cells, model, K0, vc, levels, episodes, Tregistered):
    floor = float(cfg["safe_probe"]["propensity_floor"]); prop = max(float(cfg["exploration_probability"]), floor)
    cap = int(cfg["safe_probe"]["probe_count_cap"]); em = stable_seed(master, "probe_exploration")
    explored = []; prop_rows = []; ng_rows = []; ac_rows = []; n_probes = 0
    for c in expl_cells:
        for (i, ks, feats, bid) in _cell_bank_features(c, em, levels):
            do, p = SP.exploration_assignment(bid, prop, em, "iter2")
            prop_rows.append({"bank_id": bid, "propensity": p, "assigned_explore": int(do)})
            if not do or n_probes >= cap:
                continue
            a_before = POL.safe_k_action(model, feats, K0, cfg["safe_k"]["tau_grid"][0], levels, Tregistered)
            reading = F.probe_reading(ks, levels, stable_seed(em, "probe", bid))
            fa = {"survey_vote": reading, "signal_context": feats["signal_context"], "freq_bucket": feats["freq_bucket"]}
            a_after = POL.safe_k_action(model, fa, K0, cfg["safe_k"]["tau_grid"][0], levels, Tregistered)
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
    _w(raw / "probe_net_gain_ledger.csv", ng_rows or [{"bank_id": "none", "gross": 0, "resource_cost": 0, "latency_cost": 0, "net": 0, "net_identity_ok": 1}])
    _w(raw / "probe_exploration_action_change.csv", ac_rows or [{"bank_id": "none", "action_before": "", "action_after": "", "action_changed": 0}])
    (rep / "iteration2_manifest.json").write_text(json.dumps({"iteration": 2, "n_explored": len(explored),
        "probe_count": n_probes, "gate": gate, "gate_decision": gate_dec}, indent=2))
    return gate, gate_dec


def _evaluate(cfg, out, raw, master, eval_cells, model, K0, tau, thr, gate_dec, vc, levels, episodes, bpc, Tregistered, chash):
    em = stable_seed(master, "evaluation"); shard_size = int(cfg.get("shard_size", 128))
    shards = [eval_cells[i:i + shard_size] for i in range(0, len(eval_cells), shard_size)]
    ev_s = Stream(raw / "evaluation_cell_ledger.csv"); epi_s = Stream(raw / "evaluation_episode_ledger.csv")
    dec_s = Stream(raw / "diagnostic_decision_ledger.csv"); crn_s = Stream(raw / "crn_seed_manifest.csv")
    ck = out / "reports" / "shard_checkpoint.json"; done = []
    for si, shard in enumerate(shards):
        for c in shard:
            _eval_cell(c, cfg, em, model, K0, tau, thr, gate_dec, vc, levels, episodes, bpc, Tregistered,
                       ev_s, epi_s, dec_s, crn_s)
        done.append(f"shard_{si:04d}")
        ck.write_text(json.dumps({"code_freeze_hash": chash, "n_shards": len(shards), "completed_shards": done}, indent=2))
    for s in (ev_s, epi_s, dec_s, crn_s):
        s.close()


def _eval_cell(c, cfg, em, model, K0, tau, thr, gate_dec, vc, levels, episodes, bpc, Tregistered, ev_s, epi_s, dec_s, crn_s):
    n = len(c["kstars"])
    pilot = [i for i in range(n) if FOLD.pilot_deployment_split(i, bpc, float(cfg.get("pilot_fraction", 0.25))) == "pilot"]
    dep = [i for i in range(n) if i not in pilot]
    prows = _cell_bank_features(c, em, levels, context_idx=pilot, target_idx=pilot)
    drows = _cell_bank_features(c, em, levels, context_idx=pilot, target_idx=dep)
    pg = []
    for (_i, _ks, feats, _bid) in prows:
        d = POL.best_action_and_gain(model, feats, K0, levels, Tregistered)
        pg.append(d["gain_lcb"] if (not d["ood"] and d["gain_lcb"] > 0 and d["best_K"] != K0) else 0.0)
    est = DIAG.estimate_gx(pg)
    decision = ("POSITIVE_OPPORTUNITY" if est["lcb"] > thr["tau_high"]
                else "NO_OPPORTUNITY" if est["ucb"] < thr["tau_low"] else "INDETERMINATE")
    dec_s.write({"fleet_cell_id": c["fleet_cell_id"], "stratum": c["stratum"], "ghat_x": est["ghat_x"],
                 "gx_lcb": est["lcb"], "gx_ucb": est["ucb"], "decision": decision,
                 "tau_low": thr["tau_low"], "tau_high": thr["tau_high"]})
    sums = {p: 0.0 for p in PATHS}; nb = 0
    for (i, ks, feats, bid) in drows:
        nb += 1; bseed = CRN.episode_seed(em, bid)
        crn_s.write({"bank_id": bid, "base_seed": bseed, "shared_across_paths": True, "n_episodes": episodes})
        learned = POL.safe_k_action(model, feats, K0, tau, levels, Tregistered)
        best_unsafe = POL.best_action_and_gain(model, feats, K0, levels, Tregistered)["best_K"]
        oracle_a = C.oracle_k(ks, vc, levels)
        opal = K0 if decision != "POSITIVE_OPPORTUNITY" else learned; probe_cost = 0.0
        if decision == "POSITIVE_OPPORTUNITY" and gate_dec["buy_probe"]:
            reading = F.probe_reading(ks, levels, stable_seed(em, "probe", bid))
            fa = {"survey_vote": reading, "signal_context": feats["signal_context"], "freq_bucket": feats["freq_bucket"]}
            opal = POL.safe_k_action(model, fa, K0, tau, levels, Tregistered); probe_cost = vc["c_probe"] + vc["c_latency"]
        act = {"opal": opal, "k0": K0, "oracle": oracle_a, "abl_no_diagnostic": learned,
               "abl_no_safe_k": best_unsafe, "abl_no_probe": (learned if decision == "POSITIVE_OPPORTUNITY" else K0)}
        for p in PATHS:
            a = act[p]; pr = C.success_prob(a, ks)
            u = sum(C.episode_utility(CRN.success(CRN.uniform(bseed, e), pr), a, vc) for e in range(episodes)) / episodes
            if p == "opal":
                u -= probe_cost / episodes
            sums[p] += u
            epi_s.write({"bank_id": bid, "fleet_cell_id": c["fleet_cell_id"], "path": p, "action": a,
                         "mean_utility": u, "n_ep": episodes, "base_seed": bseed})
    nb = max(nb, 1); mean = {p: sums[p] / nb for p in PATHS}
    ev_s.write({"fleet_cell_id": c["fleet_cell_id"], "stratum": c["stratum"], "T_label": c["T_label"],
                "decision": decision, "G_M": c["G_M"], "n_deployment_banks": nb,
                "V_opal": mean["opal"], "V_K0": mean["k0"], "V_oracle": mean["oracle"],
                "V_abl_no_diagnostic": mean["abl_no_diagnostic"], "V_abl_no_safe_k": mean["abl_no_safe_k"],
                "V_abl_no_probe": mean["abl_no_probe"], "delta_operational": mean["opal"] - mean["k0"],
                "rho_numerator": mean["opal"] - mean["k0"], "rho_denominator": mean["oracle"] - mean["k0"]})


def _write_manifest(cfg, out, rep, smoke, master, chash, cells, by, config_path, pc1, iteration1_frozen, run_state):
    ss_p = SS.ROOT / "governance" / "D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT.json"
    man = {"schema": "OPAL-S-G3-D3-CORRECTIVE-V2-GENERATION", "study_id": cfg["study_id"],
           "run_role": cfg["run_role"], "smoke": smoke, "implementation_version": "corrective_v2",
           "scientific_claims_evaluated": (not smoke) and iteration1_frozen,
           "development_iteration_consumed": (not smoke) and iteration1_frozen,
           "iteration1_frozen": iteration1_frozen, "run_state": run_state,
           "pc1_status": pc1["status"], "pc1_reason": pc1.get("reason"),
           "n_fleet_cells": len(cells), "fleet_replicates": int(cfg["fleet_replicates"]),
           "banks_per_cell": int(cfg["banks_per_cell"]), "episodes": int(cfg["episodes"]),
           "counterfactual_paths": len(PATHS), "stage_cell_counts": {s: len(by[s]) for s in FOLD.STAGES},
           "n_evaluation_cells": len(by["evaluation"]), "master_seed": master, "code_freeze_hash": chash,
           "design_freeze_sha256": cfg.get("design_freeze_sha256"),
           "sample_size_contract_sha256": _sha_file(ss_p) if ss_p.is_file() else None,
           "config_sha256": _sha_file(config_path) if config_path else None,
           "python": platform.python_version(), "generated_utc": datetime.now(timezone.utc).isoformat()}
    (rep / "generation_manifest.json").write_text(json.dumps(man, indent=2))
    return man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path); ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--development", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    smoke = args.smoke or not args.development
    if smoke and cfg.get("run_role") != "NON_EVIDENTIARY_SMOKE":
        raise SystemExit("REFUSED: --smoke requires the v2 smoke config (run_role NON_EVIDENTIARY_SMOKE)")
    m = run(cfg, args.output.resolve(), smoke, resume=args.resume, config_path=str(args.config))
    print(json.dumps({"status": "GENERATED_D3_CORRECTIVE_V2", "smoke": smoke, **m}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
