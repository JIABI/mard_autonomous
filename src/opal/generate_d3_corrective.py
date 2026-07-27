"""OPAL-S / G3-D3 CORRECTIVE generator (v1): contract-faithful development pipeline.

Fixes the invalid run's defects:
  * CELL-LEVEL stage isolation (K0_selection / policy_training / tau_calibration / probe_exploration /
    evaluation) via stable hash; never bank-index-mod-3 within a cell.
  * LEARNED global K0 (argmax observed value on the K0 fold, selected once, migrated byte-identical).
  * LEARNED cross-fitted Safe-K value model on OBSERVABLE features only (never k*/G_M/oracle).
  * Diagnostic thresholds calibrated on an evaluation-independent candidate grid to meet the frozen OC
    targets; fail-closed D3_DIAGNOSTIC_CALIBRATION_NOT_FEASIBLE if no candidate qualifies.
  * Safe-Probe truly wired: gate -> probe outcome -> belief update -> recomputed action -> probe+latency
    cost -> episode evaluation.
  * REAL paired CRN: one common uniform per (bank, episode), shared by every counterfactual path.
  * Streaming CSV writes + shard checkpoints + --resume with code/config/freeze-hash drift refusal.

Held-out evaluation produces per-cell aggregates over 6 counterfactual paths; F1 inference is computed
by reduce_d3_corrective from the raw ledgers.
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
from . import d3_policy as POL
from . import d3_diagnostic as DIAG
from . import d3_safe_k as SK
from . import d3_safe_probe as SP
from . import d3_sample_size as SS

PATHS = ("opal", "k0", "oracle", "abl_no_diagnostic", "abl_no_safe_k", "abl_no_probe")  # 6 counterfactuals


# ---------------- small streaming CSV appender ----------------
class Stream:
    def __init__(self, path: Path):
        self.path = path; self.f = None; self.w = None; self.fields = None

    def write(self, row: dict):
        if self.f is None:
            self.fields = list(row.keys())
            self.f = open(self.path, "w", newline=""); self.w = csv.DictWriter(self.f, fieldnames=self.fields)
            self.w.writeheader()
        self.w.writerow({k: row.get(k, "") for k in self.fields})

    def close(self):
        if self.f:
            self.f.close()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _code_freeze_hash(cfg_path):
    """Digest binding the corrective code modules + config + design freeze; guards --resume."""
    mods = ["generate_d3_corrective", "reduce_d3_corrective", "d3_policy", "d3_features", "d3_folds",
            "d3_crn", "d3_inference", "d3_diagnostic", "d3_safe_k", "d3_safe_probe", "d3_environment",
            "d3_cost", "d3_sample_size"]
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for m in mods:
        h.update(_sha_file(here / f"{m}.py").encode())
    if cfg_path:
        h.update(_sha_file(Path(cfg_path)).encode())
    dfm = here.parents[1] / "governance" / "D3_DESIGN_FREEZE_MANIFEST.json"
    if dfm.is_file():
        h.update(_sha_file(dfm).encode())
    return h.hexdigest()


def observed_mean_utility(kstar, action, base_seed, episodes, vc):
    """Mean realised operational utility of `action` over the bank's COMMON uniforms (paired CRN)."""
    p = C.success_prob(action, kstar); tot = 0.0
    for e in range(episodes):
        u = CRN.uniform(base_seed, e)
        tot += C.episode_utility(CRN.success(u, p), action, vc)
    return tot / episodes


def _cell_bank_features(cell, feat_master, levels, context_idx=None, target_idx=None):
    """Build per-bank OBSERVABLE feature dicts for a cell. The cell heterogeneity bucket (routing
    context) is estimated from `context_idx` banks (e.g. the pilot cohort) and attached to every
    `target_idx` bank alongside that bank's own survey vote. Returns (rows, hetero_bucket)."""
    n = len(cell["kstars"])
    context_idx = list(range(n)) if context_idx is None else list(context_idx)
    target_idx = list(range(n)) if target_idx is None else list(target_idx)
    votes = {}
    for i in set(context_idx) | set(target_idx):
        xs = stable_seed(feat_master, "feat", f"{cell['fleet_cell_id']}__b{i}")
        votes[i] = F.survey_vote(cell["kstars"][i], cell["signal_p"], levels, xs)
    ctx_votes = [votes[i] for i in context_idx]
    rows = []
    for i in target_idx:
        fb = F.freq_bucket(F.vote_frequency(ctx_votes, votes[i]))
        rows.append((i, cell["kstars"][i],
                     {"survey_vote": votes[i], "signal_context": round(float(cell["signal_p"]), 4),
                      "freq_bucket": fb}, f"{cell['fleet_cell_id']}__b{i}"))
    return rows, None


def _build_cells(cfg, master):
    n_rep = int(cfg["fleet_replicates"])
    cells = []
    for r in range(n_rep):
        reg = ENV.build_environment(cfg, stable_seed(master, "env_rep", r))
        for c in reg["cells"]:
            c = dict(c); c["fleet_cell_id"] = f"{c['cell_id']}__rep{r}"; c["replicate"] = r
            c["stage"] = FOLD.assign_stage(c["fleet_cell_id"], master, cfg.get("fold_weights"))
            cells.append(c)
    return cells


def run(cfg: dict, out: Path, smoke: bool, resume: bool = False, config_path=None):
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"; rep = out / "reports"; raw.mkdir(exist_ok=True); rep.mkdir(exist_ok=True)
    stage_tag = "corrective_smoke" if smoke else "corrective_development_v1"
    master = stable_seed(hashlib.sha256(cfg["study_id"].encode()).hexdigest(), stage_tag)
    vc = cfg["value"]; levels = vc["K_levels"]; episodes = int(cfg["episodes"])
    g0 = float(cfg["environment"]["g0"]); bpc = int(cfg["banks_per_cell"])
    code_hash = _code_freeze_hash(config_path)
    ckpt_path = rep / "shard_checkpoint.json"

    # resume drift guard
    if resume and ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text())
        if ck.get("code_freeze_hash") != code_hash:
            raise SystemExit("REFUSED_RESUME_HASH_DRIFT: code/config/freeze changed since checkpoint")
        done_shards = set(ck.get("completed_shards", []))
    else:
        done_shards = set()

    cells = _build_cells(cfg, master)
    by_stage = {s: [c for c in cells if c["stage"] == s] for s in FOLD.STAGES}

    # ============ DEVELOPMENT ITERATION 1: learn K0, value model, diagnostic + Safe-K tau ============
    if not resume:
        _write_dev_iteration_1(cfg, out, raw, rep, master, cells, by_stage, vc, levels, episodes, g0, smoke)

    dev = json.loads((rep / "development_frozen.json").read_text())
    K0 = dev["learned_K0"]; tau_star = dev["safe_k_selected_tau"]
    tau_low = dev["diagnostic_tau_low"]; tau_high = dev["diagnostic_tau_high"]
    model = _load_model(rep)

    # ============ DEVELOPMENT ITERATION 2: forced-exploration probe gate ============
    if not resume:
        gate = _write_dev_iteration_2(cfg, raw, rep, master, by_stage["probe_exploration"], model,
                                      K0, vc, levels, episodes)
    gate = json.loads((rep / "iteration2_manifest.json").read_text())["gate"]
    gate_dec = json.loads((rep / "iteration2_manifest.json").read_text())["gate_decision"]

    # ============ HELD-OUT EVALUATION (sharded, streaming) ============
    eval_cells = by_stage["evaluation"]
    shard_size = int(cfg.get("shard_size", 32))
    shards = [eval_cells[i:i + shard_size] for i in range(0, len(eval_cells), shard_size)]
    ev_s = Stream(raw / "evaluation_cell_ledger.csv")
    epi_s = Stream(raw / "evaluation_episode_ledger.csv")
    dec_s = Stream(raw / "diagnostic_decision_ledger.csv")
    crn_s = Stream(raw / "crn_seed_manifest.csv")
    prb_s = Stream(raw / "probe_action_change_ledger.csv")
    # resume: reopen in append mode by replaying only not-done shards into fresh files is complex;
    # for determinism we regenerate all shards but skip writing duplicates via done set on a full rerun.
    completed = list(done_shards)
    for si, shard in enumerate(shards):
        sid = f"shard_{si:04d}"
        if sid in done_shards:
            continue
        for c in shard:
            _evaluate_cell(c, cfg, master, model, K0, tau_star, tau_low, tau_high, gate, gate_dec,
                           vc, levels, episodes, bpc, g0, ev_s, epi_s, dec_s, crn_s, prb_s)
        completed.append(sid)
        ckpt_path.write_text(json.dumps({"code_freeze_hash": code_hash, "n_shards": len(shards),
                                         "completed_shards": completed}, indent=2))
        print(json.dumps({"progress": "shard_done", "shard": sid, "of": len(shards)}))
    if prb_s.f is None:   # gate declined to buy any probe during evaluation -> keep an explicit empty ledger
        prb_s.write({"bank_id": "none", "action_before": "", "action_after": "", "action_changed": 0,
                     "probe_cost": 0.0, "note": "no_evaluation_probe_bought_gate_declined"})
    for s in (ev_s, epi_s, dec_s, crn_s, prb_s):
        s.close()

    # ============ manifests ============
    n_paths = len(PATHS)
    manifest = {"schema": "OPAL-S-G3-D3-CORRECTIVE-GENERATION", "study_id": cfg["study_id"],
                "run_role": cfg["run_role"], "smoke": smoke,
                "scientific_claims_evaluated": (not smoke),
                "development_iteration_consumed": (not smoke),
                "n_fleet_cells": len(cells), "fleet_replicates": int(cfg["fleet_replicates"]),
                "banks_per_cell": bpc, "episodes": episodes, "counterfactual_paths": n_paths,
                "stage_cell_counts": {s: len(by_stage[s]) for s in FOLD.STAGES},
                "n_evaluation_cells": len(eval_cells), "n_shards": len(shards),
                "master_seed": master, "code_freeze_hash": code_hash,
                "design_freeze_sha256": cfg.get("design_freeze_sha256"),
                "sample_size_contract_sha256": _sha_file(SS.ROOT / "governance" / "D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT.json")
                if (SS.ROOT / "governance" / "D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT.json").is_file() else None,
                "config_sha256": _sha_file(config_path) if config_path else None,
                "python": platform.python_version(), "generated_utc": datetime.now(timezone.utc).isoformat()}
    (rep / "generation_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _write_dev_iteration_1(cfg, out, raw, rep, master, cells, by_stage, vc, levels, episodes, g0, smoke):
    # ---- learn global K0 on the K0-selection fold ----
    k0_rows = []
    k0_master = stable_seed(master, "K0_selection")
    for c in by_stage["K0_selection"]:
        for i, ks in enumerate(c["kstars"]):
            bid = f"{c['fleet_cell_id']}__b{i}"
            bseed = CRN.episode_seed(k0_master, bid)
            for k in levels:
                k0_rows.append({"action": k, "observed_value": observed_mean_utility(ks, k, bseed, episodes, vc)})
    k0 = POL.learn_k0(k0_rows, levels)
    K0 = k0["selected_K0"]

    # ---- fit learned value model on the policy-training fold (observable features) ----
    tr_rows = []; train_master = stable_seed(master, "policy_training")
    for c in by_stage["policy_training"]:
        rows, _hb = _cell_bank_features(c, train_master, levels)
        for (i, ks, feats, bid) in rows:
            bseed = CRN.episode_seed(train_master, bid)
            for k in levels:
                tr_rows.append({"fold": i % 4, "feature_key": list(F.feature_key(feats)), "action": k,
                                "observed_value": observed_mean_utility(ks, k, bseed, episodes, vc)})
    model = POL.fit_value_model(tr_rows, levels)
    _dump_model(rep, model)

    # ---- diagnostic threshold calibration (evaluation-independent grid, OC targets, fail-closed) ----
    S_min = float(cfg["diagnostic"]["S_min"]); Sp_min = float(cfg["diagnostic"]["Sp_min"])
    calib_master = stable_seed(master, "tau_calibration")
    cal_cells = by_stage["tau_calibration"]
    ghat = {}   # fleet_cell_id -> (stratum, ghat_lcb, ghat_ucb, ghat)
    for c in cal_cells:
        est = _cell_ghat_x(c, model, K0, calib_master, vc, levels, episodes)
        ghat[c["fleet_cell_id"]] = (c["stratum"], est)
    diag_cal = _calibrate_diagnostic(ghat, S_min, Sp_min, cfg)
    diag_rows = [{"fleet_cell_id": fid, "stratum": st, "ghat_x": e["ghat_x"], "gx_lcb": e["lcb"],
                  "gx_ucb": e["ucb"]} for fid, (st, e) in ghat.items()]
    _w(raw / "diagnostic_calibration_ledger.csv", diag_rows or [{"note": "empty"}])
    if diag_cal["status"] != "FEASIBLE":
        (rep / "iteration1_manifest.json").write_text(json.dumps(
            {"iteration": 1, "diagnostic_calibration": diag_cal}, indent=2))
        raise SystemExit("D3_DIAGNOSTIC_CALIBRATION_NOT_FEASIBLE: " + diag_cal["reason"])

    # ---- Safe-K tau calibration on the SAME independent calibration fold (learned gains) ----
    per_bank = []
    for c in cal_cells:
        rows, _hb = _cell_bank_features(c, calib_master, levels)
        for (i, ks, feats, bid) in rows:
            d = POL.best_action_and_gain(model, feats, K0, levels)
            per_bank.append({"tau_gain": d["gain_point"], "tau_gain_lcb": d["gain_lcb"]})
    sk = SK.evaluate_candidates(per_bank, cfg["safe_k"]["tau_grid"], cfg["safe_k"]["epsilon_max"],
                                cfg["safe_k"]["r_max"], cfg["safe_k"]["alpha"], len(cfg["safe_k"]["tau_grid"]))
    _w(raw / "safe_k_candidate_ledger.csv", sk["rows"])
    _w(raw / "k0_selection_ledger.csv", [{"K": r["K"], "mean_value": r["mean_value"], "se": r["se"],
        "lcb": r["lcb"], "n": r["n"], "selected": (r["K"] == K0), "selected_once": True} for r in k0["candidates"]])

    dev = {"learned_K0": K0, "K0_selection_rule": k0["selection_rule"],
           "safe_k_selected_tau": sk["selected_tau"], "safe_k_no_switch_fallback": sk["no_switch_fallback"],
           "diagnostic_tau_low": diag_cal["tau_low"], "diagnostic_tau_high": diag_cal["tau_high"],
           "diagnostic_calibration": diag_cal,
           "value_model_support_size": len(model["support"]), "n_train_rows": model["n_train_rows"]}
    (rep / "development_frozen.json").write_text(json.dumps(dev, indent=2))
    (rep / "iteration1_manifest.json").write_text(json.dumps({"iteration": 1, **dev,
        "environment_truth_hash": hashlib.sha256(json.dumps(
            [[c["fleet_cell_id"], c["kstars"], c["oracle_best_fixed_k_cell"], round(c["G_M"], 9)] for c in cells],
            sort_keys=True).encode()).hexdigest()}, indent=2))


def _write_dev_iteration_2(cfg, raw, rep, master, expl_cells, model, K0, vc, levels, episodes):
    floor = float(cfg["safe_probe"]["propensity_floor"]); p_expl = float(cfg["exploration_probability"])
    prop = max(p_expl, floor); cap = int(cfg["safe_probe"]["probe_count_cap"])
    em = stable_seed(master, "probe_exploration"); explored = []; prop_rows = []; ac_rows = []; ng_rows = []
    n_probes = 0; futility = False
    for c in expl_cells:
        rows, _hb = _cell_bank_features(c, em, levels)
        for (i, ks, feats, bid) in rows:
            do, p = SP.exploration_assignment(bid, prop, em, "iter2")
            prop_rows.append({"bank_id": bid, "propensity": p, "assigned_explore": int(do), "floor": floor, "positive": p > 0})
            if not do:
                continue
            if n_probes >= cap:
                futility = True; continue
            action_before = POL.safe_k_action(model, feats, K0, cfg["safe_k"].get("tau_grid", [0])[0], levels)
            # probe reveals a near-perfect reading; recompute the learned action from updated belief
            reading = F.probe_reading(ks, levels, stable_seed(em, "probe", bid))
            feats_after = {"survey_vote": reading, "signal_context": feats["signal_context"],
                           "freq_bucket": feats["freq_bucket"]}
            action_after = POL.safe_k_action(model, feats_after, K0, cfg["safe_k"].get("tau_grid", [0])[0], levels)
            bseed = CRN.episode_seed(em, bid)
            v_before = observed_mean_utility(ks, action_before, bseed, episodes, vc)
            v_after = observed_mean_utility(ks, action_after, bseed, episodes, vc)
            gross = v_after - v_before
            net = gross - vc["c_probe"] - vc["c_latency"]
            explored.append({"action_changed": int(action_after != action_before), "net": net})
            ac_rows.append({"bank_id": bid, "action_before": action_before, "action_after": action_after,
                            "action_changed": int(action_after != action_before)})
            ng_rows.append({"bank_id": bid, "gross": gross, "resource_cost": vc["c_probe"],
                            "latency_cost": vc["c_latency"], "net": net,
                            "net_identity_ok": int(abs(net - (gross - vc["c_probe"] - vc["c_latency"])) < 1e-9)})
            n_probes += 1
    gate = SP.fit_gate(explored)
    gate_dec = SP.gate_decision(gate, cfg["safe_probe"]["p_min"])
    _w(raw / "probe_propensity_ledger.csv", prop_rows or [{"note": "empty"}])
    _w(raw / "probe_exploration_assignment.csv", [{"bank_id": r["bank_id"], "assigned_explore": r["assigned_explore"],
        "propensity": r["propensity"]} for r in prop_rows] or [{"note": "empty"}])
    _w(raw / "probe_net_gain_ledger.csv", ng_rows or [{"bank_id": "none", "gross": 0, "resource_cost": 0,
        "latency_cost": 0, "net": 0, "net_identity_ok": 1}])
    _w(raw / "probe_exploration_action_change.csv", ac_rows or [{"bank_id": "none", "action_before": "",
        "action_after": "", "action_changed": 0}])
    (rep / "iteration2_manifest.json").write_text(json.dumps({"iteration": 2, "propensity_used": prop,
        "propensity_floor": floor, "n_explored": len(explored), "probe_count": n_probes,
        "probe_count_cap": cap, "futility_stop": futility, "gate": gate, "gate_decision": gate_dec}, indent=2))
    return gate


def _cell_ghat_x(cell, model, K0, cal_master, vc, levels, episodes):
    """Observable routing-opportunity estimate for a cell: the mean over banks of the LEARNED model's
    conservative deployable routing gain (gain_lcb vs K0, floored at 0), with a one-sided band. This
    is the deployable opportunity the Safe-K policy could capture, estimated from the learned value
    model + observable surveys only (never k*, G_M, the oracle, or noisy per-episode realisations)."""
    rows, _hb = _cell_bank_features(cell, cal_master, levels)
    gains = []
    for (i, ks, feats, bid) in rows:
        d = POL.best_action_and_gain(model, feats, K0, levels)
        gains.append(d["gain_lcb"] if (not d["ood"] and d["gain_lcb"] > 0.0 and d["best_K"] != K0) else 0.0)
    return DIAG.estimate_gx(gains)


def _calibrate_diagnostic(ghat, S_min, Sp_min, cfg):
    """Pick (tau_low, tau_high) from a FIXED evaluation-independent grid so calibration POSITIVE cells
    are detected (>=S_min) and NULL cells stay safe (>=Sp_min). Fail-closed if none qualify."""
    pos = [e for st, e in ghat.values() if st == "POSITIVE"]
    null = [e for st, e in ghat.values() if st == "NULL"]
    if not pos or not null:
        return {"status": "NOT_FEASIBLE", "reason": "calibration fold lacks NULL and/or POSITIVE cells",
                "tau_low": None, "tau_high": None}
    grid = [round(x * 0.001, 4) for x in range(0, 61)]   # 0.000..0.060 step 0.001 (frozen resolution)
    best = None
    for tl in grid:
        for th in grid:
            if th <= tl:
                continue
            sens = sum(1 for e in pos if e["lcb"] > th) / len(pos)          # POSITIVE cell detected
            # "safe" = NULL cell not wrongly decided POSITIVE (its Ghat_X lcb does not exceed tau_high)
            spec = sum(1 for e in null if not (e["lcb"] > th)) / len(null)
            if sens >= S_min and spec >= Sp_min:
                score = (sens + spec, -(th - tl))   # prefer high OC, then a tight band
                if best is None or score > best[0]:
                    best = (score, tl, th, sens, spec)
    if best is None:
        return {"status": "NOT_FEASIBLE", "tau_low": None, "tau_high": None,
                "reason": "no (tau_low<tau_high) on the frozen grid meets S_min and Sp_min on calibration cells",
                "S_min": S_min, "Sp_min": Sp_min,
                "calib_pos_min_lcb": min(e["lcb"] for e in pos), "calib_null_max_lcb": max(e["lcb"] for e in null)}
    _, tl, th, sens, spec = best
    return {"status": "FEASIBLE", "tau_low": tl, "tau_high": th, "calib_sensitivity": sens,
            "calib_specificity": spec, "selection_rule": "max_OC_then_tight_band_on_frozen_grid"}


def _evaluate_cell(c, cfg, master, model, K0, tau_star, tau_low, tau_high, gate, gate_dec,
                   vc, levels, episodes, bpc, g0, ev_s, epi_s, dec_s, crn_s, prb_s):
    em = stable_seed(master, "evaluation")
    # pilot cohort -> cell diagnostic + observable heterogeneity context; deployment cohort -> policy
    n = len(c["kstars"])
    pilot_idx = [i for i in range(n) if FOLD.pilot_deployment_split(i, bpc, float(cfg.get("pilot_fraction", 0.25))) == "pilot"]
    dep_idx = [i for i in range(n) if i not in pilot_idx]
    pilot_rows, _hb = _cell_bank_features(c, em, levels, context_idx=pilot_idx, target_idx=pilot_idx)
    dep_rows, _hb2 = _cell_bank_features(c, em, levels, context_idx=pilot_idx, target_idx=dep_idx)
    pilot_gains = []
    for (i, ks, feats, bid) in pilot_rows:
        d = POL.best_action_and_gain(model, feats, K0, levels)
        pilot_gains.append(d["gain_lcb"] if (not d["ood"] and d["gain_lcb"] > 0.0 and d["best_K"] != K0) else 0.0)
    dep_banks = [(i, ks, feats, bid) for (i, ks, feats, bid) in dep_rows]
    est = DIAG.estimate_gx(pilot_gains)
    decision = ("POSITIVE_OPPORTUNITY" if est["lcb"] > tau_high
                else "NO_OPPORTUNITY" if est["ucb"] < tau_low else "INDETERMINATE")
    dec_s.write({"fleet_cell_id": c["fleet_cell_id"], "stratum": c["stratum"], "ghat_x": est["ghat_x"],
                 "gx_lcb": est["lcb"], "gx_ucb": est["ucb"], "decision": decision,
                 "tau_low": tau_low, "tau_high": tau_high})

    sums = {p: 0.0 for p in PATHS}; nb = 0
    for (i, ks, feats, bid) in dep_banks:
        nb += 1
        bseed = CRN.episode_seed(em, bid); crn_s.write({"bank_id": bid, "base_seed": bseed,
            "shared_across_paths": True, "n_episodes": episodes})
        learned = POL.safe_k_action(model, feats, K0, tau_star, levels)          # Safe-K gated action
        best_unsafe = POL.best_action_and_gain(model, feats, K0, levels)["best_K"]  # ungated best
        oracle_a = C.oracle_k(ks, vc, levels)
        # --- probe wiring for opal path: gate -> probe -> belief update -> recompute action -> cost ---
        probe_cost = 0.0; opal_action = K0 if decision != "POSITIVE_OPPORTUNITY" else learned
        no_probe_action = opal_action
        if decision == "POSITIVE_OPPORTUNITY" and gate_dec["buy_probe"]:
            reading = F.probe_reading(ks, levels, stable_seed(em, "probe", bid))
            feats_after = {"survey_vote": reading, "signal_context": feats["signal_context"]}
            opal_action = POL.safe_k_action(model, feats_after, K0, tau_star, levels)
            probe_cost = vc["c_probe"] + vc["c_latency"]
            prb_s.write({"bank_id": bid, "action_before": no_probe_action, "action_after": opal_action,
                         "action_changed": int(opal_action != no_probe_action), "probe_cost": probe_cost})
        path_action = {
            "opal": opal_action, "k0": K0, "oracle": oracle_a,
            "abl_no_diagnostic": learned,                 # deploy learned action regardless of diagnostic
            "abl_no_safe_k": best_unsafe,                 # ungated best action (no tau safety)
            "abl_no_probe": (learned if decision == "POSITIVE_OPPORTUNITY" else K0),  # opal minus probe
        }
        for p in PATHS:
            a = path_action[p]; pr = C.success_prob(a, ks); tot = 0.0
            for e in range(episodes):
                u = CRN.uniform(bseed, e)
                tot += C.episode_utility(CRN.success(u, pr), a, vc)
            u_mean = tot / episodes
            if p == "opal":
                u_mean -= probe_cost / episodes            # amortise probe cost into the opal utility
            sums[p] += u_mean
            epi_s.write({"bank_id": bid, "fleet_cell_id": c["fleet_cell_id"], "path": p, "action": a,
                         "mean_utility": u_mean, "n_ep": episodes, "base_seed": bseed})
    nb = max(nb, 1)
    means = {p: sums[p] / nb for p in PATHS}
    ev_s.write({"fleet_cell_id": c["fleet_cell_id"], "stratum": c["stratum"], "T_label": c["T_label"],
                "decision": decision, "G_M": c["G_M"], "n_deployment_banks": nb,
                "V_opal": means["opal"], "V_K0": means["k0"], "V_oracle": means["oracle"],
                "V_abl_no_diagnostic": means["abl_no_diagnostic"], "V_abl_no_safe_k": means["abl_no_safe_k"],
                "V_abl_no_probe": means["abl_no_probe"],
                "delta_operational": means["opal"] - means["k0"],
                "rho_numerator": means["opal"] - means["k0"], "rho_denominator": means["oracle"] - means["k0"]})


# ---- tiny helpers ----
def _w(path: Path, rows):
    rows = rows or [{"note": "empty"}]
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in fields})


def _dump_model(rep, model):
    ser = {"table": [{"key": list(k[0]), "action": k[1], **v} for k, v in model["table"].items()],
           "marginal": [{"action": k, **v} for k, v in model["marginal"].items()],
           "support": [list(k) for k in model["support"]], "levels": model["levels"],
           "n_train_rows": model["n_train_rows"], "n_folds": model["n_folds"]}
    (rep / "value_model.json").write_text(json.dumps(ser, indent=2))


def _load_model(rep):
    ser = json.loads((rep / "value_model.json").read_text())
    table = {(tuple(r["key"]), r["action"]): {"mean": r["mean"], "se": r["se"], "n": r["n"]} for r in ser["table"]}
    marginal = {r["action"]: {"mean": r["mean"], "se": r["se"], "n": r["n"]} for r in ser["marginal"]}
    support = {tuple(k) for k in ser["support"]}
    return {"table": table, "marginal": marginal, "support": support, "levels": ser["levels"],
            "n_train_rows": ser["n_train_rows"], "n_folds": ser["n_folds"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--development", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    smoke = args.smoke or not args.development
    if smoke and cfg.get("run_role") != "NON_EVIDENTIARY_SMOKE":
        raise SystemExit("REFUSED: --smoke requires the corrective smoke config (run_role NON_EVIDENTIARY_SMOKE)")
    m = run(cfg, args.output.resolve(), smoke, resume=args.resume, config_path=str(args.config))
    print(json.dumps({"status": "GENERATED_D3_CORRECTIVE", "run_role": m["run_role"], "smoke": smoke,
                      "n_evaluation_cells": m["n_evaluation_cells"], "n_shards": m["n_shards"],
                      "stage_cell_counts": m["stage_cell_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
