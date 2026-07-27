"""OPAL-S / G3-D3B Phase A: deployment-isomorphic pilot calibration (calibration ONLY).

Produces, without generating a single official evaluation cell outcome:

  * an unbiased hash-selected pilot per cell (d3b_pilot_v2.select_pilot_indices),
  * a pilot-size operating-characteristic curve over the preregistered q in {4,6,8},
  * the cost-first selection of the SMALLEST feasible q and its tau_high,
  * an INDEPENDENT lock validation of that single (q, tau_high) pair using exact simultaneous
    Clopper-Pearson lower bounds at alpha = 0.025/3,
  * the simultaneous routing lower bound p_lb = min(CP_L(H2), CP_L(H3)),
  * the exact-binomial H4 routing-assurance N, and
  * a frozen K0 + value model, so that Phase C scores cells with exactly the callable and model the
    thresholds were calibrated on.

Tuning and lock use disjoint cell ids and disjoint seed namespaces, and neither may read any
evaluation output. If no q admits an eligible threshold, or if the lock fails, this module writes the
complete feasibility evidence and terminates NOT_FEASIBLE -- it never reselects q or tau.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from . import d3_crn as CRN
from . import d3b_cost as C          # noqa: F401  (registered cost constants live in the config)
from . import d3b_environment as ENV
from . import d3b_features as F
from . import d3b_pilot_v2 as PV2
from . import d3b_policy as POL
from . import d3b_sample_size as SS
from . import generate_d3b as GEN
from .governance import stable_seed

ROOT = Path(__file__).resolve().parents[2]

TUNING_STAGE = "pilot_threshold_tuning"
LOCK_STAGE = "pilot_threshold_lock_validation"
TRAIN_STAGES = ("K0_selection", "policy_training", "probe_exploration")
BINDING = {"H1": "LATENT_POSITIVE_ACTIONABLE", "H2": "LATENT_NULL",
           "H3": "LATENT_POSITIVE_NONACTIONABLE"}
DESCRIPTIVE_STRATA = ("LATENT_POSITIVE_TRANSITION", "LATENT_WEAK")

NOT_FEASIBLE = "D3B_DEPLOYMENT_MATCHED_DIAGNOSTIC_NOT_FEASIBLE"


def pilot_selection_master_seed(study_id="OPAL_S_G3_D3B"):
    """The single frozen seed governing pilot selection in EVERY phase."""
    return stable_seed(hashlib.sha256(study_id.encode()).hexdigest(), PV2.NAMESPACE)


def build_plan(cfg, fixtures):
    """Explicit per-(stage, stratum) calibration plan. Cell ids are stage-prefixed, so tuning, lock
    and evaluation cell ids are disjoint by construction."""
    plan = []
    for stage, by_stratum in cfg["calibration_cells"].items():
        for stratum in SS.STRATA:
            n = int(by_stratum.get(stratum, 0))
            R, sp = fixtures[stratum]
            for i in range(n):
                plan.append({"cell_id": f"{stage}__{stratum}__{i:05d}", "stage": stage,
                             "stratum": stratum, "R_level": R, "signal_p": sp})
    return plan


def _vote_fn(cell, kstars, feat_master, levels):
    """Observable survey realization for one bank. The scorer calls this ONLY for pilot banks."""
    def fn(i):
        return F.survey_vote(kstars[i], cell["signal_p"], levels,
                             stable_seed(feat_master, "feat", f"{cell['cell_id']}__b{i}"))
    return fn


def _score_stage(cells, truth, feat_master, q, seed, model, K0, levels, Treg, probe_cost, bpc):
    """Score every cell of one stage through the SINGLE shared deployment-matched scorer."""
    out = []
    for cid in cells:
        t = truth[cid]
        sc = PV2.score_cell_from_deployment_pilot(
            cell_id=cid, context=t["cell"]["context"], banks_per_cell=bpc, pilot_size=q,
            frozen_master_seed=seed, vote_fn=_vote_fn(t["cell"], t["kstars"], feat_master, levels),
            model=model, K0=K0, levels=levels, registered_contexts=Treg, probe_cost=probe_cost)
        sc["stratum"] = t["cell"]["stratum"]
        out.append(sc)
    return out


def _oc_at(scored, tau_high):
    """H1/H2/H3 point rates at one tau_high. Only tau_high can change the actionable call."""
    def rate(stratum, actionable_is_success):
        rows = [s for s in scored if s["stratum"] == stratum]
        if not rows:
            return None, 0, 0
        hit = sum(1 for s in rows if (s["combined_lcb"] > tau_high) == actionable_is_success)
        return hit / len(rows), hit, len(rows)
    h1, h1c, h1n = rate(BINDING["H1"], True)     # actionable cells must be CALLED actionable
    h2, h2c, h2n = rate(BINDING["H2"], False)    # latent-null cells must NOT be called actionable
    h3, h3c, h3n = rate(BINDING["H3"], False)    # nonactionable cells must abstain
    return {"H1": h1, "H2": h2, "H3": h3,
            "H1_count": h1c, "H1_n": h1n, "H2_count": h2c, "H2_n": h2n,
            "H3_count": h3c, "H3_n": h3n}


def _pilot_cost(q, bpc, vc, scored, eval_cells_hint):
    """Full pilot accounting at pilot size q. No registered cost is reduced or omitted."""
    c_dec = float(vc["c_decision"]); c_lat = float(vc["c_latency"]); c_setup = float(vc["c_setup"])
    diagnostic_resource_cost = q * (c_dec + c_setup)          # scoring q banks per cell
    latency_cost = q * c_lat                                  # diagnostic latency per pilot bank
    # opportunity cost: pilot banks stay on K0 while being observed, so any actionable routing gain
    # they would have earned is forgone. Use the observed mean per-bank actionable gain.
    mean_gain = (sum(max(0.0, s["ghat_x"]) for s in scored) / len(scored)) if scored else 0.0
    pilot_opportunity_cost = q * mean_gain
    total = diagnostic_resource_cost + latency_cost + pilot_opportunity_cost
    return {"pilot_size_q": q, "pilot_fraction": q / bpc, "deployment_banks": bpc - q,
            "diagnostic_resource_cost": diagnostic_resource_cost,
            "latency_cost": latency_cost,
            "pilot_opportunity_cost": pilot_opportunity_cost,
            "total_pilot_cost_per_cell": total,
            "lifecycle_cost_input_total": total * eval_cells_hint,
            "hstar_cost_input_per_cell": total}


def run(cfg, out: Path, config_path=None):
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"; summ = out / "summaries"; rep = out / "reports"
    for d in (raw, summ, rep):
        d.mkdir(exist_ok=True)

    vc = cfg["value"]; levels = vc["K_levels"]; bpc = int(cfg["banks_per_cell"])
    episodes = int(cfg["episodes"]); Treg = list(ENV.REGISTERED_CONTEXTS)
    g0 = float(cfg["environment"]["g0"]); g1 = float(cfg["environment"]["g1"])
    probe_cost = vc["c_probe"] + vc["c_latency"]
    master = stable_seed(hashlib.sha256(cfg["study_id"].encode()).hexdigest(), "d3b_pilot_calibration_v2")
    pilot_seed = pilot_selection_master_seed()
    chash = GEN.code_freeze_hash(config_path)

    fixtures = ENV.calibrate_stratum_fixtures(vc, levels, g0, g1)
    plan = build_plan(cfg, fixtures)

    # ---- truth, frozen before any training ----
    truth, truth_rows = {}, []
    for c in plan:
        cell = ENV.build_cell(c["cell_id"], c["R_level"], c["signal_p"], vc, levels, g0, g1)
        if cell["contract"] != "OK":
            raise SystemExit("CONTRACT_OR_SIMULATOR_DEFECT: " + c["cell_id"])
        cell["stage"] = c["stage"]; cell["context"] = ENV.context_label(c["signal_p"])
        truth[c["cell_id"]] = {"cell": cell, "kstars": ENV.assign_banks(cell, bpc)}
        truth_rows.append({"cell_id": c["cell_id"], "stage": c["stage"], "stratum": cell["stratum"],
                           "R_level": c["R_level"], "signal_p": c["signal_p"],
                           "context": cell["context"], "G_M": cell["G_M"], "G_X": cell["G_X"],
                           "G_A": cell["G_A"], "eta": cell["eta"], "contract": cell["contract"]})
    thash = ENV.truth_hash([t["cell"] for t in truth.values()])
    GEN._w(raw / "environment_truth_registry.csv", truth_rows)
    (raw / "truth_freeze_manifest.json").write_text(json.dumps(
        {"truth_hash": thash, "n_cells": len(plan), "frozen_before_training": True,
         "stratum_fixtures": fixtures}, indent=2))

    by_stage = {}
    for c in plan:
        by_stage.setdefault(c["stage"], []).append(c["cell_id"])

    GEN._w(raw / "pilot_tuning_cell_assignment.csv",
           [{"cell_id": c, "stage": TUNING_STAGE, "stratum": truth[c]["cell"]["stratum"],
             "seed_namespace": TUNING_STAGE} for c in by_stage.get(TUNING_STAGE, [])])
    GEN._w(raw / "pilot_lock_cell_assignment.csv",
           [{"cell_id": c, "stage": LOCK_STAGE, "stratum": truth[c]["cell"]["stratum"],
             "seed_namespace": LOCK_STAGE} for c in by_stage.get(LOCK_STAGE, [])])

    # ---- K0 + cross-fitted value model (training uses logged history across all banks; only the
    #      DEPLOYMENT-TIME diagnostic score is restricted to the pilot information set) ----
    k0m = stable_seed(master, "K0_selection"); k0_rows = []
    for cid in by_stage.get("K0_selection", []):
        t = truth[cid]
        for (_i, ks, _f, bid) in GEN._cell_bank_feats(t["cell"], t["kstars"], k0m,
                                                      t["cell"]["context"], levels):
            bs = CRN.episode_seed(k0m, bid)
            for k in levels:
                k0_rows.append({"action": k,
                                "observed_value": GEN.observed_mean_utility(ks, k, bs, episodes, vc)})
    from . import d3_policy as POLV1
    k0 = POLV1.learn_k0(k0_rows, levels); K0 = k0["selected_K0"]
    GEN._w(raw / "k0_candidate_ledger.csv",
           [{"K": r["K"], "mean_value": r["mean_value"], "se": r["se"], "lcb": r["lcb"],
             "n": r["n"], "selected": (r["K"] == K0)} for r in k0["candidates"]])

    trm = stable_seed(master, "policy_training"); tr_rows = []
    for cid in by_stage.get("policy_training", []):
        t = truth[cid]
        for (_i, ks, feats, bid) in GEN._cell_bank_feats(t["cell"], t["kstars"], trm,
                                                         t["cell"]["context"], levels):
            bs = CRN.episode_seed(trm, bid); key = F.feature_key(feats, Treg)
            for k in levels:
                tr_rows.append({"fleet_cell_id": cid, "feature_key": list(key), "action": k,
                                "observed_value": GEN.observed_mean_utility(ks, k, bs, episodes, vc)})
    cf = POL.fit_crossfit(tr_rows, levels, master, int(cfg.get("cv_folds", 4)))
    model = cf["final_model"]
    (rep / "value_model.json").write_text(json.dumps(POL.serialize_final(model), indent=2))
    GEN._write_model(raw, rep, cf, tr_rows, Treg)
    model_hash = POL.model_hash(model)

    # ================================ TUNING (selects q and tau_high) ================================
    tune_m = stable_seed(master, TUNING_STAGE)          # namespace disjoint from the lock stage
    tuning_cells = by_stage.get(TUNING_STAGE, [])
    curve_rows, cand_rows, sel_rows, cost_rows = [], [], [], []
    per_q = {}
    n_eval_hint = sum(int(v) for v in cfg.get("evaluation_cells_hint", {}).values()) or 16048

    for q in cfg.get("pilot_sizes", list(PV2.PILOT_SIZES)):
        scored = _score_stage(tuning_cells, truth, tune_m, q, pilot_seed, model, K0, levels,
                              Treg, probe_cost, bpc)
        for s in scored:
            sel_rows.append({"stage": TUNING_STAGE, "cell_id": s["cell_id"], "stratum": s["stratum"],
                             "pilot_size_q": q, "pilot_indices": json.dumps(s["pilot_indices"]),
                             "pilot_selection_hash": s["pilot_selection_hash"],
                             "inclusion_probability": s["inclusion_probability"],
                             "observable_feature_digest": s["observable_feature_digest"],
                             "combined_lcb": s["combined_lcb"], "data_source": TUNING_STAGE})
        eligible = []
        for th in PV2.TAU_GRID:
            oc = _oc_at(scored, th)
            ok = (oc["H1"] is not None and oc["H2"] is not None and oc["H3"] is not None
                  and oc["H1"] >= PV2.OC_TARGETS["H1"] and oc["H2"] >= PV2.OC_TARGETS["H2"]
                  and oc["H3"] >= PV2.OC_TARGETS["H3"])
            row = {"stage": TUNING_STAGE, "pilot_size_q": q, "tau_high": th,
                   "H1_rate": oc["H1"], "H2_rate": oc["H2"], "H3_rate": oc["H3"],
                   "H1_count": oc["H1_count"], "H1_n": oc["H1_n"], "H2_count": oc["H2_count"],
                   "H2_n": oc["H2_n"], "H3_count": oc["H3_count"], "H3_n": oc["H3_n"],
                   "eligible": ok, "selection_score": ((oc["H1"] or 0) + (oc["H2"] or 0) + (oc["H3"] or 0)),
                   "data_source": TUNING_STAGE}
            curve_rows.append(row); cand_rows.append(row)
            if ok:
                eligible.append(row)
        best = min(eligible, key=lambda r: (-r["selection_score"], r["tau_high"])) if eligible else None
        per_q[q] = {"eligible": bool(eligible), "n_eligible": len(eligible), "best": best,
                    "scored": scored}
        # report the OC triple even when no threshold is eligible: fall back to the best-achievable
        # point (the tau maximising the minimum margin to target) so every q has a full curve.
        shown = best or _best_achievable({"scored": scored})
        cost_rows.append({**_pilot_cost(q, bpc, vc, scored, n_eval_hint),
                          "H1_tuning_OC": shown.get("H1_rate", shown.get("H1")),
                          "H2_tuning_OC": shown.get("H2_rate", shown.get("H2")),
                          "H3_tuning_OC": shown.get("H3_rate", shown.get("H3")),
                          "oc_reported_at_tau_high": shown["tau_high"],
                          "oc_is_best_achievable_not_eligible": best is None,
                          "eligible": bool(eligible), "selected": False})

    GEN._w(raw / "pilot_oc_tuning_curve.csv", curve_rows)
    GEN._w(raw / "pilot_tuning_candidate_ledger.csv", cand_rows)
    GEN._w(raw / "pilot_selection_ledger.csv", sel_rows)

    feasible_qs = sorted(q for q, v in per_q.items() if v["eligible"])
    if not feasible_qs:
        for r in cost_rows:
            r["selected"] = False
        GEN._w(summ / "pilot_size_oc_cost_curve.csv", cost_rows)
        frozen = {"status": NOT_FEASIBLE, "reason": "no preregistered pilot size q in "
                  f"{list(per_q)} admits a tau_high on the frozen grid meeting H1>=0.90, "
                  "H2>=0.95 and H3>=0.95 simultaneously on the tuning cells",
                  "pilot_sizes_examined": list(per_q),
                  "per_q_eligible": {q: per_q[q]["eligible"] for q in per_q},
                  "per_q_best_achievable": {q: _best_achievable(per_q[q]) for q in per_q},
                  "tau_grid": PV2.TAU_GRID, "oc_targets": PV2.OC_TARGETS,
                  "no_reselection_permitted": True, "evaluation_permitted": False,
                  "truth_hash": thash, "value_model_hash": model_hash,
                  "software": PV2.software_versions()}
        (rep / "pilot_tuning_frozen.json").write_text(json.dumps(frozen, indent=2))
        # The lock and the H4 assurance are DEFINED only for a selected (q, tau_high) pair. Emit both
        # artifacts explicitly as NOT EXECUTED so the artifact set is complete and unambiguous, and so
        # no downstream stage can mistake a missing file for a passing one.
        GEN._w(raw / "pilot_lock_validation_ledger.csv", [{
            "stage": LOCK_STAGE, "endpoint": e, "stratum": BINDING[e], "pilot_size_q": None,
            "tau_high": None, "count": None, "n": None, "point_rate": None, "cp_lower_bound": None,
            "target": PV2.OC_TARGETS[e], "alpha_per_endpoint": PV2.ALPHA_PER_ENDPOINT,
            "required_lock_n": PV2.lock_sample_sizes()[e]["n"], "pass": None,
            "data_source": "LOCK_NOT_EXECUTED_NO_ELIGIBLE_PAIR"} for e in ("H1", "H2", "H3")])
        (rep / "pilot_lock_validation_frozen.json").write_text(json.dumps({
            "status": "LOCK_NOT_EXECUTED", "lock_status": "NOT_EXECUTED",
            "reason": "tuning selected no (q, tau_high) pair; the lock validates a single already-"
                      "selected pair and may never be used to search for one",
            "validated_pilot_size_q": None, "validated_tau_high": None,
            "gamma_OC_total": PV2.GAMMA_OC_TOTAL, "alpha_per_endpoint": PV2.ALPHA_PER_ENDPOINT,
            "required_lock_sample_sizes": PV2.lock_sample_sizes(),
            "lock_design_alternatives_power_only": PV2.LOCK_DESIGN_ALTERNATIVES,
            "endpoint_targets_unchanged": PV2.OC_TARGETS,
            "fallback_or_reselection_permitted": False,
            "software": PV2.software_versions()}, indent=2))
        (rep / "h4_assurance_frozen.json").write_text(json.dumps({
            "status": "H4_ASSURANCE_NOT_COMPUTED",
            "reason": "p_lb = min(CP_L(H2 lock), CP_L(H3 lock)) is defined only after the lock PASSES; "
                      "no lock was executed because tuning found no eligible (q, tau_high)",
            "p_lb": None, "computed_eligible_N": None,
            "required_actual_K0_routed_n": PV2.REQUIRED_K0_ROUTED_N,
            "gamma_OC_total": PV2.GAMMA_OC_TOTAL, "beta_H4_routing": PV2.BETA_H4_ROUTING,
            "overall_assurance_lower_bound": PV2.OVERALL_ASSURANCE_LOWER_BOUND,
            "assurance_rule": "min N with binom.sf(10208 - 1, N, p_lb) >= 1 - beta",
            "software": PV2.software_versions()}, indent=2))
        (rep / "calibration_status.json").write_text(json.dumps(
            {"status": NOT_FEASIBLE, "stage": "TUNING", "lock_status": "NOT_EXECUTED",
             "evaluation_permitted": False, "no_reselection_permitted": True,
             "evaluation_config_written": False,
             "smoke_claims": "NOT_EVALUATED_SMOKE"}, indent=2))
        return frozen

    q_sel = feasible_qs[0]                       # preregistered cost-first rule: smallest feasible q
    best = per_q[q_sel]["best"]
    tau_sel = best["tau_high"]
    for r in cost_rows:
        r["selected"] = (r["pilot_size_q"] == q_sel)
    GEN._w(summ / "pilot_size_oc_cost_curve.csv", cost_rows)

    tuning_frozen = {
        "status": "TUNING_FEASIBLE",
        "selected_pilot_size_q": q_sel, "selected_tau_high": tau_sel,
        "selection_rule": "smallest q admitting an eligible tau_high (cost-first, preregistered); "
                          "within q: max(H1+H2+H3), tie -> smaller tau_high",
        "tuning_H1": best["H1_rate"], "tuning_H2": best["H2_rate"], "tuning_H3": best["H3_rate"],
        "tuning_counts": {"H1": [best["H1_count"], best["H1_n"]],
                          "H2": [best["H2_count"], best["H2_n"]],
                          "H3": [best["H3_count"], best["H3_n"]]},
        "feasible_pilot_sizes": feasible_qs,
        "per_q_eligible": {q: per_q[q]["eligible"] for q in per_q},
        "per_q_n_eligible_thresholds": {q: per_q[q]["n_eligible"] for q in per_q},
        "tau_grid": PV2.TAU_GRID, "oc_targets": PV2.OC_TARGETS,
        "only_tau_high_affects_actionable_call": True,
        "pilot_selection_namespace": PV2.NAMESPACE,
        "pilot_selection_master_seed": pilot_seed,
        "truth_hash": thash, "value_model_hash": model_hash,
        "n_tuning_cells": len(tuning_cells),
        "software": PV2.software_versions(),
    }
    (rep / "pilot_tuning_frozen.json").write_text(json.dumps(tuning_frozen, indent=2))

    # ============================ LOCK VALIDATION (single pair, no fallback) ============================
    lock_m = stable_seed(master, LOCK_STAGE)             # disjoint namespace from tuning
    lock_cells = by_stage.get(LOCK_STAGE, [])
    lock_scored = _score_stage(lock_cells, truth, lock_m, q_sel, pilot_seed, model, K0, levels,
                               Treg, probe_cost, bpc)
    for s in lock_scored:
        sel_rows.append({"stage": LOCK_STAGE, "cell_id": s["cell_id"], "stratum": s["stratum"],
                         "pilot_size_q": q_sel, "pilot_indices": json.dumps(s["pilot_indices"]),
                         "pilot_selection_hash": s["pilot_selection_hash"],
                         "inclusion_probability": s["inclusion_probability"],
                         "observable_feature_digest": s["observable_feature_digest"],
                         "combined_lcb": s["combined_lcb"], "data_source": LOCK_STAGE})
    GEN._w(raw / "pilot_selection_ledger.csv", sel_rows)

    oc = _oc_at(lock_scored, tau_sel)
    sizes = PV2.lock_sample_sizes()
    lock_rows, bounds, all_pass = [], {}, True
    for e in ("H1", "H2", "H3"):
        k, n = oc[f"{e}_count"], oc[f"{e}_n"]
        lb = PV2.cp_lower(k, n, PV2.ALPHA_PER_ENDPOINT) if n else 0.0
        target = PV2.OC_TARGETS[e]
        passed = bool(n) and lb >= target
        all_pass = all_pass and passed
        bounds[e] = {"count": k, "n": n, "point_rate": (k / n if n else None),
                     "cp_lower_bound": lb, "target": target, "pass": passed,
                     "alpha": PV2.ALPHA_PER_ENDPOINT,
                     "required_lock_n": sizes[e]["n"], "meets_required_lock_n": bool(n >= sizes[e]["n"])}
        lock_rows.append({"stage": LOCK_STAGE, "endpoint": e, "stratum": BINDING[e],
                          "pilot_size_q": q_sel, "tau_high": tau_sel, "count": k, "n": n,
                          "point_rate": (k / n if n else None), "cp_lower_bound": lb,
                          "target": target, "alpha_per_endpoint": PV2.ALPHA_PER_ENDPOINT,
                          "required_lock_n": sizes[e]["n"], "pass": passed,
                          "data_source": LOCK_STAGE})
    # descriptive-only strata: never in a primary denominator
    for st in DESCRIPTIVE_STRATA:
        rows = [s for s in lock_scored if s["stratum"] == st]
        if rows:
            lock_rows.append({"stage": LOCK_STAGE, "endpoint": f"{st}_actionable_call_rate_DESCRIPTIVE",
                              "stratum": st, "pilot_size_q": q_sel, "tau_high": tau_sel,
                              "count": sum(1 for s in rows if s["combined_lcb"] > tau_sel),
                              "n": len(rows), "point_rate": sum(1 for s in rows if s["combined_lcb"] > tau_sel) / len(rows),
                              "cp_lower_bound": None, "target": "DESCRIPTIVE",
                              "alpha_per_endpoint": None, "required_lock_n": None, "pass": None,
                              "data_source": LOCK_STAGE})
    GEN._w(raw / "pilot_lock_validation_ledger.csv", lock_rows)

    lock_frozen = {
        "status": "LOCK_PASS" if all_pass else "LOCK_FAIL",
        "lock_status": "PASS" if all_pass else "FAIL",
        "validated_pilot_size_q": q_sel, "validated_tau_high": tau_sel,
        "single_pair_only": True, "fallback_or_reselection_permitted": False,
        "gamma_OC_total": PV2.GAMMA_OC_TOTAL, "alpha_per_endpoint": PV2.ALPHA_PER_ENDPOINT,
        "bounds": bounds, "required_lock_sample_sizes": sizes,
        "lock_design_alternatives_power_only": PV2.LOCK_DESIGN_ALTERNATIVES,
        "lock_power_target": PV2.LOCK_POWER_TARGET,
        "endpoint_targets_unchanged": PV2.OC_TARGETS,
        "descriptive_strata_not_in_primary_denominator": list(DESCRIPTIVE_STRATA),
        "n_lock_cells": len(lock_cells), "truth_hash": thash, "value_model_hash": model_hash,
        "software": PV2.software_versions(),
    }
    (rep / "pilot_lock_validation_frozen.json").write_text(json.dumps(lock_frozen, indent=2))

    if not all_pass:
        (rep / "calibration_status.json").write_text(json.dumps(
            {"status": NOT_FEASIBLE, "stage": "LOCK", "lock_status": "FAIL",
             "evaluation_permitted": False, "no_reselection_permitted": True}, indent=2))
        return {"status": NOT_FEASIBLE, "lock_status": "FAIL", "bounds": bounds,
                "selected_pilot_size_q": q_sel, "selected_tau_high": tau_sel,
                "evaluation_permitted": False}

    # ================================ H4 ROUTING ASSURANCE (post-lock only) ================================
    p_lb = min(bounds["H2"]["cp_lower_bound"], bounds["H3"]["cp_lower_bound"])
    asr = PV2.assurance_min_N(PV2.REQUIRED_K0_ROUTED_N, p_lb, PV2.BETA_H4_ROUTING)
    if asr is None:
        raise SystemExit("D3B_H4_ASSURANCE_INFEASIBLE_UNDER_COMPUTE_CAP: no N found")
    alloc = PV2.balanced_allocation(asr["N"])
    h4 = {
        "schema": "D3B_H4_ROUTING_ASSURANCE_POWER_V2",
        "H2_lock_count": bounds["H2"]["count"], "H2_lock_n": bounds["H2"]["n"],
        "H3_lock_count": bounds["H3"]["count"], "H3_lock_n": bounds["H3"]["n"],
        "H2_cp_lower_bound": bounds["H2"]["cp_lower_bound"],
        "H3_cp_lower_bound": bounds["H3"]["cp_lower_bound"],
        "simultaneous_alpha_per_endpoint": PV2.ALPHA_PER_ENDPOINT,
        "p_lb": p_lb, "p_lb_rule": "min(CP_L(H2 lock), CP_L(H3 lock))",
        "gamma_OC_total": PV2.GAMMA_OC_TOTAL, "beta_H4_routing": PV2.BETA_H4_ROUTING,
        "overall_assurance_lower_bound": PV2.OVERALL_ASSURANCE_LOWER_BOUND,
        "required_actual_K0_routed_n": PV2.REQUIRED_K0_ROUTED_N,
        "computed_eligible_N": asr["N"], "exact_tail_probability": asr["tail"],
        "tail_definition": asr["tail_definition"],
        "assurance_rule": "min N with P(X >= 10208 | N, p_lb) >= 1 - beta, conservative binomial "
                          "domination using the simultaneous lower bound (never a point estimate)",
        "allocation_split": alloc,
        "software": PV2.software_versions(),
        "source_hashes": {"truth_hash": thash, "value_model_hash": model_hash,
                          "tuning_frozen_sha256": _sha(rep / "pilot_tuning_frozen.json"),
                          "lock_frozen_sha256": _sha(rep / "pilot_lock_validation_frozen.json")},
    }
    (rep / "h4_assurance_frozen.json").write_text(json.dumps(h4, indent=2))
    (ROOT / "design" / "D3B_H4_ROUTING_ASSURANCE_POWER_V2.json").write_text(json.dumps(h4, indent=2))

    # ---- corrected evaluation config (N frozen AFTER calibration, BEFORE evaluation) ----
    ev_cfg, compute = _corrected_eval_config(cfg, q_sel, tau_sel, alloc, p_lb, asr, model_hash,
                                             thash, rep, out, write=not cfg.get("smoke"))
    cap_ok = compute["within_episode_cap"] and compute["within_storage_cap"]
    if not cap_ok:
        (rep / "calibration_status.json").write_text(json.dumps(
            {"status": "D3B_H4_ASSURANCE_INFEASIBLE_UNDER_COMPUTE_CAP", "compute": compute,
             "evaluation_permitted": False}, indent=2))
        raise SystemExit("D3B_H4_ASSURANCE_INFEASIBLE_UNDER_COMPUTE_CAP: " + json.dumps(compute))

    calib_freeze = {
        "schema": "D3B_PILOT_CALIBRATION_V2_FREEZE",
        "status": "CALIBRATION_FROZEN",
        "authorization": "D3B_DEPLOYMENT_ISOMORPHISM_AND_H4_ASSURANCE_CORRIGENDUM_V2",
        "author_approval_status": "AUTHOR_APPROVED_NOT_SIGNED", "author_signature": None,
        "run_role": "DEVELOPMENT_CORRECTIVE_NOT_CONFIRMATORY",
        "selected_pilot_size_q": q_sel, "selected_tau_high": tau_sel,
        "pilot_selection_namespace": PV2.NAMESPACE, "pilot_selection_master_seed": pilot_seed,
        "learned_K0": K0, "value_model_hash": model_hash, "truth_hash": thash,
        "tuning": {k: tuning_frozen[k] for k in ("tuning_H1", "tuning_H2", "tuning_H3",
                                                 "tuning_counts", "feasible_pilot_sizes")},
        "lock": {"bounds": bounds, "lock_status": "PASS"},
        "p_lb": p_lb, "h4_eligible_N": asr["N"], "h4_allocation": alloc,
        "exact_tail_probability": asr["tail"],
        "overall_assurance_lower_bound": PV2.OVERALL_ASSURANCE_LOWER_BOUND,
        "evaluation_config": "config/opal_s_g3_d3b_deployment_isomorphic_corrective_v2.json",
        "evaluation_compute": compute,
        "evaluation_permitted": True,
        "software": PV2.software_versions(),
        "artifact_hashes": {
            "pilot_tuning_frozen": _sha(rep / "pilot_tuning_frozen.json"),
            "pilot_lock_validation_frozen": _sha(rep / "pilot_lock_validation_frozen.json"),
            "h4_assurance_frozen": _sha(rep / "h4_assurance_frozen.json"),
            "value_model": _sha(rep / "value_model.json"),
        },
    }
    (rep / "pilot_calibration_frozen.json").write_text(json.dumps(calib_freeze, indent=2))
    (rep / "calibration_status.json").write_text(json.dumps(
        {"status": "CALIBRATION_FROZEN", "selected_pilot_size_q": q_sel,
         "selected_tau_high": tau_sel, "p_lb": p_lb, "h4_eligible_N": asr["N"],
         "evaluation_permitted": True, "compute": compute,
         "smoke_claims": "NOT_EVALUATED_SMOKE"}, indent=2))
    (rep / "generation_manifest.json").write_text(json.dumps(
        {"phase": "PILOT_CALIBRATION_V2", "smoke": False, "master_seed": master,
         "pilot_selection_master_seed": pilot_seed, "truth_hash": thash,
         "code_freeze_hash": chash, "episodes": episodes, "banks_per_cell": bpc,
         "no_evaluation_cells_generated": True}, indent=2))
    return calib_freeze


def _best_achievable(v):
    """Best simultaneously-achievable OC triple for a q with no eligible threshold (evidence only)."""
    rows = []
    for th in PV2.TAU_GRID:
        oc = _oc_at(v["scored"], th)
        rows.append({"tau_high": th, "H1": oc["H1"], "H2": oc["H2"], "H3": oc["H3"],
                     "min_margin": min((oc["H1"] or 0) - PV2.OC_TARGETS["H1"],
                                       (oc["H2"] or 0) - PV2.OC_TARGETS["H2"],
                                       (oc["H3"] or 0) - PV2.OC_TARGETS["H3"])})
    return max(rows, key=lambda r: r["min_margin"])


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _corrected_eval_config(cfg, q, tau, alloc, p_lb, asr, model_hash, thash, rep, out, write=True):
    """Build the official V2 evaluation config from the FROZEN calibration outputs."""
    base = json.loads((ROOT / "config" / "opal_s_g3_d3b_h3h4_development.json").read_text())
    ev = dict(base)
    ev["study_id"] = "OPAL_S_G3_D3B"
    ev["config_id"] = "opal_s_g3_d3b_deployment_isomorphic_corrective_v2"
    ev["run_role"] = "DEVELOPMENT_CORRECTIVE_NOT_CONFIRMATORY"
    ev["authorization"] = "D3B_DEPLOYMENT_ISOMORPHISM_AND_H4_ASSURANCE_CORRIGENDUM_V2"
    prev = base["evaluation_cells_by_stratum"]
    ev["evaluation_cells_by_stratum"] = {
        "LATENT_POSITIVE_ACTIONABLE": prev["LATENT_POSITIVE_ACTIONABLE"],
        "LATENT_NULL": max(prev["LATENT_NULL"], alloc["LATENT_NULL"]),
        "LATENT_POSITIVE_NONACTIONABLE": max(prev["LATENT_POSITIVE_NONACTIONABLE"],
                                             alloc["LATENT_POSITIVE_NONACTIONABLE"]),
        "LATENT_POSITIVE_TRANSITION": prev["LATENT_POSITIVE_TRANSITION"],
        "LATENT_WEAK": prev["LATENT_WEAK"],
    }
    ev["pilot_calibration_v2"] = {
        "calibration_output": str(out.relative_to(ROOT)),
        "pilot_size_q": q, "tau_high": tau,
        "pilot_selection_namespace": PV2.NAMESPACE,
        "pilot_selection_master_seed": pilot_selection_master_seed(),
        "value_model_hash": model_hash, "calibration_truth_hash": thash,
        "p_lb": p_lb, "h4_eligible_N": asr["N"], "h4_allocation": alloc,
        "required_actual_K0_routed_n": PV2.REQUIRED_K0_ROUTED_N,
        "exact_tail_probability": asr["tail"],
        "frozen_after_calibration_before_evaluation": True,
    }
    ev.pop("h4_topup", None)
    compute = _compute(ev)
    ev["compute_prediction"] = compute
    if write:
        (ROOT / "config" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2.json").write_text(
            json.dumps(ev, indent=2))
    return ev, compute


def _compute(ev):
    total_eval = sum(int(v) for v in ev["evaluation_cells_by_stratum"].values())
    total_dev = sum(int(v) for v in ev["development_cells"].values())
    cells = total_eval + total_dev
    banks = cells * int(ev["banks_per_cell"])
    episodes = banks * int(ev["episodes"])
    rows = episodes * int(ev["eval_paths"])
    gib = rows * float(ev.get("storage_gib_per_counterfactual_row", 2.384e-07))
    return {"total_evaluation_cells": total_eval, "total_development_cells": total_dev,
            "total_cells": cells, "total_banks": banks, "total_eval_episodes": episodes,
            "counterfactual_rows": rows, "approx_storage_gib": round(gib, 4),
            "within_episode_cap": episodes <= 20000000, "within_storage_cap": gib <= 64.0,
            "episode_cap": 20000000, "storage_cap_gib": 64.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    res = run(cfg, Path(a.output), config_path=a.config)
    print(json.dumps({k: res.get(k) for k in ("status", "selected_pilot_size_q", "selected_tau_high",
                                              "p_lb", "h4_eligible_N", "evaluation_permitted",
                                              "lock_status", "reason")}, indent=2))
    if res.get("status") == NOT_FEASIBLE:
        raise SystemExit(NOT_FEASIBLE)


if __name__ == "__main__":
    main()
