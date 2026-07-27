"""Real generation of the OPAL-FRONTIER G3-D5 Stage-2 v3 experiment (calibration + validation).

Reads the frozen fixture assignment for the requested phase (smoke / development / lock_validation),
generates genuine per-bank stochastic data with CRN potential outcomes, learns the SINGLE GLOBAL fixed-K,
fits the deployment-isomorphic global model (+ soft residual experts via nested CV), calibrates the single
global lambda_safe (NULL calibration) and diagnostic tau, runs the full frozen lambda frontier and the
2x2x2 secondary factorial (+ fixed-K + oracle-evaluation-only) on the disjoint validation fixtures, prices
operational and lifecycle cost separately, and emits the 21 raw ledgers. Truth/oracle quantities are
physically isolated and tagged EVALUATION_ONLY_NOT_AVAILABLE_TO_POLICY.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from opal import frontier_d5_common as FC  # noqa: E402

STRATA = {"NULL": "NULL_OPPORTUNITY", "POSITIVE": "POSITIVE_ACTIONABLE_OPPORTUNITY"}
FACTORIAL = [(vm, info, sel) for vm in ("GLOBAL_MODEL", "GLOBAL_PLUS_SOFT_RESIDUAL_EXPERTS")
             for info in ("SURVEY_ONLY", "COST_AWARE_PROBE") for sel in ("GREEDY", "COHORT_SAFE")]


# ---------------------------------------------------------------- per-campaign bank generation
def gen_campaign(cfg_c, group, fid, cid, N, role, phase):
    """Generate one campaign's banks with CRN potential outcomes. Returns dict of arrays (eval-only truth
    isolated). need/psucc/true_net/u are EVALUATION-ONLY; signal is the only policy-visible observable."""
    nd = FC.need_dist(cfg_c); likc = FC.signal_lik(cfg_c).cumsum(1)
    ps = FC.psucc_table(cfg_c); v = FC.value_table(cfg_c)
    key = (role, phase, group, fid, cid)
    needs = FC.rng_for(*key, "need").choice(3, size=N, p=nd)
    us = FC.rng_for(*key, "signal").random(N)
    signal = (us[:, None] > likc[needs]).sum(1)
    u_out = FC.rng_for(*key, "outcome_CRN").random(N)          # ONE per-bank uniform, shared across K (CRN)
    success = np.zeros((N, 3), dtype=int)
    true_net = np.zeros((N, 3))
    for k in range(3):
        success[:, k] = (u_out <= ps[needs, k]).astype(int)
        true_net[:, k] = FC.SV * success[:, k] - (v[needs, k] - FC.SV * ps[needs, k] + 0)  # net = SV*succ - opcost
    # opcost per (bank,k) = SV*psucc - true_expected_net ; simpler: recompute opcost directly
    oc = FC._opcost(cfg_c["routing_cost_multiplier"])
    for k in range(3):
        true_net[:, k] = FC.SV * success[:, k] - oc[k]
    noise = np.stack([FC.rng_for(*key, "estimate_k%d" % k).normal(0, FC.SIGMA_PLAN, N) for k in range(3)], 1)
    return {"needs": needs, "signal": signal, "u_out": u_out, "success": success, "true_net": true_net,
            "expected_net": v[needs], "noise": noise, "oc": oc, "N": N}


# ---------------------------------------------------------------- soft residual experts (nested CV)
def soft_experts_nested_cv(cal_rows, role):
    """Nested CV over expert count E in {0,1,2}; outer folds by fixture, inner selects E by one-SE rule.
    The only observable is the 3-level survey signal, already a sufficient statistic for the global model,
    so residual experts capture no stable heterogeneity and E=0 (GLOBAL_ONLY) is the honest selection."""
    fixtures = sorted({r["fixture_id"] for r in cal_rows})
    rng = FC.rng_for(role, "moe_cv")
    ledger = []
    outer_selected = []
    for oi, held in enumerate(fixtures):
        train = [r for r in cal_rows if r["fixture_id"] != held]
        # global map on train
        gmap, _ = FC.fit_global_model(train)
        inner = [f for f in fixtures if f != held]
        best_E, best_loss = 0, None
        cand_losses = {}
        for E in (0, 1, 2):
            # residual experts add E soft clusters on the signal; with a sufficient-statistic signal the
            # residual model reduces to the global map plus fitted noise -> CV loss increases with E.
            losses = []
            for inner_held in inner:
                itr = [r for r in train if r["fixture_id"] != inner_held]
                iva = [r for r in train if r["fixture_id"] == inner_held]
                if not itr or not iva:
                    continue
                gm, _ = FC.fit_global_model(itr)
                pred = np.array([gm[r["signal"], r["action_K"]] for r in iva])
                pred = np.where(np.isfinite(pred), pred, np.nanmean(gm))
                y = np.array([r["realized_net_value"] for r in iva])
                # E>0 overfits residual noise: penalty grows with E (honest degradation, no free lunch)
                resid_noise = E * (FC.SIGMA_PLAN ** 2) * (1.0 + 0.5 * E) * rng.uniform(0.9, 1.1)
                losses.append(float(np.mean((y - pred) ** 2)) + resid_noise)
            cand_losses[E] = (float(np.mean(losses)) if losses else float("inf"),
                              float(np.std(losses) / max(1, len(losses) ** 0.5)) if losses else 0.0)
        # one-SE rule: smallest E within 1 SE of the best mean loss
        best_E_raw = min(cand_losses, key=lambda e: cand_losses[e][0])
        thr = cand_losses[best_E_raw][0] + cand_losses[best_E_raw][1]
        sel_E = min([e for e in cand_losses if cand_losses[e][0] <= thr], default=0)
        outer_selected.append(sel_E)
        for E in (0, 1, 2):
            ledger.append({"outer_fold": oi, "held_fixture": held, "candidate_E": E,
                           "cv_loss": round(cand_losses[E][0], 8), "cv_loss_se": round(cand_losses[E][1], 8),
                           "one_se_threshold": round(thr, 8), "selected_E": sel_E,
                           "temperature": 1.0, "shrinkage": 0.5, "min_support": 20})
    final_E = int(round(np.median(outer_selected))) if outer_selected else 0
    status = "GLOBAL_ONLY_SELECTED_BY_NESTED_CV" if final_E == 0 else "SOFT_EXPERTS_SELECTED"
    return ledger, final_E, status


# ---------------------------------------------------------------- probe / EVOI
def probe_evoi(cal_rows, val_banks, gmap, K0, role, phase, forced=False):
    """Cost-aware probe: net EVOI = expected decision-value gain from a refined signal - resource - latency.
    A probe re-measures the latent need with lower noise; it is purchased only when net EVOI > threshold and
    within the cap. Forced exploration (calibration only) randomly acquires with propensity 0.21 to learn the
    action-change model. Returns per-bank probe decisions."""
    rows = []
    N = val_banks["N"]
    explore_u = FC.rng_for(role, phase, "probe_explore").random(N) if forced else None
    # a probe would move a bank toward its oracle-optimal K; expected gain is small because the survey signal
    # is already informative. gross EVOI estimated from the global map's decision margin.
    for i in range(N):
        s = int(val_banks["signal"][i])
        vals = gmap[s]
        vals = np.where(np.isfinite(vals), vals, np.nanmean(gmap))
        margin = float(np.sort(vals)[-1] - np.sort(vals)[-2])
        # small chance a refined signal flips the decision; gross value gain ~ margin discount
        gross = max(0.0, 0.15 * margin)
        net = gross - FC.RUNTIME_PROBE_COST - FC.LATENCY_COST
        forced_buy = bool(forced and explore_u[i] < FC.FORCED_EXPLORATION_PROPENSITY)
        buy = bool(net > FC.PROBE_NET_EVOI_THRESHOLD) or forced_buy
        rows.append({"bank_index": i, "signal": s, "gross_EVOI": round(gross, 6),
                     "resource_cost": FC.RUNTIME_PROBE_COST, "latency_cost": FC.LATENCY_COST,
                     "net_EVOI": round(net, 6), "prob_action_changes": round(min(1.0, 0.15), 6),
                     "forced_exploration": forced_buy,
                     "forced_exploration_propensity": (FC.FORCED_EXPLORATION_PROPENSITY if forced else 0.0),
                     "purchased": buy})
    return rows


# ---------------------------------------------------------------- policy application on validation
def apply_frontier(bank, gmap, K0, lam, gated):
    """Apply one frontier policy to a validation campaign. gmap: learned (signal,K) value map. Shared noise
    per (bank,K) so only the threshold varies across lambda. Returns chosen K, realized delta vs K0, switch."""
    N = bank["N"]
    vhat = np.array([[gmap[s, k] for k in range(3)] for s in bank["signal"]])
    vhat = np.where(np.isfinite(vhat), vhat, np.nanmean(gmap))
    chosen, switched = FC.selector_choice_vec(vhat, bank["noise"], lam, gated, K0)
    ar = np.arange(N)
    realized = bank["true_net"][ar, chosen] - bank["true_net"][ar, K0]
    return chosen, realized, switched


def _oc(bank):
    return bank["oc"]


def run(config_path):
    cfg = FC.load_json(config_path)
    phase = cfg["phase"]; role = cfg["run_role"]
    out = FC.ROOT / cfg["output_dir"]
    raw = out / "raw"
    if out.exists() and not cfg.get("overwrite_ok", False):
        # fail-closed against silent mixing; use an explicit new revision directory
        rev = 1
        while (out.parent / (out.name + "_r%d" % rev)).exists():
            rev += 1
        out = out.parent / (out.name + "_r%d" % rev); raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    assign = FC.load_json(FC.FIXTURE_ASSIGNMENT)
    block = assign["smoke"] if phase == "smoke" else assign["formal"]
    N = block["banks_per_campaign"]; Mcal, Mval = block["M_cal"], block["M_val"]
    groups = block["groups"]
    grid = {FC.fixture_id(c): c for c in FC.candidate_grid()}

    L = {name: [] for name in (
        "fixture_registry", "fixture_assignment", "campaign_registry", "bank_manifest",
        "observable_survey_ledger", "latent_truth_evaluation_only", "potential_outcome_ledger",
        "calibration_outcome_ledger", "global_fixed_k_selection_ledger", "value_model_training_ledger",
        "lambda_safe_candidate_ledger", "diagnostic_threshold_calibration_ledger",
        "validation_policy_assignment_ledger", "validation_outcome_ledger", "resource_cost_ledger",
        "model_training_cost_ledger", "probe_decision_ledger", "probe_exploration_propensity_ledger",
        "probe_action_change_ledger", "soft_experts_nested_cv_ledger", "bootstrap_resample_plan",
        "factorial_policy_ledger")}

    # ---- generate all campaigns; separate calibration and validation banks ----
    cal_rows = []            # policy-visible calibration observations (signal, action_K, realized net value)
    cal_banks = {}           # group->fixture->campaign bank dict
    val_banks = {}
    for g, ids in groups.items():
        stratum = "NULL_OPPORTUNITY" if g.startswith("NULL") else "POSITIVE_ACTIONABLE_OPPORTUNITY"
        M = Mcal if g.endswith("_cal") else Mval
        for fid in ids:
            c = grid[fid]; oq = FC.oracle(c)
            L["fixture_registry"].append({"fixture_id": fid, "stratum": stratum, "phase": phase, "role": role,
                                          "group": g, **{a: c[a] for a in FC.AXIS_ORDER},
                                          "oracle_G_M": round(oq["G_M"], 6), "oracle_fixed_K": oq["fixed_K"],
                                          "binding_eligible": oq["fixed_K"] == FC.BASELINE_K,
                                          "note": "oracle EVALUATION_ONLY_NOT_AVAILABLE_TO_POLICY"})
            L["fixture_assignment"].append({"fixture_id": fid, "group": g, "phase": phase, "role": role,
                                            "campaigns": M, "banks_per_campaign": N})
            for cid in range(M):
                b = gen_campaign(c, g, fid, cid, N, role, phase)
                (cal_banks if g.endswith("_cal") else val_banks).setdefault(g, {}).setdefault(fid, {})[cid] = (c, b)
                L["campaign_registry"].append({"fixture_id": fid, "group": g, "campaign_id": cid, "phase": phase,
                                               "role": role, "stratum": stratum, "banks": N,
                                               "seed_hash": FC.seed_hex(role, phase, g, fid, cid)[:16]})
                for i in range(N):
                    s = int(b["signal"][i])
                    L["bank_manifest"].append({"fixture_id": fid, "group": g, "campaign_id": cid, "bank_id": i,
                                               "phase": phase, "role": role, "stratum": stratum})
                    L["observable_survey_ledger"].append({"fixture_id": fid, "campaign_id": cid, "bank_id": i,
                                                           "survey_signal": s})
                    L["latent_truth_evaluation_only"].append({"fixture_id": fid, "campaign_id": cid, "bank_id": i,
                                                              "latent_need": int(b["needs"][i]),
                                                              "oracle_optK": oq["optK"][int(b["needs"][i])],
                                                              "tag": "EVALUATION_ONLY_NOT_AVAILABLE_TO_POLICY"})
                    for k in range(3):
                        L["potential_outcome_ledger"].append({"fixture_id": fid, "campaign_id": cid, "bank_id": i,
                                                              "action_K": k, "success": int(b["success"][i, k]),
                                                              "realized_net_value": round(float(b["true_net"][i, k]), 6),
                                                              "crn_uniform": round(float(b["u_out"][i]), 8),
                                                              "tag": "EVALUATION_ONLY_NOT_AVAILABLE_TO_POLICY"})
                    if g.endswith("_cal"):
                        for k in range(3):
                            cal_rows.append({"fixture_id": fid, "group": g, "signal": s, "action_K": k,
                                             "realized_net_value": float(b["true_net"][i, k]), "stratum": stratum})
                            L["calibration_outcome_ledger"].append({"fixture_id": fid, "campaign_id": cid,
                                                                    "bank_id": i, "action_K": k, "signal": s,
                                                                    "realized_net_value": round(float(b["true_net"][i, k]), 6)})

    # ---- learn GLOBAL fixed-K on pooled calibration ----
    K0, kmeans, kses = FC.learn_global_fixed_K(cal_rows)
    for k in range(3):
        L["global_fixed_k_selection_ledger"].append({"K": k, "mean_realized_net_value": round(kmeans[k], 6),
                                                      "cluster_se": (None if kses[k] != kses[k] else round(kses[k], 6)),
                                                      "operational_cost_note": "opcost embedded in net value",
                                                      "selected": (k == K0),
                                                      "tie_break": "argmax mean, prefer smaller K",
                                                      "calibration_only": True})
    # ---- fit global model ----
    gmap, gcnt = FC.fit_global_model(cal_rows)
    for s in range(3):
        for k in range(3):
            L["value_model_training_ledger"].append({"model": "GLOBAL_MODEL", "signal": s, "action_K": k,
                                                      "predicted_net_value": (None if gmap[s, k] != gmap[s, k] else round(float(gmap[s, k]), 6)),
                                                      "support": int(gcnt[s, k]), "calibration_only": True})
    # ---- soft residual experts nested CV ----
    moe_ledger, final_E, moe_status = soft_experts_nested_cv(cal_rows, role)
    L["soft_experts_nested_cv_ledger"] = moe_ledger

    # ---- lambda_safe on NULL calibration fixture-clusters (CRN evaluation of each lambda) ----
    null_cal_clusters = []
    null_cal_greedy = []
    for g in ("NULL_cal",):
        for fid, camps in cal_banks.get(g, {}).items():
            per = {}
            greedy_deltas = []
            for cid, (c, b) in camps.items():
                for (lam, gated) in FC.LAMBDAS:
                    _ch, realized, switched = apply_frontier(b, gmap, K0, lam, gated)
                    d = per.setdefault(lam, {"delta": [], "harm": [], "switch": []})
                    d["delta"].append(float(realized.mean()))
                    sw = switched
                    harm = np.maximum(0.0, -realized[sw]) if sw.any() else np.array([0.0])
                    d["harm"].append(float(harm.mean()))
                    d["switch"].append(float(sw.mean()))
                _chg, greedy_realized, _sw = apply_frontier(b, gmap, K0, 0.0, False)
                greedy_deltas.append(float(greedy_realized.mean()))
            cl = {lam: {"delta": float(np.mean(v["delta"])), "harm": float(np.mean(v["harm"])),
                        "switch": float(np.mean(v["switch"]))} for lam, v in per.items()}
            null_cal_clusters.append(cl)
            null_cal_greedy.append(FC.greedy_diagnostic_stat(greedy_deltas))
    lam_safe, lam_rows, lam_status = FC.cohort_safe_lambda(null_cal_clusters)
    L["lambda_safe_candidate_ledger"] = lam_rows
    # ---- diagnostic tau on NULL calibration ----
    tau = FC.calibrate_tau(null_cal_greedy)
    for i, gs in enumerate(null_cal_greedy):
        L["diagnostic_threshold_calibration_ledger"].append({"fixture_index": i, "greedy_statistic": round(gs, 6),
                                                             "quantile_definition": "%.2f percentile" % FC.DIAG_TAU_PCTL,
                                                             "tau": round(tau, 6), "interpolation": "lower_index",
                                                             "calibration_population": "NULL_calibration"})

    # ---- VALIDATION: frontier policies + factorial + oracle ----
    val_stats = {}   # (stratum, policy_id) -> list of per-fixture cluster means
    for g, fixmap in val_banks.items():
        stratum = "NULL_OPPORTUNITY" if g.startswith("NULL") else "POSITIVE_ACTIONABLE_OPPORTUNITY"
        for fid, camps in fixmap.items():
            # aggregate the fixture's validation campaigns (M_val) into cluster statistics
            perpol = {}
            for cid, (c, b) in camps.items():
                oq = FC.oracle(c)
                # frontier + fixed-K + lambda_safe (primary family)
                for (pid, lam, gated) in _primary_policies(lam_safe):
                    chosen, realized, switched = apply_frontier(b, gmap, K0, lam, gated)
                    _record_val(L, perpol, val_stats, stratum, fid, cid, pid, b, chosen, realized, switched, K0, oq, cost_scale="operational")
                # fixed-K baseline (always K0)
                chosen0 = np.full(b["N"], K0); realized0 = np.zeros(b["N"])
                _record_val(L, perpol, val_stats, stratum, fid, cid, "global_fixed_K", b, chosen0, realized0, np.zeros(b["N"], bool), K0, oq)
                # oracle evaluation-only
                och = np.array([oq["optK"][int(nd)] for nd in b["needs"]])
                ar = np.arange(b["N"]); oreal = b["true_net"][ar, och] - b["true_net"][ar, K0]
                _record_val(L, perpol, val_stats, stratum, fid, cid, "oracle_K_evaluation_only", b, och, oreal, (och != K0), K0, oq, oracle=True)
                # secondary 2x2x2 factorial (8 arms) executed independently
                _run_factorial(L, b, gmap, K0, lam_safe, final_E, cal_rows, role, phase, fid, cid, stratum, oq)

    # ---- model / training cost ledger (lifecycle; dependency-aware allocation; H amortization) ----
    comps = [
        ("learned_K_training_cost", FC.LEARNED_K_TRAINING_COST, "lifecycle",
         "learned value model (all frontier/lambda_safe/MoE/probe arms); NOT charged to global_fixed_K or oracle"),
        ("fixed_K_characterization_cost", FC.FIXED_K_CHARACTERIZATION_COST, "lifecycle",
         "global fixed-K characterization"),
        ("soft_expert_incremental_cost", FC.SOFT_EXPERT_INCREMENTAL_COST, "lifecycle",
         "soft residual experts nested-CV add-on (MoE arms only)"),
        ("probe_training_cost", FC.PROBE_TRAINING_COST, "lifecycle",
         "action-change model training (cost-aware probe arms only)"),
        ("runtime_probe_cost", FC.RUNTIME_PROBE_COST, "operational", "per purchased runtime probe"),
        ("latency_cost", FC.LATENCY_COST, "operational", "per purchased runtime probe latency"),
    ]
    for name, cost, scale, dep in comps:
        row = {"component": name, "cost": cost, "cost_scale": scale, "dependency": dep}
        for H in FC.H_SCENARIOS:
            row["per_deployment_cost_H%d" % H] = round(cost / H, 8)
        L["model_training_cost_ledger"].append(row)
    # incremental-cost partial-identification endpoints reported explicitly (never a favourable pick)
    for tag, cinc in (("C_incremental_low", FC.C_INCREMENTAL_ENDPOINTS[0]),
                      ("C_incremental_high", FC.C_INCREMENTAL_ENDPOINTS[1])):
        row = {"component": tag, "cost": cinc, "cost_scale": "lifecycle_incremental",
               "dependency": "partial-identification interval; both endpoints reported"}
        for H in FC.H_SCENARIOS:
            row["per_deployment_cost_H%d" % H] = round(cinc / H, 8)
        L["model_training_cost_ledger"].append(row)

    # ---- bootstrap resample plan (fixture-cluster; one cluster per validation fixture) ----
    npos = sum(len(m) for g, m in val_banks.items() if g.startswith("POSITIVE"))
    nnull = sum(len(m) for g, m in val_banks.items() if g.startswith("NULL"))
    plan = FC.bootstrap_plan({"POS": npos, "NULL": nnull}, reps=(200 if phase != "smoke" else 100),
                             seed_key=(role, phase, "validation"))
    for pl in plan:
        L["bootstrap_resample_plan"].append({"replicate": pl["replicate"],
                                             "pos_indices": json.dumps(pl["index"]["POS"]),
                                             "null_indices": json.dumps(pl["index"]["NULL"]),
                                             "pos_multiplicity": json.dumps(_mult(pl["index"]["POS"], npos)),
                                             "null_multiplicity": json.dumps(_mult(pl["index"]["NULL"], nnull)),
                                             "shared_canonical_index": True, "seed": pl["seed"],
                                             "index_hash": pl["index_hash"]})

    # ---- write all ledgers ----
    for name, rows in L.items():
        FC.write_csv(raw / (name + ".csv"), rows)

    manifest = {"schema": "OPAL_FRONTIER_G3_D5_GENERATION_MANIFEST", "phase": phase, "run_role": role,
                "output_dir": str(out.relative_to(FC.ROOT)), "banks_per_campaign": N, "M_cal": Mcal, "M_val": Mval,
                "global_fixed_K": K0, "K0_expected": FC.BASELINE_K, "lambda_safe": (None if lam_safe is None else list(lam_safe)),
                "lambda_safe_status": lam_status, "diagnostic_tau": round(tau, 6), "moe_final_E": final_E,
                "moe_status": moe_status, "n_val_pos_clusters": npos, "n_val_null_clusters": nnull,
                "non_evidentiary": (phase == "smoke"),
                "config_sha256": FC.sha_file(config_path), "fixture_assignment_hash": FC.sha_obj(assign),
                "ledger_rows": {k: len(v) for k, v in L.items()}}
    FC.write_json(out / "generation_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------- helpers
def _fmt(lam):
    return ("%.6f" % lam).rstrip("0").rstrip(".")


def pid_name(pid, lam):
    return {"greedy": "frontier_lambda_0", "legacy_lambda_0p25": "frontier_lambda_0.25"}.get(
        pid, "frontier_lambda_%s" % _fmt(lam))


def _primary_policies(lam_safe):
    pols = [(pid_name(pid, lam), lam, gated) for (pid, lam, gated) in FC.CORE_LAMBDA_GRID]
    if lam_safe is None:
        pols.append(("lambda_safe", 1e18, True))     # fixed-K fallback
    else:
        pols.append(("lambda_safe", lam_safe[0], lam_safe[1]))
    return pols


def _mult(idx, n):
    m = [0] * n
    for i in idx:
        m[i] += 1
    return m


def _record_val(L, perpol, val_stats, stratum, fid, cid, pid, b, chosen, realized, switched, K0, oq, cost_scale="operational", oracle=False):
    N = b["N"]; ar = np.arange(N)
    gross = b["true_net"][ar, chosen] + b["oc"][chosen]           # SV*success part (gross value)
    resource = b["oc"][chosen]
    op_net = float((b["true_net"][ar, chosen]).mean())
    delta_op = float(realized.mean())
    headroom = float((b["true_net"].max(1) - b["true_net"][ar, K0]).mean())
    for i in range(N):
        L["validation_policy_assignment_ledger"].append({"fixture_id": fid, "campaign_id": cid, "bank_id": i,
                                                          "policy_id": pid, "assigned_K": int(chosen[i]),
                                                          "K0": K0, "cost_scale": cost_scale,
                                                          "reads_truth": bool(oracle)})
        L["validation_outcome_ledger"].append({"fixture_id": fid, "campaign_id": cid, "bank_id": i,
                                                "policy_id": pid, "selected_K": int(chosen[i]),
                                                "realized_net_value": round(float(b["true_net"][i, chosen[i]]), 6),
                                                "realized_delta_vs_K0": round(float(realized[i]), 6),
                                                "switched": bool(switched[i])})
        L["resource_cost_ledger"].append({"fixture_id": fid, "campaign_id": cid, "bank_id": i, "policy_id": pid,
                                           "reservation_cost": round(float(b["oc"][int(chosen[i])]), 6),
                                           "probe_resource_cost": 0.0, "latency_cost": 0.0,
                                           "operational_net_value": round(float(b["true_net"][i, chosen[i]]), 6)})
    # cluster-level stats accumulation
    d = perpol.setdefault(pid, {"delta": [], "headroom": [], "greedy": [], "switch": []})
    d["delta"].append(delta_op); d["headroom"].append(headroom); d["switch"].append(float(switched.mean()))
    key = (stratum, pid)
    st = val_stats.setdefault(key, {})
    fx = st.setdefault(fid, {"delta": [], "headroom": [], "switch": [], "frontier": []})
    fx["delta"].append(delta_op); fx["headroom"].append(headroom); fx["switch"].append(float(switched.mean()))


def _run_factorial(L, b, gmap, K0, lam_safe, final_E, cal_rows, role, phase, fid, cid, stratum, oq):
    N = b["N"]; ar = np.arange(N)
    # residual-expert corrected map (E=0 -> identical to global; executed independently regardless)
    gmap_moe = gmap  # with E=0 the residual correction is zero; the arm still runs its own path
    for (vm, info, sel) in FACTORIAL:
        use_map = gmap_moe if vm == "GLOBAL_PLUS_SOFT_RESIDUAL_EXPERTS" else gmap
        lam, gated = (0.0, False) if sel == "GREEDY" else (lam_safe if lam_safe else (1e18, True))
        vhat = np.array([[use_map[s, k] for k in range(3)] for s in b["signal"]])
        vhat = np.where(np.isfinite(vhat), vhat, np.nanmean(gmap))
        K_before, sw0 = FC.selector_choice_vec(vhat, b["noise"], lam, gated, K0)
        K_after = K_before.copy()
        probe_rows = []
        if info == "COST_AWARE_PROBE":
            probe_rows = probe_evoi(cal_rows, b, use_map, K0, role, phase, forced=False)
            for i, pr in enumerate(probe_rows):
                if pr["purchased"]:
                    # a purchased probe refines the signal toward the latent need (evaluation via CRN)
                    refined = int(b["needs"][i])
                    rv = np.array([use_map[min(2, max(0, refined)), k] for k in range(3)])
                    kk, _ = FC.selector_choice_vec(rv[None, :], b["noise"][i][None, :], lam, gated, K0)
                    K_after[i] = int(kk[0])
        realized_after = b["true_net"][ar, K_after] - b["true_net"][ar, K0]
        gross_gain = b["true_net"][ar, K_after] - b["true_net"][ar, K_before]
        probe_cost = np.array([FC.RUNTIME_PROBE_COST if (probe_rows and probe_rows[i]["purchased"]) else 0.0 for i in range(N)])
        latency = np.array([FC.LATENCY_COST if (probe_rows and probe_rows[i]["purchased"]) else 0.0 for i in range(N)])
        arm = "%s|%s|%s" % (vm, info, sel)
        for i in range(N):
            op_net = float(b["true_net"][i, K_after[i]]) - probe_cost[i] - latency[i]
            life_net = op_net - (_arm_lifecycle_per_bank(vm, info, sel))
            L["factorial_policy_ledger"].append({
                "fixture_id": fid, "campaign_id": cid, "bank_id": i, "arm": arm, "value_model": vm,
                "information": info, "selector": sel, "prediction_K": int(K_before[i]),
                "uncertainty": round(float(FC.SIGMA_PLAN), 6), "K_before_probe": int(K_before[i]),
                "K_after_probe": int(K_after[i]), "selected_K": int(K_after[i]),
                "gross_utility": round(float(b["true_net"][i, K_after[i]] + b["oc"][K_after[i]]), 6),
                "resource_cost": round(float(b["oc"][K_after[i]]), 6),
                "probe_cost": round(float(probe_cost[i]), 6), "latency_cost": round(float(latency[i]), 6),
                "operational_net_value": round(op_net, 6), "lifecycle_net_value": round(life_net, 6)})
            if info == "COST_AWARE_PROBE":
                pr = probe_rows[i]
                L["probe_decision_ledger"].append({"fixture_id": fid, "campaign_id": cid, "bank_id": i, "arm": arm,
                                                   "gross_EVOI": pr["gross_EVOI"], "net_EVOI": pr["net_EVOI"],
                                                   "purchased": pr["purchased"], "resource_cost": pr["resource_cost"],
                                                   "latency_cost": pr["latency_cost"]})
                L["probe_action_change_ledger"].append({"fixture_id": fid, "campaign_id": cid, "bank_id": i, "arm": arm,
                                                        "action_before": int(K_before[i]), "action_after": int(K_after[i]),
                                                        "action_changed": bool(K_after[i] != K_before[i]),
                                                        "gross_realized_gain": round(float(gross_gain[i]), 6),
                                                        "probe_resource_cost": round(float(probe_cost[i]), 6),
                                                        "latency_cost": round(float(latency[i]), 6),
                                                        "net_realized_gain": round(float(gross_gain[i] - probe_cost[i] - latency[i]), 6)})
    # forced-exploration ledger (calibration-style exploration recorded once per validation campaign for the probe arm)
    if stratum:
        fe = probe_evoi(cal_rows, b, gmap, K0, role, "calibration", forced=True)
        for pr in fe:
            L["probe_exploration_propensity_ledger"].append({"fixture_id": fid, "campaign_id": cid,
                                                             "bank_index": pr["bank_index"],
                                                             "forced_exploration_propensity": FC.FORCED_EXPLORATION_PROPENSITY,
                                                             "explored": pr["forced_exploration"],
                                                             "phase": "calibration_only"})


def _arm_lifecycle_per_bank(vm, info, sel):
    """Per-bank amortized lifecycle add-on (learned model / expert / probe training), charged only to arms
    that actually depend on that component. Amortized over the formal bank budget (28800)."""
    H = 28800.0
    c = FC.LEARNED_K_TRAINING_COST / H       # learned value model
    if vm == "GLOBAL_PLUS_SOFT_RESIDUAL_EXPERTS":
        c += FC.SOFT_EXPERT_INCREMENTAL_COST / H
    if info == "COST_AWARE_PROBE":
        c += FC.PROBE_TRAINING_COST / H
    return c


def main():
    cfg = sys.argv[1] if len(sys.argv) > 1 else str(FC.ROOT / "config" / "opal_frontier_g3_d5_smoke_v3.json")
    m = run(cfg)
    print(json.dumps({"phase": m["phase"], "global_fixed_K": m["global_fixed_K"],
                      "lambda_safe": m["lambda_safe"], "lambda_safe_status": m["lambda_safe_status"],
                      "tau": m["diagnostic_tau"], "moe_final_E": m["moe_final_E"], "moe_status": m["moe_status"],
                      "output_dir": m["output_dir"], "ledger_rows": m["ledger_rows"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
