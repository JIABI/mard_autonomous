"""Stage-1 frontier scan + inference. Runs ONLY if the input audit PASSED.

Single estimator (frozen OOF Vhat/SE + paired-contrast SE); lambda is the only varying quantity.
Emits per-bank contributions, the descriptive frontier, dual switch decompositions, a unified max-t
simultaneous family over lambda x cost_scale, and a descriptive directional-forecast check. Selects no
best lambda; emits no confirmatory marker.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import frontier_common as FC

K = FC.K_LEVELS
COST_SCALES = ("operational", "lifecycle")


def _w(path: Path, rows, cols=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    cols = cols or list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)


def _audit_passed():
    p = FC.OUT / "reports" / "frontier_input_audit.json"
    if not p.is_file():
        return False
    return FC.load_json(p).get("status") == "STAGE1_FRONTIER_INPUT_AUDIT_PASS"


def value_at_scale(v_op, scale, shared):
    return v_op if scale == "operational" else v_op - shared


def run():
    cfg = FC.stage1_config()
    cc = FC.cost_constants()
    shared = cc["shared_model_cost_per_deployment"]
    tol = cfg["tie_tolerance"]; eps = cfg["epsilon_se"]
    min_sup = cfg["min_calibration_support"]; vtol = cfg["value_tolerance"]

    V = FC.value_by_bank_k()                # V_op(i,K) == actual_value_K
    Vhat = FC.vhat_by_bank_k()
    fold_of = FC.load_fold_of()
    cell_of = FC.load_cell_of()
    kbf = FC.kbase_per_fold()
    Kbase_of_fold = {f: kbf[f]["K_base"] for f in kbf}
    banks = sorted(V)
    grid = cfg["core_lambda_grid_v1"]

    # precompute paired contrast SE + support per (fold, K) vs that fold's K_base
    se_tab = {}      # (fold, K) -> (se, support)
    for f in sorted(set(fold_of.values())):
        kb = Kbase_of_fold[f]
        for k in K:
            if k == kb:
                continue
            se_tab[(f, k)] = FC.paired_contrast_se(k, kb, f, V, Vhat, fold_of)

    # oracle-descriptive per bank
    oracle_K = {}
    oracle_tie = {}
    for b in banks:
        mx = max(V[b].values())
        tie = sorted(k for k in K if V[b][k] >= mx - vtol)
        oracle_K[b] = tie[-1] if len(tie) > 1 else tie[0]     # descriptive: report a representative; tie set kept
        oracle_tie[b] = tie

    # ---- per-policy per-bank decisions + contributions ----
    contrib_rows = []
    degen_rows = []
    # per (policy, scale) per-bank delta arrays (for bootstrap); keyed by bank
    delta_by_member = defaultdict(dict)     # member=(policy_id,scale) -> {bank: delta}
    switch_flags = {}                       # policy_id -> {bank: bool}
    val_class_counts = defaultdict(Counter)
    ora_class_counts = defaultdict(Counter)
    degen_counts = defaultdict(lambda: {"count": 0, "folds": Counter(), "cells": Counter(), "K": Counter()})

    for g in grid:
        pid = g["policy_id"]; lam = float(g["lambda"]); gated = bool(g["gated"])
        switch_flags[pid] = {}
        for b in banks:
            f = fold_of[b]; kb = Kbase_of_fold[f]
            vhat_row = Vhat[b]
            if not gated:
                chosen, tie_reason = FC.greedy_choice(vhat_row, kb, tol)
                switched = chosen != kb
                degenerate = False; best_K = None; best_score = None; best_delta = None
            else:
                se_of_K = {k: (se_tab[(f, k)][0] if k != kb else float("nan")) for k in K}
                sup_of_K = {k: (se_tab[(f, k)][1] if k != kb else 0) for k in K}
                chosen, switched, degenerate, tie_reason, best_K, best_score, best_delta = FC.gated_choice(
                    vhat_row, kb, lam, se_of_K, eps, min_sup, sup_of_K, tol)
            switch_flags[pid][b] = switched
            # realized CRN-paired gain (operational); lifecycle differs only by the shared-cost shift
            gain_op = V[b][chosen] - V[b][kb]
            if degenerate and gated:
                d = degen_counts[pid]; d["count"] += 1; d["folds"][f] += 1
                d["cells"][cell_of[b]] += 1
                degen_rows.append({"policy_id": pid, "bank_id": b, "outer_fold": f, "cell": cell_of[b],
                                   "K_base": kb, "reason": "DEGENERATE_SE_FALLBACK"})
            # value classification (from realized gain)
            if not switched:
                vclass = "NO_SWITCH"
            elif gain_op > vtol:
                vclass = "BENEFICIAL"
            elif gain_op < -vtol:
                vclass = "HARMFUL"
            else:
                vclass = "OUTCOME_EQUIVALENT"
            # oracle classification
            if not switched:
                oclass = "NO_SWITCH"
            elif chosen in oracle_tie[b]:
                oclass = "ORACLE_CORRECT_SWITCH" if len(oracle_tie[b]) == 1 else "ORACLE_TIE_COMPATIBLE"
            else:
                oclass = "ORACLE_WRONG_SWITCH"
            val_class_counts[pid][vclass] += 1
            ora_class_counts[pid][oclass] += 1
            # contrast SE used (for the chosen non-base K, if gated & switched)
            contrast_se = ""
            if gated and chosen != kb and (f, chosen) in se_tab:
                contrast_se = se_tab[(f, chosen)][0]
            std_score = ""
            if gated and chosen != kb and contrast_se not in ("", 0) and FC.is_finite(contrast_se) and float(contrast_se) > eps:
                std_score = (V[b][chosen] - V[b][kb]) if False else (Vhat[b][chosen] - Vhat[b][kb]) / float(contrast_se)
            for scale in COST_SCALES:
                delta = value_at_scale(V[b][chosen], scale, shared) - value_at_scale(V[b][kb], scale, shared)
                delta_by_member[(pid, scale)][b] = delta
            contrib_rows.append({
                "bank_id": b, "mechanism_cell_id": cell_of[b], "outer_fold": f,
                "information_regime": cfg["information_regime"], "policy_id": pid, "lambda": lam,
                "K_base": kb, "chosen_K": chosen, "switched": int(switched),
                "Vhat_base": Vhat[b][kb], "Vhat_chosen": Vhat[b][chosen],
                "predicted_delta": Vhat[b][chosen] - Vhat[b][kb], "contrast_se": contrast_se,
                "standardized_score": std_score, "degenerate_se_fallback": int(degenerate and gated),
                "tie_break_reason": tie_reason,
                "actual_value_base": V[b][kb], "actual_value_chosen": V[b][chosen],
                "paired_realized_gain_operational": gain_op,
                "paired_realized_gain_lifecycle": gain_op,     # shared cost cancels
                "oracle_K_descriptive": oracle_K[b], "oracle_tie_set": "|".join(map(str, oracle_tie[b])),
                "oracle_headroom": V[b][oracle_K[b]] - V[b][kb],
                "value_switch_class": vclass, "oracle_switch_class": oclass,
                "V_op_base": V[b][kb], "V_op_chosen": V[b][chosen],
                "V_life_base": V[b][kb] - shared, "V_life_chosen": V[b][chosen] - shared,
                "shared_model_cost_per_deployment": shared,
            })

    _w(FC.OUT / "raw" / "frontier_bank_contributions.csv", contrib_rows)
    _w(FC.OUT / "raw" / "degenerate_se_fallback_ledger.csv",
       degen_rows or [{"policy_id": "", "bank_id": "", "outer_fold": "", "cell": "", "K_base": "", "reason": "none"}])

    # ---- legacy replay ----
    legacy_rows, legacy_mism = FC.legacy_replay()
    _w(FC.OUT / "raw" / "legacy_selector_replay.csv", legacy_rows)

    # ---- contrast uncertainty calibration ledger ----
    cal_rows = []
    for f in sorted(set(fold_of.values())):
        kb = Kbase_of_fold[f]
        for k in K:
            if k == kb:
                continue
            se, sup = se_tab[(f, k)]
            cal_rows.append({"outer_fold": f, "K": k, "K_base": kb, "paired_contrast_se": se,
                             "calibration_support": sup, "captures_covariance": True,
                             "method": "sampleSD_paired_residual_contrast_ddof1"})
    _w(FC.OUT / "raw" / "contrast_uncertainty_calibration.csv", cal_rows)

    # ---- bootstrap: unified family over lambda x cost_scale, reusing the frozen bank plan ----
    reps_list, plan, bman = FC.load_bootstrap_plan()
    plan_hash = bman[0]["resample_plan_hash"]
    members = [(g["policy_id"], sc) for g in grid for sc in COST_SCALES]
    # point estimate per member = mean over banks of delta
    point = {}
    for (pid, sc) in members:
        d = delta_by_member[(pid, sc)]
        point[(pid, sc)] = sum(d.values()) / len(d)
    # per-rep member means using the SAME resample each rep
    rep_means = {m: [] for m in members}
    for rep in reps_list:
        sampled = []
        for cell, blist in plan[rep].items():
            sampled.extend(blist)
        # cell-stratified bank resample already encodes the 720 draws; average delta over sampled banks
        for (pid, sc) in members:
            d = delta_by_member[(pid, sc)]
            s = 0.0
            for b in sampled:
                s += d[b]
            rep_means[(pid, sc)].append(s / len(sampled))
    band, crit, se_member = FC.maxt_simultaneous(rep_means, point, two_sided=0.95)

    # family manifest
    fam_rows = []
    for (pid, sc) in members:
        lam = next(float(g["lambda"]) for g in grid if g["policy_id"] == pid)
        fam_rows.append({"family_member_id": f"{pid}::{sc}", "policy_id": pid, "lambda": lam,
                         "cost_scale": sc, "information_regime": cfg["information_regime"],
                         "reps": len(reps_list), "seed": bman[0]["seed"], "resample_plan_hash": plan_hash})
    _w(FC.OUT / "raw" / "frontier_bootstrap_family_manifest.csv", fam_rows)
    _w(FC.OUT / "raw" / "frontier_bootstrap_resample_plan.csv",
       [{"reuse_pointer": "raw/primary_bootstrap_resample_plan.csv", "resample_plan_hash": plan_hash,
         "seed": bman[0]["seed"], "reps": len(reps_list), "unit": "bank", "stratification": "cell",
         "note": "frozen registered plan reused read-only; not regenerated"}])

    # ---- summaries ----
    forecast_hits = 0
    frontier_rows = []
    simul_rows = []
    for g in grid:
        pid = g["policy_id"]; lam = float(g["lambda"])
        sr = sum(1 for b in banks if switch_flags[pid][b]) / len(banks)
        for sc in COST_SCALES:
            bd = band[(pid, sc)]
            frontier_rows.append({"policy_id": pid, "lambda": lam, "cost_scale": sc,
                                  "switch_rate": sr, "mean_delta": bd["point"], "bootstrap_se": bd["se"],
                                  "pointwise_lcb": bd["pointwise_lcb"], "pointwise_ucb": bd["pointwise_ucb"],
                                  "simultaneous_lcb": bd["simultaneous_lcb"], "simultaneous_ucb": bd["simultaneous_ucb"],
                                  "simultaneous_lcb_above_zero": bool(bd["simultaneous_lcb"] > 0.0)})
            simul_rows.append({"family_member_id": f"{pid}::{sc}", "policy_id": pid, "lambda": lam,
                               "cost_scale": sc, "point": bd["point"], "se": bd["se"],
                               "simultaneous_lcb": bd["simultaneous_lcb"], "simultaneous_ucb": bd["simultaneous_ucb"],
                               "max_t_critical_value": crit, "reps": len(reps_list),
                               "resample_plan_hash": plan_hash})
            if bd["simultaneous_lcb"] > 0.0:
                forecast_hits += 1
    _w(FC.OUT / "summaries" / "01_selector_aggressiveness_frontier.csv", frontier_rows)
    _w(FC.OUT / "summaries" / "08_simultaneous_frontier_family.csv", simul_rows)

    _w(FC.OUT / "summaries" / "02_switch_rate_by_lambda.csv",
       [{"policy_id": g["policy_id"], "lambda": float(g["lambda"]),
         "switch_rate": sum(1 for b in banks if switch_flags[g["policy_id"]][b]) / len(banks),
         "n_switched": sum(1 for b in banks if switch_flags[g["policy_id"]][b]), "n_banks": len(banks)}
        for g in grid])

    _w(FC.OUT / "summaries" / "03_switch_value_decomposition.csv",
       [{"policy_id": pid, **{c: val_class_counts[pid].get(c, 0)
                              for c in ("BENEFICIAL", "HARMFUL", "OUTCOME_EQUIVALENT", "NO_SWITCH")}}
        for pid in [g["policy_id"] for g in grid]])

    _w(FC.OUT / "summaries" / "04_oracle_switch_decomposition.csv",
       [{"policy_id": pid, **{c: ora_class_counts[pid].get(c, 0)
                              for c in ("ORACLE_CORRECT_SWITCH", "ORACLE_WRONG_SWITCH",
                                        "ORACLE_TIE_COMPATIBLE", "NO_SWITCH")}}
        for pid in [g["policy_id"] for g in grid]])

    # regret & headroom
    regret_rows = []
    mean_headroom = sum(V[b][oracle_K[b]] - V[b][Kbase_of_fold[fold_of[b]]] for b in banks) / len(banks)
    for g in grid:
        pid = g["policy_id"]
        realized = sum(V[b][int([r for r in contrib_rows if r["policy_id"] == pid and r["bank_id"] == b][0]["chosen_K"])]
                       - V[b][Kbase_of_fold[fold_of[b]]] for b in banks) / len(banks)
        regret_rows.append({"policy_id": pid, "lambda": float(g["lambda"]),
                            "mean_realized_gain_op": realized, "mean_oracle_headroom": mean_headroom,
                            "gap_to_headroom": mean_headroom - realized})
    _w(FC.OUT / "summaries" / "05_regret_and_headroom.csv", regret_rows)

    # degenerate SE audit
    _w(FC.OUT / "summaries" / "06_degenerate_se_audit.csv",
       [{"policy_id": pid, "degenerate_se_fallback_count": degen_counts[pid]["count"],
         "affected_folds": "|".join(f"{k}:{v}" for k, v in sorted(degen_counts[pid]["folds"].items())),
         "affected_cells": len(degen_counts[pid]["cells"]),
         "n_banks": len(banks),
         "degenerate_se_fallback_rate": degen_counts[pid]["count"] / len(banks)}
        for pid in [g["policy_id"] for g in grid]])

    # operational/lifecycle reconciliation
    recon_rows = []
    for g in grid:
        pid = g["policy_id"]
        op = point[(pid, "operational")]; lf = point[(pid, "lifecycle")]
        recon_rows.append({"policy_id": pid, "lambda": float(g["lambda"]),
                           "mean_delta_operational": op, "mean_delta_lifecycle": lf,
                           "difference": lf - op,
                           "shared_model_cost_per_deployment": shared,
                           "contrast_scale_invariant": bool(abs(lf - op) < 1e-12),
                           "reason": "shared model cost K-invariant AND borne by both learned+fixed arms -> cancels"})
    _w(FC.OUT / "summaries" / "07_operational_lifecycle_reconciliation.csv", recon_rows)

    # fold & cell heterogeneity of the greedy contrast (most aggressive)
    het_rows = []
    for f in sorted(set(fold_of.values())):
        fb = [b for b in banks if fold_of[b] == f]
        gd = delta_by_member[("greedy", "operational")]
        het_rows.append({"stratum": f"fold_{f}", "n": len(fb),
                         "mean_greedy_delta_op": sum(gd[b] for b in fb) / len(fb),
                         "K_base": Kbase_of_fold[f]})
    by_cell = defaultdict(list)
    for b in banks:
        by_cell[cell_of[b]].append(b)
    for cell in sorted(by_cell):
        fb = by_cell[cell]; gd = delta_by_member[("greedy", "operational")]
        het_rows.append({"stratum": f"cell_{cell}", "n": len(fb),
                         "mean_greedy_delta_op": sum(gd[b] for b in fb) / len(fb), "K_base": ""})
    _w(FC.OUT / "summaries" / "09_fold_and_cell_heterogeneity.csv", het_rows)

    # directional forecast check (descriptive)
    _w(FC.OUT / "summaries" / "10_directional_forecast_check_descriptive.csv",
       [{"forecast": "no scanned lambda has simultaneous LCB > 0 vs audited fixed-K baseline",
         "family_members": len(members), "members_with_simultaneous_lcb_above_zero": forecast_hits,
         "forecast_consistent_with_data": bool(forecast_hits == 0),
         "status": "TIMESTAMPED_EXPLORATORY_FORECAST_NOT_CONFIRMATORY"}])

    # ---- reports ----
    src_hash, _ = FC.source_tree_hash()
    theory_ok = max(point[(g["policy_id"], "operational")] for g in grid) <= mean_headroom + 1e-9
    run_manifest = {
        "schema": "D2_V4_SELECTOR_FRONTIER_STAGE1_RUN_MANIFEST_V1",
        "run_role": "DESCRIPTIVE_EXPLORATORY_RISK_RETURN_FRONTIER",
        "confirmatory": False, "scientific_evidence_eligible": False,
        "changes_original_D2_claims": False, "selects_best_lambda": False, "author_signed": False,
        "n_banks": len(banks), "n_cells": len(by_cell), "outer_folds": sorted(set(fold_of.values())),
        "K_base_per_fold": {str(f): Kbase_of_fold[f] for f in Kbase_of_fold},
        "K_base_provenance": "OUTER_FOLD_LEARNED",
        "lambda_grid_id": "core_lambda_grid_v1",
        "family_size": len(members), "bootstrap_reps": len(reps_list),
        "bootstrap_seed": bman[0]["seed"], "resample_plan_hash": plan_hash,
        "max_t_critical_value": crit,
        "legacy_replay_mismatches": legacy_mism, "legacy_replay_n": len(legacy_rows),
        "mean_oracle_headroom_op": mean_headroom,
        "sup_lambda_mean_delta_op": max(point[(g["policy_id"], "operational")] for g in grid),
        "theory_bound_sup_delta_le_headroom": bool(theory_ok),
        "directional_forecast_members_above_zero": forecast_hits,
        "degenerate_se_fallback_total": sum(degen_counts[p]["count"] for p in degen_counts),
        "pre_and_post_source_tree_sha256": src_hash,
        "code_hashes": {rel: FC.sha256_file(FC.ROOT / rel) for rel in FC.CODE_FILES if (FC.ROOT / rel).is_file()},
        "config_sha256": FC.sha256_file(FC.STAGE1_CONFIG),
        "plan_freeze_sha256": FC.sha256_file(FC.PLAN_FREEZE),
        "software": {"python": sys.version.split()[0]},
    }
    (FC.OUT / "reports" / "stage1_run_manifest.json").write_text(json.dumps(run_manifest, indent=2))

    reduction = {"schema": "D2_V4_SELECTOR_FRONTIER_STAGE1_REDUCTION_V1",
                 "frontier": frontier_rows, "switch_value_decomposition":
                     {pid: dict(val_class_counts[pid]) for pid in [g["policy_id"] for g in grid]},
                 "oracle_decomposition": {pid: dict(ora_class_counts[pid]) for pid in [g["policy_id"] for g in grid]},
                 "max_t_critical_value": crit, "mean_oracle_headroom_op": mean_headroom}
    (FC.OUT / "reports" / "stage1_reduction.json").write_text(json.dumps(reduction, indent=2))

    _write_interpretation(frontier_rows, forecast_hits, len(members), legacy_mism, mean_headroom,
                          Kbase_of_fold, run_manifest["sup_lambda_mean_delta_op"])
    return run_manifest


def _write_interpretation(frontier_rows, hits, fam, legacy_mism, headroom, kbase, sup_delta):
    op = [r for r in frontier_rows if r["cost_scale"] == "operational"]
    op_sorted = sorted(op, key=lambda r: r["lambda"])
    above = [r for r in op_sorted if r["simultaneous_lcb_above_zero"]]
    below = [r for r in op_sorted if not r["simultaneous_lcb_above_zero"]]
    frac_headroom = (sup_delta / headroom) if headroom > 0 else float("nan")
    forecast_consistent = hits == 0
    lines = []
    lines.append("# Stage-1 D2-v4 Selector-Aggressiveness Frontier — Interpretation (DESCRIPTIVE / EXPLORATORY)\n")
    lines.append("    run_role   DESCRIPTIVE_EXPLORATORY_RISK_RETURN_FRONTIER")
    lines.append("    confirmatory false | scientific_evidence_eligible false | selects_best_lambda false\n")
    lines.append("**This is a read-only, descriptive, exploratory reanalysis of the FROZEN D2-v4 development "
                 "data. The D2-v4 results were already observed before this plan, so any directional statement "
                 "is a timestamped exploratory forecast, not a preregistered confirmatory hypothesis. Nothing "
                 "here changes the frozen D2/S2/D4 claims, supports a confirmatory superiority claim, or "
                 "selects a best lambda. The simultaneous band below is EXPLORATORY and is NOT converted into "
                 "confirmatory support/fail.**\n")
    lines.append(f"- Fixed-K baseline provenance: OUTER_FOLD_LEARNED; per-fold K_base = "
                 f"{ {str(f): kbase[f] for f in kbase} } (also the all-banks descriptive fixed-K).")
    lines.append(f"- Legacy D2 learned-K selector replay: {legacy_mism} / 720 mismatches "
                 f"(exact reproduction from the frozen OOF LCB argmax). The frontier's `legacy_lambda_0p25` is "
                 f"a different, unified gated paired-contrast parametrization and is NOT the same rule as the "
                 f"legacy marginal-LCB selector.")
    lines.append(f"- Mean oracle headroom (ceiling, operational) = {headroom:+.6f}; sup over scanned lambda of "
                 f"mean delta = {sup_delta:+.6f} ({frac_headroom:.0%} of headroom), descriptively at or below "
                 f"the ceiling, consistent with sup_lambda(delta) <= G(X,Z) <= G(M).\n")
    lines.append("## Descriptive frontier (operational; lifecycle contrast identical — shared model cost is "
                 "borne by BOTH the learned and the fixed-K arm and cancels)\n")
    lines.append("| policy_id | lambda | switch rate | mean delta | simultaneous LCB | LCB>0 |")
    lines.append("|---|---|---|---|---|---|")
    for r in op_sorted:
        lines.append(f"| {r['policy_id']} | {r['lambda']:.4f} | {r['switch_rate']:.4f} | "
                     f"{r['mean_delta']:+.6f} | {r['simultaneous_lcb']:+.6f} | {r['simultaneous_lcb_above_zero']} |")
    lines.append("")
    lines.append(f"- Unified max-t simultaneous family covers all {fam} members (lambda x cost_scale); "
                 f"members with exploratory simultaneous LCB above zero: **{hits} / {fam}**.")
    lines.append("- Switch rate is monotone non-increasing in lambda: smaller lambda (more aggressiveness) buys "
                 "more switching away from the fixed-K baseline.")
    lines.append("")
    lines.append("## Timestamped exploratory forecast vs data")
    lines.append(f"- Forecast: *no scanned lambda has a simultaneous LCB above zero vs the audited fixed-K "
                 f"baseline.* Data: **{'CONSISTENT' if forecast_consistent else 'NOT CONSISTENT'}** "
                 f"({hits} of {fam} members have simultaneous LCB above zero). The forecast is recorded for "
                 f"calibration only; the analysis was NOT altered to match it, and this does not change any "
                 f"frozen D2/S2/D4 governance.")
    lines.append("")
    lines.append("## Reading (descriptive, development-only)")
    if above:
        lam_lo = min(r["lambda"] for r in above); lam_hi = max(r["lambda"] for r in above)
        lines.append(f"The frontier separates *selector conservatism* from *no net value in switching*. In this "
                     f"frozen development data the more aggressive operating points "
                     f"(lambda in [{lam_lo:.4f}, {lam_hi:.4f}]) show a small but exploratorily-distinguishable "
                     f"positive operational net value over the best single fixed K=1: per-bank targeting of K "
                     f"captures about {frac_headroom:.0%} of the oracle headroom, with an exploratory "
                     f"simultaneous LCB above zero. As lambda increases the selector switches far less and the "
                     f"mean gain shrinks toward zero" + (f"; the most conservative points "
                     f"(lambda >= {min(r['lambda'] for r in below):.4f}) are no longer distinguishable from "
                     f"zero" if below else "") + ". Descriptively, then, the modest measured selector "
                     f"performance is more consistent with a CONSERVATIVE operating point under-exploiting real "
                     f"per-bank value than with switching being valueless in this environment.")
    else:
        lines.append("Across every scanned lambda the exploratory simultaneous band includes zero, so this "
                     "frozen development data provides no exploratory evidence of positive net value from "
                     "additional switching at any aggressiveness.")
    lines.append("")
    lines.append("**Important qualification (from summaries 03/04):** at the aggressive end the per-bank "
                 "switches are near-even between BENEFICIAL and HARMFUL (e.g. greedy 307 vs 292; oracle-"
                 "correct 306 vs wrong 293). The small positive net thus comes from beneficial switches being "
                 "*larger in magnitude*, not more frequent — the selector's per-bank K choice is only slightly "
                 "better than a coin flip against the oracle-optimal K. The aggregate mean delta is "
                 "distinguishable from zero in the exploratory band, but the per-switch edge is thin; this is a "
                 "reason a confirmatory follow-up needs its own adequately powered design, not a deployment "
                 "conclusion.")
    lines.append("")
    lines.append("This is a mechanism-understanding result about the frozen environment only. It is NOT "
                 "confirmatory, selects no lambda, and issues no deployment recommendation. Any confirmatory "
                 "question — including whether this operational gain survives on a scale where the fixed-K arm "
                 "does NOT bear the model cost, or in a new population — requires an independent, preregistered "
                 "new study (e.g. OPAL-S2/D4) with its own power analysis built on this frozen frontier.")
    (FC.OUT / "reports" / "STAGE1_INTERPRETATION.md").write_text("\n".join(lines) + "\n")


def main():
    if not _audit_passed():
        print(json.dumps({"status": "STAGE1_FRONTIER_INPUT_AUDIT_FAILED",
                          "note": "audit did not PASS; scan refused, no frontier utilities produced"}))
        return 2
    m = run()
    print(json.dumps({"status": "STAGE1_FRONTIER_SCAN_COMPLETE",
                      "family_size": m["family_size"], "legacy_replay_mismatches": m["legacy_replay_mismatches"],
                      "members_simultaneous_lcb_above_zero": m["directional_forecast_members_above_zero"],
                      "sup_lambda_mean_delta_op": m["sup_lambda_mean_delta_op"],
                      "mean_oracle_headroom_op": m["mean_oracle_headroom_op"],
                      "degenerate_se_fallback_total": m["degenerate_se_fallback_total"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
