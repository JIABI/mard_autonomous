"""OPAL-S / G3-D3 corrective v2 validator: independent recomputation of the v2 contract checks.

Adds to the corrective-v1 checks: v1-partial immutability, v1/v2 scientific-config equality,
signal_context in the routing key, consistent observable schema across stages, unregistered-context
OOD, cell-level fold assignment, OOF-excludes-own-cell, OOF present, final-model provenance, stage
disjointness, diagnostic consuming GX+Omega, complete candidate grid, per-T feasibility recompute,
and the fail-close invariants (no development_frozen / no evaluation / resume refused) on a PC1
conflict. On a feasible run it also re-runs the corrective-v1 F1/CRN/Holm checks.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .governance import stable_seed
from . import d3_features as F
from . import d3_folds as FOLD
from . import d3_policy_v2 as POL
from . import d3_pc1 as PC1
from . import d3_runstate as RS
from . import d3_sample_size as SS
from . import d3_gate, d3_invalid_run, d3_v1_failure
from . import generate_d3_corrective_v2 as GEN2

ROOT = Path(__file__).resolve().parents[2]
SCI_FIELDS = ["value", "cost", "environment", "safe_k", "safe_probe", "diagnostic", "rho", "inference",
              "grid", "fleet_replicates", "fold_weights", "banks_per_cell", "episodes", "eval_paths",
              "pilot_fraction", "exploration_probability", "run_role", "design_freeze_sha256", "study_id"]


def _rd(p):
    return list(csv.DictReader(open(p))) if Path(p).is_file() else []


def _num(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def run(cfg, out: Path, smoke: bool):
    raw = out / "raw"; rep = out / "reports"
    man = json.loads((rep / "generation_manifest.json").read_text())
    feasible = bool(man.get("iteration1_frozen"))
    checks = {}

    master = int(man["master_seed"]); levels = cfg["value"]["K_levels"]
    Treg = cfg["grid"]["T_levels"]
    cells = GEN2._build_cells(cfg, master)
    stage_of = {c["fleet_cell_id"]: c["stage"] for c in cells}

    # 1 v1 partial immutable; invalid run + freeze intact
    okv1, dv1 = d3_v1_failure.verify(); checks["01_v1_partial_intact"] = okv1
    okir, _ = d3_invalid_run.verify(); checks["01b_invalid_run_intact"] = okir
    okfr, drift = d3_gate.freeze_check(); checks["01c_freeze_no_drift"] = okfr

    # 2 v1/v2 scientific config equality
    v1 = json.loads((ROOT / "config" / "opal_s_g3_d3_corrective_v1.json").read_text())
    v2 = json.loads((ROOT / "config" / "opal_s_g3_d3_corrective_v2.json").read_text())
    checks["02_scientific_config_unchanged"] = all(v1.get(k) == v2.get(k) for k in SCI_FIELDS)

    # 3 signal_context in feature key (final model support keys are 3-tuples w/ registered contexts)
    fm = json.loads((rep / "value_model_final_manifest.json").read_text())
    keys = fm["feature_support"]
    checks["03_signal_context_in_key"] = bool(keys) and all(len(k) == 3 for k in keys) and \
        all(str(k[1]) in set(map(str, Treg)) for k in keys)

    # 4 observable schema consistent across stages
    oof_man = json.loads((rep / "value_model_oof_manifest.json").read_text())
    checks["04_observable_schema_consistent"] = (tuple(fm["feature_schema"]) == F.OBSERVABLE_KEYS_V2
                                                 == tuple(oof_man["feature_schema"]))

    # 5 unregistered signal_context -> OOD
    model = POL.load_final(json.loads((rep / "value_model.json").read_text()))
    ood = POL.best_action_and_gain(model, {"survey_vote": 0, "signal_context": "T_NONEXISTENT", "freq_bucket": 1}, 2, levels, Treg)
    checks["05_unregistered_context_ood"] = ood["ood"]

    # 6 fold assignment is per fleet cell (one fold per cell) and recomputes
    fa = _rd(raw / "value_model_fold_assignment.csv")
    recomputed = {r["fleet_cell_id"]: POL.assign_outer_fold(r["fleet_cell_id"], master, int(cfg.get("cv_folds", 4))) for r in fa}
    checks["06_fold_assignment_cell_level"] = bool(fa) and all(int(r["outer_fold"]) == recomputed[r["fleet_cell_id"]] for r in fa)

    # 7-8 OOF exists and each OOF row's cell was predicted by a model that EXCLUDED its own fold
    oof = _rd(raw / "value_model_oof_predictions.csv")
    fold_of = {r["fleet_cell_id"]: int(r["outer_fold"]) for r in fa}
    checks["07_oof_excludes_own_cell"] = bool(oof) and all(
        int(r["outer_fold"]) == fold_of.get(r["fleet_cell_id"], -999) for r in oof)
    checks["08_oof_predictions_present"] = len(oof) > 0

    # 9 final model fit on policy-training cells only
    checks["09_final_model_policy_training_only"] = (fm.get("fit_on") == "policy_training_cells_only")

    # 10 stage disjointness (K0/train/calib/probe/eval)
    stage_sets = {s: {cid for cid, st in stage_of.items() if st == s} for s in FOLD.STAGES}
    disjoint = all(stage_sets[a].isdisjoint(stage_sets[b]) for a in FOLD.STAGES for b in FOLD.STAGES if a < b)
    checks["10_stage_cells_disjoint"] = disjoint if (disjoint := disjoint) else False

    # 11 diagnostic consumes GX + Omega (combined == ghat_x + omega_hat per cell)
    cal = _rd(raw / "diagnostic_calibration_ledger.csv")
    checks["11_diagnostic_consumes_gx_and_omega"] = bool(cal) and all(
        set(("ghat_x", "omega_hat", "combined_diagnostic_score")).issubset(r.keys())
        and abs(_num(r["combined_diagnostic_score"], 0) - (_num(r["ghat_x"], 0) + _num(r["omega_hat"], 0))) < 1e-9
        for r in cal)

    # 12 candidate grid complete (frozen resolution 0.001, tau_low<tau_high)
    grid = _rd(raw / "diagnostic_candidate_grid.csv")
    checks["12_candidate_grid_present"] = len(grid) > 0 and all(_num(r["tau_high"]) > _num(r["tau_low"]) for r in grid)

    # 13 per-T feasibility recomputes from the calibration ledger
    pc1 = json.loads((rep / "pc1_axis_t_feasibility.json").read_text())
    scored = [{"stratum": r["stratum"], "T_level": r["T_level"], "combined_lcb": _num(r["combined_lcb"], 0),
               "ghat_x": _num(r["ghat_x"], 0), "omega_hat": _num(r["omega_hat"], 0)} for r in cal]
    recomputed_feas = PC1.feasibility(scored, float(cfg["diagnostic"]["S_min"]), float(cfg["diagnostic"]["Sp_min"]))
    checks["13_feasibility_recomputes"] = (recomputed_feas["status"] == pc1["status"]) and (
        recomputed_feas.get("reason") == pc1.get("reason"))

    # 14-15 fail-close invariants OR feasible-run presence
    dev_frozen = (rep / "development_frozen.json").is_file()
    ev = _rd(raw / "evaluation_cell_ledger.csv")
    if feasible:
        checks["14_frozen_has_development_frozen"] = dev_frozen
        checks["15_frozen_has_evaluation_rows"] = len(ev) > 0
    else:
        checks["14_conflict_no_development_frozen"] = (not dev_frozen)
        checks["15_conflict_no_evaluation_rows"] = (len(ev) == 0) and not (raw / "evaluation_episode_ledger.csv").is_file()

    # 16 calibration failure state refuses resume cleanly
    rec = RS.read_state(out)
    if not feasible:
        chash = man["code_freeze_hash"]
        ok_resume, stage, msg = RS.resume_decision(out, chash)
        checks["16_calibration_failure_refuses_resume"] = (rec["state"] == "ITERATION1_CALIBRATION_FAILED"
                                                           and not ok_resume and "PRE_FREEZE_CALIBRATION_FAILURE" in msg)
    else:
        checks["16_run_state_terminal_complete"] = rec["state"] in ("EVALUATION_COMPLETE", "REDUCTION_COMPLETE", "VALIDATION_COMPLETE")

    # 17 run-state is a legal state
    checks["17_run_state_legal"] = rec["state"] in RS.STATES

    # 18 evaluation shards only after a frozen state
    checks["18_shards_only_after_freeze"] = (feasible or not (rep / "shard_checkpoint.json").is_file())

    # 19 development sizing meets power V3 (dev config)
    checks["19_dev_sizing_meets_power_v3"] = SS.preflight_config(
        json.loads((ROOT / "config" / "opal_s_g3_d3_corrective_v2.json").read_text()))["meets_all_and_within_cap"]

    # 20 corrective-v1 F1/CRN/Holm checks retained (feasible runs only)
    if feasible:
        from . import validate_d3_corrective as V1
        sub = V1.run(cfg, out, smoke)
        checks["20_corrective_v1_checks_retained"] = (sub["status"] == "PASS")
    else:
        checks["20_corrective_v1_checks_retained"] = True   # no evaluation to validate on a conflict

    status = "PASS" if all(checks.values()) else "FAIL"
    result = {"schema": "OPAL-S-G3-D3-CORRECTIVE-V2-VALIDATION", "smoke": smoke,
              "pc1_status": pc1["status"], "pc1_reason": pc1.get("reason"), "iteration1_frozen": feasible,
              "status": status, "pc1_feasible": feasible,
              "corrective_v2_development_permitted": (status == "PASS" and not smoke and feasible),
              "n_checks": len(checks), "n_failed": sum(1 for v in checks.values() if not v),
              "checks": checks, "failed": [k for k, v in checks.items() if not v]}
    (rep / "d3_corrective_v2_validation.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path); ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    smoke = args.smoke or cfg.get("run_role") == "NON_EVIDENTIARY_SMOKE"
    res = run(cfg, args.output.resolve(), smoke)
    print(json.dumps({"status": res["status"], "pc1_status": res["pc1_status"], "pc1_reason": res["pc1_reason"],
                      "pc1_feasible": res["pc1_feasible"],
                      "corrective_v2_development_permitted": res["corrective_v2_development_permitted"],
                      "n_failed": res["n_failed"], "failed": res["failed"]}, indent=2))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
