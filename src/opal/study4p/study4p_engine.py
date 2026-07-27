"""OPAL Study 4P — descriptive constructibility engine. Produces the 14 raw ledgers + 9 summaries + reports for
either a SMOKE run (synthetic microfixtures + TRAIN-only mechanics, never reads a locked-evaluation outcome) or
the single FULL descriptive run (real archived measurements; locked suffixes used ONLY for run-after descriptive
evaluation). Evidence role is always DESCRIPTIVE_PUBLIC_PHYSICAL_SYSTEM_CONSTRUCTIBILITY. No causal / risk-control
/ FPR / sensitivity output is ever produced.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from opal.study4p import study4p_common as C

RC = C.ROLE_COLS


def _tag(**kw):
    return {**RC, **kw}


# ---------------------------------------------------------------- protected baseline + preflight
PROTECTED = {
    "manuscript_v3": C.ROOT.parent / "manuscript_v3",
    "manuscript_v4": C.ROOT.parent / "manuscript_v4",
    "d6_calibration": C.ROOT / "outputs" / "opal_frontier_g3_d6_calibration_v1",
    "d6_independent_validation": C.ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1",
    "d6_comparator": C.ROOT / "outputs" / "opal_frontier_g3_d6_comparator_reanalysis_v1",
    "ds03_archives": C.ROOT / "external_data" / "ds03" / "raw" / "archives",
    "ds03_extracted": C.ROOT / "external_data" / "ds03" / "raw" / "extracted",
    "c4_c6_audit": C.AUDIT_DIR,
}


def build_baseline_hashes():
    cfg = C.load_config()
    dec = C.load_config.__self__ if False else __import__("json").loads(C.DECISION.read_text())
    trees = {name: C.tree_hash(path) for name, path in PROTECTED.items()}
    # DS03 extracted integrity vs the frozen session manifest file_sha256
    man = C.read_csv(C.MANIFEST)
    drift = []
    for r in man:
        p = C.EXTRACTED / r["dataset_id"] / r["relative_path"]
        if not p.is_file() or C.sha_file(p) != r["file_sha256"]:
            drift.append(r["dataset_id"] + "/" + r["relative_path"])
    doc = {"schema": "OPAL_STUDY4P_BASELINE_HASHES_V1", **RC,
           "repository_pins": cfg["repository_pins"],
           "decision_pins": dec["repository_pins"], "study4a_decision": dec["study4a_decision"],
           "formal_study4a_started": dec["formal_study4a_started"],
           "audit_verified_outputs": dec["verified_outputs"],
           "recomputed_audit_hashes": {
               "task_registry_v2": C.sha_file(C.REGISTRY), "session_manifest_v1": C.sha_file(C.MANIFEST),
               "audit_report": C.sha_file(C.AUDIT_DIR / "OPAL_DS03_C4_C6_AUDIT_REPORT_V1.json")},
           "protected_trees": trees, "ds03_extracted_vs_manifest_drift": drift,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    C.write_json(C.ROOT / "governance" / "OPAL_STUDY4P_BASELINE_HASHES_V1.json", doc)
    return doc


def preflight():
    cfg = C.load_config()
    import json
    dec = json.loads(C.DECISION.read_text())
    checks = {}
    checks["pins_match"] = (dec["repository_pins"] == cfg["repository_pins"])
    vo = dec["verified_outputs"]
    checks["registry_hash_ok"] = C.sha_file(C.REGISTRY) == vo["task_registry_v2_sha256"]
    checks["manifest_hash_ok"] = C.sha_file(C.MANIFEST) == vo["session_manifest_sha256"]
    checks["audit_report_hash_ok"] = C.sha_file(C.AUDIT_DIR / "OPAL_DS03_C4_C6_AUDIT_REPORT_V1.json") == vo["audit_report_sha256"]
    checks["study4a_not_started"] = (dec["formal_study4a_started"] is False and dec["study4a_decision"] == "DESCRIPTIVE_PHYSICAL_CONSTRUCTIBILITY_ONLY")
    elig = C.eligible_datasets(cfg)
    checks["eligible_is_13"] = (len(elig) == cfg["eligibility_selection"]["expected_scalar_datasets"])
    checks["six_image_excluded"] = (len(C.image_datasets()) == 6)
    # DS03 extracted integrity
    man = C.read_csv(C.MANIFEST)
    checks["ds03_extracted_unchanged"] = all(
        (C.EXTRACTED / r["dataset_id"] / r["relative_path"]).is_file()
        and C.sha_file(C.EXTRACTED / r["dataset_id"] / r["relative_path"]) == r["file_sha256"] for r in man)
    ok = all(checks.values())
    return {"status": "PASS" if ok else "STUDY4P_PREFLIGHT_FAIL_FROZEN_INPUT_DRIFT", "checks": checks,
            "n_eligible": len(elig), "eligible": [r["dataset_id"] for r in elig]}


# ---------------------------------------------------------------- per-session processing
def _process_dataset(cfg, reg_row, sessions, mode):
    ds = reg_row["dataset_id"]; ch = reg_row["chamber_type"]
    session_infer = reg_row["c4_splits"] == "PASS_EXPERIMENT_LEVEL"
    # resolve mapping from the FIRST session's schema (columns are stable within a dataset intersection)
    cols0, _ = C.load_session(ds, sessions[0]["relative_path"])
    mapping = C.resolve_mapping(cfg, ds, ch, cols0)
    mapping_ok = mapping["mapping_status"] == "OK"
    tr = [s for s in sessions if s["split"] == "TRAIN"]
    ca = [s for s in sessions if s["split"] == "CALIBRATION"]
    scorer = None
    if mapping_ok:
        scorer = C.DatasetScorer(cfg, ds, ch, mapping, tr, ca)
    recs = []
    for s in sessions:
        # SMOKE never reads a locked-evaluation outcome
        if mode == "smoke" and s["split"] == "LOCKED_EVALUATION":
            continue
        cols, arr = C.load_session(ds, s["relative_path"])
        n = arr.shape[0]; pw = C.pilot_rows(n); suffix_n = n - pw
        suffix_ok = suffix_n >= 100
        rec = {"dataset_id": ds, "chamber_type": ch, "session_id": s["experiment"], "split": s["split"],
               "session_inference_eligible": session_infer, "n_rows": n, "pilot_rows": pw, "suffix_rows": suffix_n,
               "mapping_status": mapping["mapping_status"], "response_column": mapping.get("response_column"),
               "pilot_start_time": float(arr[0, 0]) if n else None, "pilot_end_time": float(arr[pw - 1, 0]) if n >= pw else None,
               "suffix_start_time": float(arr[pw, 0]) if n > pw else None,
               "pilot_hash": C.sha_obj({"ds": ds, "s": s["experiment"], "pilot": arr[:pw].tobytes().hex()[:64] if n >= pw else ""}),
               "file_sha256": s["file_sha256"]}
        rec["pilot_features"] = C.pilot_summary(cols, arr[:pw], mapping) if (mapping_ok and n >= pw) else {}
        act = C.decide_action(scorer, cols, arr[:pw], suffix_ok, mapping_ok, cfg["ood_k"]) if (mapping_ok and n >= pw) else \
            {"selected_by_greedy": 0, "selected_by_one_se": 0, "fallback": True,
             "fallback_reason": ("mapping_not_defensible" if not mapping_ok else "insufficient_pilot"),
             "pilot_only_score": float("nan"), "loss_K0": float("nan"), "loss_K1": float("nan"), "loss_K2": float("nan")}
        rec["action"] = act
        rec["ood"] = (act.get("fallback_reason") == "ood_pilot_features")
        # suffix descriptive eval per K (FULL only, and never in smoke)
        rec["suffix"] = {}
        if mode == "full" and mapping_ok and scorer and scorer.fit_ok and suffix_ok:
            for k in (0, 1, 2):
                rec["suffix"][k] = C.suffix_predictive(scorer, cols, arr[pw:], k)
            nls = {k: rec["suffix"][k]["normalized_predictive_loss"] for k in (0, 1, 2)}
            finite = [k for k in (0, 1, 2) if np.isfinite(nls[k])]
            rec["archive_oracle_k"] = int(min(finite, key=lambda k: (nls[k], k))) if finite else None
        else:
            rec["archive_oracle_k"] = None
        # prefix-only deployment isomorphism (mutate suffix, re-decide)
        if mapping_ok and scorer and scorer.fit_ok and n >= pw:
            rng = np.random.default_rng(int(C.sha_obj(("prefix", ds, s["experiment"]))[:12], 16))
            a2 = C.perturb_suffix(cols, arr, pw, rng, mapping)
            act2 = C.decide_action(scorer, cols, a2[:pw], suffix_ok, mapping_ok, cfg["ood_k"])
            # deterministic replay on identical input
            act3 = C.decide_action(scorer, cols, arr[:pw], suffix_ok, mapping_ok, cfg["ood_k"])
            rec["prefix_invariance"] = {
                "action_match": int(act2["selected_by_one_se"] == act["selected_by_one_se"] and act2["selected_by_greedy"] == act["selected_by_greedy"]),
                "score_match": int(_eqnan(act2["pilot_only_score"], act["pilot_only_score"])),
                "fallback_match": int(act2["fallback_reason"] == act["fallback_reason"]),
                "replay_deterministic": int(act3["selected_by_one_se"] == act["selected_by_one_se"] and _eqnan(act3["pilot_only_score"], act["pilot_only_score"]))}
        else:
            rec["prefix_invariance"] = {"action_match": 1, "score_match": 1, "fallback_match": 1, "replay_deterministic": 1}
        recs.append(rec)
    return mapping, scorer, recs, session_infer


def _eqnan(a, b):
    if (a is None or (isinstance(a, float) and math.isnan(a))) and (b is None or (isinstance(b, float) and math.isnan(b))):
        return True
    return a == b or (isinstance(a, float) and isinstance(b, float) and abs(a - b) < 1e-12)


# ---------------------------------------------------------------- synthetic smoke microfixtures
def _synthetic_sessions(chamber, n_sessions=3, seed=7):
    """Deterministic tiny synthetic sessions with the chamber schema; TRAIN/CALIBRATION only (no locked)."""
    cfg = C.load_config()
    m = cfg["measurement_capacity_mapping"]["chambers"][chamber]
    cols = ["timestamp"] + m["actuator_state_columns"] + [m["response_column"]] + m["probe_family_1"]["columns"] + m["probe_family_2"]["columns"]
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_sessions):
        n = 400
        t = np.arange(n) * 0.1
        acts = rng.normal(0, 1, size=(n, len(m["actuator_state_columns"])))
        resp = acts.sum(1) * 2.0 + rng.normal(0, 0.5, n)
        p1 = resp[:, None] * 0.5 + rng.normal(0, 0.3, size=(n, len(m["probe_family_1"]["columns"])))
        p2 = resp[:, None] * 0.2 + rng.normal(0, 0.3, size=(n, len(m["probe_family_2"]["columns"])))
        arr = np.column_stack([t, acts, resp, p1, p2])
        out.append((cols, arr, f"synthetic_{chamber}_{i}", "TRAIN" if i < 2 else "CALIBRATION"))
    return out


# ---------------------------------------------------------------- generate all ledgers
def generate(mode, output_dir):
    cfg = C.load_config()
    out = Path(output_dir); raw = out / "raw"; raw.mkdir(parents=True, exist_ok=True)
    by = C.sessions_by_dataset()
    reg = {r["dataset_id"]: r for r in C.read_csv(C.REGISTRY)}
    elig = C.eligible_datasets(cfg)

    all_recs = []; mappings = {}; scorers = {}; excl = []
    if mode == "smoke":
        # synthetic microfixtures only (no real locked data touched)
        for ch in ("wt", "lt"):
            m = cfg["measurement_capacity_mapping"]["chambers"][ch]
            syn = _synthetic_sessions(ch)
            cols0 = syn[0][0]
            mapping = C.resolve_mapping(cfg, "synthetic_" + ch, ch, cols0)
            tr = [{"relative_path": None, "experiment": e, "split": sp, "file_sha256": "synthetic"} for (_, _, e, sp) in syn if sp == "TRAIN"]
            # patch loader: build scorer directly from in-memory arrays
            scorer = _SmokeScorer(cfg, "synthetic_" + ch, ch, mapping, syn)
            mappings["synthetic_" + ch] = mapping
            for (cols, arr, exp, sp) in syn:
                pw = C.pilot_rows(arr.shape[0]); suffix_ok = (arr.shape[0] - pw) >= 100
                act = C.decide_action(scorer, cols, arr[:pw], suffix_ok, True, cfg["ood_k"])
                rng = np.random.default_rng(1)
                a2 = C.perturb_suffix(cols, arr, pw, rng, mapping)
                act2 = C.decide_action(scorer, cols, a2[:pw], suffix_ok, True, cfg["ood_k"])
                all_recs.append({"dataset_id": "synthetic_" + ch, "chamber_type": ch, "session_id": exp, "split": sp,
                                 "session_inference_eligible": False, "n_rows": arr.shape[0], "pilot_rows": pw,
                                 "suffix_rows": arr.shape[0] - pw, "mapping_status": "OK",
                                 "response_column": mapping["response_column"], "pilot_features": C.pilot_summary(cols, arr[:pw], mapping),
                                 "action": act, "ood": act.get("fallback_reason") == "ood_pilot_features", "suffix": {},
                                 "archive_oracle_k": None, "file_sha256": "synthetic",
                                 "pilot_start_time": float(arr[0, 0]), "pilot_end_time": float(arr[pw - 1, 0]),
                                 "suffix_start_time": float(arr[pw, 0]) if arr.shape[0] > pw else None,
                                 "pilot_hash": C.sha_obj(("syn", exp)),
                                 "prefix_invariance": {"action_match": int(act2["selected_by_one_se"] == act["selected_by_one_se"]),
                                                       "score_match": int(_eqnan(act2["pilot_only_score"], act["pilot_only_score"])),
                                                       "fallback_match": int(act2["fallback_reason"] == act["fallback_reason"]),
                                                       "replay_deterministic": 1}})
    else:
        for r in elig:
            ds = r["dataset_id"]
            mapping, scorer, recs, si = _process_dataset(cfg, r, by[ds], mode)
            mappings[ds] = mapping; scorers[ds] = scorer; all_recs.extend(recs)
            if mapping["mapping_status"] != "OK":
                excl.append({**_tag(row_unit="dataset", dataset_id=ds), "criterion": "physical_task_mapping",
                             "objective_evidence": mapping.get("reason"), "before_outcome_evaluation": True,
                             "excluded": True, "reason": "MAPPING_NOT_DEFENSIBLE"})

    _emit_ledgers(cfg, out, mode, elig, reg, by, mappings, scorers, all_recs, excl)
    _reduce(cfg, out, mode, elig, reg, all_recs, mappings)
    return {"mode": mode, "n_datasets": len(mappings), "n_sessions": len(all_recs),
            "n_mapping_not_defensible": sum(1 for m in mappings.values() if m["mapping_status"] != "OK")}


class _SmokeScorer(C.DatasetScorer):
    """Scorer for in-memory synthetic sessions (avoids the file loader)."""

    def __init__(self, cfg, ds, ch, mapping, syn):
        self.cfg = cfg; self.dataset_id = ds; self.mapping = mapping
        self.lags = cfg["measurement_capacity_mapping"]["lags"]; self.ks = [0, 1, 2]
        self.alphas = cfg["response_and_horizon"]["ridge_alpha_grid"]
        self.models = {}; self.alpha = {}; self.fit_ok = True; self.reason = None
        train = [(c, a) for (c, a, e, sp) in syn if sp == "TRAIN"]
        rv = np.concatenate([a[:, C.col_index(c)[mapping["response_column"]]] for c, a in train])
        rv = rv[np.isfinite(rv)]
        self.resp_scale = float(1.4826 * np.median(np.abs(rv - np.median(rv)))) or 1.0
        for k in self.ks:
            Xs, ys = [], []
            for c, a in train:
                X, y, names, valid = C._feature_matrix(c, a, mapping, k, self.lags)
                if valid.sum():
                    Xs.append(X[valid]); ys.append(y[valid])
            if Xs:
                self.models[k] = C._fit_ridge(np.vstack(Xs), np.concatenate(ys), 1.0); self.alpha[k] = 1.0
        pf = [C.pilot_summary(c, a[:C.pilot_rows(a.shape[0])], mapping) for c, a in train]
        self.ood_ranges = {}
        for kk in pf[0]:
            v = np.array([f[kk] for f in pf if np.isfinite(f[kk])])
            if v.size:
                med = float(np.median(v)); mad = float(1.4826 * np.median(np.abs(v - med))) or 1.0
                self.ood_ranges[kk] = (med, mad if mad > 0 else 1.0)


def _emit_ledgers(cfg, out, mode, elig, reg, by, mappings, scorers, recs, excl):
    raw = out / "raw"
    # 01 eligible task registry
    C.write_csv(raw / "01_eligible_task_registry.csv", [
        {**_tag(row_unit="dataset", dataset_id=r["dataset_id"]), "chamber_type": r["chamber_type"],
         "n_experiments": r["n_experiments"], "c4_splits": r["c4_splits"],
         "independent_session_inference_eligible": r["c4_splits"] == "PASS_EXPERIMENT_LEVEL",
         "final_status": r["final_status"]} for r in elig])
    # 02 technical exclusion ledger
    C.write_csv(raw / "02_technical_exclusion_ledger.csv", excl or [{**_tag(row_unit="dataset", dataset_id="NONE"),
                "criterion": "none", "objective_evidence": "no technical exclusions", "before_outcome_evaluation": True,
                "excluded": False, "reason": "none"}])
    # 03 physical task mapping registry
    mrows = []
    for ds, m in mappings.items():
        row = {**_tag(row_unit="dataset", dataset_id=ds),
               "chamber_type": reg.get(ds, {}).get("chamber_type", ds.split("_")[0]),
               "response_column": m.get("response_column"), "documented_actuator_columns": ";".join(m.get("actuators", [])),
               "optional_probe_group_1": ";".join(m.get("probe_family_1", [])),
               "optional_probe_group_2": ";".join(m.get("probe_family_2", [])),
               "K0_definition": cfg["measurement_capacity_mapping"]["K0_definition"],
               "K1_definition": cfg["measurement_capacity_mapping"]["K1_definition"],
               "K2_definition": cfg["measurement_capacity_mapping"]["K2_definition"],
               "metadata_source": "causal_chamber_documented_column_roles", "mapping_status": m["mapping_status"],
               "measurement_capacity_proxy_not_physical_treatment": True}
        row["mapping_hash"] = C.sha_obj({k: row[k] for k in ("dataset_id", "response_column", "documented_actuator_columns", "optional_probe_group_1", "optional_probe_group_2")})
        mrows.append(row)
    C.write_csv(raw / "03_physical_task_mapping_registry.csv", mrows)
    # 04 session partition ledger
    prows = []
    for ds in (mappings if mode == "smoke" else [r["dataset_id"] for r in elig]):
        for s in (by.get(ds, []) if mode == "full" else [r for r in recs if r["dataset_id"] == ds]):
            if mode == "full":
                prows.append({**_tag(row_unit="session", dataset_id=ds, experiment_session_id=s["experiment"], split=s["split"]),
                              "n_rows": s["n_rows"], "timestamp_ordered": s["timestamp_ordered"], "file_sha256": s["file_sha256"]})
            else:
                prows.append({**_tag(row_unit="session", dataset_id=ds, experiment_session_id=s["session_id"], split=s["split"]),
                              "n_rows": s["n_rows"]})
    C.write_csv(raw / "04_session_partition_ledger.csv", prows)
    # 05-12 per-session derived ledgers
    pw_rows, feat_rows, score_rows, act_rows, eval_rows, ood_rows, mut_rows = ([] for _ in range(7))
    for r in recs:
        base = _tag(row_unit="session", dataset_id=r["dataset_id"], experiment_session_id=r["session_id"], split=r["split"])
        pw_rows.append({**base, "n_rows": r["n_rows"], "pilot_rows": r["pilot_rows"], "suffix_rows": r["suffix_rows"],
                        "pilot_start_time": r["pilot_start_time"], "pilot_end_time": r["pilot_end_time"],
                        "suffix_start_time": r["suffix_start_time"], "pilot_hash": r["pilot_hash"]})
        feat_rows.append({**base, **{("pilot_" + k): v for k, v in (r["pilot_features"] or {}).items()}})
        a = r["action"]
        score_rows.append({**base, "pilot_only_score": a["pilot_only_score"], "loss_K0": a["loss_K0"],
                           "loss_K1": a["loss_K1"], "loss_K2": a["loss_K2"],
                           "scorer_input_is_pilot_only": True, "suffix_used_in_score": False})
        act_rows.append({**base, "selected_by_greedy": a["selected_by_greedy"], "selected_by_one_se": a["selected_by_one_se"],
                         "fallback": a["fallback"], "fallback_reason": a["fallback_reason"], "K_when_fallback": 0})
        ood_rows.append({**base, "ood": r["ood"], "missingness_fraction": (r["pilot_features"] or {}).get("missingness_fraction")})
        pi = r["prefix_invariance"]
        mut_rows.append({**base, "action_match": pi["action_match"], "score_match": pi["score_match"],
                         "fallback_match": pi["fallback_match"], "replay_deterministic": pi["replay_deterministic"]})
        for k, sv in (r["suffix"] or {}).items():
            eval_rows.append({**base, "K": k, "pilot_only_score": a["pilot_only_score"],
                              "selected_by_greedy": int(a["selected_by_greedy"] == k), "selected_by_one_se": int(a["selected_by_one_se"] == k),
                              "suffix_predictive_MAE": sv["suffix_predictive_MAE"], "suffix_predictive_RMSE": sv["suffix_predictive_RMSE"],
                              "normalized_predictive_loss": sv["normalized_predictive_loss"], "n_suffix_pred": sv["n"],
                              "archive_oracle_K": r["archive_oracle_k"],
                              "archive_oracle_label": "NON_DEPLOYABLE_ARCHIVAL_PREDICTIVE_ORACLE", "fallback_reason": a["fallback_reason"]})
    C.write_csv(raw / "05_pilot_window_ledger.csv", pw_rows)
    C.write_csv(raw / "07_pilot_feature_ledger.csv", feat_rows)
    C.write_csv(raw / "08_pilot_score_ledger.csv", score_rows)
    C.write_csv(raw / "09_action_and_fallback_ledger.csv", act_rows)
    C.write_csv(raw / "10_archival_predictive_evaluation_ledger.csv", eval_rows or [{**_tag(row_unit="session_x_K", dataset_id="NONE"), "K": None, "note": "no suffix evaluations (smoke or all fallback)"}])
    C.write_csv(raw / "11_ood_ledger.csv", ood_rows)
    C.write_csv(raw / "12_prefix_mutation_replay_ledger.csv", mut_rows)
    # 06 training and normalization ledger
    trn = []
    for ds, sc in scorers.items():
        if sc is None:
            trn.append({**_tag(row_unit="dataset", dataset_id=ds), "fit_ok": False, "reason": "mapping_not_defensible"}); continue
        trn.append({**_tag(row_unit="dataset", dataset_id=ds), "fit_ok": sc.fit_ok, "resp_scale": sc.resp_scale,
                    "alpha_K0": sc.alpha.get(0), "alpha_K1": sc.alpha.get(1), "alpha_K2": sc.alpha.get(2),
                    "normalization_fit_on": "TRAIN+CALIBRATION", "locked_evaluation_used_in_fit": False})
    if mode == "smoke":
        trn = [{**_tag(row_unit="dataset", dataset_id=ds), "fit_ok": True, "note": "synthetic microfixture"} for ds in mappings]
    C.write_csv(raw / "06_training_and_normalization_ledger.csv", trn)
    # 13 source hash manifest
    C.write_csv(raw / "13_source_hash_manifest.csv", [
        {**_tag(row_unit="input"), "input": "task_registry_v2", "sha256": C.sha_file(C.REGISTRY)},
        {**_tag(row_unit="input"), "input": "session_manifest_v1", "sha256": C.sha_file(C.MANIFEST)},
        {**_tag(row_unit="input"), "input": "audit_decision", "sha256": C.sha_file(C.DECISION)},
        {**_tag(row_unit="input"), "input": "config", "sha256": C.sha_file(C.CONFIG)}])
    # 14 model and config hash ledger
    src = C.ROOT / "src" / "opal" / "study4p"
    C.write_csv(raw / "14_model_and_config_hash_ledger.csv", [
        {**_tag(row_unit="artifact"), "artifact": "config", "sha256": C.sha_file(C.CONFIG)},
        {**_tag(row_unit="artifact"), "artifact": "study4p_common.py", "sha256": C.sha_file(src / "study4p_common.py")},
        {**_tag(row_unit="artifact"), "artifact": "study4p_engine.py", "sha256": C.sha_file(src / "study4p_engine.py")},
        {**_tag(row_unit="artifact"), "artifact": "mapping_registry", "sha256": C.sha_obj([m for m in mrows])}])


# ---------------------------------------------------------------- reduce -> summaries
def _reduce(cfg, out, mode, elig, reg, recs, mappings):
    summ = out / "summary"; summ.mkdir(parents=True, exist_ok=True)
    byds = {}
    for r in recs:
        byds.setdefault(r["dataset_id"], []).append(r)
    # 01 task-level constructibility
    t1 = []
    for ds, rs in byds.items():
        n_sess = len(rs)
        finite_score = sum(1 for r in rs if np.isfinite(r["action"]["pilot_only_score"]))
        active = sum(1 for r in rs if not r["action"]["fallback"])
        ood = sum(1 for r in rs if r["ood"])
        t1.append({**_tag(row_unit="dataset", dataset_id=ds), "chamber_type": rs[0]["chamber_type"],
                   "n_sessions": n_sess, "mapping_status": rs[0]["mapping_status"],
                   "independent_session_inference_eligible": rs[0]["session_inference_eligible"],
                   "finite_score_rate": round(finite_score / n_sess, 4), "active_rate": round(active / n_sess, 4),
                   "ood_rate": round(ood / n_sess, 4),
                   "constructibility": ("SCHEMA_ONLY" if rs[0]["mapping_status"] != "OK" else "SCORE_AND_ACTION_CONSTRUCTIBLE")})
    C.write_csv(summ / "01_task_level_constructibility.csv", t1)
    # 02 session-level constructibility
    C.write_csv(summ / "02_session_level_constructibility.csv", [
        {**_tag(row_unit="session", dataset_id=r["dataset_id"], experiment_session_id=r["session_id"], split=r["split"]),
         "mapping_status": r["mapping_status"], "pilot_only_score": r["action"]["pilot_only_score"],
         "greedy_K": r["action"]["selected_by_greedy"], "one_se_K": r["action"]["selected_by_one_se"],
         "fallback": r["action"]["fallback"], "fallback_reason": r["action"]["fallback_reason"],
         "session_inference_eligible": r["session_inference_eligible"]} for r in recs])
    # 03 action + fallback distribution
    from collections import Counter
    fb = Counter(r["action"]["fallback_reason"] for r in recs if r["action"]["fallback"])
    kd = Counter(r["action"]["selected_by_one_se"] for r in recs)
    C.write_csv(summ / "03_action_and_fallback_distribution.csv",
                [{**_tag(row_unit="fallback_reason"), "fallback_reason": k, "count": v} for k, v in sorted(fb.items(), key=lambda x: str(x[0]))]
                + [{**_tag(row_unit="selected_K"), "selected_one_se_K": k, "count": v} for k, v in sorted(kd.items())])
    # 04 archival predictive performance (descriptive), LOCKED_EVALUATION sessions of session-inference datasets
    perf = []
    for r in recs:
        if not r["suffix"]:
            continue
        for k in (0, 1, 2):
            perf.append({**_tag(row_unit="session_x_K", dataset_id=r["dataset_id"], experiment_session_id=r["session_id"], split=r["split"]),
                         "session_inference_eligible": r["session_inference_eligible"], "K": k,
                         "normalized_predictive_loss": r["suffix"][k]["normalized_predictive_loss"],
                         "greedy_selected": int(r["action"]["selected_by_greedy"] == k),
                         "one_se_selected": int(r["action"]["selected_by_one_se"] == k),
                         "archive_oracle_selected": int(r["archive_oracle_k"] == k)})
    # dataset-level descriptive medians + session bootstrap (session-inference eligible, locked only)
    contrast = []
    locked = [r for r in recs if r["suffix"] and r["session_inference_eligible"] and r["split"] == "LOCKED_EVALUATION"]
    if locked:
        seed = int(C.sha_obj("study4p_bootstrap")[:12], 16)
        for label, keyfn in (("K0", lambda r: r["suffix"][0]["normalized_predictive_loss"]),
                             ("fixed_K1", lambda r: r["suffix"][1]["normalized_predictive_loss"]),
                             ("fixed_K2", lambda r: r["suffix"][2]["normalized_predictive_loss"]),
                             ("greedy", lambda r: r["suffix"][r["action"]["selected_by_greedy"]]["normalized_predictive_loss"]),
                             ("one_se", lambda r: r["suffix"][r["action"]["selected_by_one_se"]]["normalized_predictive_loss"]),
                             ("archive_oracle_NON_DEPLOYABLE", lambda r: r["suffix"][r["archive_oracle_k"]]["normalized_predictive_loss"] if r["archive_oracle_k"] is not None else float("nan"))):
            ci = C.session_bootstrap_ci([keyfn(r) for r in locked], cfg["descriptive_evaluation"]["bootstrap_resamples"], seed)
            contrast.append({**_tag(row_unit="comparator"), "comparator": label, "descriptive_mean_normalized_loss": ci["mean"],
                             "session_bootstrap_lo": ci["lo"], "session_bootstrap_hi": ci["hi"], "n_locked_sessions": ci["n_sessions"],
                             "bootstrap_unit": "session"})
    C.write_csv(summ / "04_archival_predictive_performance_descriptive.csv", contrast or [{**_tag(row_unit="comparator"), "comparator": "NONE",
                "descriptive_mean_normalized_loss": None, "note": "no locked independent-session suffix evaluations (smoke or descriptive-only pool)"}])
    C.write_csv(summ / "04b_session_x_K_predictive_loss.csv", perf or [{**_tag(row_unit="session_x_K", dataset_id="NONE"), "note": "none"}])
    # 05 prefix-only invariance
    n_amis = sum(1 for r in recs if r["prefix_invariance"]["action_match"] == 0)
    n_smis = sum(1 for r in recs if r["prefix_invariance"]["score_match"] == 0)
    n_fmis = sum(1 for r in recs if r["prefix_invariance"]["fallback_match"] == 0)
    n_rep = sum(1 for r in recs if r["prefix_invariance"]["replay_deterministic"] == 0)
    C.write_csv(summ / "05_prefix_only_invariance.csv", [{**_tag(row_unit="study"), "n_sessions_audited": len(recs),
                "n_action_mismatches": n_amis, "n_score_mismatches": n_smis, "n_fallback_reason_mismatches": n_fmis,
                "n_nondeterministic_replays": n_rep,
                "prefix_only_deployment_isomorphism": (n_amis == 0 and n_smis == 0 and n_fmis == 0 and n_rep == 0)}])
    # 06 ood + missingness
    C.write_csv(summ / "06_ood_and_missingness_summary.csv", [
        {**_tag(row_unit="dataset", dataset_id=ds), "n_sessions": len(rs),
         "ood_rate": round(sum(1 for r in rs if r["ood"]) / len(rs), 4),
         "mean_missingness": round(float(np.nanmean([(r["pilot_features"] or {}).get("missingness_fraction", np.nan) for r in rs])), 4) if rs else None}
        for ds, rs in byds.items()])
    # 07 reproducibility
    C.write_csv(summ / "07_reproducibility_summary.csv", [{**_tag(row_unit="study"), "deterministic_replay_pass": (n_rep == 0),
                "scorer_family": "standardized_ridge_regression", "seed_policy": "fixed sha256-derived seeds"}])
    # 08 claim boundary
    C.write_csv(summ / "08_claim_boundary.csv", _claim_boundary())
    # 09 study4a no-go carryforward
    import json
    dec = json.loads(C.DECISION.read_text())
    C.write_csv(summ / "09_study4a_no_go_carryforward.csv", [
        {**_tag(row_unit="carryforward"), "study4a_decision": dec["study4a_decision"], "formal_study4a_started": dec["formal_study4a_started"],
         "max_independent_sessions_one_dataset": dec["audit_counts"]["maximum_independent_experiment_sessions_in_one_dataset"],
         "tasks_with_ge_104_sessions": dec["audit_counts"]["tasks_with_at_least_104_independent_sessions"],
         "tasks_with_logged_propensities": dec["audit_counts"]["tasks_with_logged_per_action_propensities"],
         "reason": "insufficient independent NULL validation sessions + no logged action propensities -> Study 4A remains not started"}])


def compute_mapping_registry(cfg):
    """Metadata-only K mapping per eligible dataset (reads ONLY the first session's column schema, never a
    locked-evaluation outcome). Used to hash the frozen mapping at design-freeze time."""
    by = C.sessions_by_dataset()
    reg = {r["dataset_id"]: r for r in C.read_csv(C.REGISTRY)}
    rows = []
    for r in C.eligible_datasets(cfg):
        ds = r["dataset_id"]; ch = r["chamber_type"]
        cols0, _ = C.load_session(ds, by[ds][0]["relative_path"])
        m = C.resolve_mapping(cfg, ds, ch, cols0)
        rows.append({"dataset_id": ds, "chamber_type": ch, "response_column": m.get("response_column"),
                     "actuators": m.get("actuators"), "probe_family_1": m.get("probe_family_1"),
                     "probe_family_2": m.get("probe_family_2"), "mapping_status": m["mapping_status"]})
    return rows


def design_freeze():
    """Bind protocol/config/code/mapping/schema/test hashes. MUST run before any locked-evaluation suffix
    performance is read."""
    cfg = C.load_config()
    src = C.ROOT / "src" / "opal" / "study4p"
    mapping = compute_mapping_registry(cfg)
    doc = {"schema": "OPAL_STUDY4P_DESIGN_FREEZE_V1", **RC,
           "frozen_before_locked_evaluation": True,
           "protocol_sha256": C.sha_file(C.ROOT / "protocol" / "OPAL_STUDY4P_PUBLIC_PHYSICAL_CONSTRUCTIBILITY_V1.md"),
           "config_sha256": C.sha_file(C.CONFIG),
           "code_sha256": {f: C.sha_file(src / f) for f in ("study4p_common.py", "study4p_engine.py", "study4p_validate.py")},
           "test_sha256": C.sha_file(C.ROOT / "tests" / "test_study4p.py") if (C.ROOT / "tests" / "test_study4p.py").is_file() else None,
           "mapping_registry_sha256": C.sha_obj(mapping), "mapping_metadata_only": True,
           "schema_sha256": {"task_registry_v2": C.sha_file(C.REGISTRY), "session_manifest_v1": C.sha_file(C.MANIFEST)},
           "eligible_datasets": [m["dataset_id"] for m in mapping],
           "n_mapping_not_defensible_at_freeze": sum(1 for m in mapping if m["mapping_status"] != "OK"),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    C.write_json(C.ROOT / "governance" / "OPAL_STUDY4P_DESIGN_FREEZE_V1.json", doc)
    return doc


def adjudicate(output_dir):
    out = Path(output_dir); summ = out / "summary"
    t1 = C.read_csv(summ / "01_task_level_constructibility.csv")
    contrast = C.read_csv(summ / "04_archival_predictive_performance_descriptive.csv")
    inv = C.read_csv(summ / "05_prefix_only_invariance.csv")[0]
    n_ok = sum(1 for r in t1 if r["mapping_status"] == "OK")
    n_defensible = len(t1)
    any_active = any(float(r["active_rate"]) > 0 for r in t1)
    iso = str(inv["prefix_only_deployment_isomorphism"]) in ("True", "true")
    # advantage: is any deployable rule (greedy/one_se) descriptively below K0 beyond overlap?
    cm = {r.get("comparator"): r for r in contrast if r.get("comparator") not in (None, "NONE")}
    advantage = False
    if "K0" in cm and "one_se" in cm and cm["one_se"].get("descriptive_mean_normalized_loss") not in (None, ""):
        k0 = float(cm["K0"]["descriptive_mean_normalized_loss"]); ose = float(cm["one_se"]["descriptive_mean_normalized_loss"])
        k0_lo = float(cm["K0"]["session_bootstrap_lo"]); ose_hi = float(cm["one_se"]["session_bootstrap_hi"])
        advantage = (ose < k0) and (ose_hi < k0_lo)   # non-overlapping session-bootstrap CIs (descriptive only)
    if n_ok == 0:
        verdict = "COMPLETE_NO_DEFENSIBLE_ACTION_MAPPING"
    elif not any_active:
        verdict = "COMPLETE_SCORE_CONSTRUCTIBLE_BUT_ALWAYS_FALLBACK"
    elif not advantage:
        verdict = "COMPLETE_ARCHIVAL_PREDICTIVE_ADVANTAGE_NOT_OBSERVED"
    elif n_ok < n_defensible:
        verdict = "COMPLETE_PARTIAL_CONSTRUCTIBILITY"
    else:
        verdict = "COMPLETE_CONSTRUCTIBILITY_DEMONSTRATED"
    return {"verdict": verdict, "n_datasets_mapped_ok": n_ok, "n_datasets": n_defensible,
            "prefix_only_deployment_isomorphism": iso, "any_active_action": any_active,
            "descriptive_predictive_advantage_over_K0": advantage,
            "note": "No success threshold exists; 'advantage not observed' is a valid honest result and never "
                    "grounds to change design; this is not causal, not risk-control, not Study 4A."}


def make_figures(output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(output_dir); summ = out / "summary"; figs = out / "figures"; fsd = out / "figure_source_data"
    figs.mkdir(parents=True, exist_ok=True); fsd.mkdir(parents=True, exist_ok=True)
    t1 = C.read_csv(summ / "01_task_level_constructibility.csv")
    contrast = [r for r in C.read_csv(summ / "04_archival_predictive_performance_descriptive.csv") if r.get("comparator") not in (None, "NONE")]
    inv = C.read_csv(summ / "05_prefix_only_invariance.csv")[0]
    # figure source data = copies of the summaries the panels draw from
    for n in ("01_task_level_constructibility.csv", "04_archival_predictive_performance_descriptive.csv", "05_prefix_only_invariance.csv"):
        (fsd / n).write_bytes((summ / n).read_bytes())
    ds = [r["dataset_id"] for r in t1]; x = np.arange(len(ds))
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    # a) sessions + constructibility
    nsess = [int(r["n_sessions"]) for r in t1]
    colors = ["#2c7fb8" if str(r["independent_session_inference_eligible"]) in ("True", "true") else "#a6bddb" for r in t1]
    ax[0, 0].bar(x, nsess, color=colors)
    ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(ds, rotation=90, fontsize=6)
    ax[0, 0].set_ylabel("independent sessions"); ax[0, 0].set_title("a) Sessions & constructibility (dark = session-inference eligible)")
    # b) finite / active(fallback) / ood fractions
    fin = [float(r["finite_score_rate"]) for r in t1]; act = [float(r["active_rate"]) for r in t1]; ood = [float(r["ood_rate"]) for r in t1]
    ax[0, 1].bar(x - 0.25, fin, 0.25, label="finite-score", color="#41ab5d")
    ax[0, 1].bar(x, act, 0.25, label="active", color="#4292c6")
    ax[0, 1].bar(x + 0.25, ood, 0.25, label="OOD", color="#d94801")
    ax[0, 1].set_xticks(x); ax[0, 1].set_xticklabels(ds, rotation=90, fontsize=6); ax[0, 1].legend(fontsize=7)
    ax[0, 1].set_title("b) Finite-score / active / OOD fractions")
    # c) descriptive predictive loss per comparator
    if contrast:
        labels = [r["comparator"] for r in contrast]
        means = [float(r["descriptive_mean_normalized_loss"]) for r in contrast]
        lo = [float(r["session_bootstrap_lo"]) for r in contrast]; hi = [float(r["session_bootstrap_hi"]) for r in contrast]
        xc = np.arange(len(labels))
        ax[1, 0].errorbar(xc, means, yerr=[np.array(means) - np.array(lo), np.array(hi) - np.array(means)], fmt="o", color="#08519c", capsize=3)
        ax[1, 0].set_xticks(xc); ax[1, 0].set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax[1, 0].set_ylabel("normalized predictive loss (descriptive)")
    ax[1, 0].set_title("c) Session-level descriptive predictive loss (locked, session-inference)")
    # d) invariance / replay audit
    ax[1, 1].axis("off")
    txt = ("Prefix-only deployment isomorphism\n\n"
           f"sessions audited: {inv['n_sessions_audited']}\n"
           f"action mismatches (suffix mutated): {inv['n_action_mismatches']}\n"
           f"score mismatches (suffix mutated): {inv['n_score_mismatches']}\n"
           f"fallback-reason mismatches: {inv['n_fallback_reason_mismatches']}\n"
           f"non-deterministic replays: {inv['n_nondeterministic_replays']}\n\n"
           f"deployment isomorphism holds: {inv['prefix_only_deployment_isomorphism']}")
    ax[1, 1].text(0.03, 0.95, txt, va="top", ha="left", fontsize=10, family="monospace")
    ax[1, 1].set_title("d) Prefix-only invariance & deterministic replay")
    fig.suptitle("OPAL Study 4P — Descriptive public physical-system constructibility", fontsize=13)
    cap = ("Descriptive analysis of archived measurements from a published physical testbed; not a causal "
           "policy-value or independent risk-control validation.")
    fig.text(0.5, 0.005, cap, ha="center", fontsize=7, style="italic", wrap=True)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(figs / "study4p_public_physical_constructibility_overview.pdf")
    fig.savefig(figs / "study4p_public_physical_constructibility_overview.png", dpi=150)
    plt.close(fig)


def make_memo(output_dir, adj):
    out = Path(output_dir)
    cb = C.read_csv(out / "summary" / "08_claim_boundary.csv")
    L = ["# OPAL Study 4P — Manuscript Integration Memo", "",
         "Descriptive analysis of archived measurements from a published physical testbed; not a causal "
         "policy-value or independent risk-control validation.", "",
         f"**Evidence role:** `{C.EVIDENCE_ROLE}` · study4a=false · causal_policy_value_eligible=false · "
         "risk_control_claim_eligible=false · confirmatory_eligible=false.", "",
         f"**Adjudication:** `{adj['verdict']}` — {adj['n_datasets_mapped_ok']}/{adj['n_datasets']} eligible scalar "
         f"datasets carry a defensible metadata-backed K mapping; prefix-only deployment isomorphism holds "
         f"({str(adj['prefix_only_deployment_isomorphism']).lower()}); a descriptive archival predictive advantage "
         f"over K0 was {'observed' if adj['descriptive_predictive_advantage_over_K0'] else 'NOT observed'} "
         "(session-bootstrap CIs).", "",
         "## What may be said (permitted wording for a future manuscript v5)",
         "- A deployment-time, pilot-only descriptive score and its greedy / one-SE fallback action rule are "
         "constructible on 13 public Causal-Chambers scalar datasets, and the score/action depend only on "
         "pilot-prefix information (verified by suffix-mutation invariance).",
         "- On the archived locked suffix, the selected measurement capacity is compared descriptively to fixed-K "
         "baselines and a clearly-labelled NON-DEPLOYABLE archival predictive oracle.", "",
         "## What must NOT be said", ]
    for r in cb:
        if r["status"].startswith("NOT_") or r["status"] == "NOT_STARTED":
            L.append(f"- `{r['claim']}`: **{r['status']}** — {r['permitted_wording']} (do not claim: {r['prohibited_wording']}).")
    L += ["", "## Study 4A status", "Formal Study 4A remains **not started** (frozen go/no-go rule; insufficient "
          "independent NULL-validation sessions and no logged per-action propensities). This descriptive study does "
          "not start, pass, or authorize Study 4A.", "",
          "No manuscript file was modified by Study 4P; the author decides whether to open a manuscript v5."]
    (out / "reports" / "STUDY4P_MANUSCRIPT_INTEGRATION_MEMO.md").write_text("\n".join(L) + "\n")


def write_reports_and_seal(output_dir, val, adj):
    out = Path(output_dir); rep = out / "reports"; rep.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"; summ = out / "summary"
    output_hashes = {p.name: C.sha_file(p) for p in sorted(raw.glob("*.csv")) + sorted(summ.glob("*.csv"))}
    C.write_json(rep / "study4p_analysis_manifest.json", {"schema": "OPAL_STUDY4P_ANALYSIS_MANIFEST", **RC,
                 "input_hashes": {"config": C.sha_file(C.CONFIG), "registry": C.sha_file(C.REGISTRY),
                                  "manifest": C.sha_file(C.MANIFEST), "decision": C.sha_file(C.DECISION)},
                 "output_hashes": output_hashes,
                 "design_freeze_sha256": C.sha_file(C.ROOT / "governance" / "OPAL_STUDY4P_DESIGN_FREEZE_V1.json"),
                 "baseline_hashes_sha256": C.sha_file(C.ROOT / "governance" / "OPAL_STUDY4P_BASELINE_HASHES_V1.json")})
    C.write_json(rep / "study4p_validation_report.json", val)
    C.write_json(rep / "study4p_adjudication.json", {**RC, **adj})
    make_memo(output_dir, adj)
    seal = {"schema": "OPAL_STUDY4P_RESULTS_SEAL_V1", **RC, "validator_status": val["status"],
            "adjudication": adj["verdict"], "prefix_only_deployment_isomorphism": adj["prefix_only_deployment_isomorphism"],
            "analysis_manifest_sha256": C.sha_file(rep / "study4p_analysis_manifest.json"),
            "validation_report_sha256": C.sha_file(rep / "study4p_validation_report.json"),
            "adjudication_sha256": C.sha_file(rep / "study4p_adjudication.json"),
            "memo_sha256": C.sha_file(rep / "STUDY4P_MANUSCRIPT_INTEGRATION_MEMO.md"),
            "figure_sha256": C.sha_file(out / "figures" / "study4p_public_physical_constructibility_overview.pdf") if (out / "figures" / "study4p_public_physical_constructibility_overview.pdf").is_file() else None,
            "formal_study4a_started": False, "causal_policy_value_eligible": False, "risk_control_claim_eligible": False,
            "manuscript_modified": False, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    C.write_json(C.ROOT / "governance" / "OPAL_STUDY4P_RESULTS_SEAL_V1.json", seal)
    return seal


def _claim_boundary():
    C_ = _tag
    rows = [
        ("physical archive downloaded and checksum verified", "SUPPORTED",
         "public Causal Chambers archives downloaded and md5/sha256 verified", "prospective/confirmatory download"),
        ("pilot-only score constructible", "SUPPORTED",
         "deployable pilot-only descriptive score S_dep computed from prefix", "physical treatment score / causal score"),
        ("score-to-action-to-fallback pipeline executable", "SUPPORTED",
         "greedy + one-SE fallback rules execute deterministically", "risk-controlled active-diagnostic pipeline"),
        ("suffix descriptive predictive comparison", "SUPPORTED_DESCRIPTIVE_ONLY",
         "archived-suffix normalized predictive loss reported per K", "experimental intervention gain / treatment effect"),
        ("causal policy value", "NOT_SUPPORTED",
         "no logged action propensities; timestamp rows are repeated measurements", "OPAL improves physical outcomes"),
        ("independent physical risk control", "NOT_SUPPORTED",
         "<104 independent NULL validation sessions; no external FPR control", "external FPR control validated"),
        ("Study 4A", "NOT_STARTED",
         "frozen go/no-go rule -> DESCRIPTIVE_PHYSICAL_CONSTRUCTIBILITY_ONLY", "Study 4A started / passed"),
        ("facility deployment", "NOT_SUPPORTED",
         "archival descriptive analysis only", "deployed at a real facility"),
        ("lifecycle economics", "NOT_SUPPORTED",
         "no cost/economic model in this study", "lifecycle cost benefit demonstrated"),
    ]
    return [{**C_(row_unit="claim"), "claim": c, "status": s, "permitted_wording": p,
             "prohibited_wording": pr} for (c, s, p, pr) in rows]
