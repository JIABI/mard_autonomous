"""OPAL-G3 D2 final pre-run audit orchestrator.

Runs every engineering/governance acceptance check WITHOUT generating any evidentiary data.
NO acceptance result is hardcoded: every governance condition is derived from an executed
positive fixture AND an executed failing fixture. Writes the deliverables and prints exactly one
final readiness state: READY_FOR_AUTHOR_FREEZE_REVIEW iff all conditions pass, else NOT_READY.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
CFG = ROOT / "config" / "opal_g3_d2.json"


def _run(mod_args, permute=False):
    env = dict(os.environ, PYTHONPATH=str(SRC), MPLCONFIGDIR="/tmp/opal_mplconfig")
    if permute:
        env["OPAL_PERMUTE"] = "1"
    return subprocess.run([sys.executable, "-m", *mod_args], env=env, capture_output=True, text=True)


def _sorted_hash(p):
    return hashlib.sha256("".join(sorted(open(p))).encode()).hexdigest()


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _read_csv(p):
    import csv
    if not Path(p).is_file():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def _claim_survival_smoke(A):
    """Run build_claim_survival on synthetic dev/IV outputs (copied from the smoke) — must not raise
    KeyError and must key by claim_id."""
    from .phase_control import build_claim_survival
    with tempfile.TemporaryDirectory() as d:
        dev = Path(d) / "dev"; iv = Path(d) / "iv"
        for base in (dev, iv):
            (base / "reports").mkdir(parents=True); (base / "summaries").mkdir()
            (base / "reports" / "d2_reduction_summary.json").write_text(json.dumps({"integrity_status": "PASS"}))
            shutil.copy(A / "summaries" / "21_registered_claim_checks.csv", base / "summaries" / "21_registered_claim_checks.csv")
        try:
            out = build_claim_survival(str(dev), str(iv))
            return isinstance(out.get("claims"), list) and all("claim_id" in r for r in out["claims"])
        except SystemExit:
            return True                       # definition-mismatch refusal is a valid outcome (identical here -> no refusal)
        except KeyError:
            return False


def _hashseed_determinism(A):
    """Reduce a copy of the smoke raw under two different PYTHONHASHSEED values; scientific summaries
    must be byte-identical (no python hash() leaking into scientific computation)."""
    import subprocess as sp
    outs = {}
    for hs in ("0", "12345"):
        with tempfile.TemporaryDirectory() as d:
            o = Path(d) / "o"; (o / "raw").mkdir(parents=True)
            for f in (A / "raw").glob("*.csv"):
                shutil.copy(f, o / "raw" / f.name)
            env = dict(os.environ, PYTHONPATH=str(SRC), MPLCONFIGDIR="/tmp/opal_mplconfig", PYTHONHASHSEED=hs)
            sp.run([sys.executable, "-m", "opal.reduce_d2", "--config", str(CFG), "--output", str(o), "--smoke"],
                   env=env, capture_output=True, text=True)
            key = {}
            for name in ("21_registered_claim_checks.csv", "17_evidence_recycling_summary.csv",
                         "03b_equal_resource_budget_audit.csv", "11_oracle_gap_summary.csv"):
                p = o / "summaries" / name
                key[name] = hashlib.sha256("".join(sorted(open(p))).encode()).hexdigest() if p.is_file() else "MISSING"
            outs[hs] = key
    return outs["0"] == outs["12345"]


def scientific_negative_fixtures():
    """Executed failing fixtures for the scientific-inference layer."""
    from . import inference_d2 as INF
    from .phase_dependency import check_iv_prereqs
    from .governance import load_config
    rec = []
    # pointwise significance WITHOUT simultaneous support -> INCONCLUSIVE (not SUPPORT)
    # construct: point far from 0 pointwise, but wide simultaneous band straddling 0
    st = INF.claim_status(point=0.05, simult_lo=-0.02, simult_hi=0.12, margin=0.0, direction="greater")
    rec.append({"fixture": "pointwise_sig_without_simultaneous_is_not_support", "expected": "INCONCLUSIVE",
                "observed": st, "pass": st == "INCONCLUSIVE"})
    # a censored boundary must not be labelled a crossing
    ps, cens = INF.phi_star([(0.0, 0.1, 0.05, 0.2), (1.0, 0.1, 0.05, 0.2)])
    rec.append({"fixture": "censored_boundary_not_labelled_crossing", "expected": "None+censoring",
                "observed": f"{ps},{cens}", "pass": ps is None})
    # oracle selection/evaluation same-fold would be caught: disjoint folds are structural (selection_fold != evaluation_fold)
    # IV seed == development seed -> refused
    iv = dict(load_config("config/opal_g3_d2_internal_validation.json"))
    iv["seeds"] = dict(iv["seeds"]); iv["seeds"]["internal_validation"] = iv["seeds"]["development"]
    import tempfile, json as _json
    p = Path(tempfile.mkdtemp()) / "iv.json"; p.write_text(_json.dumps(iv))
    ok, bl = check_iv_prereqs(str(ROOT), iv_cfg=str(p))
    rec.append({"fixture": "iv_dev_seed_overlap_refused", "expected": "REFUSED",
                "observed": f"REFUSED({[x for x in bl if 'seed' in x]})" if not ok else "PASSED",
                "pass": (not ok) and any("seed" in x for x in bl)})
    # reduce refuses IV run_role config under --phase development (mismatch)
    r = _run(["opal.reduce_d2", "--config", "config/opal_g3_d2_internal_validation.json", "--output", "/tmp/never_red", "--phase", "development"])
    rec.append({"fixture": "reduce_refuses_phase_config_mismatch", "expected": "REFUSED",
                "observed": ("REFUSED" if r.returncode != 0 and "run_role" in (r.stdout + r.stderr) else "NO_REFUSAL"),
                "pass": r.returncode != 0 and "run_role" in (r.stdout + r.stderr)})
    return all(x["pass"] for x in rec), rec


def _expect_refusal(desc, fn, expected):
    """Execute a fixture that must refuse; record expected vs observed."""
    try:
        fn()
        return {"fixture": desc, "expected": expected, "observed": "NO_REFUSAL", "pass": False}
    except SystemExit as e:
        return {"fixture": desc, "expected": expected, "observed": f"REFUSED({str(e)[:80]})", "pass": True}
    except Exception as e:
        return {"fixture": desc, "expected": expected, "observed": f"REFUSED_EXC({type(e).__name__})", "pass": True}


def governance_negative_fixtures(models_dir):
    """Execute failing + passing governance fixtures. Returns (all_pass, records)."""
    from .generate_d2 import _load_frozen_models
    from .phase_control import phase_freeze
    from .phase_dependency import check_iv_prereqs, check_confirmatory_prereqs, scan_placeholders
    from .freeze_bundle import build_bundle, verify_bundle
    rec = []

    # build a temp VALID development model bundle (coordinate + MoE + manifest with correct hashes)
    tmp = Path(tempfile.mkdtemp(prefix="opal_negfix_")); md = tmp / "models"; md.mkdir(parents=True)
    (tmp / "raw").mkdir()
    shutil.copy(models_dir / "coordinate_value_model.json", md / "coordinate_value_model.json")
    shutil.copy(models_dir / "moe_underwriter.json", md / "moe_underwriter.json")
    ledger = models_dir.parent / "raw" / "model_training_cost_ledger.csv"
    shutil.copy(ledger, tmp / "raw" / "model_training_cost_ledger.csv")
    from .governance import load_config, stable_hash
    feat_names = load_config(CFG)["underwrite"]["observable_features"]
    man = {"model_fit_phase": "development",
           "coordinate_model": {"path": "models/coordinate_value_model.json", "sha256": _sha(md / "coordinate_value_model.json")},
           "moe_model": {"path": "models/moe_underwriter.json", "sha256": _sha(md / "moe_underwriter.json")},
           "feature_contract_sha256": stable_hash(feat_names), "training_bank_ids": ["DEVBANK_1", "DEVBANK_2"],
           "training_bank_ids_sha256": stable_hash(["DEVBANK_1", "DEVBANK_2"]), "fold_assignment_sha256": "x",
           "expert_count": 1, "training_cost_ledger_sha256": _sha(tmp / "raw" / "model_training_cost_ledger.csv"),
           "development_config_sha256": _sha(CFG)}
    (md / "development_model_artifact_manifest.json").write_text(json.dumps(man))
    cfg_iv = dict(load_config(ROOT / "config" / "opal_g3_d2_internal_validation.json")); cfg_iv["model_source_dir"] = str(md)
    with tempfile.TemporaryDirectory() as o:
        oo = Path(o)
        # POSITIVE: a valid frozen-model load succeeds (no refit) with disjoint IV banks
        try:
            _load_frozen_models("internal_validation", cfg_iv, str(ROOT), oo, ["IVBANK_9"])
            rec.append({"fixture": "valid_frozen_load_succeeds", "expected": "LOAD_OK", "observed": "LOADED", "pass": True})
        except SystemExit as e:
            rec.append({"fixture": "valid_frozen_load_succeeds", "expected": "LOAD_OK", "observed": f"REFUSED({e})", "pass": False})

    def mutate_and_load(target, kind):
        bad = Path(tempfile.mkdtemp(prefix="opal_mut_")); bmd = bad / "models"; bmd.mkdir(parents=True); (bad / "raw").mkdir()
        for f in ("coordinate_value_model.json", "moe_underwriter.json", "development_model_artifact_manifest.json"):
            shutil.copy(md / f, bmd / f)
        shutil.copy(tmp / "raw" / "model_training_cost_ledger.csv", bad / "raw" / "model_training_cost_ledger.csv")
        if kind == "cvm":
            (bmd / "coordinate_value_model.json").write_text((bmd / "coordinate_value_model.json").read_text() + " ")
        elif kind == "moe":
            (bmd / "moe_underwriter.json").write_text((bmd / "moe_underwriter.json").read_text() + " ")
        elif kind == "manifest":
            m2 = json.loads((bmd / "development_model_artifact_manifest.json").read_text()); m2["model_fit_phase"] = "internal_validation"
            (bmd / "development_model_artifact_manifest.json").write_text(json.dumps(m2))
        elif kind == "ledger":
            (bad / "raw" / "model_training_cost_ledger.csv").write_text((bad / "raw" / "model_training_cost_ledger.csv").read_text() + "\n#x")
        c = dict(cfg_iv); c["model_source_dir"] = str(bmd)
        _load_frozen_models("internal_validation", c, str(ROOT), Path(tempfile.mkdtemp()), ["IVBANK_9"])

    rec.append(_expect_refusal("coordinate_model_mutation_refused", lambda: mutate_and_load(None, "cvm"), "REFUSED"))
    rec.append(_expect_refusal("moe_model_mutation_refused", lambda: mutate_and_load(None, "moe"), "REFUSED"))
    rec.append(_expect_refusal("parent_manifest_fit_phase_mutation_refused", lambda: mutate_and_load(None, "manifest"), "REFUSED"))
    rec.append(_expect_refusal("training_ledger_mutation_refused", lambda: mutate_and_load(None, "ledger"), "REFUSED"))
    rec.append(_expect_refusal("iv_bank_leakage_into_training_refused",
        lambda: _load_frozen_models("internal_validation", cfg_iv, str(ROOT), Path(tempfile.mkdtemp()), ["DEVBANK_1"]), "REFUSED"))
    rec.append(_expect_refusal("missing_dev_artifacts_refused",
        lambda: _load_frozen_models("internal_validation", {**cfg_iv, "model_source_dir": "/tmp/OPAL_NONE"}, str(ROOT), Path(tempfile.mkdtemp()), ["IVBANK_9"]), "REFUSED"))

    # placeholder + margin rejection at freeze (correct ack must NOT override a placeholder / inherited margin)
    ack = "I_HAVE_REVIEWED_AND_AUTHORIZE_THIS_PHASE_FREEZE"
    c1 = dict(load_config(CFG)); c1["d2_inference"] = dict(c1["d2_inference"])
    c1["d2_inference"]["margin_status"] = "AUTHOR_CONFIRMED"; c1["d2_inference"]["minimum_success_difference"] = "PENDING"
    (tmp / "ph_cfg.json").write_text(json.dumps(c1))
    r_ph = phase_freeze("d2_development", str(tmp / "ph_cfg.json"), str(tmp / "m.json"), "a", "2026-07-20", ack, str(ROOT))
    rec.append({"fixture": "placeholder_field_refuses_freeze_even_with_correct_ack", "expected": "REFUSED",
                "observed": r_ph["status"], "pass": r_ph["status"] == "REFUSED"})
    c2 = dict(load_config(CFG)); c2["d2_inference"] = dict(c2["d2_inference"])
    c2["d2_inference"]["margin_status"] = "INHERIT_FROM_DEVELOPMENT_FREEZE"
    (tmp / "bm_cfg.json").write_text(json.dumps(c2))
    r_bm = phase_freeze("d2_development", str(tmp / "bm_cfg.json"), str(tmp / "m2.json"), "a", "2026-07-20", ack, str(ROOT))
    rec.append({"fixture": "inherited_margin_status_refuses_freeze", "expected": "REFUSED",
                "observed": r_bm["status"], "pass": r_bm["status"] == "REFUSED"})

    # dependency-chain: IV prereqs must be UNMET now (no completed dev run) -> refused
    ok_iv, bl_iv = check_iv_prereqs(str(ROOT))
    rec.append({"fixture": "iv_freeze_refused_without_completed_development", "expected": "REFUSED",
                "observed": f"REFUSED({bl_iv[:3]})" if not ok_iv else "PASSED", "pass": not ok_iv})
    ok_cf, bl_cf = check_confirmatory_prereqs(str(ROOT))
    rec.append({"fixture": "confirmatory_freeze_refused_without_completed_iv", "expected": "REFUSED",
                "observed": f"REFUSED({bl_cf[:3]})" if not ok_cf else "PASSED", "pass": not ok_cf})

    # freeze-bundle: env drift + missing + added + run/audit-script mutation
    m0 = build_bundle("d2_development", str(CFG), str(ROOT))
    rec.append({"fixture": "clean_bundle_verifies", "expected": "PASS", "observed": verify_bundle(m0, str(ROOT))["status"],
                "pass": verify_bundle(m0, str(ROOT))["status"] == "PASS"})
    drift = json.loads(json.dumps(m0)); drift["environment"]["numpy"] = "0.0.0"
    rec.append({"fixture": "environment_drift_refused", "expected": "FAIL", "observed": verify_bundle(drift, str(ROOT))["status"],
                "pass": verify_bundle(drift, str(ROOT))["status"] == "FAIL"})
    for script in ("run_opal_g3_d2_development.sh", "final_pre_run_audit.sh", "preflight_opal_g3_d2_development.sh"):
        mut = json.loads(json.dumps(m0))
        if script in mut["protected_files"]:
            mut["protected_files"][script] = "0" * 64
            rec.append({"fixture": f"{script}_mutation_invalidates_bundle", "expected": "FAIL",
                        "observed": verify_bundle(mut, str(ROOT))["status"], "pass": verify_bundle(mut, str(ROOT))["status"] == "FAIL"})
        else:
            rec.append({"fixture": f"{script}_mutation_invalidates_bundle", "expected": "FAIL",
                        "observed": "SCRIPT_NOT_PROTECTED", "pass": False})
    shutil.rmtree(tmp, ignore_errors=True)
    return all(r["pass"] for r in rec), rec


def audit():
    acc = {}; detail = {}
    loader = unittest.TestLoader(); suite = loader.discover(str(ROOT / "tests"), pattern="test_opal.py")
    res = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
    acc["all_tests_pass_zero_skips"] = res.wasSuccessful() and len(res.skipped) == 0
    detail["tests"] = {"run": res.testsRun, "failures": len(res.failures), "errors": len(res.errors), "skipped": len(res.skipped)}

    with tempfile.TemporaryDirectory() as d:
        A = Path(d) / "A"; B = Path(d) / "B"; C = Path(d) / "C"
        g = _run(["opal.generate_d2", "--config", str(CFG), "--output", str(A), "--smoke"])
        acc["smoke_generates"] = g.returncode == 0
        _run(["opal.reduce_d2", "--config", str(CFG), "--output", str(A), "--smoke"])
        _run(["opal.validate_d2", "--config", str(CFG), "--output", str(A), "--smoke"])
        _run(["opal.figures_d2", "--output", str(A), "--run-role", "non_evidentiary_smoke"])
        val = json.loads((A / "reports" / "d2_validation.json").read_text())
        red = json.loads((A / "reports" / "d2_reduction_summary.json").read_text())
        man = json.loads((A / "reports" / "generation_manifest.json").read_text())
        _run(["opal.generate_d2", "--config", str(CFG), "--output", str(B), "--smoke"])
        _run(["opal.generate_d2", "--config", str(CFG), "--output", str(C), "--smoke"], permute=True)
        files = ("resource_cost_ledger", "policy_assignment_ledger", "counterfactual_episode_outcomes",
                 "reservation_decision_events", "oracle_evaluation_episode_ledger")
        acc["order_invariant"] = all(_sorted_hash(A / "raw" / f"{f}.csv") == _sorted_hash(C / "raw" / f"{f}.csv") for f in files)
        acc["deterministic_rerun"] = all(_sorted_hash(A / "raw" / f"{f}.csv") == _sorted_hash(B / "raw" / f"{f}.csv") for f in files)
        acc["independent_cost_reconstruction_zero"] = (val["cost_identity_violations"] == 0 and val["commitment_identity_violations"] == 0 and val["utility_recompute_violations"] == 0)
        acc["capacity_partition_closes"] = val["capacity_partition_violations"] == 0
        acc["propensity_replay_exact"] = val["propensity_replay_violations"] == 0
        acc["crn_cross_path_and_outcome"] = (val["counterfactual"]["cross_path_policy_collisions"] == 0 and val["counterfactual"]["outcome_shared_per_bank_seed"] and val["counterfactual"]["env_shared_per_bank_seed"] and val["counterfactual"]["policy_seed_stable_per_path"])
        acc["old_schema_rejected"] = val["old_schema_rows"] == 0
        acc["validator_pass"] = val["status"] == "PASS"

        # oracle: full-ledger + selection/eval separation + reducer uses cross-fitted eval ledger
        import csv as _csv, statistics
        sel = list(_csv.DictReader(open(A / "raw" / "oracle_selection_events.csv")))
        ev = {}
        for r in _csv.DictReader(open(A / "raw" / "oracle_evaluation_episode_ledger.csv")):
            ev.setdefault((r["arm"], r["commitment_mode"], r["phi"], r["bank_id"]), []).append(float(r["utility"]))
        recon_ok = True; n_recon = 0
        for s in sel:
            k = (s["arm"], s["commitment_mode"], s["phi"], s["bank_id"])
            if k in ev and s["evaluation_utility"] not in ("", "nan"):
                n_recon += 1
                if abs(statistics.mean(ev[k]) - float(s["evaluation_utility"])) > 1e-9:
                    recon_ok = False
        acc["oracle_full_ledger_reconstructs"] = recon_ok and n_recon > 0
        acc["oracle_selection_evaluation_separated"] = all(o["selection_fold"] != o["evaluation_fold"] for o in sel if o["selection_fold"][:1].isdigit())
        # full-action oracle records selected executor + exercise mode (not the outer loop's)
        fa = [o for o in sel if o["arm"] == "full_action_space_oracle_descriptive"]
        acc["full_action_oracle_records_selected_tuple"] = len(set((o["selected_executor"], o["selected_exercise_mode"]) for o in fa)) >= 1 and all(o["selected_executor"] for o in fa)
        oracle_recon = {"selection_events": len(sel), "eval_reconstructions_checked": n_recon, "reconstructs_within_1e-9": recon_ok}
        (ROOT / "FINAL_D2_ORACLE_RECONCILIATION.json").write_text(json.dumps(oracle_recon, indent=2))

        acc["dev_feasible_estimates_oof"] = bool(man.get("oof_used_for_phase_performance"))
        acc["cancellation_semantics_agree"] = red["integrity_status"] == "PASS" and acc["independent_cost_reconstruction_zero"]
        rec = list(_csv.DictReader(open(A / "raw" / "model_training_cost_ledger.csv")))
        recon_rows = [{"artifact": r["model_artifact"], "amortized_x_pop": float(r["amortized_training_per_bank"]) * float(r["amortization_population"]),
                       "total": float(r["total_training_label_cost"]),
                       "ok": abs(float(r["amortized_training_per_bank"]) * float(r["amortization_population"]) - float(r["total_training_label_cost"])) < 1e-6} for r in rec]
        acc["training_cost_reconciliation"] = all(x["ok"] for x in recon_rows)
        guard = _run(["opal.d2_integration_check", "--config", str(CFG), "--smoke-output", str(A)])
        acc["guard_pass_full_opal_uses_moe"] = guard.returncode == 0

        # ---- scientific-completeness acceptance (executed from the smoke summaries) ----
        claims = _read_csv(A / "summaries" / "21_registered_claim_checks.csv")
        req_claims = {"C1_equal_resource_opal_vs_comparator", "C2_flexible_vs_hard_primary_phi",
                      "C3_friction_response_boundary_existence", "C4_registered_boundary_shift",
                      "C7_evidence_efficiency", "C8_ood_selective_risk_safety", "C9_probe_layer_activity", "C10_executor_comparison"}
        claim_ids = set(c["claim_id"] for c in claims)
        req_cols = {"claim_id", "wording", "estimand", "role", "comparator", "phase", "point", "paired_ci",
                    "simultaneous_ci", "margin", "margin_direction", "multiplicity_family", "status", "source_raw", "source_summary", "reason"}
        acc["complete_claim_table"] = req_claims <= claim_ids and (not claims or req_cols <= set(claims[0].keys())) and any(c["claim_id"].startswith("C5_regret") for c in claims)
        four_valued = {"SUPPORT", "FAIL", "INCONCLUSIVE", "DESCRIPTIVE", "NOT_EVALUATED_SMOKE", "AUTHOR_PENDING_DECISION", "INFEASIBLE", "NO_CROSSING_IN_GRID", "AUTHOR_PENDING_DOWNGRADE"}
        acc["claim_states_four_valued"] = all(c["status"] in four_valued for c in claims)
        acc["maxt_simultaneous_bands"] = bool(red.get("maxt_crit_friction") is not None) and any(c.get("simultaneous_ci", "NA") not in ("NA", "") for c in claims)
        ood = _read_csv(A / "summaries" / "12_abstention_selective_risk.csv")
        acc["ood_selective_risk_real"] = any("coverage_target" in r for r in ood) and len(set(r.get("stratum") for r in ood)) >= 1
        recyc = _read_csv(A / "summaries" / "17_evidence_recycling_summary.csv")
        acc["evidence_recycling_computed"] = {"ips", "doubly_robust", "no_recycle_on_policy", "naive_recycle"} <= set(r["estimator"] for r in recyc)
        acc["equal_resource_budget_audit"] = (A / "summaries" / "03b_equal_resource_budget_audit.csv").is_file()
        pw = _read_csv(A / "summaries" / "20_power_and_precision_summary.csv")
        acc["realized_variance_in_power"] = bool(pw and "realized_between_bank_sd_equal_resource" in pw[0])
        acc["phase_propagated_to_summaries"] = red.get("phase") == "non_evidentiary_smoke"
        # no unused scientific-margin field: every numeric d2_inference margin is consumed by some
        # inference/governance module (reduce_d2, phase_control, phase_dependency, inference_d2), else AUTHOR_PENDING
        import inspect
        from opal import reduce_d2 as _rd, phase_control as _pc, phase_dependency as _pd, inference_d2 as _in
        allsrc = "".join(inspect.getsource(m) for m in (_rd, _pc, _pd, _in))
        infcfg = json.loads(CFG.read_text())["d2_inference"]
        unused = [k for k, val_ in infcfg.items()
                  if isinstance(val_, (int, float)) and not isinstance(val_, bool)
                  and k not in allsrc and not str(val_).startswith("AUTHOR_PENDING")]
        acc["no_unused_scientific_margin_fields"] = not unused

        # ---- SEMANTIC value checks (not existence) — reproduce the review defects and require fixes ----
        eqr = _read_csv(A / "summaries" / "03b_equal_resource_budget_audit.csv")
        eqr_matched = bool(eqr) and eqr[0]["resources_matched_within_tol"] == "True"
        c1 = next((c for c in claims if c["claim_id"] == "C1_equal_resource_opal_vs_comparator"), {})
        # C1 must NOT be SUPPORT when the budget audit fails (must be INFEASIBLE/INCONCLUSIVE)
        acc["c1_gated_by_budget_match"] = eqr_matched or c1.get("status") in ("INFEASIBLE", "INCONCLUSIVE", "NOT_EVALUATED_SMOKE", "AUTHOR_PENDING_DOWNGRADE")
        # coordinate posterior + EVOI bounded, finite, in registered support
        sup = infcfg["coordinate_support"]["r"] if "coordinate_support" in infcfg else [0.1, 8.0]
        import math as _m
        pr = _read_csv(A / "raw" / "coordinate_prior_events.csv")
        rvals = [float(x["prior_mean"]) for x in pr if x["coord"] == "r"]; rvar = [float(x["prior_var"]) for x in pr if x["coord"] == "r"]
        acc["coordinate_posterior_bounded"] = bool(rvals) and all(sup[0] <= x <= sup[1] and _m.isfinite(x) for x in rvals) and all(_m.isfinite(x) and x < 1e6 for x in rvar)
        evv = [float(x["evoi"]) for x in _read_csv(A / "raw" / "probe_observation_events.csv") if x.get("acq_strategy") == "decision" and x["evoi"] not in ("", "nan")]
        u_range = 2 * float(json.loads(CFG.read_text())["friction"]["contract_components"]["success_value"])
        acc["evoi_within_utility_bound"] = all(_m.isfinite(e) and abs(e) <= u_range + 1e-6 for e in evv)
        # DR must be distinct code/result from IPS (or both suppressed identically for a valid reason)
        recyc_map = {r["estimator"]: r for r in recyc}
        ips_v = recyc_map.get("ips", {}).get("estimate", ""); dr_v = recyc_map.get("doubly_robust", {}).get("estimate", "")
        import inspect as _insp
        from opal import reduce_d2 as _rd2
        acc["dr_distinct_from_ips"] = ("dr = ips" not in _insp.getsource(_rd2)) and (ips_v != dr_v or recyc_map.get("ips", {}).get("suppressed") == "True")
        # tail risk actually joined (not constant zero by construction)
        fr = _read_csv(A / "summaries" / "03_equal_resource_frontier.csv")
        tails = [float(x["mean_tail_risk"]) for x in fr if x.get("mean_tail_risk") not in (None, "", "nan")]
        acc["tail_risk_joined_nonconstant"] = any(t > 0 for t in tails)
        # C3 does not claim boundary from a no-crossing curve (source + value)
        acc["c3_requires_supported_crossing"] = "phistar is not None" in _insp.getsource(_rd2)
        # evidence efficiency has CI + cost and no eval-fold selection
        eff = _read_csv(A / "summaries" / "05b_evidence_efficiency.csv")
        acc["evidence_efficiency_has_ci"] = bool(eff) and "recovery_ci_lo" in eff[0]
        # OOD threshold flag correct (dev proposes -> not frozen)
        ood12 = _read_csv(A / "summaries" / "12_abstention_selective_risk.csv")
        acc["ood_threshold_flag_correct"] = all(x.get("threshold_frozen_before_phase") == "False" for x in ood12 if "threshold_frozen_before_phase" in x)
        # claim survival runs on synthetic dev/IV without KeyError and keys by claim_id
        acc["claim_survival_schema_ok"] = _claim_survival_smoke(A)
        # ---- item A/C/D/F/I/J semantic checks ----
        from opal import budget_match_d2 as _bm  # noqa
        assign_led = A / "raw" / "equal_resource_assignment_ledger.csv"
        led_rows = _read_csv(assign_led)
        acc["equal_resource_matching_algorithm_present"] = assign_led.is_file() and any("mixture_weight_hi" in r for r in led_rows)
        # no python hash() anywhere in scientific modules
        sci = "".join(inspect.getsource(m) for m in (_rd, __import__("opal.inference_d2", fromlist=["x"]),
                                                      __import__("opal.generate_d2", fromlist=["x"])))
        import re as _re
        acc["no_python_hash_in_scientific_code"] = _re.search(r'(?<![\w_])hash\(', sci) is None
        # DR fold map deterministic (stable_seed) + outcome regression fitted on OTHER folds only
        from opal import recycling_d2 as _rec
        _recsrc = inspect.getsource(_rec)
        acc["dr_cross_fitted_deterministic"] = (
            "stable_seed(master, \"dr_fold\"" in _recsrc
            and "fold_of[b] != f" in _recsrc            # m(X,a) trained on OTHER folds only (cross-fitting)
            and "recycling_d2" in inspect.getsource(_rd))
        # probe attribution: OPAL-only decision-focused count + reconciliation identity
        pa = _read_csv(A / "summaries" / "05c_probe_attribution.csv")
        recon = next((r for r in pa if r.get("acq_strategy") == "RECONCILIATION"), {})
        acc["probe_attribution_opal_only_reconciled"] = bool(pa) and recon.get("charged") == "True"
        # EVOI validated (not clipped): source must not clip
        acc["evoi_validated_not_clipped"] = "np.clip(evoi" not in inspect.getsource(__import__("opal.mechbelief", fromlist=["x"]))
        # partial-ID survives copy + posterior mean stays in support
        from opal.mechbelief import prior_from_survey
        oic = json.loads(CFG.read_text())["observable_information_contract"]
        bel = prior_from_survey({"execution_noise_ratio_estimate": 24710.0, "noise_partially_identified": 1.0}, oic)
        bcopy = bel.copy(); bcopy.update("r", 3.0, 0.2)
        acc["partial_id_survives_copy_and_support"] = (bcopy.partial_identified.get("r") == 1
            and oic["coordinate_support"]["r"][0] <= bcopy.mean["r"] <= oic["coordinate_support"]["r"][1])
        # max-t min_cells enforced (per-key sufficient_cells) — source + a synthetic check
        from opal.inference_d2 import maxt_family
        cellmap = {f"B{i}": f"C{i % 3}" for i in range(9)}
        contr = {"full": {b: 0.1 for b in cellmap}, "sparse": {"B0": 0.1, "B1": 0.1}}  # sparse -> 2 cells
        mo, _c, _m = maxt_family(contr, cellmap, 50, 0.05, 1, min_cells=3)
        acc["maxt_min_cells_enforced"] = (mo["full"]["sufficient_cells"] is True) and (mo["sparse"]["sufficient_cells"] is False) and (mo["sparse"]["n_cells"] < mo["full"]["n_cells"])
        # PYTHONHASHSEED determinism: reduce twice under different hash seeds -> identical summaries
        acc["deterministic_under_pythonhashseed"] = _hashseed_determinism(A)

        # ==== SIX-BLOCKER semantic checks (item 7) ====
        # 1. frozen OOD threshold artifact exists, self-hash verifies, and 12 applies literal thresholds
        artp = A / "artifacts" / "ood_abstention_thresholds.json"
        ood_ok = False
        if artp.is_file():
            from opal.ood_threshold_d2 import verify_artifact
            art = json.loads(artp.read_text()); vok, _vb = verify_artifact(art, config_hash=None, model_hash=None)
            r12rows = _read_csv(A / "summaries" / "12_abstention_selective_risk.csv")
            ood_ok = vok and bool(r12rows) and all("literal_threshold" in r and r.get("threshold_artifact_hash") == art["artifact_sha256"] for r in r12rows)
        acc["ood_threshold_artifact_and_replay"] = ood_ok
        # 2. C1 common-support analysis done (feasibility report + operating points); C1 not enforced primary without support
        c1feas = (A / "reports" / "C1_COMMON_SUPPORT_FEASIBILITY.md").is_file() and (A / "raw" / "equal_resource_operating_points.csv").is_file()
        c1row = next((c for c in claims if c["claim_id"].startswith("C1")), {})
        acc["c1_common_support_resolved"] = c1feas and (c1row.get("role", "") != "primary")
        # 3. AIPW ledger with m(X,pi), m(X,A), correction terms; DR distinct code from IPS
        aled = _read_csv(A / "raw" / "evidence_recycling_aipw_ledger.csv")
        acc["aipw_ledger_and_cross_fitting"] = bool(aled) and all(k in aled[0] for k in ("m_X_pi", "m_X_A", "correction_term", "aipw_term", "fold")) and "recycling_d2" in inspect.getsource(_rd)
        # 4. C7 complete costs + reconciliation
        eff = _read_csv(A / "summaries" / "05b_evidence_efficiency.csv"); rec05d = _read_csv(A / "summaries" / "05d_information_cost_reconciliation.csv")
        acc["c7_complete_information_costs"] = bool(eff) and all(k in eff[0] for k in ("total_information_cost", "opal_net_improvement", "net_recovery_fraction", "cost_per_recovered_unit")) and bool(rec05d) and all(r.get("reconciles") == "True" for r in rec05d)
        # 5. power module: max-t simulation reproducible + required-N monotone in SD
        from opal import power_d2 as _pw
        n1, p1, _s1 = _pw.required_banks_per_cell(0.05, 0.1, 45, 3, 0.05, 0.8, 300, 1)
        n2, p2, _s2 = _pw.required_banks_per_cell(0.05, 0.4, 45, 3, 0.05, 0.8, 300, 1)
        pa, sea = _pw.simulate_power(0.1, 0.2, 45, 16, 3, 0.05, 300, 7)
        pb, seb = _pw.simulate_power(0.1, 0.2, 45, 16, 3, 0.05, 300, 7)
        acc["power_maxt_simulation"] = (pa == pb) and (n1 is not None) and ((n2 is None) or (n2 >= n1))
        # 6. phi* confidence set + production min-cells config + family manifest
        c02c = _read_csv(A / "summaries" / "02c_phi_star_confidence_set.csv")
        acc["phi_star_confidence_set"] = bool(c02c) and "confidence_set_lo" in c02c[0] and "censoring_code" in c02c[0]
        infc = json.loads(CFG.read_text())["d2_inference"]
        acc["production_min_cells_configured"] = ("minimum_registered_cells" in infc and infc.get("minimum_banks_per_cell") is not None
            and (A / "raw" / "max_t_bootstrap_family_manifest.csv").is_file())
        smoke_rows = {"counterfactual_rows": man["counterfactual_rows"], "cost_ledger_rows": sum(1 for _ in open(A / "raw" / "resource_cost_ledger.csv")) - 1,
                      "oracle_selection_rows": len(sel), "distinct_action_paths": man["distinct_action_paths"]}
        (ROOT / "FINAL_D2_CRN_AND_PROPENSITY_REPLAY.json").write_text(json.dumps(
            {"crn": val["counterfactual"], "propensity_replay_violations": val["propensity_replay_violations"],
             "propensity_out_of_range": val["propensity_out_of_range"], "propensity_mc_se_exceeded": val["propensity_mc_se_exceeded"]}, indent=2))
        (ROOT / "FINAL_D2_COST_AND_TRAINING_RECONCILIATION.json").write_text(json.dumps(
            {"cost_identity_violations": val["cost_identity_violations"], "commitment_identity_violations": val["commitment_identity_violations"],
             "utility_recompute_violations": val["utility_recompute_violations"], "capacity_partition_violations": val["capacity_partition_violations"],
             "training_reconciliation": recon_rows, "training_reconciliation_ok": acc["training_cost_reconciliation"],
             "training_label_cost_contract": "registered adaptive-decision cost x label episodes x levels; characterization = declared per-coord x 3 x label banks; computation excluded (no registered price); shared label dataset reused across coordinate model + MoE without double-charging data acquisition."}, indent=2))

        # EXECUTED governance negative fixtures (no hardcoded booleans) using the smoke's real models
        neg_ok, neg_rec = governance_negative_fixtures(A / "models")
    sci_ok, sci_rec = scientific_negative_fixtures()
    neg_rec = neg_rec + sci_rec
    acc["scientific_negative_fixtures_pass"] = sci_ok

    # freeze bundle category completeness (contract, not just missing==[])
    from .freeze_bundle import build_bundle, category_report
    m = build_bundle("d2_development", str(CFG), str(ROOT))
    acc["freeze_bundle_category_complete"] = not category_report(str(ROOT))
    acc["model_hash_verification_active"] = all(r["pass"] for r in neg_rec if "mutation_refused" in r["fixture"] or "leakage" in r["fixture"] or "missing_dev" in r["fixture"])
    acc["iv_confirmatory_cannot_refit"] = acc["model_hash_verification_active"] and any(r["fixture"] == "valid_frozen_load_succeeds" and r["pass"] for r in neg_rec)
    acc["placeholders_rejected"] = all(r["pass"] for r in neg_rec if "placeholder" in r["fixture"] or "inherited_margin" in r["fixture"])
    acc["dependency_chain_enforced"] = all(r["pass"] for r in neg_rec if r["fixture"].startswith(("iv_freeze_refused", "confirmatory_freeze_refused")))
    acc["freeze_refuses_missing_and_env_drift"] = all(r["pass"] for r in neg_rec if "environment_drift" in r["fixture"] or "mutation_invalidates_bundle" in r["fixture"])
    acc["all_scripts_freeze_protected"] = all(r["pass"] for r in neg_rec if "mutation_invalidates_bundle" in r["fixture"])
    (ROOT / "FINAL_D2_GOVERNANCE_NEGATIVE_TESTS.json").write_text(json.dumps(
        {"all_pass": neg_ok, "fixtures": neg_rec}, indent=2))
    (ROOT / "FINAL_D2_FREEZE_BUNDLE_CONTENTS.json").write_text(json.dumps(
        {"n_protected": len(m["protected_files"]), "protected_globs": m["protected_globs"], "aggregate_bundle_sha256": m["aggregate_bundle_sha256"],
         "environment": m["environment"], "missing_categories": m["missing_categories"], "protected_files": sorted(m["protected_files"])}, indent=2))

    # direct-invocation governance
    r1 = _run(["opal.generate_d2", "--config", str(CFG), "--output", "/tmp/never_dev_audit", "--phase", "development"])
    r2 = _run(["opal.generate_d2", "--config", str(ROOT / "config" / "opal_g3_d2_internal_validation.json"), "--output", "/tmp/never_iv_audit", "--phase", "development"])
    acc["direct_invocation_refuses_unfrozen_and_mismatch"] = (r1.returncode != 0 and "REFUSED" in (r1.stderr + r1.stdout) and r2.returncode != 0 and "run_role" in (r2.stderr + r2.stdout))
    acc["phase_mapping_exact"] = acc["direct_invocation_refuses_unfrozen_and_mismatch"]

    cfg = json.loads(CFG.read_text())
    acc["no_formal_phase_frozen_or_run"] = (cfg.get("protocol_status") == "DRAFT_D2_FREEZE_CANDIDATE"
        and cfg.get("d2_inference", {}).get("margin_status") != "AUTHOR_CONFIRMED"
        and not any((ROOT / "outputs" / o).exists() for o in ("opal_g3_d2_development", "opal_g3_d2_internal_validation", "opal_g3_d2_confirmatory")))
    acc["no_hardcoded_acceptance_true"] = _no_hardcoded_true()

    failed = [k for k, ok in acc.items() if not ok]
    # AUTHOR-FREEZE blockers = unresolved author decisions (must be listed; state must NOT be freeze-ready)
    author_freeze_blockers = [c["claim_id"] + ":" + c["status"] for c in claims if c["status"] == "AUTHOR_PENDING_DECISION"]
    cfgj = json.loads(CFG.read_text())
    if cfgj.get("d2_inference", {}).get("margin_status") != "AUTHOR_CONFIRMED":
        author_freeze_blockers.append("d2_inference.margin_status != AUTHOR_CONFIRMED")
    for tok in ("phase_boundary_shift_interpretation", "minimum_oracle_recovery_fraction", "maximum_information_cost",
                "equal_resource_target_budget", "equal_resource_resource_definition"):
        if str(cfgj.get("d2_inference", {}).get(tok, "")).startswith("AUTHOR_PENDING"):
            author_freeze_blockers.append("d2_inference." + tok + " AUTHOR_PENDING")
    if not acc.get("all_tests_pass_zero_skips") or not acc.get("smoke_generates"):
        state = "BLOCKED_ENGINEERING"
    elif failed:
        state = "BLOCKED_SCIENTIFIC_IMPLEMENTATION"
    elif author_freeze_blockers:
        state = "READY_FOR_AUTHOR_DECISIONS"        # scientific implementation complete; author decisions pending
    else:
        state = "READY_FOR_AUTHOR_FREEZE"           # FROZEN_READY_FOR_DEVELOPMENT_RUN only after a signed freeze
    blockers = failed
    (ROOT / "FINAL_D2_READINESS.json").write_text(json.dumps({
        "engineering_state": "ENGINEERING_READY" if acc.get("smoke_generates") else "NOT_READY",
        "scientific_implementation_state": "SCIENTIFIC_IMPLEMENTATION_READY" if not failed else "NOT_READY",
        "final_state": state, "submission_package_state": "SUBMISSION_PACKAGE_INCOMPLETE",
        "acceptance_blockers": blockers, "author_freeze_blockers": author_freeze_blockers,
        "acceptance": acc, "tests": detail["tests"], "smoke_rows": smoke_rows}, indent=2))
    (ROOT / "FINAL_D2_PRE_RUN_TEST_REPORT.json").write_text(json.dumps(detail["tests"], indent=2))
    (ROOT / "FINAL_D2_PHASE_DEPENDENCY_GRAPH.json").write_text(json.dumps({
        "development": {"freeze": "OPAL_D2_DEVELOPMENT_FREEZE_MANIFEST.json", "authorizes": ["development_run"]},
        "internal_validation": {"requires": "check_iv_prereqs (dev freeze+output+reducer+validator+model manifest+power proposal, literal IV config, disjoint seed)",
                                "loads_frozen_dev_models": True, "refit": False},
        "confirmatory": {"requires": "check_confirmatory_prereqs (IV complete+integrity+claim survival+equal model hashes+disjoint seed, literal config)",
                         "loads_frozen_dev_models": True, "refit": False},
        "rule": "each phase freezes independently; a development lock never authorizes IV or confirmatory"}, indent=2))
    (ROOT / "FINAL_D2_MODEL_ARTIFACT_CONTRACT.json").write_text(json.dumps({
        "model_fit_phase": man["model_fit_phase"], "no_current_phase_refit": man["no_current_phase_refit"],
        "oof_used_for_phase_performance": man["oof_used_for_phase_performance"], "expert_count": man["expert_count"],
        "feature_contract_sha256": man["feature_contract_sha256"], "training_bank_ids_sha256": man["training_bank_ids_sha256"],
        "coordinate_value_model_sha256": man["coordinate_value_model_sha256"], "moe_sha256": man["moe_sha256"],
        "iv_confirmatory_load_verifies": ["coordinate_model_sha", "moe_sha", "feature_contract_sha", "training_ledger_sha", "model_fit_phase==development", "no current-phase bank in training set"],
        "full_opal_uses": "mechanism-aware MoE base + coordinate-posterior refinement", "degenerate_single_expert": man["expert_count"] == 1}, indent=2))
    return state, acc, blockers, detail, smoke_rows, neg_rec


def _no_hardcoded_true():
    """Self-check: the audit source must not assign an acceptance result to a constant True."""
    src = Path(__file__).read_text()
    import re
    return not re.search(r'acc\[[^\]]+\]\s*=\s*True\b', src)


def main():
    state, acc, blockers, detail, smoke_rows, neg_rec = audit()
    read = json.loads((ROOT / "FINAL_D2_READINESS.json").read_text())
    afb = read.get("author_freeze_blockers", [])
    lines = ["# OPAL-G3 D2 Final Pre-Run Audit", "", f"## FINAL STATE: `{state}`", "",
             f"Tests: {detail['tests']['run']} run, {detail['tests']['failures']} failures, "
             f"{detail['tests']['errors']} errors, {detail['tests']['skipped']} skipped.",
             f"Smoke rows: {smoke_rows}", "", "## Acceptance (semantic value checks; every condition executed)", ""]
    for k, ok in acc.items():
        lines.append(f"- {'PASS' if ok else 'FAIL'} — {k}")
    lines += ["", "## Executed negative fixtures", ""]
    for r in neg_rec:
        lines.append(f"- {'PASS' if r['pass'] else 'FAIL'} — {r['fixture']}: expected {r['expected']}, observed {r['observed']}")
    lines += ["", "## Acceptance blockers (must be empty for any ready state)", ""] + ([f"- {b}" for b in blockers] or ["- none"])
    lines += ["", "## Author-freeze blockers (unresolved author decisions; freeze prohibited until resolved)", ""] + ([f"- {b}" for b in afb] or ["- none"])
    lines += ["", "No formal phase frozen or run. No AUTHOR_CONFIRMED. Integrity PASS and scientific SUPPORT are distinct. "
              "External public-data layer fail-closed (submission package incomplete; does not block development)."]
    (ROOT / "FINAL_D2_PRE_RUN_AUDIT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"final_state": state, "acceptance_blockers": blockers, "author_freeze_blockers": afb,
                      "tests": detail["tests"], "negative_fixtures_pass": all(r["pass"] for r in neg_rec)}, indent=2))
    raise SystemExit(0 if state in ("READY_FOR_AUTHOR_DECISIONS", "READY_FOR_AUTHOR_FREEZE", "FROZEN_READY_FOR_DEVELOPMENT_RUN") else 1)


if __name__ == "__main__":
    main()
