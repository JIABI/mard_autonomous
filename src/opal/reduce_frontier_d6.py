"""OPAL-FRONTIER G3-D6 Corrigendum V1 — production reducer (implementation).

Recomputes everything from the RAW ledgers (never copies a design/certification PASS field): the per-campaign
diagnostic score is rebuilt from the bank-level greedy deltas; the order-statistic threshold is selected on the
tuning scores; the risk-lock and NULL-validation exact-CP UCBs and the POSITIVE sensitivity interval are
recomputed. Emits summary CSVs 01-10 and report JSONs 00-10. The primary claim status is one of
SUPPORTED / NOT_SUPPORTED / NOT_EVALUABLE_LOCK_FALLBACK / INVALID_IMPLEMENTATION. Sensitivity is estimation-only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from opal import frontier_d6_common as D6
from opal import frontier_d5_common as FC


def _scores_from_banks(raw):
    """Recompute each campaign's diagnostic score = mean greedy delta over its 200 banks (from the raw
    potential-outcome ledger), and return {partition: {campaign_id: score}} keyed by generation order."""
    po = FC.read_csv(raw / "potential_outcome_ledger.csv")
    agg = defaultdict(lambda: [0.0, 0])
    part_of = {}
    for r in po:
        cid = r["campaign_id"]; agg[cid][0] += float(r["greedy_delta"]); agg[cid][1] += 1
        part_of[cid] = r["partition"]
    scores = {}
    for cid, (s, n) in agg.items():
        scores[cid] = (s / n, n, part_of[cid])
    return scores


def _partition_scores(raw):
    scores = _scores_from_banks(raw)
    by = defaultdict(list)
    for cid, (sc, n, part) in scores.items():
        by[part].append((cid, sc, n))
    # keep a stable order by campaign_id for determinism
    for p in by:
        by[p].sort(key=lambda x: x[0])
    return by, scores


def reduce_run(output_dir, frozen_tau=None):
    """Phase-aware reduction. SMOKE is self-contained (tuning->lock->validation->sensitivity). CALIBRATION uses
    only tuning + risk-lock (status NOT_EVALUATED_CALIBRATION + a calibration_lock_status). INDEPENDENT_VALIDATION
    uses the SINGLE tau frozen by a successful calibration (`frozen_tau`) and never re-selects a threshold."""
    out = Path(output_dir); raw = out / "raw"
    summ = out / "summary"; rep = out / "reports"
    summ.mkdir(parents=True, exist_ok=True); rep.mkdir(parents=True, exist_ok=True)
    meta = FC.load_json(out / "generate_meta.json")
    role = meta["run_role"]
    by, scores = _partition_scores(raw)

    # bank-count integrity: every campaign has exactly 200 banks
    bad_banks = [cid for cid, (_, n, _) in scores.items() if n != D6.BANKS_PER_CAMPAIGN]
    invalid = len(bad_banks) > 0

    tune = [s for _, s, _ in by.get("NULL_TUNING", [])]
    lock = [s for _, s, _ in by.get("NULL_RISK_LOCK", [])]
    nval = [s for _, s, _ in by.get("NULL_VALIDATION", [])]
    pval = [s for _, s, _ in by.get("POSITIVE_VALIDATION", [])]
    kmax_tune = None
    calibration_lock_status = None

    if role == "INDEPENDENT_VALIDATION":
        # the ONLY tau is the one frozen by a successful calibration; NEVER re-selected here
        tau = frozen_tau
        feasible = tau is not None
        lock_res = None
        active = feasible
        fallback = False
        nv_res = D6.null_validation(nval, tau) if (feasible and nval) else None
        sens = D6.positive_sensitivity(pval, tau) if (feasible and pval) else None
        if invalid or tau is None or nv_res is None:
            status = "INVALID_IMPLEMENTATION"
        else:
            status = "SUPPORTED" if nv_res["risk_controlled"] else "NOT_SUPPORTED"
    elif role == "CALIBRATION":
        tau, kmax_tune, feasible = D6.select_tau(tune) if tune else (None, None, False)
        lock_res = D6.risk_lock(lock, tau) if (feasible and lock) else None
        active = bool(lock_res and lock_res["active_diagnostic"])
        calibration_lock_status = "CALIBRATION_LOCK_PASSED" if active else "CALIBRATION_LOCK_FAILED_FALLBACK"
        fallback = not active
        nv_res = None
        sens = None
        status = "INVALID_IMPLEMENTATION" if (invalid or not feasible) else "NOT_EVALUATED_CALIBRATION"
    else:   # SMOKE (self-contained mechanical check)
        tau, kmax_tune, feasible = D6.select_tau(tune) if tune else (None, None, False)
        lock_res = D6.risk_lock(lock, tau) if (feasible and lock) else None
        active = bool(lock_res and lock_res["active_diagnostic"])
        fallback = bool(lock_res is not None and not active) or (not feasible)
        nv_res = D6.null_validation(nval, tau) if (active and nval) else None
        sens = D6.positive_sensitivity(pval, tau) if (active and pval) else None
        if invalid:
            status = "INVALID_IMPLEMENTATION"
        elif fallback:
            status = "NOT_EVALUABLE_LOCK_FALLBACK"
        elif nv_res is None:
            status = "INVALID_IMPLEMENTATION"
        else:
            status = "SUPPORTED" if nv_res["risk_controlled"] else "NOT_SUPPORTED"

    thr_manifest = {"schema": "D6_THRESHOLD_FREEZE_MANIFEST", "run_role": role, "n_tune": len(tune),
                    "kmax_tune": kmax_tune, "tau": tau, "tuning_feasible": feasible,
                    "tau_source": ("calibration_freeze" if role == "INDEPENDENT_VALIDATION" else "TUNING_SCORE_ORDER_STATISTIC_CLASS"),
                    "class": "TUNING_SCORE_ORDER_STATISTIC_CLASS",
                    "tau_hash": (FC.sha_obj({"tau": tau}) if tau is not None else None),
                    "positive_or_lock_used_in_tuning": False,
                    "select_tau_called_in_validation": False}

    # ---- summaries ----
    FC.write_csv(summ / "01_threshold_selection.csv", [{"n_tune": len(tune), "kmax_tune": kmax_tune, "tau": tau,
                 "tuning_feasible": feasible, "class": "order_statistic", "used_positive_or_lock": False}])
    FC.write_csv(summ / "02_risk_lock.csv", [lock_res or {"n": len(lock), "k": None, "ucb": None,
                 "active_diagnostic": False, "fallback": ("NO_TUNING_TAU" if not feasible else "ALWAYS_FIXED_K")}])
    FC.write_csv(summ / "03_null_risk_primary.csv", [nv_res or {"n": len(nval), "k": None, "ucb": None,
                 "risk_controlled": None, "note": "active_diagnostic=false" if not active else "no_null_validation"}])
    FC.write_csv(summ / "04_positive_sensitivity.csv", [sens or {"n": len(pval), "point": None, "ci_halfwidth": None,
                 "role": "ESTIMATION_ONLY", "status": ("NOT_EVALUATED_ACTIVE_POLICY_DISABLED" if not active else "n/a")}])
    FC.write_csv(summ / "05_fallback_status.csv", [{"fallback": fallback, "active_diagnostic": active,
                 "reason": ("NO_TUNING_TAU" if not feasible else ("LOCK_UCB_ABOVE_TARGET" if fallback else "NONE")),
                 "calibration_lock_status": calibration_lock_status, "K_when_disabled": D6.K0,
                 "second_tau_tried": False}])
    FC.write_csv(summ / "06_partition_and_unit_audit.csv", [{"partition": p, "n_fixtures": len(by.get(p, [])),
                 "campaigns": len(by.get(p, [])), "banks": len(by.get(p, [])) * D6.BANKS_PER_CAMPAIGN,
                 "m_primary": D6.M_PRIMARY, "banks_per_campaign": D6.BANKS_PER_CAMPAIGN,
                 "cp_n_equals_fixtures": True} for p in D6.PARTITIONS])
    FC.write_csv(summ / "07_opportunity_truth_strata.csv", [{"partition": p, "regime": D6.PARTITION_REGIME[p],
                 "oracle_fixed_K": 1, "n": len(by.get(p, []))} for p in D6.PARTITIONS])
    allsc = [s for _, s, _ in sum((by.get(p, []) for p in D6.PARTITIONS), [])]
    FC.write_csv(summ / "08_score_distribution.csv", [{"partition": p, "n": len(by.get(p, [])),
                 "min": (min(s for _, s, _ in by[p]) if by.get(p) else None),
                 "max": (max(s for _, s, _ in by[p]) if by.get(p) else None),
                 "mean": (sum(s for _, s, _ in by[p]) / len(by[p]) if by.get(p) else None)} for p in D6.PARTITIONS])
    FC.write_csv(summ / "09_primary_claim_status.csv", [{"binding_claim": "PC1_D6_NULL_RISK_CONTROL",
                 "status": status, "tau": tau, "null_val_ucb": (nv_res["ucb"] if nv_res else None),
                 "fpr_target": D6.FPR_TARGET, "risk_alpha": D6.RISK_ALPHA, "evidentiary": meta["evidentiary"]}])
    FC.write_csv(summ / "10_cost_and_resource_summary.csv", [{"total_fixtures": meta["total_fixtures"],
                 "total_campaigns": meta["total_fixtures"], "total_banks": meta["total_banks"],
                 "banks_per_campaign": D6.BANKS_PER_CAMPAIGN}])

    # ---- reports ----
    FC.write_json(rep / "00_run_status.json", {"study_id": D6.STUDY_ID, "run_role": meta["run_role"],
                  "evidentiary": meta["evidentiary"], "primary_claim_status": status,
                  "calibration_lock_status": calibration_lock_status,
                  "active_diagnostic": active, "fallback": fallback,
                  "experiment_run_permitted": False})
    FC.write_json(rep / "01_frozen_contract.json", {"frozen_config_sha256": FC.sha_file(D6.FROZEN_CONFIG),
                  "frozen_score_source_sha256": D6.frozen_score_hash(), "K0": D6.K0, "risk_alpha": D6.RISK_ALPHA,
                  "fpr_target": D6.FPR_TARGET, "m_primary": D6.M_PRIMARY, "banks_per_campaign": D6.BANKS_PER_CAMPAIGN,
                  "n_pos_cal": D6.N_POS_CAL, "primary_unit": "distinct_fixture_one_fresh_campaign"})
    FC.write_json(rep / "02_seed_and_rng_provenance.json", {"seed_derivation": "SHA-256 (public smoke) / "
                  "HMAC-SHA256 (secret formal); no python hash(); no plaintext seed persisted",
                  "streams": FC.read_csv(raw / "seed_derivation_audit.csv")})
    FC.write_json(rep / "03_threshold_freeze_manifest.json", thr_manifest)
    FC.write_json(rep / "04_primary_claim.json", {"binding_claim": "PC1_D6_NULL_RISK_CONTROL", "status": status,
                  "tau": tau, "null_validation": nv_res, "cp_n_is_distinct_fixtures": True,
                  "cp_n": (nv_res["n"] if nv_res else None)})
    FC.write_json(rep / "05_sensitivity_estimation.json", {"role": "ESTIMATION_ONLY", "binding_threshold": None,
                  "sensitivity": sens, "status": ("NOT_EVALUATED_ACTIVE_POLICY_DISABLED" if (not active) else "ESTIMATED")})
    FC.write_json(rep / "06_fallback_and_adverse_status.json", {"fallback": fallback, "active_diagnostic": active,
                  "calibration_lock_status": calibration_lock_status,
                  "null_risk_when_disabled": (0.0 if not active else None), "second_tau_tried": False,
                  "re_tuned_after_lock": False, "lock_k": (lock_res["k"] if lock_res else None),
                  "lock_ucb": (lock_res["ucb"] if lock_res else None)})
    FC.write_json(rep / "07_data_flow_audit.json", {"observable_inputs": ["signal_observable"],
                  "decision_inputs": ["signal_observable", "frozen_global_model", "planning_noise"],
                  "evaluation_only": ["need_latent", "success_chosen", "success_K0", "truenet_chosen", "truenet_K0",
                                      "greedy_delta", "G_M"], "oracle_feature_in_decision": False,
                  "score_recomputed_from_banks": True, "bad_bank_count_campaigns": len(bad_banks)})
    FC.write_json(rep / "08_immutability_recheck.json", _immutability())
    outputs = {p.name: FC.sha_file(p) for p in sorted(summ.glob("*.csv")) + sorted(rep.glob("0*.json"))}
    FC.write_json(rep / "09_output_manifest.json", {"schema": "D6_OUTPUT_MANIFEST", "run_role": meta["run_role"],
                  "evidentiary": meta["evidentiary"], "raw_hashes": {p.name: FC.sha_file(p) for p in sorted(raw.glob("*.csv"))},
                  "summary_report_hashes": outputs, "generate_meta_sha256": FC.sha_file(out / "generate_meta.json"),
                  "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    FC.write_json(rep / "10_validation_report.json", {"reduced_status": status, "invalid_implementation": invalid,
                  "note": "validate_frontier_d6.py is the authoritative validator; it recomputes independently"})
    return {"status": status, "run_role": role, "active_diagnostic": active, "fallback": fallback, "tau": tau,
            "tau_hash": thr_manifest["tau_hash"], "kmax_tune": kmax_tune,
            "calibration_lock_status": calibration_lock_status,
            "lock_k": (lock_res["k"] if lock_res else None), "lock_ucb": (lock_res["ucb"] if lock_res else None),
            "n_tune": len(tune), "n_lock": len(lock), "n_nval": len(nval), "n_pval": len(pval),
            "null_val_ucb": (nv_res["ucb"] if nv_res else None), "null_val_k": (nv_res["k"] if nv_res else None),
            "null_val_n": (nv_res["n"] if nv_res else None), "risk_controlled": (nv_res["risk_controlled"] if nv_res else None),
            "sensitivity_point": (sens["point"] if sens else None),
            "sensitivity_ci_halfwidth": (sens["ci_halfwidth"] if sens else None),
            "invalid_implementation": invalid, "evidentiary": meta["evidentiary"]}


def _immutability():
    from opal import corrective_reanalysis_v1 as CR
    base = D6.ROOT / "governance" / "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_BASELINE_V1.json"
    drift = []
    if base.is_file():
        snap = FC.load_json(base)
        drift = [rel for rel, h in snap["files"].items()
                 if (not (D6.ROOT / rel).is_file() or FC.sha_file(D6.ROOT / rel) != h)]
    return {"protected_history_changed_files": len(drift), "changed": drift[:20],
            "d5_dev_raw_changed": CR.verify_source_unchanged()["source_raw_changed_files"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    r = reduce_run(a.output_dir)
    print(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
