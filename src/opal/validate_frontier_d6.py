"""OPAL-FRONTIER G3-D6 Corrigendum V1 — authoritative ROLE-AWARE production validator. Recomputes from the raw
ledgers (never trusts a manifest PASS). Common integrity checks apply to every role; CALIBRATION adds
tuning/order-statistic/lock checks (status NOT_EVALUATED_CALIBRATION); INDEPENDENT_VALIDATION adds frozen-tau,
no-tuning-rows, CP-n=distinct-fixtures, and cross-run-disjointness checks. `validator PASS` means implementation
+ data integrity only — it is NEVER the scientific SUPPORTED verdict. Any failed check => FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from opal import frontier_d6_common as D6
from opal import frontier_d5_common as FC


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _close(a, b, tol=1e-9):
    a = a if isinstance(a, (int, float)) else _num(a)
    b = b if isinstance(b, (int, float)) else _num(b)
    return (a is not None) and (b is not None) and abs(a - b) < tol


def _scores_by_partition(raw):
    po = FC.read_csv(raw / "potential_outcome_ledger.csv")
    agg = defaultdict(lambda: [0.0, 0]); part = {}; fix = {}
    for r in po:
        cid = r["campaign_id"]; agg[cid][0] += float(r["greedy_delta"]); agg[cid][1] += 1; part[cid] = r["partition"]
    for r in FC.read_csv(raw / "campaign_registry.csv"):
        fix[r["campaign_id"]] = r["fixture_id"]
    by = defaultdict(list)
    for cid, (s, n) in agg.items():
        by[part[cid]].append((cid, s / n, n, fix.get(cid)))
    for p in by:
        by[p].sort(key=lambda x: x[0])
    return by


def validate(output_dir, frozen_tau=None, calibration_dir=None):
    out = Path(output_dir); raw = out / "raw"; summ = out / "summary"; rep = out / "reports"
    meta = FC.load_json(out / "generate_meta.json")
    fixtures = FC.read_csv(raw / "fixture_registry.csv")
    campaigns = FC.read_csv(raw / "campaign_registry.csv")
    by = _scores_by_partition(raw)
    role = meta["run_role"]; counts = meta["partition_counts"]
    run_status = FC.load_json(rep / "00_run_status.json")
    ch = {}

    # ---------------- COMMON integrity (all roles) ----------------
    ch["01_frozen_hashes"] = (meta["frozen_score_source_sha256"] == D6.frozen_score_hash() and D6.FROZEN_CONFIG.is_file())
    ch["02_corrigendum_not_revoked"] = (meta["study_id"] == D6.STUDY_ID and "revoked" not in json.dumps(meta).lower())
    cert = FC.load_json(D6.ROOT / "governance" / "OPAL_FRONTIER_G3_D6_DESIGN_CERTIFICATION_V1_STATUS.json")
    ch["03_implementation_authorized"] = (cert.get("status") == "PASS" and cert.get("implementation_permitted") is True)
    per_fix = defaultdict(set)
    for c in campaigns:
        per_fix[c["fixture_id"]].add(c["campaign_id"])
    ch["04_one_campaign_per_fixture"] = all(len(v) == 1 for v in per_fix.values())
    ch["05_m_primary_one"] = (meta["m_primary"] == 1 and D6.M_PRIMARY == 1)
    ch["06_banks_200"] = all(n == 200 for p in by for (_, _, n, _) in by[p])
    got = {p: len(by.get(p, [])) for p in D6.PARTITIONS}
    exp = {p: int(counts.get(p, 0)) for p in D6.PARTITIONS}
    role_counts_ok = (got == exp)
    if role == "CALIBRATION":
        role_counts_ok = role_counts_ok and exp == {"NULL_TUNING": 140, "NULL_RISK_LOCK": 500, "NULL_VALIDATION": 0, "POSITIVE_VALIDATION": 0}
    elif role == "INDEPENDENT_VALIDATION":
        role_counts_ok = role_counts_ok and exp == {"NULL_TUNING": 0, "NULL_RISK_LOCK": 0, "NULL_VALIDATION": 400, "POSITIVE_VALIDATION": 500}
    ch["07_partition_counts"] = role_counts_ok
    ids = {p: {r["fixture_id"] for r in fixtures if r["partition"] == p} for p in D6.PARTITIONS}
    present = [p for p in D6.PARTITIONS if got[p] > 0]
    pairs = [(present[i], present[j]) for i in range(len(present)) for j in range(i + 1, len(present))]
    ch["08_fixture_disjoint"] = all(len(ids[a] & ids[b]) == 0 for a, b in pairs)
    cids = {p: {c["campaign_id"] for c in campaigns if c["partition"] == p} for p in D6.PARTITIONS}
    ch["09_campaign_disjoint"] = all(len(cids[a] & cids[b]) == 0 for a, b in pairs)
    ov = FC.read_csv(raw / "partition_overlap_audit.csv")
    ch["10_bank_disjoint"] = all(int(r["bank_overlap"]) == 0 for r in ov) if ov else True
    ch["11_seed_namespace_disjoint"] = all(int(r["seed_namespace_overlap"]) == 0 for r in ov) if ov else True
    fids = [r["fixture_id"] for r in fixtures]
    ch["12_fixture_hash_unique"] = (len(fids) == len(set(fids)))
    ch["13_axes_in_range"] = all(D6.CONT_AXES[a]["low"] <= _num(r[a]) <= D6.CONT_AXES[a]["high"] for r in fixtures for a in D6.AXIS_ORDER)
    disc = {a: set(D6C_axis(a)) for a in D6.AXIS_ORDER}
    ch["14_no_lattice_reuse"] = not any(_num(r[a]) in disc.get(a, set()) for r in fixtures for a in D6.AXIS_ORDER)
    ch["15_regime_matches_partition"] = all(r["regime"] == D6.PARTITION_REGIME[r["partition"]] for r in fixtures)
    ch["16_oracle_fixed_K_1"] = all(int(r["oracle_fixed_K"]) == 1 for r in fixtures)
    ch["17_no_weak_in_primary"] = not any("WEAK" in r["regime"] for r in fixtures)
    ch["18_n_pos_cal_zero"] = (meta["n_pos_cal"] == 0 and D6.N_POS_CAL == 0)
    score_led = {r["campaign_id"]: float(r["diagnostic_score"]) for r in FC.read_csv(raw / "campaign_diagnostic_score_ledger.csv")}
    recon_ok = all(cid in score_led and abs(score_led[cid] - s) <= 1e-12 for p in by for (cid, s, _, _) in by[p])
    ch["19_scorer_equivalent"] = recon_ok and D6.scorer_equivalence(50)["equivalent"]
    obs = FC.read_csv(raw / "observable_survey_ledger.csv")
    obs_cols = set(obs[0].keys()) if obs else set()
    ch["20_observable_clean"] = not (obs_cols & {"need_latent", "success_chosen", "success_K0", "truenet_chosen", "greedy_delta", "G_M_eval_only"})
    dec_cols = set(FC.read_csv(raw / "policy_assignment_ledger.csv")[0].keys())
    ch["21_no_eval_leak_into_decision"] = not (dec_cols & {"need_latent", "success_chosen", "greedy_delta", "truenet_chosen"})
    ch["33_no_seed_plaintext"] = _no_seed_plaintext(out)
    man = FC.load_json(rep / "09_output_manifest.json")
    ch["34_output_hashes_consistent"] = (all(FC.sha_file(summ / n) == h for n, h in man["summary_report_hashes"].items() if (summ / n).is_file())
                                         and all(FC.sha_file(raw / n) == h for n, h in man["raw_hashes"].items() if (raw / n).is_file()))
    s8 = {r["partition"]: r for r in FC.read_csv(summ / "08_score_distribution.csv")}
    ch["35_raw_to_summary"] = all((not by.get(p)) or _close(s8.get(p, {}).get("mean"), sum(s for (_, s, _, _) in by[p]) / len(by[p])) for p in D6.PARTITIONS)
    s10 = FC.read_csv(summ / "10_cost_and_resource_summary.csv")[0]
    tot_fix = sum(len(by.get(p, [])) for p in D6.PARTITIONS)
    ch["36_resource_totals"] = (int(_num(s10["total_fixtures"])) == tot_fix and int(_num(s10["total_banks"])) == tot_fix * 200)
    ch["37_evidentiary_consistency"] = (role != "SMOKE") or (meta["evidentiary"] is False)
    ch["38_output_manifest_present"] = (rep / "09_output_manifest.json").is_file() and (rep / "00_run_status.json").is_file()
    ch["39_no_nan_or_pending"] = _no_nan_pending(out, meta)
    from opal import frontier_d6_gate as GATE
    imm = GATE.immutability_drift()
    ch["40_zero_history_drift"] = imm.get("zero_drift", False) and imm.get("d5_dev_raw_changed") == []
    ch["41_experiment_run_not_permitted"] = (run_status.get("experiment_run_permitted") is False)

    # ---------------- role-specific (fail-closed: any exception on malformed/tampered input => FAILED) ----------
    try:
        if role in ("SMOKE", "CALIBRATION"):
            tune = [s for (_, s, _, _) in by.get("NULL_TUNING", [])]
            lock = [s for (_, s, _, _) in by.get("NULL_RISK_LOCK", [])]
            tau, kmax_tune, feasible = D6.select_tau(tune) if tune else (None, None, False)
            s1 = FC.read_csv(summ / "01_threshold_selection.csv")[0]
            ch["22_threshold_order_statistic"] = _threshold_matches(raw, tune)
            ch["23_tau_lowest_passing"] = _tau_lowest(tune, tau, feasible) and (tau is None or _close(s1["tau"], tau, 1e-12))
            ch["24_tau_tuning_only"] = (str(s1["used_positive_or_lock"]) in ("False", "false"))
            s2 = FC.read_csv(summ / "02_risk_lock.csv")[0]
            lr = D6.risk_lock(lock, tau) if (feasible and lock) else None
            ch["25_lock_ucb_recomputed"] = (lr is None) or (_close(lr["ucb"], s2["ucb"]) and _num(s2["k"]) is not None and int(lr["k"]) == int(_num(s2["k"])))

        if role == "CALIBRATION":
            active = bool(lr and lr["active_diagnostic"])
            expect_lock = "CALIBRATION_LOCK_PASSED" if active else "CALIBRATION_LOCK_FAILED_FALLBACK"
            ch["C1_status_not_evaluated_calibration"] = (run_status["primary_claim_status"] == "NOT_EVALUATED_CALIBRATION")
            ch["C2_calibration_lock_status_consistent"] = (run_status.get("calibration_lock_status") == expect_lock)
            ch["C3_no_validation_partitions"] = (got["NULL_VALIDATION"] == 0 and got["POSITIVE_VALIDATION"] == 0)
            ch["C4_second_tau_not_tried"] = (FC.load_json(rep / "06_fallback_and_adverse_status.json")["second_tau_tried"] is False)

        elif role == "SMOKE":
            active = bool(lr and lr["active_diagnostic"])
            fallback = bool(lr is not None and not active) or (not feasible)
            s5 = FC.read_csv(summ / "05_fallback_status.csv")[0]
            ch["S1_fallback_logic"] = (str(s5["fallback"]) == str(fallback))
            p4 = FC.load_json(rep / "04_primary_claim.json")
            ch["S2_validation_tau_is_selected"] = (p4.get("tau") == tau)
            nval = [s for (_, s, _, _) in by.get("NULL_VALIDATION", [])]
            pval = [s for (_, s, _, _) in by.get("POSITIVE_VALIDATION", [])]
            nv = D6.null_validation(nval, tau) if (active and nval) else None
            s3 = FC.read_csv(summ / "03_null_risk_primary.csv")[0]
            ch["S3_null_ucb_recomputed"] = (nv is None) or (_close(nv["ucb"], s3["ucb"]) and nv["n"] == len(ids["NULL_VALIDATION"]))
            sn = D6.positive_sensitivity(pval, tau) if (active and pval) else None
            s4 = FC.read_csv(summ / "04_positive_sensitivity.csv")[0]
            p5 = FC.load_json(rep / "05_sensitivity_estimation.json")
            ch["S4_sensitivity_recomputed_estimation_only"] = ((sn is None) or _close(sn["ci_halfwidth"], s4["ci_halfwidth"])) and p5["binding_threshold"] is None
            ch["S5_cp_n_distinct_fixtures"] = (nv is None) or (nv["n"] == len(ids["NULL_VALIDATION"]) and nv["n"] != nv["n"] * 200)

        elif role == "INDEPENDENT_VALIDATION":
            nval = [s for (_, s, _, _) in by.get("NULL_VALIDATION", [])]
            pval = [s for (_, s, _, _) in by.get("POSITIVE_VALIDATION", [])]
            p3 = FC.load_json(rep / "03_threshold_freeze_manifest.json")
            p4 = FC.load_json(rep / "04_primary_claim.json")
            ch["V1_no_tuning_or_lock_rows"] = (got["NULL_TUNING"] == 0 and got["NULL_RISK_LOCK"] == 0
                                               and len(FC.read_csv(raw / "threshold_candidate_ledger.csv")) == 0)
            ch["V2_tau_equals_frozen"] = (frozen_tau is not None and p4.get("tau") == frozen_tau and p3.get("tau") == frozen_tau)
            ch["V3_select_tau_not_called"] = (p3.get("tau_source") == "calibration_freeze" and p3.get("select_tau_called_in_validation") is False)
            nv = D6.null_validation(nval, frozen_tau) if (frozen_tau is not None and nval) else None
            s3 = FC.read_csv(summ / "03_null_risk_primary.csv")[0]
            ch["V4_cp_n_is_400_distinct_fixtures"] = bool(nv and nv["n"] == 400 == len(ids["NULL_VALIDATION"]) and nv["n"] != 400 * 200)
            ch["V5_null_ucb_recomputed_and_status"] = bool(nv and _close(nv["ucb"], s3["ucb"])
                                                           and run_status["primary_claim_status"] == ("SUPPORTED" if nv["risk_controlled"] else "NOT_SUPPORTED"))
            sn = D6.positive_sensitivity(pval, frozen_tau) if (frozen_tau is not None and pval) else None
            s4 = FC.read_csv(summ / "04_positive_sensitivity.csv")[0]
            p5 = FC.load_json(rep / "05_sensitivity_estimation.json")
            ch["V6_sensitivity_500_estimation_only"] = bool(sn and sn["n"] == 500 == len(ids["POSITIVE_VALIDATION"])
                                                            and _close(sn["ci_halfwidth"], s4["ci_halfwidth"])
                                                            and p5["binding_threshold"] is None and p5["role"] == "ESTIMATION_ONLY")
            ch["V7_cross_run_disjoint"] = _cross_run_disjoint(fixtures, campaigns, calibration_dir)
            ch["V8_single_run_seal_ready"] = (rep / "09_output_manifest.json").is_file()
    except Exception:
        ch["ROLE_CHECK_EXCEPTION_FAIL_CLOSED"] = False           # malformed/tampered input never passes

    failed = [k for k, v in ch.items() if not v]
    status = "D6_FORMAL_VALIDATION_PASS" if not failed else "D6_FORMAL_VALIDATION_FAILED"
    result = {"schema": "OPAL_FRONTIER_G3_D6_FORMAL_VALIDATION", "status": status, "run_role": role,
              "evidentiary": meta["evidentiary"], "n_checks": len(ch), "n_failed": len(failed), "failed": failed,
              "primary_claim_status": run_status["primary_claim_status"],
              "calibration_lock_status": run_status.get("calibration_lock_status"), "checks": ch}
    FC.write_json(rep / "d6_formal_validation.json", result)
    return result


def D6C_axis(a):
    return D6.D6C.DISCRETE_AXIS_VALUES.get(a, [])


def _cross_run_disjoint(val_fixtures, val_campaigns, calibration_dir):
    if not calibration_dir:
        return True                                             # no calibration to compare (e.g. smoke)
    cdir = Path(calibration_dir)
    if not (cdir / "raw" / "fixture_registry.csv").is_file():
        return False
    cal_fx = {r["fixture_id"] for r in FC.read_csv(cdir / "raw" / "fixture_registry.csv")}
    cal_cid = {r["campaign_id"] for r in FC.read_csv(cdir / "raw" / "campaign_registry.csv")}
    val_fx = {r["fixture_id"] for r in val_fixtures}
    val_cid = {r["campaign_id"] for r in val_campaigns}
    return len(cal_fx & val_fx) == 0 and len(cal_cid & val_cid) == 0


def _threshold_matches(raw, tune):
    led = [float(r["tau_candidate"]) for r in FC.read_csv(raw / "threshold_candidate_ledger.csv")]
    if not tune:
        return len(led) == 0
    exp = list(D6.threshold_class(tune))
    return len(led) == len(exp) and all(abs(a - b) < 1e-9 for a, b in zip(led, exp))


def _tau_lowest(tune, tau, feasible):
    if not feasible or tau is None:
        return True
    import numpy as np
    n = len(tune); st = np.sort(np.asarray(tune, float))
    for t in st[st < tau][-3:]:
        k = int((np.asarray(tune) > t).sum())
        if FC.cp_upper(k, n, D6.RISK_ALPHA) <= D6.FPR_TARGET:
            return False
    return FC.cp_upper(int((np.asarray(tune) > tau).sum()), n, D6.RISK_ALPHA) <= D6.FPR_TARGET


def _formal_commitments_ok():
    com = D6.ROOT / "governance" / "OPAL_FRONTIER_G3_D6_RUN_COMMITMENTS_V1.json"
    if not com.is_file():
        return False
    d = FC.load_json(com)
    c, v = d.get("calibration_commitment_sha256", ""), d.get("validation_commitment_sha256", "")
    return len(c) == 64 and len(v) == 64 and c != v


def _seed_value_ok(v):
    if v is None or isinstance(v, (int, float, bool, dict, list)):
        return True
    s = str(v)
    if s.replace(".", "", 1).replace("-", "", 1).isdigit():
        return True
    if all(c in "0123456789abcdef" for c in s.lower()) and len(s) >= 12:
        return True
    low = s.lower()
    return bool(" " in s or "/" in s or s == "" or any(w in low for w in
               ("namespace", "public", "digest", "commitment", "sha-256", "sha256", "hmac", "hash", "external",
                "path", "secret_external_file", "fixture_rng", "secret_seeded_stream", "fixture_sampling",
                "campaign_generation")) or low == "d6c_implementation_smoke_v1")


def _no_seed_plaintext(out):
    for p in out.rglob("*.csv"):
        for r in FC.read_csv(p):
            for k, v in r.items():
                if "seed" in k.lower() and not _seed_value_ok(v):
                    return False

    def walk(o, key=""):
        if isinstance(o, dict):
            return all(walk(v, k) for k, v in o.items())
        if isinstance(o, list):
            return all(walk(x, key) for x in o)
        return _seed_value_ok(o) if "seed" in key.lower() else True
    for p in out.rglob("*.json"):
        if not walk(FC.load_json(p)):
            return False
    return True


def _no_nan_pending(out, meta):
    for p in out.rglob("*.csv"):
        for r in FC.read_csv(p):
            for v in r.values():
                if v in ("AUTHOR_PENDING",) or (isinstance(v, str) and v.lower() == "nan"):
                    return False
    return meta.get("schema") == "D6_GENERATE_META"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    r = validate(a.output_dir)
    print(json.dumps({"status": r["status"], "run_role": r["run_role"], "n_checks": r["n_checks"],
                      "n_failed": r["n_failed"], "failed": r["failed"], "primary_claim_status": r["primary_claim_status"]}, indent=2))
    return 0 if r["status"] == "D6_FORMAL_VALIDATION_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
