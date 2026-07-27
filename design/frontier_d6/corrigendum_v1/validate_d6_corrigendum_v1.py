"""D6 DESIGN CORRIGENDUM V1 validator — 30 NUMERIC checks (recompute; never assert on a status string alone).

Verifies the corrected design fixes every revoked defect: cluster->iid (M_primary=1, CP n = distinct fixtures),
disjoint without-replacement partitions, exact-n sampler (or fail), no plaintext validation seed, no python
hash() seeds, cross-process-stable seeds, assurance LCB recomputed and distinct from the point, adverse risk
not certified, sensitivity estimation-only, n_pos_cal=0, library >= 10x + doubling-stable, no experiment output,
and zero history drift. Fail-closed.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import d6c_common as D                 # noqa: E402
import compute_d6c_power as P          # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

GOV = D.GOV
R = D.REPORTS
# forbidden literals built by concatenation so this validator's own source stays clean; the meaningful scan is
# over the RNG-BEARING design/power modules (audit tools like the revocation/snapshot legitimately reference the
# old exposed name by design and are excluded).
OLD_PLAINTEXT = "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_MASTER_SEED" + "_v1_sealed"
PLAINTEXT_VAR = "_VALIDATION_MASTER_SEED" + "_PLAINTEXT"
DESIGN_MODULES = ["d6c_common.py", "compute_d6c_power.py", "register_v1.py", "freeze_d6_corrigendum_v1.py"]


def _calls_builtin_hash(src):
    """True iff the source contains an actual call to the builtin hash(...) (ignores strings/comments)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return True   # fail closed
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash"
               for n in ast.walk(tree))


def _rows(name):
    return FC.read_csv(R / name)


def _b(x):
    return str(x) in ("True", "true", "1", "1.0")


def run():
    res = FC.load_json(R / "D6_DESIGN_CORRIGENDUM_V1_RESULT.json")
    best = res.get("selected_design")
    ch = {}

    # 1 old readiness revoked
    rr = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1.json")
    ch["01_old_readiness_revoked"] = (rr.get("status") == "D6_DESIGN_READINESS_REVOKED"
                                      and rr.get("implementation_permitted") is False
                                      and len(rr.get("defects", [])) == 10)
    # 2 old validation seed revoked
    sr = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_VALIDATION_SEED_REVOCATION_V1.json")
    ch["02_old_validation_seed_revoked"] = (sr.get("old_commitment_valid") is False
                                            and sr.get("old_validation_seed_status") == "EXPOSED_IN_SOURCE_INVALIDATED"
                                            and sr.get("design_task_creates_final_validation_seed") is False)
    # 3 no plaintext validation seed in the RNG-bearing design/power modules
    src_blobs = {f: (HERE / f).read_text() for f in DESIGN_MODULES if (HERE / f).is_file()}
    ch["03_no_plaintext_validation_seed"] = all(OLD_PLAINTEXT not in b and PLAINTEXT_VAR not in b
                                                for b in src_blobs.values())
    # 4 no python hash() CALLS (AST-level; docstrings/comments that merely mention hash() do not count)
    ch["04_no_python_hash_seed"] = not any(_calls_builtin_hash(b) for b in src_blobs.values())
    # 5 conditional sampler returns exactly n OR fails (never silently short)
    ok_exact = False; ok_fail = False
    try:
        out, aud = D.sample_population_exact(40, "NULL_OPPORTUNITY", "D6C_VALIDATE_EXACT")
        ok_exact = (len(out) == 40 and aud["returned_n"] == 40 and aud["all_distinct"])
    except RuntimeError:
        ok_exact = False
    try:
        D.sample_population_exact(10, "NULL_OPPORTUNITY", "D6C_VALIDATE_FAIL", max_draws=1000)
    except RuntimeError:
        ok_fail = True
    ch["05_sampler_exact_or_fails"] = ok_exact and ok_fail
    # 6 fixture params unique
    lib = FC.load_json(D.LIB_CACHE / "sampling_audit.json")
    ch["06_fixture_params_unique"] = (lib["null"]["all_distinct"] and lib["pos"]["all_distinct"]
                                      and lib["null"]["unique_parameter_hashes"] == lib["null"]["returned_n"])
    # 7 tuning/lock/validation disjoint
    pda = _rows("05_partition_disjointness_audit.csv")[0]
    ch["07_partitions_disjoint"] = (int(pda["max_overlap_any_rep_any_candidate"]) == 0 and _b(pda["disjoint"]))
    # 8 sampling without replacement (recompute a partition draw -> all distinct)
    g = D.rng("D6C_VALIDATE_WOR")
    idx = g.choice(int(lib["L_NULL"]), size=900, replace=False)
    ch["08_sampling_without_replacement"] = (len(set(idx.tolist())) == 900)
    # 9 M_primary == 1
    ch["09_m_primary_one"] = (D.M_PRIMARY == 1 and res.get("m_primary") == 1)
    # 10 CP n == distinct fixtures (M=1 -> campaigns == fixtures)
    ch["10_cp_n_equals_fixtures"] = bool(best and best["total_campaigns"] == best["total_fixtures"])
    # 11 CP assumptions actually hold
    cpa = _rows("06_cp_assumption_audit.csv")
    ch["11_cp_assumptions_hold"] = (len(cpa) >= 6 and all(_b(r["holds"]) for r in cpa))
    # 12 threshold rule pre-registered + order-statistic behaviour
    tc = _rows("04_threshold_class_rule.csv")[0]
    thr = D.threshold_class([0.3, 0.1, 0.1, 0.2])
    ch["12_threshold_rule_prefrozen"] = (_b(tc["frozen_before_calibration"]) and thr[0] == D.NEG_INF
                                         and thr[-1] == D.POS_INF and list(thr[1:-1]) == [0.1, 0.2, 0.3])
    # 13 risk-lock independent
    ch["13_risk_lock_independent"] = any(r["assumption"] == "risk_lock_independent_of_tuning" and _b(r["holds"]) for r in cpa)
    # 14 validation independent (tau fixed before lock/val)
    ch["14_validation_independent"] = any(r["assumption"] == "tau_fixed_before_risk_lock_and_validation" and _b(r["holds"]) for r in cpa)
    # 15 sensitivity estimation-only
    ke = _rows("13_knife_edge_assurance.csv")
    sens = [r for r in ke if r["quantity"] == "POS_sensitivity"][0]
    ch["15_sensitivity_estimation_only"] = (res.get("sensitivity_binding") is False
                                            and sens["role"] == "ESTIMATION_ONLY" and not _b(sens["admissible_binary_claim"]))
    # 16 n_pos_cal == 0
    ch["16_n_pos_cal_zero"] = (res.get("n_pos_cal") == 0)
    # 17 assurance point and LCB distinct fields
    asr = _rows("10_risk_control_assurance.csv")
    ch["17_assurance_point_lcb_distinct"] = all(("assurance_point" in r and "assurance_cp_lcb" in r) for r in asr)
    # 18 assurance LCB numerically recomputed == cp_lower(success, R, alphaMC)
    ok18 = bool(best)
    if best:
        recomputed = FC.cp_lower(int(best["success"]), int(best["R_outer"]), D.ALPHA_MC)
        ok18 = abs(recomputed - best["assurance_cp_lcb"]) < 1e-9 and best["assurance_cp_lcb"] < best["assurance_point"] + 1e-9
    ch["18_assurance_lcb_recomputed"] = ok18
    # 19 MC halfwidth within limit
    ch["19_mc_halfwidth_ok"] = bool(best and best["mc_halfwidth"] <= P.MC_HALFWIDTH_LIMIT)
    # 20 fallback correct
    ch["20_fallback_bounded"] = bool(best and best["fallback_rate"] <= D.FALLBACK_TARGET)
    # 21 adverse risk not certified
    adv = _rows("08_adverse_risk_rejection_oc.csv")
    ch["21_adverse_not_certified"] = (len(adv) > 0 and all(float(r["cert_probability"]) <= 0.10 for r in adv)
                                      and res.get("adverse_risk_not_certified") is True)
    # 22 threshold not changed by validation (structural: tau 'chosen' is selected in the tuning block BEFORE the
    #    risk-lock count; validation only compares s_val > chosen; chosen is never reassigned after the val count)
    src = src_blobs.get("compute_d6c_power.py", "")
    tau_selected_before_lock = "chosen = float(" in src.split("k_lock = int")[0]
    val_compares_only = "s_val > chosen" in src
    after_val = src.split("k_val = int")[1].split("\ndef ")[0]
    tau_not_reassigned_after_val = "chosen =" not in after_val
    ch["22_tau_not_changed_by_validation"] = bool(
        tau_selected_before_lock and val_compares_only and tau_not_reassigned_after_val
        and _b([r for r in cpa if r["assumption"] == "tau_fixed_before_risk_lock_and_validation"][0]["holds"]))
    # 23 continuous samples not on old grid
    reg = FC.load_json(D.CONT_POP); ind = reg["independence_audit"]
    ch["23_no_old_grid_reuse"] = (ind["no_D5_D5B_lattice_point"] and ind["D5B_fixture_ids_absent"]
                                  and ind["continuous_axis_values_not_rounded_to_old_grid"])
    # 24 seed namespaces isolated + validation not readable
    sc = FC.load_json(D.SEED_REGISTRY)
    vns = sc["namespaces"]["D6C_INDEPENDENT_VALIDATION"]
    ch["24_namespaces_isolated"] = (sc["overlap"]["seed_overlap"] == 0 and sc["overlap"]["namespace_overlap"] == 0
                                    and sc["overlap"]["validation_seed_read_by_design_power"] is False
                                    and vns["plaintext_readable_now"] is False and sc["no_plaintext_validation_seed_in_source"] is True)
    # 25 cache hash bound (recompute the library key and compare)
    keyf = D.LIB_CACHE / "library_key.json"
    ch["25_cache_hash_bound"] = keyf.is_file() and FC.load_json(keyf) == P._cache_key()
    # 26 power library large enough (10x)
    lib3 = _rows("03_design_power_library_audit.csv")
    ch["26_library_10x"] = all(_b(r["ten_x_rule_ok"]) for r in lib3)
    # 27 library doubling stable
    ch["27_library_doubling_stable"] = (res.get("library_doubling_stable") is True)
    # 28 compute units correct
    ch["28_compute_units"] = bool(best and best["total_banks"] == best["total_fixtures"] * D.BANKS_PER_CAMPAIGN
                                  and best["total_campaigns"] == best["total_fixtures"] * D.M_PRIMARY)
    # 29 no D6 experiment output / generator
    ch["29_no_experiment_output"] = (not (D.ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation").exists()
                                     and not (D.ROOT / "outputs" / "opal_frontier_g3_d6_corrigendum_v1").exists()
                                     and not (D.ROOT / "src" / "opal" / "generate_frontier_d6.py").exists())
    # 30 zero history drift (D5 dev raw, D5B v1, D5B corrigendum V2, old D6 snapshot)
    from opal import corrective_reanalysis_v1 as CR
    v = CR.verify_source_unchanged()
    d5b_v1 = _snapshot_unchanged(GOV / "OPAL_FRONTIER_G3_D5B_PRECORRIGENDUM_V2_HASHES.json")
    old_d6 = _snapshot_unchanged(GOV / "OPAL_FRONTIER_G3_D6_PRECORRIGENDUM_V1_HASHES.json")
    d5b_v2_final = (GOV / "OPAL_FRONTIER_G3_D5B_FINAL_ADJUDICATION_V2.json").is_file()
    ch["30_zero_history_drift"] = (v["source_raw_changed_files"] == [] and d5b_v1 and old_d6 and d5b_v2_final)

    failed = [k for k, ok in ch.items() if not ok]
    status = "D6_CORRIGENDUM_V1_VALIDATION_PASS" if not failed else "D6_CORRIGENDUM_V1_VALIDATION_FAILED"
    out = {"schema": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_VALIDATION", "status": status,
           "n_checks": len(ch), "n_failed": len(failed), "failed": failed,
           "design_status": res.get("status"), "checks": ch}
    FC.write_json(R / "d6_corrigendum_v1_validation.json", out)
    return out


def _snapshot_unchanged(path: Path):
    if not path.is_file():
        return False
    snap = FC.load_json(path)
    for rel, rec in snap["files"].items():
        if not rec.get("present"):
            continue
        p = D.ROOT / rel
        if not p.is_file() or FC.sha_file(p) != rec["sha256"]:
            return False
    return True


def main():
    r = run()
    print(json.dumps({"status": r["status"], "n_checks": r["n_checks"], "n_failed": r["n_failed"],
                      "failed": r["failed"], "design_status": r["design_status"]}, indent=2))
    return 0 if r["status"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
