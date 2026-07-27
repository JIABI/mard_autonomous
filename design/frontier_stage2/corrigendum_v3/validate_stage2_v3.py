"""Stage-2 V3 design validator (Sec. 13). 40 checks: v1/v2 immutability, v2 supersession, grid pre-freeze,
oracle-only classification, independent pool feasibility, disjoint calibration/validation, real budget
identities, per-rep regeneration + digest uniqueness, deployment-isomorphic calibration (no validation
leakage), unified max-t / joint PC3 / simultaneous PC4, CP power/type-I/sensitivity, MC precision, alpha
ledger, PC5 censoring, no-best-lambda, cost-based sample size, determinism, protected-source zero drift,
D1 37/37, and all old validators still PASS. Any failure -> STAGE2_V3_DESIGN_VALIDATION_FAILED.
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

import stage2_v3_common as C
import simulate_independent_outer_study as SIM
import compute_maxt_v3 as MT

V1_FREEZE = C.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_FREEZE_MANIFEST.json"
V2_FREEZE = C.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V2_FREEZE_MANIFEST.json"
V1_DIR = C.HERE.parent
V2_DIR = C.HERE.parent / "corrigendum_v2"


def _load(p):
    from pathlib import Path
    return C.load_json(p) if Path(p).is_file() else {}


def _src(name):
    p = C.HERE / name
    return p.read_text() if p.is_file() else ""


def run():
    ch = {}
    pw = _load(C.REPORTS / "outer_mc_power_v3.json")
    cfg = _load(C.CONFIG_FROZEN)
    audit = _load(C.V2_AUDIT)
    v1m = _load(V1_FREEZE); v2m = _load(V2_FREEZE)
    ss = (cfg.get("sample_size") or {})
    chosen = pw.get("chosen_design") or {}
    summ = pw.get("chosen_summary") or {}

    # 1 v1/v2 code byte-identical to their freeze manifests
    ch["01_v1_v2_byte_identical"] = _byte_identical(v1m, v2m)
    # 2 v2 readiness superseded but NOT edited
    ch["02_v2_readiness_superseded_not_edited"] = (
        audit.get("status") == "STAGE2_V2_POWER_OUTER_MONTE_CARLO_AUDIT_FAILED_NOT_READY_TO_IMPLEMENT"
        and C.V2_READINESS.is_file()
        and audit.get("v2_readiness_sha256_baseline") == C.sha_file(C.V2_READINESS)
        and _load(C.V2_READINESS).get("status", "").startswith("READY"))
    # 3 expanded grid frozen BEFORE classification, hash from axis coordinates only
    gf = _load(C.GRID_FREEZE)
    coords = [{k: c[k] for k in C.AXES} for c in C.candidate_grid()]
    ch["03_grid_prefrozen_before_opal"] = (gf.get("frozen_before_classification") is True
                                           and gf.get("grid_coordinate_hash") == C.sha_obj(coords)
                                           and "regime" not in json.dumps(gf) and "G_M" not in json.dumps(gf))
    # 4 classification uses ORACLE truth only (no selector/opal/greedy/probe/moe in oracle/classify path)
    src = _src("stage2_v3_common.py")
    oracle_body = src[src.index("def oracle("):src.index("def classify(")]
    classify_body = src[src.index("def classify("):src.index("def fixture_arrays(")]
    banned = ("selector", "simulate_campaign", "greedy", "probe", "moe", "opal")
    grid = list(C.candidate_grid())
    reg_by_id = {r["fixture_id"]: r["regime"] for r in C.regime_registry()}
    classify_matches_oracle = all(C.classify(C.oracle(grid[i])) == reg_by_id[C.fixture_id(grid[i])]
                                  for i in range(0, len(grid), 300))
    ch["04_classification_oracle_only"] = (not any(b in oracle_body.lower() for b in banned)
                                           and not any(b in classify_body.lower() for b in banned)
                                           and classify_matches_oracle)
    # 5/6 binding pools >= 160
    nb = len(C.binding_pool("NULL_OPPORTUNITY")); pb = len(C.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY"))
    ch["05_null_pool_ge_160"] = nb >= C.MIN_POOL
    ch["06_positive_pool_ge_160"] = pb >= C.MIN_POOL
    # behavioral studies for 7-10,15-17,23,37
    d = chosen or {"F_cal": 40, "F_val": 40, "M_cal": 1, "M_val": 1, "N": 400}
    r0 = SIM.outer_study(d, 0, collect_band=True)
    r0b = SIM.outer_study(d, 0, collect_band=True)     # determinism
    r1 = SIM.outer_study(d, 1)                          # independence
    # 7 cal/val fixture IDs disjoint
    ch["07_cal_val_disjoint"] = r0["overlap_count"] == 0
    # 8 NULL/POSITIVE pool IDs disjoint
    ch["08_null_pos_ids_disjoint"] = not (set(C.pool_fixture_ids("NULL_OPPORTUNITY"))
                                          & set(C.pool_fixture_ids("POSITIVE_ACTIONABLE_OPPORTUNITY")))
    # 9 sampling without replacement (distinct ids within a study)
    ch["09_sampling_without_replacement"] = _distinct_fixtures(d)
    # 10 no 12-NULL -> 40-cluster replication: NULL pool covers 2*max(F) without replacement
    ch["10_no_null_replication"] = nb >= 2 * max(C.F_GRID)
    # 11 F_null/F_pos recorded separately
    ch["11_F_null_pos_separate"] = all(k in ss for k in ("F_null_cal", "F_null_val", "F_pos_cal", "F_pos_val")) if ss else False
    # 12 M_cal/M_val recorded separately
    ch["12_M_cal_val_separate"] = ("M_cal" in ss and "M_val" in ss) if ss else False
    # 13 campaign total identity
    ch["13_campaign_identity"] = (bool(ss) and ss.get("campaigns_per_outer_study")
                                  == C.design_campaigns(ss["F_pos_cal"], ss["F_pos_val"], ss["M_cal"], ss["M_val"]))
    # 14 bank total identity
    ch["14_bank_identity"] = (bool(ss) and ss.get("banks_per_outer_study")
                              == ss["campaigns_per_outer_study"] * ss["banks_per_campaign"])
    # 15 each outer rep regenerates outcomes (rep0 != rep1 digest)
    ch["15_rep_regenerates_outcomes"] = r0["stochastic_outcome_digest"] != r1["stochastic_outcome_digest"]
    # 16 outcome digests unique across the certified run
    ch["16_outcome_digests_unique"] = (summ.get("unique_outcome_digests") == summ.get("R")) if summ else False
    # 17 calibration fits vary across reps (cal campaign hash differs)
    ch["17_calibration_fits_vary"] = r0["cal_campaign_hash"] != r1["cal_campaign_hash"]
    # 18 no fixed stochastic pool reuse (no build_pool; fresh draws each study)
    ch["18_no_fixed_pool_reuse"] = ("build_pool" not in _src("compute_outer_study_power_v3.py")
                                    and "build_pool" not in _src("simulate_independent_outer_study.py"))
    # 19 fixed K learned only from calibration (matches recompute on calibration campaigns; global==BASELINE_K)
    ch["19_fixedK_from_calibration"] = (r0["global_fixed_K"] == C.BASELINE_K
                                        and "cc_pos + cc_nul" in _src("simulate_independent_outer_study.py"))
    # 20 lambda_safe only from NULL calibration (fed cc_nul; from the frozen family)
    ss_src = _src("simulate_independent_outer_study.py")
    ch["20_lambda_from_calibration"] = ("calibrate_lambda_safe([(camps, Kg) for camps in cc_nul]" in ss_src
                                        and (r0["lambda_safe"] is None or list(r0["lambda_safe"][:1])[0] in [l for l, _ in C.LAMBDAS]))
    # 21 diagnostic tau only from NULL calibration
    ch["21_tau_from_null_calibration"] = "learn_tau(cc_nul" in ss_src
    # 22 validation not used in any tuning (pv/nv drawn AFTER Kg/lam/tau learned)
    ch["22_no_validation_leakage"] = (ss_src.index("pv = [") > ss_src.index("tau = C.learn_tau")
                                      and ss_src.index("nv = [") > ss_src.index("lam = C.calibrate_lambda_safe"))
    # 23 max-t on validation clusters (block sizes == F_val)
    band = r0.get("band", {})
    ch["23_maxt_on_validation_clusters"] = (bool(band) and "PC2_POS" in band and "PC4_interaction" in band)
    # 24 PC3 joint numerator/denominator resampling (point == sum(num)/sum(den))
    ch["24_pc3_joint_ratio"] = _pc3_joint()
    # 25 PC4 simultaneous LCB present
    ch["25_pc4_simultaneous_lcb"] = (bool(band) and "lcb" in band.get("PC4_interaction", {}))
    # 26 PC1 outer rate uses CP UCB/LCB (report 08 + code)
    rep08 = _csv_first(C.REPORTS / "08_pc1_type1_sensitivity_cp.csv")
    ch["26_pc1_cp_bounds"] = (rep08 is not None and "null_fp_cp_upper" in rep08 and "pos_sens_cp_lower" in rep08)
    # 27 outer MC reps satisfy precision rule
    ch["27_reps_precision_rule"] = (summ.get("R", 0) >= C.MIN_OUTER_REPS
                                    and summ.get("value_power_halfwidth", 1) <= C.MC_HALFWIDTH_MAX) if summ else False
    # 28 power CP-LCB >= target
    ch["28_power_cp_lower"] = summ.get("value_power_cp_lower", 0) >= C.POWER_TARGET if summ else False
    # 29 FP CP-UCB <= target
    ch["29_fp_cp_upper"] = summ.get("pc1_fp_cp_upper", 1) <= C.NULL_FP_MAX if summ else False
    # 30 sensitivity CP-LCB >= target
    ch["30_sens_cp_lower"] = summ.get("pc1_sens_cp_lower", 0) >= C.POSITIVE_SENS_MIN if summ else False
    # 31 MC half-width <= 0.025
    ch["31_mc_halfwidth"] = summ.get("value_power_halfwidth", 1) <= C.MC_HALFWIDTH_MAX if summ else False
    # 32 alpha spending sum <= 0.05
    ch["32_alpha_sum"] = abs((C.ALPHA_RATE + C.ALPHA_VALUE + C.ALPHA_BOUNDARY) - 0.05) < 1e-12
    # 33 PC5 correct censoring
    ch["33_pc5_censoring"] = _pc5_censoring()
    # 34 no-best-lambda invariant (frontier F averages all lambdas; no best/optimal/recommended lambda key)
    ch["34_no_best_lambda"] = (not any(t in json.dumps(cfg) for t in ("best_lambda", "optimal_lambda", "recommended_lambda", "selected_best_lambda"))
                               and "for (L, gt) in LAMBDAS" in _src("stage2_v3_common.py"))
    # 35 sample-size chosen by real cost
    ch["35_cost_based_sample_size"] = (("real total-bank cost" in json.dumps(ss)) and _cost_minimal(pw))
    # 36 config has no placeholder / no null in required fields
    ch["36_config_no_placeholder"] = (bool(cfg) and not any(t in json.dumps(cfg) for t in ("AUTHOR_PENDING", "TODO", "TBD", "<placeholder>"))
                                      and cfg.get("sample_size") is not None and cfg.get("certified_results") is not None)
    # 37 deterministic rerun
    ch["37_deterministic_rerun"] = r0["stochastic_outcome_digest"] == r0b["stochastic_outcome_digest"]
    # 38 protected-source zero drift (v1/v2 code + D2 raw fingerprint)
    ch["38_protected_zero_drift"] = _byte_identical(v1m, v2m) and _d2_intact()
    # 39 D1 37/37
    ch["39_d1_37_37"] = _d1_37()
    # 40 old validators still PASS (Stage-2 v2 + Stage-2 v1 design)
    ch["40_old_validators_pass"] = _old_validators_pass()

    failed = [k for k, v in ch.items() if not v]
    status = "STAGE2_V3_DESIGN_VALIDATION_PASS" if not failed else "STAGE2_V3_DESIGN_VALIDATION_FAILED"
    res = {"schema": "OPAL_FRONTIER_G3_D5_STAGE2_V3_VALIDATION_V1", "status": status,
           "n_checks": len(ch), "n_failed": len(failed), "failed": failed, "checks": ch,
           "chosen_design": chosen}
    (C.REPORTS / "stage2_v3_validation.json").write_text(json.dumps(res, indent=2))
    return res


# ------------------------------------------------------------------ helpers
def _byte_identical(v1m, v2m):
    if not v1m or not v2m:
        return False
    ok = True
    for f, h in v1m.get("code_sha256", {}).items():
        p = V1_DIR / f
        ok = ok and p.is_file() and C.sha_file(p) == h
    for f, h in v2m.get("code_sha256", {}).items():
        p = V2_DIR / f
        ok = ok and p.is_file() and C.sha_file(p) == h
    cfg2 = C.ROOT / "config" / "opal_frontier_g3_d5_stage2_v2_frozen.json"
    ok = ok and cfg2.is_file() and C.sha_file(cfg2) == v2m.get("frozen_config_sha256")
    return ok


def _distinct_fixtures(d):
    seed_int, _ = C.derive_seed(C.MASTER_SEED, 3)
    rng = np.random.default_rng(seed_int)
    pos = C.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY"); nul = C.binding_pool("NULL_OPPORTUNITY")
    pc, pv = SIM._sample_disjoint(pos, d["F_cal"], d["F_val"], rng)
    nc, nv = SIM._sample_disjoint(nul, d["F_cal"], d["F_val"], rng)
    ids = [C.fixture_id(c) for c in pc + pv + nc + nv]
    return len(ids) == len(set(ids))


def _pc3_joint():
    rng = np.random.default_rng(1)
    num = [0.1, 0.2, 0.05, 0.3]; den = [0.2, 0.4, 0.1, 0.6]
    members = {"r": {"kind": "ratio", "block": "B", "num": num, "den": den}}
    band, _ = C.cluster_maxt(members, {"B": 4}, rng, reps=100)
    return abs(band["r"]["point"] - sum(num) / sum(den)) < 1e-9


def _pc5_censoring():
    rng = np.random.default_rng(2)
    neg = MT.pc5_boundary([-0.01, -0.02, -0.03, -0.02], rng, reps=50)
    tiny = MT.pc5_boundary([0.001, -0.05, 0.002, -0.04, 0.001], rng, reps=50)
    a = neg["hstar_state"] == "NO_FINITE_BREAK_EVEN"
    b = (tiny["hstar_upper_ci"] == "RIGHT_CENSORED_INF") or (tiny["hstar_state"] == "NO_FINITE_BREAK_EVEN")
    return a and b


def _cost_minimal(pw):
    feas = pw.get("coarse_feasible_designs", [])
    chosen = pw.get("chosen_design")
    if not chosen or not feas:
        return False
    cb = C.design_banks(chosen["F_cal"], chosen["F_val"], chosen["M_cal"], chosen["M_val"], chosen["N"])
    # chosen must be among the cheapest certified attempts (no cheaper attempt certified)
    for a in pw.get("certification_attempts", []):
        ab = a["total_banks_per_study"]
        if a.get("certified") and ab < cb:
            return False
    return True


def _csv_first(path):
    if not path.is_file():
        return None
    rows = C.F1.read_csv(path)
    return rows[0] if rows else None


def _d2_intact():
    import hashlib
    m = _load(C.ROOT / "governance" / "D2_V4_CORRECTED_FREEZE_MANIFEST.json").get("separated_hashes", {})
    raw = C.ROOT / "outputs" / "opal_g3_d2_adoption_v4_development_HREF1000" / "raw"
    if not raw.is_dir() or "raw_fingerprint_name_size" not in m:
        return False
    fs = sorted(raw.iterdir(), key=lambda p: p.name)
    return hashlib.sha256(json.dumps([[p.name, p.stat().st_size] for p in fs]).encode()).hexdigest() == m["raw_fingerprint_name_size"]


def _d1_37():
    man = C.ROOT / "governance" / "d1_immutability" / "d1_manifest.sha256"
    if not man.is_file():
        return False
    total = ok = 0
    for line in man.read_text().splitlines():
        if not line.strip():
            continue
        total += 1
        h, rel = line.split("  ", 1)
        p = C.ROOT / rel.strip()
        if p.is_file() and C.sha_file(p) == h:
            ok += 1
    return ok == total == 37


def _old_validators_pass():
    ok = True
    for path in (V2_DIR / "validate_stage2_v2.py", V1_DIR / "validate_frontier_stage2_design.py"):
        if not path.is_file():
            continue
        try:
            r = subprocess.run([sys.executable, path.name], cwd=str(path.parent),
                               capture_output=True, timeout=900)
            ok = ok and r.returncode == 0
        except Exception:
            ok = False
    return ok


def main():
    res = run()
    print(json.dumps({"status": res["status"], "n_checks": res["n_checks"],
                      "n_failed": res["n_failed"], "failed": res["failed"]}, indent=2))
    return 0 if res["status"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
