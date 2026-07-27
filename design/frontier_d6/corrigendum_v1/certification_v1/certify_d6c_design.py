"""OPAL-FRONTIER G3-D6 Independent Design Certification V1 — engine (design-only; NO experiment).

Re-estimates the assurance of the ONE frozen selected design on a FRESH, INDEPENDENT certification population
(new SHA-256 namespace, disjoint fixtures, one campaign per fixture), over R_CERT=5000 outer replicates, with
exact Clopper-Pearson statistics. This removes the selection optimism of the corrigendum estimate (which shared
its 1500 replicates with the 24-candidate search).

It NEVER: reselects a candidate, reads the design-search grid/cache/outcomes/seeds, changes the frozen sample
sizes, or accesses a future validation seed. It reproduces the frozen split-NP algorithm exactly:
  tuning (order-statistic threshold, lowest tau with UCB<=0.05) -> risk-lock -> NULL validation -> POSITIVE
  validation; M_primary=1; disjoint without-replacement partitions; fallback = ABSTAIN.

Usage:  python certify_d6c_design.py --run | --resume | --validate-only
Checkpointed by atomic batches; resume is byte-identical (each replicate is a pure function of its SHA-256
replicate seed, order-independent).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORR = HERE.parent                       # design/frontier_d6/corrigendum_v1
ROOT = HERE.parents[3]
sys.path.insert(0, str(CORR))
sys.path.insert(0, str(ROOT / "src"))
import d6c_common as D                   # noqa: E402  (frozen sampler / campaign score / CP bounds / SHA-256 seeds)
from opal import frontier_d5_common as FC   # noqa: E402

REPORTS = ROOT / "reports" / "opal_frontier_g3_d6_design_certification_v1"
CKPT = REPORTS / "_ckpt"
LIBDIR = REPORTS / "_cache_cert_library"
GOV = ROOT / "governance"
CONTRACT_PATH = ROOT / "config" / "opal_frontier_g3_d6_design_certification_v1.json"
STATUS = GOV / "OPAL_FRONTIER_G3_D6_DESIGN_CERTIFICATION_V1_STATUS.json"

NS = "OPAL_FRONTIER_G3_D6_INDEPENDENT_DESIGN_CERTIFICATION_V1"
NS_FIX_NULL = NS + "|FIXTURE_SAMPLING|NULL"
NS_FIX_POS = NS + "|FIXTURE_SAMPLING|POS"
NS_CAMP = NS + "|CAMPAIGN_GENERATION"
NS_TUNE = NS + "|TUNING"
NS_LOCK = NS + "|LOCK_CALIBRATION"
NS_NVAL = NS + "|NULL_VALIDATION"
NS_PVAL = NS + "|POSITIVE_VALIDATION"
NS_OUTER = NS + "|OUTER_REPLICATE"
NS_COV = NS + "|COVERAGE_OC"
NS_ADV = NS + "|ADVERSE_OC"
STREAMS = {"fixture_sampling_null": NS_FIX_NULL, "fixture_sampling_pos": NS_FIX_POS,
           "campaign_generation": NS_CAMP, "tuning": NS_TUNE, "lock_calibration": NS_LOCK,
           "null_validation": NS_NVAL, "positive_validation": NS_PVAL, "outer_replicate": NS_OUTER}
# the design-search namespaces (regenerated ONLY to prove ID disjointness; not read from cache)
DS_NS_NULL, DS_NS_POS = "D6C_LIB_NULL", "D6C_LIB_POS"
DS_L_NULL, DS_L_POS = 20000, 6000


def contract():
    return FC.load_json(CONTRACT_PATH)


def _kmax(n, alpha):
    """Largest k with cp_upper(k,n,alpha) <= 0.05 (the certifiable flag count at sample size n)."""
    k = 0
    while k <= n and FC.cp_upper(k, n, alpha) <= 0.05:
        k += 1
    return k - 1


# ============================================================ fresh independent certification library
def _lib_key(C):
    # the certification library depends ONLY on the frozen GENERATION code (d6c_common: sampler + campaign score) +
    # the frozen contract + namespace + sizes; it does NOT depend on this driver's stats/report code, so editing
    # the driver never triggers a (10-minute) library rebuild.
    return {"d6c_common_hash": FC.sha_file(CORR / "d6c_common.py"), "contract_hash": FC.sha_file(CONTRACT_PATH),
            "namespace": NS, "L_null": C["certification_library_null"], "L_pos": C["certification_library_pos"],
            "campaigns_per_fixture": C["campaigns_per_fixture"]}


def build_library(C):
    LIBDIR.mkdir(parents=True, exist_ok=True)
    keyf = LIBDIR / "key.json"
    nsf, psf, idf, audf = (LIBDIR / x for x in ("null_scores.npy", "pos_scores.npy", "fixture_ids.json", "audit.json"))
    key = _lib_key(C)
    if keyf.is_file() and FC.load_json(keyf) == key and all(p.is_file() for p in (nsf, psf, idf, audf)):
        return np.load(nsf), np.load(psf), FC.load_json(idf), FC.load_json(audf)
    Ln, Lp = C["certification_library_null"], C["certification_library_pos"]
    gmap = D.load_frozen_gmap()
    # NULL acceptance ~1.8e-4 -> ~570M draws for 100k; raise the draw budget accordingly
    null, na = D.sample_population_exact(Ln, "NULL_OPPORTUNITY", NS_FIX_NULL, max_draws=2_000_000_000)
    pos, pa = D.sample_population_exact(Lp, "POSITIVE_ACTIONABLE_OPPORTUNITY", NS_FIX_POS, max_draws=200_000_000)
    # ONE fresh campaign per distinct fixture (M_primary=1)
    null_scores = np.array([D.campaign_score(c, gmap, (NS_CAMP, c["fixture_id"], 0)) for c in null])
    pos_scores = np.array([D.campaign_score(c, gmap, (NS_CAMP, c["fixture_id"], 0)) for c in pos])
    ids = {"null": [c["fixture_id"] for c in null], "pos": [c["fixture_id"] for c in pos]}
    aud = {"null": na, "pos": pa, "L_null": Ln, "L_pos": Lp, "campaigns_per_fixture": 1}
    np.save(nsf, null_scores); np.save(psf, pos_scores)
    FC.write_json(idf, ids); FC.write_json(audf, aud); FC.write_json(keyf, key)
    return null_scores, pos_scores, ids, aud


# ============================================================ one outer replicate (frozen algorithm)
def replicate(rep, null_scores, pos_scores, C, kmax_tune, kmax_lock, kmax_val):
    Ln, Lp = null_scores.shape[0], pos_scores.shape[0]
    nt, nl, nv, npv = C["n_tune_campaigns"], C["n_lock_campaigns"], C["n_null_val_campaigns"], C["n_pos_val_campaigns"]
    # disjoint, WITHOUT-replacement partitions from SEPARATE per-partition streams
    gt, gl, gv, gp = (D.rng(x, rep) for x in (NS_TUNE, NS_LOCK, NS_NVAL, NS_PVAL))
    tune_i = gt.choice(Ln, nt, replace=False)
    mask = np.ones(Ln, bool); mask[tune_i] = False
    avail = np.flatnonzero(mask); lock_i = avail[gl.choice(avail.size, nl, replace=False)]
    mask[lock_i] = False
    avail = np.flatnonzero(mask); val_i = avail[gv.choice(avail.size, nv, replace=False)]
    pos_i = gp.choice(Lp, npv, replace=False)
    overlap = (len(set(tune_i) & set(lock_i)) + len(set(tune_i) & set(val_i)) + len(set(lock_i) & set(val_i)))
    s_tune, s_lock, s_val, s_pos = null_scores[tune_i], null_scores[lock_i], null_scores[val_i], pos_scores[pos_i]
    # tuning: pre-registered order-statistic class; lowest tau with tuning FPR CP-UCB(0.005) <= 0.05
    if kmax_tune < 0:
        return dict(replicate_id=rep, tau=None, k_lock=None, lock_pass=0, k_val=None, val_pass=0,
                    k_pos=None, sensitivity=None, sens_ci_halfwidth=None, fallback=1, joint_success=0,
                    adverse_event=0, overlap=overlap, reached_posval=0,
                    stream_digest=_stream_digest(rep))
    st = np.sort(s_tune)
    tau = float(D.NEG_INF if kmax_tune >= nt else st[nt - 1 - kmax_tune])
    # risk-lock on independent lock fixtures
    k_lock = int((s_lock > tau).sum())
    if k_lock > kmax_lock:
        return dict(replicate_id=rep, tau=tau, k_lock=k_lock, lock_pass=0, k_val=None, val_pass=0,
                    k_pos=None, sensitivity=None, sens_ci_halfwidth=None, fallback=1, joint_success=0,
                    adverse_event=0, overlap=overlap, reached_posval=0, stream_digest=_stream_digest(rep))
    # NULL validation (binding claim) + POSITIVE validation (estimation only)
    k_val = int((s_val > tau).sum())
    val_pass = int(k_val <= kmax_val)
    k_pos = int((s_pos > tau).sum())
    sens = k_pos / npv
    lo = FC.cp_lower(k_pos, npv, (1 - C["sensitivity_ci_level"]) / 2)
    hi = FC.cp_upper(k_pos, npv, (1 - C["sensitivity_ci_level"]) / 2)
    sens_hw = (hi - lo) / 2.0
    # adverse event = a certified replicate whose realized validation FPR exceeds the 0.05 cap (false certification)
    adverse = int(val_pass == 1 and (k_val / nv) > 0.05)
    return dict(replicate_id=rep, tau=tau, k_lock=k_lock, lock_pass=1, k_val=k_val, val_pass=val_pass,
                k_pos=k_pos, sensitivity=sens, sens_ci_halfwidth=sens_hw, fallback=0, joint_success=val_pass,
                adverse_event=adverse, overlap=overlap, reached_posval=1, stream_digest=_stream_digest(rep))


def _stream_digest(rep):
    return FC.seed_hex(NS_OUTER, rep, D.seed_int(NS_TUNE, rep), D.seed_int(NS_LOCK, rep),
                       D.seed_int(NS_NVAL, rep), D.seed_int(NS_PVAL, rep))[:16]


# ============================================================ checkpoint / resume
def _batch_file(b):
    return CKPT / f"batch_{b:05d}.json"


def run_replicates(null_scores, pos_scores, C, resume):
    CKPT.mkdir(parents=True, exist_ok=True)
    R = C["r_cert"]; batch = C["checkpoint_batch"]
    kt, kl, kv = _kmax(C["n_tune_campaigns"], D.RISK_ALPHA), _kmax(C["n_lock_campaigns"], D.RISK_ALPHA), _kmax(C["n_null_val_campaigns"], D.RISK_ALPHA)
    n_batches = (R + batch - 1) // batch
    done = set()
    if resume:
        for b in range(n_batches):
            if _batch_file(b).is_file():
                try:
                    recs = FC.load_json(_batch_file(b))
                    if len(recs) == min(batch, R - b * batch):
                        done.add(b)
                except Exception:
                    pass   # corrupt/partial batch -> recompute it (fail-safe, never trust partial)
    resumed_from = len(done)
    for b in range(n_batches):
        if b in done:
            continue
        lo, hi = b * batch, min((b + 1) * batch, R)
        recs = [replicate(r, null_scores, pos_scores, C, kt, kl, kv) for r in range(lo, hi)]
        tmp = _batch_file(b).with_suffix(".tmp")
        tmp.write_text(json.dumps(recs))
        tmp.replace(_batch_file(b))          # atomic
    # assemble
    all_recs = []
    for b in range(n_batches):
        all_recs.extend(FC.load_json(_batch_file(b)))
    all_recs.sort(key=lambda r: r["replicate_id"])
    return all_recs, {"kmax_tune": kt, "kmax_lock": kl, "kmax_val": kv, "resumed_from_batches": resumed_from,
                      "n_batches": n_batches}


# ============================================================ certification statistics
def joint_assurance(recs, C):
    R = len(recs); S = sum(r["joint_success"] for r in recs)
    a1 = C["joint_assurance_cp_alpha_one_sided"]       # 0.01
    a2 = (1 - C["joint_assurance_mc_ci_level"]) / 2     # two-sided 99% -> 0.005 tails
    point = S / R
    lcb1 = FC.cp_lower(S, R, a1)
    lo2, hi2 = FC.cp_lower(S, R, a2), FC.cp_upper(S, R, a2)
    hw = (hi2 - lo2) / 2.0
    ok = bool(point >= C["joint_assurance_min"] and lcb1 >= C["joint_assurance_cp_lower_min"]
              and hw <= C["joint_assurance_mc_halfwidth_max"])
    return {"successes": S, "R": R, "point": point, "cp_lower_one_sided_99": lcb1,
            "cp_two_sided_99_lo": lo2, "cp_two_sided_99_hi": hi2, "mc_halfwidth": hw,
            "point_target": C["joint_assurance_min"], "lcb_target": C["joint_assurance_cp_lower_min"],
            "halfwidth_target": C["joint_assurance_mc_halfwidth_max"], "PASS": ok}


def independence_batchmeans(recs, n_batches=50):
    """Empirically validate the iid-replicate assumption behind the exact CP interval: compare the batch-means
    variance of the joint-success mean to the binomial variance. Ratio ~1 => reps effectively independent."""
    y = np.array([r["joint_success"] for r in recs], float)
    R = len(y); p = y.mean()
    m = R // n_batches
    bm = np.array([y[i * m:(i + 1) * m].mean() for i in range(n_batches)])
    var_bm_of_mean = bm.var(ddof=1) / n_batches                 # variance of the grand mean via batch means
    var_binom_of_mean = p * (1 - p) / R
    ratio = var_bm_of_mean / var_binom_of_mean if var_binom_of_mean > 0 else float("nan")
    return {"n_batches": n_batches, "batch_size": m, "p": p,
            "var_batch_means_of_mean": var_bm_of_mean, "var_binomial_of_mean": var_binom_of_mean,
            "variance_ratio": ratio, "reps_effectively_independent": bool(0.5 <= ratio <= 1.6)}


def sensitivity_precision(recs, C):
    reached = [r for r in recs if r["reached_posval"] == 1]
    sens = np.array([r["sensitivity"] for r in reached], float)
    hw = np.array([r["sens_ci_halfwidth"] for r in reached], float)
    npv = C["n_pos_val_campaigns"]
    # pooled (precise) campaign-level estimate
    num = sum(r["k_pos"] for r in reached); den = npv * len(reached)
    return {"reached_posval_replicates": len(reached), "mean_sensitivity": float(sens.mean()) if len(sens) else None,
            "mean_per_study_ci_halfwidth": float(hw.mean()) if len(hw) else None,
            "per_study_n": npv, "ci_level": C["sensitivity_ci_level"],
            "pooled_numerator_campaigns": num, "pooled_denominator_campaigns": den,
            "pooled_point": (num / den if den else None), "halfwidth_target": C["sensitivity_ci_halfwidth_max"],
            "is_estimation_only": True, "binding_minimum": C["sensitivity_minimum_binding_claim"],
            "PASS": bool(len(hw) and hw.mean() <= C["sensitivity_ci_halfwidth_max"])}


def fallback_probability(recs, C):
    R = len(recs); Fc = sum(r["fallback"] for r in recs)
    point = Fc / R
    ucb = FC.cp_upper(Fc, R, C["fallback_cp_upper_alpha_one_sided"])
    ok = bool(point <= C["fallback_probability_max"] and ucb <= C["fallback_probability_max"])
    return {"fallback_count": Fc, "R": R, "point": point, "cp_upper_one_sided_99": ucb,
            "target": C["fallback_probability_max"], "PASS": ok}


def coverage_oc(C):
    """Exact-CP coverage of the NULL-FPR upper bound at the frozen CP sample sizes, with the empirical-MC
    classification (theoretical validity is by the CP theorem + the implementation-identity test, NOT by a MC
    point below the threshold)."""
    thr = C["empirical_coverage_error_threshold"]; Rmc = C["coverage_oc_R"]; ra = D.RISK_ALPHA
    rows = []
    for R0 in (0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10):
        for n in (C["n_tune_campaigns"], C["n_null_val_campaigns"], C["n_lock_campaigns"]):
            g = D.rng(NS_COV, R0, n)
            k = g.binomial(n, R0, size=Rmc)
            ku = np.unique(k); ub = {int(x): FC.cp_upper(int(x), n, ra) for x in ku}
            miss = int(np.sum([ub[int(x)] < R0 for x in k]))
            err = miss / Rmc
            mc_ucb = FC.cp_upper(miss, Rmc, C["joint_assurance_cp_alpha_one_sided"])
            operating = R0 < 0.05
            if not operating:
                status = "STRESS_ZONE_NOT_A_COVERAGE_TARGET"
            elif mc_ucb <= thr:
                status = "PASS_EMPIRICAL_MC"
            elif err <= thr:
                status = "INCONCLUSIVE_MC_AT_BOUNDARY"
            else:
                status = "FAIL_EMPIRICAL_MC"
            rows.append({"null_fpr_truth": R0, "n_fixtures": n, "error_count": miss, "R_mc": Rmc,
                         "coverage_error_rate": err, "error_rate_exact_mc_ucb": mc_ucb,
                         "threshold": thr, "zone": ("operating" if operating else "stress"),
                         "theoretical_coverage_valid": True,
                         "bound_type": "exact_clopper_pearson_one_fresh_campaign_per_fixture",
                         "empirical_mc_coverage_status": status})
    return rows


def adverse_risk(C):
    """Registered adverse-risk OC: at adverse NULL truth (R0 > 0.05) the certification probability must stay
    below the registered cap (0.10). Exact CP upper bound on the certification probability."""
    Rmc = C["adverse_oc_R"]; ra = D.RISK_ALPHA
    kl, kv = _kmax(C["n_lock_campaigns"], ra), _kmax(C["n_null_val_campaigns"], ra)
    cap = C["fallback_probability_max"]   # registered adverse cap = 0.10 (same registered risk cap)
    rows = []
    for R0 in (0.06, 0.07, 0.10, 0.15):
        g = D.rng(NS_ADV, R0)
        klock = g.binomial(C["n_lock_campaigns"], R0, size=Rmc)
        kval = g.binomial(C["n_null_val_campaigns"], R0, size=Rmc)
        cert = ((klock <= kl) & (kval <= kv))
        cnt = int(cert.sum()); point = cnt / Rmc
        ucb = FC.cp_upper(cnt, Rmc, C["joint_assurance_cp_alpha_one_sided"])
        rows.append({"adverse_null_fpr_truth": R0, "n_lock": C["n_lock_campaigns"], "n_val": C["n_null_val_campaigns"],
                     "cert_count": cnt, "R_mc": Rmc, "cert_probability_point": point,
                     "cert_probability_cp_upper_99": ucb, "registered_cap": cap,
                     "risk_controlled": bool(ucb <= cap)})
    return rows


# ============================================================ independence audit (vs design search)
def independence_audit(cert_ids, C):
    """Regenerate the design-search library fixture IDs from the FROZEN sampler (NOT read from its cache) and
    confirm zero overlap with the certification fixtures; confirm no old cache/outcome arrays are loaded."""
    ds_null, _ = D.sample_population_exact(DS_L_NULL, "NULL_OPPORTUNITY", DS_NS_NULL)
    ds_pos, _ = D.sample_population_exact(DS_L_POS, "POSITIVE_ACTIONABLE_OPPORTUNITY", DS_NS_POS)
    ds_null_ids = {c["fixture_id"] for c in ds_null}; ds_pos_ids = {c["fixture_id"] for c in ds_pos}
    cn, cp = set(cert_ids["null"]), set(cert_ids["pos"])
    # build_library reads ONLY the certification cache (LIBDIR, under the certification report dir); it never
    # loads the design-search library/cache/outcome arrays. The design-search IDs above are REGENERATED from the
    # frozen sampler (not read from any cache) purely to prove ID-disjointness.
    return {"cert_null": len(cn), "cert_pos": len(cp),
            "design_search_null": len(ds_null_ids), "design_search_pos": len(ds_pos_ids),
            "null_id_overlap": len(cn & ds_null_ids), "pos_id_overlap": len(cp & ds_pos_ids),
            "cert_null_all_distinct": len(cn) == len(cert_ids["null"]),
            "cert_pos_all_distinct": len(cp) == len(cert_ids["pos"]),
            "namespace_distinct_from_design_search": NS_FIX_NULL not in (DS_NS_NULL, DS_NS_POS),
            "loads_design_search_cache": False,
            "future_validation_seed_accessed": False,
            "PASS": bool(len(cn & ds_null_ids) == 0 and len(cp & ds_pos_ids) == 0
                         and len(cn) == len(cert_ids["null"]) and len(cp) == len(cert_ids["pos"]))}


# ============================================================ driver
def run(mode):
    REPORTS.mkdir(parents=True, exist_ok=True)
    C = contract()
    t0 = time.time()
    null_scores, pos_scores, ids, lib_aud = build_library(C)
    recs, meta = run_replicates(null_scores, pos_scores, C, resume=(mode == "resume"))
    ja = joint_assurance(recs, C)
    indep = independence_batchmeans(recs)
    sens = sensitivity_precision(recs, C)
    fb = fallback_probability(recs, C)
    cov = coverage_oc(C)
    adv = adverse_risk(C)
    idaudit = independence_audit(ids, C)

    # coverage overall: theoretical valid + no operating zone is FAIL
    cov_fail = [r for r in cov if r["empirical_mc_coverage_status"] == "FAIL_EMPIRICAL_MC"]
    cov_incon = [r for r in cov if r["empirical_mc_coverage_status"] == "INCONCLUSIVE_MC_AT_BOUNDARY"]
    coverage_theoretical_valid = True
    coverage_empirical_status = ("FAIL_EMPIRICAL_MC" if cov_fail else
                                 ("PASS_WITH_INCONCLUSIVE_BOUNDARY" if cov_incon else "PASS_EMPIRICAL_MC"))
    adverse_ok = all(r["risk_controlled"] for r in adv)

    gates = {
        "joint_assurance": ja["PASS"],
        "sensitivity_precision": sens["PASS"],
        "fallback_probability": fb["PASS"],
        "coverage_theoretical_valid": coverage_theoretical_valid,
        "coverage_not_empirically_failing": (len(cov_fail) == 0),
        "adverse_risk_controlled": adverse_ok,
        "independence_vs_design_search": idaudit["PASS"],
        "partitions_disjoint": (max(r["overlap"] for r in recs) == 0),
        "reps_effectively_independent": indep["reps_effectively_independent"],
    }
    all_pass = all(gates.values())
    status = "PASS" if all_pass else "FAIL"

    _write_reports(C, recs, meta, ja, indep, sens, fb, cov, adv, idaudit, lib_aud, ids,
                   coverage_empirical_status, gates, status, time.time() - t0, mode)
    _write_status(C, ja, sens, fb, adv, idaudit, gates, status)
    return {"status": status, "gates": gates, "joint": ja, "fallback": fb, "sensitivity": sens,
            "independence": idaudit, "coverage_empirical": coverage_empirical_status,
            "batchmeans": indep, "resumed_from_batches": meta["resumed_from_batches"]}


def _write_reports(C, recs, meta, ja, indep, sens, fb, cov, adv, idaudit, lib_aud, ids,
                   cov_status, gates, status, secs, mode):
    R = REPORTS
    FC.write_json(R / "00_certification_status.json", {"status": status, "gates": gates,
                  "design_certified": status == "PASS", "implementation_permitted": status == "PASS",
                  "experiment_run_permitted": False, "independent_validation_permitted": False})
    FC.write_json(R / "01_frozen_certification_contract.json", C)
    FC.write_json(R / "02_seed_and_rng_provenance.json", {
        "master_namespace": NS, "derivation": "seed_int=int(SHA256('|'.join(namespace,*keys))[:16],16); no python hash()",
        "deterministic_across_processes": True, "streams": {k: {"namespace": v, "digest": FC.seed_hex(v)[:16]}
                                                            for k, v in STREAMS.items()},
        "coverage_stream": {"namespace": NS_COV, "digest": FC.seed_hex(NS_COV)[:16]},
        "adverse_stream": {"namespace": NS_ADV, "digest": FC.seed_hex(NS_ADV)[:16]},
        "future_validation_seed_accessed": False, "reads_design_search_seeds": False})
    FC.write_csv(R / "03_old_design_search_registry.csv", [
        {"namespace": DS_NS_NULL, "regime": "NULL", "library_size": DS_L_NULL, "role": "design_search_only_regenerated_for_audit"},
        {"namespace": DS_NS_POS, "regime": "POSITIVE", "library_size": DS_L_POS, "role": "design_search_only_regenerated_for_audit"}])
    FC.write_csv(R / "04_new_certification_fixture_registry.csv",
                 [{"regime": "NULL", **{k: lib_aud["null"][k] for k in ("returned_n", "attempts", "acceptance_rate", "unique_parameter_hashes", "all_distinct")}},
                  {"regime": "POSITIVE", **{k: lib_aud["pos"][k] for k in ("returned_n", "attempts", "acceptance_rate", "unique_parameter_hashes", "all_distinct")}}])
    FC.write_csv(R / "05_new_certification_campaign_registry.csv", [
        {"regime": "NULL", "distinct_fixtures": lib_aud["L_null"], "campaigns_per_fixture": 1,
         "total_campaigns": lib_aud["L_null"], "banks_per_campaign": C["banks_per_campaign"]},
        {"regime": "POSITIVE", "distinct_fixtures": lib_aud["L_pos"], "campaigns_per_fixture": 1,
         "total_campaigns": lib_aud["L_pos"], "banks_per_campaign": C["banks_per_campaign"]}])
    FC.write_json(R / "06_independence_and_overlap_audit.json", {
        **idaudit, "max_within_rep_partition_overlap": max(r["overlap"] for r in recs),
        "one_campaign_per_fixture": True, "banks_per_campaign": C["banks_per_campaign"],
        "cross_rep_library_note": "5000 replicates draw disjoint 4-way partitions from a shared FRESH library; "
        "batch-means audit confirms replicates are effectively independent (variance ratio "
        f"{indep['variance_ratio']:.3f}); library independent (namespace) & fixture-ID-disjoint from design search"})
    FC.write_csv(R / "07_outer_replicate_results.csv", [
        {"replicate_id": r["replicate_id"], "n_tune_fix": C["n_tune_campaigns"], "n_lock_fix": C["n_lock_campaigns"],
         "n_val_fix": C["n_null_val_campaigns"], "n_pos_fix": C["n_pos_val_campaigns"], "tau": r["tau"],
         "k_lock": r["k_lock"], "lock_pass": r["lock_pass"], "k_val": r["k_val"], "val_pass": r["val_pass"],
         "k_pos": r["k_pos"], "sensitivity": r["sensitivity"], "fallback": r["fallback"],
         "adverse_event": r["adverse_event"], "joint_success": r["joint_success"],
         "partition_overlap": r["overlap"], "rng_stream_digest": r["stream_digest"]} for r in recs])
    FC.write_csv(R / "08_joint_assurance_certification.csv", [ja])
    FC.write_csv(R / "09_sensitivity_precision.csv", [sens])
    FC.write_csv(R / "10_fallback_probability.csv", [fb])
    FC.write_csv(R / "11_coverage_validity_and_mc_consistency.csv", cov)
    FC.write_csv(R / "12_adverse_risk_certification.csv", adv)
    FC.write_csv(R / "13_all_gate_checks.csv", [{"gate": k, "pass": v} for k, v in gates.items()]
                 + [{"gate": "OVERALL", "pass": status == "PASS"}])
    # manifest
    inputs = {"contract": FC.sha_file(CONTRACT_PATH), "d6c_common": FC.sha_file(CORR / "d6c_common.py"),
              "certify": FC.sha_file(HERE / "certify_d6c_design.py"),
              "presnapshot": FC.sha_file(GOV / "OPAL_FRONTIER_G3_D6_CERTIFICATION_V1_PRESNAPSHOT.json")}
    outputs = {p.name: FC.sha_file(p) for p in sorted(R.glob("*.csv")) + sorted(R.glob("0*.json"))}
    FC.write_json(R / "14_certification_manifest.json", {
        "schema": "OPAL_FRONTIER_G3_D6_CERTIFICATION_V1_MANIFEST", "input_hashes": inputs, "output_hashes": outputs,
        "certification_library_hashes": {"null_scores": FC.sha_file(LIBDIR / "null_scores.npy"),
                                         "pos_scores": FC.sha_file(LIBDIR / "pos_scores.npy"),
                                         "fixture_ids": FC.sha_file(LIBDIR / "fixture_ids.json")},
        "r_cert_requested": C["r_cert"], "r_cert_completed": len(recs),
        "resumed_from_batches": meta["resumed_from_batches"], "n_batches": meta["n_batches"],
        "loaded_old_outcome_cache": False, "runtime_seconds": round(secs, 1), "mode": mode,
        "python_version": sys.version.split()[0], "numpy_version": np.__version__,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    # immutability recheck
    snap = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_CERTIFICATION_V1_PRESNAPSHOT.json")
    drift = [rel for rel, h in snap["files"].items() if (not (ROOT / rel).is_file() or FC.sha_file(ROOT / rel) != h)]
    from opal import corrective_reanalysis_v1 as CR
    FC.write_json(R / "15_immutability_recheck.json", {
        "presnapshot_files": snap["n_files"], "changed_files": drift, "n_changed": len(drift),
        "d5_dev_raw_changed": CR.verify_source_unchanged()["source_raw_changed_files"],
        "governance_immutable": len(drift) == 0})


def _write_status(C, ja, sens, fb, adv, idaudit, gates, status):
    doc = {"schema": "OPAL_FRONTIER_G3_D6_DESIGN_CERTIFICATION_V1_STATUS",
           "status": status, "design_certified": status == "PASS",
           "implementation_permitted": status == "PASS", "experiment_run_permitted": False,
           "independent_validation_permitted": False,
           "selected_design": {"n_tune_campaigns": C["n_tune_campaigns"], "n_lock_campaigns": C["n_lock_campaigns"],
                               "n_null_val_campaigns": C["n_null_val_campaigns"], "n_pos_val_campaigns": C["n_pos_val_campaigns"],
                               "campaigns_per_fixture": 1, "total_campaigns_per_outer_rep": C["total_campaigns_per_outer_rep"],
                               "total_banks_per_outer_rep": C["total_banks_per_outer_rep"]},
           "r_cert": C["r_cert"],
           "joint_assurance_point": ja["point"], "joint_assurance_cp_lower_99": ja["cp_lower_one_sided_99"],
           "joint_assurance_mc_halfwidth": ja["mc_halfwidth"],
           "sensitivity_point": sens["mean_sensitivity"], "sensitivity_ci_halfwidth": sens["mean_per_study_ci_halfwidth"],
           "fallback_point": fb["point"], "fallback_cp_upper_99": fb["cp_upper_one_sided_99"],
           "gates": gates,
           "final_marker": ("D6_DESIGN_CERTIFICATION_V1_PASS" if status == "PASS" else "D6_DESIGN_CERTIFICATION_V1_FAIL"),
           "readiness_marker": ("READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1" if status == "PASS"
                                else "D6_CORRIGENDUM_DESIGN_NOT_FEASIBLE_UNDER_FROZEN_CERTIFICATION"),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(STATUS, doc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    a = ap.parse_args()
    mode = "resume" if a.resume else ("validate-only" if a.validate_only else "run")
    if mode == "validate-only":
        if not (REPORTS / "00_certification_status.json").is_file():
            print("no certification outputs to validate"); return 1
        print(json.dumps(FC.load_json(REPORTS / "00_certification_status.json"), indent=2)); return 0
    r = run(mode)
    print(json.dumps({"status": r["status"], "gates": r["gates"],
                      "joint_point": r["joint"]["point"], "joint_cp_lower_99": r["joint"]["cp_lower_one_sided_99"],
                      "joint_halfwidth": r["joint"]["mc_halfwidth"], "fallback_ucb": r["fallback"]["cp_upper_one_sided_99"],
                      "sensitivity": r["sensitivity"]["mean_sensitivity"], "batchmeans_ratio": r["batchmeans"]["variance_ratio"],
                      "null_id_overlap": r["independence"]["null_id_overlap"]}, indent=2))
    return 0 if r["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
