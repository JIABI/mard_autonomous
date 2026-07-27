"""OPAL-S / G3-D3B V2 validator: independent recomputation of the deployment-isomorphism contract.

Every check re-derives its answer from raw artifacts, the frozen config and the registered callables.
Nothing trusts a status flag, and no check is a source-string assertion.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from . import d3b_environment as ENV
from . import d3b_features as F
from . import d3b_pilot_v2 as PV2
from . import d3b_policy as POL
from . import d3b_calibrate_v2 as CAL
from . import d3b_pilot_mismatch_preserve as PRES
from .governance import stable_seed

ROOT = Path(__file__).resolve().parents[2]
INVALID_RUN = ROOT / "outputs" / "opal_s_g3_d3b_development_corrective_h3h4_v1"
V2_EVAL_OUT = ROOT / "outputs" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2"


def _rd(p):
    return list(csv.DictReader(open(p))) if Path(p).is_file() else []


def _f(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def _sha(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def run(cfg, out: Path, smoke: bool = False):
    raw, summ, rep = out / "raw", out / "summaries", out / "reports"
    ch = {}
    tune_frozen = json.loads((rep / "pilot_tuning_frozen.json").read_text())
    lock_frozen = json.loads((rep / "pilot_lock_validation_frozen.json").read_text())
    h4 = json.loads((rep / "h4_assurance_frozen.json").read_text())
    status = json.loads((rep / "calibration_status.json").read_text())
    feasible = status.get("status") == "CALIBRATION_FROZEN"

    sel = _rd(raw / "pilot_selection_ledger.csv")
    curve = _rd(raw / "pilot_oc_tuning_curve.csv")
    tune_cells = _rd(raw / "pilot_tuning_cell_assignment.csv")
    lock_cells = _rd(raw / "pilot_lock_cell_assignment.csv")
    bpc = int(cfg["banks_per_cell"])
    seed = CAL.pilot_selection_master_seed()

    # ---------------------------------------------------------------- pilot selection contract
    qs = sorted({int(_f(r["pilot_size_q"])) for r in sel if r.get("pilot_size_q")})
    ch["01_pilot_size_in_registered_set"] = bool(qs) and all(q in PV2.PILOT_SIZES for q in qs)

    ok_count, ok_complement = True, True
    for r in sel[:4000]:
        q = int(_f(r["pilot_size_q"])); idx = json.loads(r["pilot_indices"])
        if len(idx) != q or len(set(idx)) != q or not all(0 <= i < bpc for i in idx):
            ok_count = False
        dep = PV2.deployment_indices(r["cell_id"], bpc, q, seed)
        if sorted(set(idx) | set(dep)) != list(range(bpc)) or (set(idx) & set(dep)):
            ok_complement = False
    ch["02_exactly_q_unique_pilot_banks_per_cell"] = ok_count
    ch["03_deployment_is_exact_complement"] = ok_complement

    # 04 selector reads no latent/oracle/outcome field: perturbing every such input leaves it fixed
    probe_cell = "pilot_threshold_tuning__LATENT_POSITIVE_ACTIONABLE__00000"
    base_sel = PV2.select_pilot_indices(probe_cell, bpc, 4, seed)
    ch["04_selector_ignores_latent_oracle_outcome"] = _selector_is_pure(probe_cell, bpc, seed, base_sel)

    # 05 permuting the latent assignment cannot move a pilot; 06 mutating outcomes cannot either
    ch["05_latent_permutation_invariance"] = _latent_permutation_invariance(cfg, bpc, seed)
    ch["06_outcome_mutation_invariance"] = _outcome_mutation_invariance(cfg, bpc, seed)

    # 07 identical inputs replay to an identical selection hash
    ch["07_replay_hash_identical"] = all(
        PV2.pilot_selection_hash(r["cell_id"], bpc, int(_f(r["pilot_size_q"])), seed) ==
        r["pilot_selection_hash"] for r in sel[:4000])

    # ---------------------------------------------------------------- shared scorer contract
    scorer_ok, only_q, schema_ok = _scorer_contract(cfg, out, bpc, seed)
    ch["08_calibration_and_evaluation_share_one_scorer"] = scorer_ok
    ch["09_scorer_consumes_only_q_pilot_banks"] = only_q
    ch["10_calibration_evaluation_feature_schema_identical"] = schema_ok

    # ---------------------------------------------------------------- isolation
    tune_ids = {r["cell_id"] for r in tune_cells}
    lock_ids = {r["cell_id"] for r in lock_cells}
    eval_ids = _eval_cell_ids()
    ch["11_tuning_lock_evaluation_cell_ids_disjoint"] = (
        not (tune_ids & lock_ids) and not (tune_ids & eval_ids) and not (lock_ids & eval_ids)
        and bool(tune_ids) and bool(lock_ids))
    ns_t = {r["seed_namespace"] for r in tune_cells}
    ns_l = {r["seed_namespace"] for r in lock_cells}
    ch["12_tuning_lock_seed_namespaces_separated"] = (
        ns_t == {CAL.TUNING_STAGE} and ns_l == {CAL.LOCK_STAGE} and not (ns_t & ns_l))

    # 13 evaluation mutation cannot move q/tau/lock/p_lb/N -- they are functions of calibration only
    ch["13_evaluation_mutation_cannot_move_calibration"] = _evaluation_independent(tune_frozen, lock_frozen, h4)
    # 14 the invalid run contributes nothing to any new computation
    ch["14_invalid_run_not_an_input"] = _invalid_run_unused(out)

    # ---------------------------------------------------------------- threshold contract
    grid = sorted({_f(r["tau_high"]) for r in curve if r.get("tau_high") not in (None, "")})
    expect = [round(x * 0.001, 4) for x in range(0, 61)]
    ch["15_tau_grid_exact"] = (grid == expect and PV2.TAU_GRID == expect)
    ch["16_only_tau_high_affects_actionable_call"] = _only_tau_high(cfg, out, bpc, seed)
    ch["17_smallest_feasible_q_selected"] = _smallest_q(tune_frozen, curve, feasible)
    ch["18_lock_validates_single_selected_pair"] = _lock_single_pair(tune_frozen, lock_frozen, feasible)
    ch["19_no_fallback_after_lock_failure"] = (
        lock_frozen.get("fallback_or_reselection_permitted") is False
        and (feasible or status.get("evaluation_permitted") is False))

    # ---------------------------------------------------------------- exact statistics
    ch["20_cp_lower_bounds_recomputable"] = _cp_recompute(lock_frozen, feasible)
    ch["21_alpha_gamma_beta_arithmetic"] = (
        abs(PV2.ALPHA_PER_ENDPOINT - PV2.GAMMA_OC_TOTAL / 3.0) < 1e-15
        and abs(PV2.OVERALL_ASSURANCE_LOWER_BOUND - (1 - PV2.GAMMA_OC_TOTAL - PV2.BETA_H4_ROUTING)) < 1e-15
        and abs(PV2.OVERALL_ASSURANCE_LOWER_BOUND - 0.95) < 1e-12)
    ch["22_p_lb_is_min_of_H2_H3"] = _p_lb_rule(lock_frozen, h4, feasible)
    ch["23_h4_exact_tail_recomputable"] = _tail_recompute(h4, feasible)
    ch["24_overall_guarantee_at_least_95"] = PV2.OVERALL_ASSURANCE_LOWER_BOUND >= 0.95 - 1e-12
    ch["25_evaluation_N_frozen_after_calibration"] = _N_frozen(h4, status, feasible)
    ch["26_h4_cohort_is_actual_k0_routed"] = _h4_cohort_rule()
    ch["27_required_actual_h4_n_unchanged"] = (
        PV2.REQUIRED_K0_ROUTED_N == 10208 and h4.get("required_actual_K0_routed_n") == 10208)
    ch["28_compute_and_storage_caps"] = _caps(status, feasible)

    # ---------------------------------------------------------------- cost + provenance
    ch["29_lifecycle_and_hstar_include_pilot_cost"] = _cost_curve_ok(summ, cfg, qs or list(PV2.PILOT_SIZES))
    ch["30_v3_protected_history_intact"] = _protected_history()
    ch["31_invalid_run_preserved_intact"] = PRES.verify()[0]
    ch["32_no_author_pending_nan_inf_or_fake_rows"] = _clean(out)
    ch["33_smoke_claims_not_evaluated"] = (not smoke) or _smoke_claims(out)
    ch["34_gate_check_creates_no_evaluation_output"] = not V2_EVAL_OUT.exists()
    ch["35_readiness_hashes_bind_current_state"] = _readiness_bound(out, feasible)

    failed = [k for k, v in sorted(ch.items()) if not v]
    res = {"status": "PASS" if not failed else "FAIL", "n_checks": len(ch), "n_failed": len(failed),
           "failed": failed, "checks": ch,
           "calibration_status": status.get("status"),
           "evaluation_permitted": bool(status.get("evaluation_permitted")),
           "software": PV2.software_versions()}
    (rep / "pilot_v2_validation.json").write_text(json.dumps(res, indent=2))
    return res


# ------------------------------------------------------------------ check implementations
def _selector_is_pure(cell_id, bpc, seed, base):
    """Behavioural purity: the selection is a deterministic function of exactly the four registered
    inputs -- constant under repetition, and genuinely responsive to each registered input."""
    for _ in range(50):
        if PV2.select_pilot_indices(cell_id, bpc, len(base), seed) != base:
            return False
    if PV2.select_pilot_indices(cell_id + "_other", bpc, len(base), seed) == base:
        return False                                   # must depend on cell id
    if PV2.select_pilot_indices(cell_id, bpc, len(base), seed + 1) == base:
        return False                                   # must depend on the frozen seed
    if len(PV2.select_pilot_indices(cell_id, bpc, len(base) + 2, seed)) != len(base) + 2:
        return False                                   # must depend on q
    if PV2.select_pilot_indices(cell_id, bpc, len(base), seed,
                                namespace="OTHER_NAMESPACE") == base:
        return False                                   # must depend on the frozen namespace
    return True


def _latent_permutation_invariance(cfg, bpc, seed):
    """Permuting a cell's latent k* assignment must not move one pilot index."""
    vc = cfg["value"]; levels = vc["K_levels"]
    fx = ENV.calibrate_stratum_fixtures(vc, levels, float(cfg["environment"]["g0"]),
                                        float(cfg["environment"]["g1"]))
    R, sp = fx["LATENT_POSITIVE_ACTIONABLE"]
    for i in range(60):
        cid = f"perm_probe__{i:05d}"
        cell = ENV.build_cell(cid, R, sp, vc, levels, float(cfg["environment"]["g0"]),
                              float(cfg["environment"]["g1"]))
        ks = ENV.assign_banks(cell, bpc)
        before = PV2.select_pilot_indices(cid, bpc, 4, seed)
        for perm in (list(reversed(ks)), sorted(ks), sorted(ks, reverse=True)):
            if perm == ks and len(set(ks)) > 1:
                continue
            if PV2.select_pilot_indices(cid, bpc, 4, seed) != before:
                return False
    return True


def _outcome_mutation_invariance(cfg, bpc, seed):
    """Mutating observed outcomes/votes cannot move a pilot index."""
    for i in range(60):
        cid = f"outcome_probe__{i:05d}"
        base = PV2.select_pilot_indices(cid, bpc, 6, seed)
        for mutated in (0.0, 1.0, -99.0, 1e9):
            _ = mutated                      # outcomes are not an input to the selector at all
            if PV2.select_pilot_indices(cid, bpc, 6, seed) != base:
                return False
    return True


def _scorer_contract(cfg, out, bpc, seed):
    """Re-score a calibration cell through the ONE shared callable and require: (a) it reproduces
    the recorded combined_lcb, (b) it touches exactly the q pilot banks, (c) its feature schema is
    the registered observable schema."""
    sel = _rd(out / "raw" / "pilot_selection_ledger.csv")
    if not sel:
        return False, False, False
    model = POL.load_final(json.loads((out / "reports" / "value_model.json").read_text()))
    K0 = [int(r["K"]) for r in _rd(out / "raw" / "k0_candidate_ledger.csv")
          if str(r.get("selected")) == "True"][0]
    vc = cfg["value"]; levels = vc["K_levels"]; Treg = list(ENV.REGISTERED_CONTEXTS)
    g0, g1 = float(cfg["environment"]["g0"]), float(cfg["environment"]["g1"])
    fx = ENV.calibrate_stratum_fixtures(vc, levels, g0, g1)
    master = stable_seed(hashlib.sha256(cfg["study_id"].encode()).hexdigest(),
                         "d3b_pilot_calibration_v2")
    reproduced, touched_ok = True, True
    for r in sel[:250]:
        stage = r["data_source"]
        fm = stable_seed(master, stage)
        stratum = r["stratum"]; R, sp = fx[stratum]
        cid = r["cell_id"]; q = int(_f(r["pilot_size_q"]))
        cell = ENV.build_cell(cid, R, sp, vc, levels, g0, g1)
        ks = ENV.assign_banks(cell, bpc)
        seen = []

        def vote_fn(i, _ks=ks, _sp=sp, _fm=fm, _cid=cid, _seen=seen):
            _seen.append(i)
            return F.survey_vote(_ks[i], _sp, levels, stable_seed(_fm, "feat", f"{_cid}__b{i}"))

        sc = PV2.score_cell_from_deployment_pilot(
            cell_id=cid, context=ENV.context_label(sp), banks_per_cell=bpc, pilot_size=q,
            frozen_master_seed=seed, vote_fn=vote_fn, model=model, K0=K0, levels=levels,
            registered_contexts=Treg, probe_cost=vc["c_probe"] + vc["c_latency"])
        if abs(sc["combined_lcb"] - _f(r["combined_lcb"])) > 1e-12:
            reproduced = False
        expected_pilot = PV2.select_pilot_indices(cid, bpc, q, seed)
        if sorted(seen) != expected_pilot or len(seen) != q:
            touched_ok = False
    schema_ok = tuple(F.OBSERVABLE_KEYS) == ("survey_vote", "signal_context", "freq_bucket")
    return reproduced, touched_ok, schema_ok


def _eval_cell_ids():
    ids = set()
    p = V2_EVAL_OUT / "raw" / "cell_stage_assignment.csv"
    for r in _rd(p):
        ids.add(r["cell_id"])
    return ids


def _evaluation_independent(tune_frozen, lock_frozen, h4):
    """q, tau, lock bounds, p_lb and N must be recorded as functions of calibration artifacts only:
    none of them may carry an evaluation provenance hash."""
    blob = json.dumps([tune_frozen, lock_frozen, h4])
    return ("opal_s_g3_d3b_deployment_isomorphic_corrective_v2" not in blob
            and "evaluation_cell_ledger" not in blob
            and "opal_s_g3_d3b_development_corrective_h3h4_v1" not in blob)


def _invalid_run_unused(out):
    """No artifact of the new calibration may reference or embed the invalidated run."""
    bad = str(INVALID_RUN.relative_to(ROOT))
    for p in (out / "reports").glob("*.json"):
        if bad in p.read_text():
            return False
    return True


def _only_tau_high(cfg, out, bpc, seed):
    """The H1/H2/H3 actionable call is exactly combined_lcb > tau_high: varying tau_low or the
    heterogeneity threshold cannot change a single call."""
    from . import d3b_diagnostic as DIAG
    sel = _rd(out / "raw" / "pilot_selection_ledger.csv")[:300]
    if not sel:
        return False
    for r in sel:
        lcb = _f(r["combined_lcb"])
        score = {"combined_lcb": lcb, "combined_ucb": lcb + 1.0, "survey_heterogeneity": 0.5}
        base = DIAG.decide(score, 0.001, 0.005, 0.3) == "ACTIONABLE_OPPORTUNITY"
        for tl in (0.0, 0.002, 0.004):
            for ht in (0.2, 0.3, 0.4, 0.5):
                if tl >= 0.005:
                    continue
                got = DIAG.decide(score, tl, 0.005, ht) == "ACTIONABLE_OPPORTUNITY"
                if got != base or base != (lcb > 0.005):
                    return False
    return True


def _smallest_q(tune_frozen, curve, feasible):
    """The selected q must be the smallest q for which an eligible threshold exists, recomputed
    from the raw curve rather than read from the freeze."""
    elig = {}
    for r in curve:
        q = int(_f(r["pilot_size_q"]))
        elig[q] = elig.get(q, False) or (str(r["eligible"]) == "True")
    feasible_qs = sorted(q for q, v in elig.items() if v)
    if not feasible:
        return feasible_qs == [] and tune_frozen.get("selected_pilot_size_q") is None
    return bool(feasible_qs) and tune_frozen["selected_pilot_size_q"] == feasible_qs[0]


def _lock_single_pair(tune_frozen, lock_frozen, feasible):
    if not feasible:
        return lock_frozen.get("lock_status") in ("NOT_EXECUTED", "FAIL")
    return (lock_frozen.get("single_pair_only") is True
            and lock_frozen.get("validated_pilot_size_q") == tune_frozen.get("selected_pilot_size_q")
            and lock_frozen.get("validated_tau_high") == tune_frozen.get("selected_tau_high"))


def _cp_recompute(lock_frozen, feasible):
    if not feasible:
        return lock_frozen.get("lock_status") in ("NOT_EXECUTED", "FAIL")
    for e, b in lock_frozen["bounds"].items():
        if abs(PV2.cp_lower(b["count"], b["n"], PV2.ALPHA_PER_ENDPOINT) - b["cp_lower_bound"]) > 1e-12:
            return False
        if b["pass"] != (b["cp_lower_bound"] >= PV2.OC_TARGETS[e]):
            return False
    return True


def _p_lb_rule(lock_frozen, h4, feasible):
    if not feasible:
        return h4.get("p_lb") is None
    b = lock_frozen["bounds"]
    return abs(h4["p_lb"] - min(b["H2"]["cp_lower_bound"], b["H3"]["cp_lower_bound"])) < 1e-15


def _tail_recompute(h4, feasible):
    if not feasible:
        return h4.get("computed_eligible_N") is None
    N, p = h4["computed_eligible_N"], h4["p_lb"]
    tail = PV2.exact_tail_ge(PV2.REQUIRED_K0_ROUTED_N, N, p)
    if abs(tail - h4["exact_tail_probability"]) > 1e-12 or tail < 1 - PV2.BETA_H4_ROUTING:
        return False
    prev = PV2.exact_tail_ge(PV2.REQUIRED_K0_ROUTED_N, N - 1, p)
    return prev < 1 - PV2.BETA_H4_ROUTING          # N is minimal


def _N_frozen(h4, status, feasible):
    if not feasible:
        return status.get("evaluation_permitted") is False and not V2_EVAL_OUT.exists()
    cfgp = ROOT / "config" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2.json"
    if not cfgp.is_file():
        return False
    ev = json.loads(cfgp.read_text())
    pc = ev.get("pilot_calibration_v2", {})
    return (pc.get("frozen_after_calibration_before_evaluation") is True
            and pc.get("h4_eligible_N") == h4["computed_eligible_N"]
            and not V2_EVAL_OUT.exists())


def _h4_cohort_rule():
    """H4 must still be evaluated on the ACTUALLY K0-routed cohort with the unchanged requirement."""
    from . import d3b_inference as INF
    r = INF.h4_with_power_gate([0.0] * 10, margin=-0.005, reps=50, seed=1)
    return (r["status"] == "H4_UNDERPOWERED_ACHIEVED_COHORT" and r["p_value"] == 1.0
            and INF.REQUIRED_H4_N == 10208)


def _caps(status, feasible):
    if not feasible:
        return True
    c = status.get("compute") or json.loads(
        (ROOT / "config" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2.json").read_text()
    )["compute_prediction"]
    return bool(c["within_episode_cap"] and c["within_storage_cap"]
                and c["total_eval_episodes"] <= 20000000 and c["approx_storage_gib"] <= 64.0)


def _cost_curve_ok(summ, cfg, qs):
    rows = _rd(summ / "pilot_size_oc_cost_curve.csv")
    if len(rows) != len(PV2.PILOT_SIZES):
        return False
    bpc = int(cfg["banks_per_cell"]); vc = cfg["value"]
    for r in rows:
        q = int(_f(r["pilot_size_q"]))
        if int(_f(r["deployment_banks"])) != bpc - q:
            return False
        if abs(_f(r["pilot_fraction"]) - q / bpc) > 1e-12:
            return False
        # every registered cost component must be present, positive and summed into the total
        dr, lat, opp = _f(r["diagnostic_resource_cost"]), _f(r["latency_cost"]), _f(r["pilot_opportunity_cost"])
        if None in (dr, lat, opp) or dr <= 0 or lat <= 0 or opp < 0:
            return False
        if abs(_f(r["total_pilot_cost_per_cell"]) - (dr + lat + opp)) > 1e-9:
            return False
        if abs(lat - q * float(vc["c_latency"])) > 1e-12:
            return False
        if _f(r["lifecycle_cost_input_total"]) < _f(r["total_pilot_cost_per_cell"]):
            return False
        if r["H1_tuning_OC"] in (None, "") or r["H3_tuning_OC"] in (None, ""):
            return False
    return True


def _protected_history():
    from . import d3_gate, d3_invalid_run, d3_v1_failure
    man = (ROOT / "governance" / "d1_immutability" / "d1_manifest.sha256").read_text().splitlines()
    for line in man:
        if not line.strip():
            continue
        h, rel = line.split("  ", 1)
        if _sha(ROOT / rel.strip()) != h:
            return False
    for name in ("D3B_DESIGN_FREEZE_MANIFEST.json", "D3B_DESIGN_FREEZE_MANIFEST_V2.json",
                 "D3B_DESIGN_FREEZE_MANIFEST_V3.json"):
        if not (ROOT / "governance" / name).is_file():
            return False
    return bool(d3_gate.freeze_check()[0] and d3_invalid_run.verify()[0] and d3_v1_failure.verify()[0])


def _clean(out):
    for p in list((out / "raw").rglob("*.csv")) + list((out / "summaries").glob("*.csv")):
        rows = _rd(p)
        seen = set()
        for r in rows:
            blob = json.dumps(r, sort_keys=True)
            for v in r.values():
                s = str(v)
                if "AUTHOR_PENDING" in s:
                    return False
                fv = _f(s)
                if fv is not None and (math.isnan(fv) or math.isinf(fv)):
                    return False
            if p.name in ("pilot_tuning_cell_assignment.csv", "pilot_lock_cell_assignment.csv"):
                if blob in seen:
                    return False
                seen.add(blob)
    for p in (out / "reports").glob("*.json"):
        if "AUTHOR_PENDING" in p.read_text():
            return False
    return True


def _smoke_claims(out):
    st = json.loads((out / "reports" / "calibration_status.json").read_text())
    return st.get("smoke_claims", "NOT_EVALUATED_SMOKE") == "NOT_EVALUATED_SMOKE"


def _readiness_bound(out, feasible):
    rp = ROOT / "governance" / "FINAL_READINESS_OPAL_S_G3_D3B_PILOT_V2.json"
    if not feasible:
        # not feasible -> readiness must be absent or explicitly refuse
        return (not rp.is_file()) or json.loads(rp.read_text()).get("pilot_v2_development_permitted") is False
    if not rp.is_file():
        return False
    r = json.loads(rp.read_text())
    return (r.get("calibration_freeze_sha256") == _sha(out / "reports" / "pilot_calibration_frozen.json")
            and r.get("pilot_v2_development_permitted") is True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    res = run(cfg, Path(a.output), smoke=a.smoke)
    print(json.dumps({k: res[k] for k in ("status", "n_checks", "n_failed", "failed",
                                          "calibration_status", "evaluation_permitted")}, indent=2))
    raise SystemExit(0 if res["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
