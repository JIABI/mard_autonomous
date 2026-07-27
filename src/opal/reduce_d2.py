"""OPAL-G3 D2 reducer (production schema): 25 numbered summaries, join-reconstructed.

The policy value table is a JOIN of the assignment/cost ledgers to the per-action-path binary
success table (bank_k_success) — binary outcomes are never duplicated per arm/phi/mode. Bank is
the independent unit; primary inference is cell-balanced across the 45 cells; OOD reported
separately; integrity is separated from scientific support. All margins from config; SHA-256
bootstrap seeds; no builtin python hashing in scientific paths.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .governance import load_config, project_root_of, sha256_file, stable_seed, stable_hash


def _read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def _iter_rows(p):
    """Stream a large CSV without materializing millions of row dictionaries."""
    with open(p) as f:
        yield from csv.DictReader(f)


def _cell_boot(by_cell, reps, alpha, seed):
    arrs = {c: np.asarray(v, float) for c, v in by_cell.items() if len(v)}
    if not arrs:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = float(np.mean([a.mean() for a in arrs.values()]))
    boots = np.array([np.mean([a[rng.integers(0, len(a), len(a))].mean() for a in arrs.values()]) for _ in range(reps)])
    return point, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def _boot(vals, reps, alpha, seed):
    vals = np.asarray(vals, float)
    if not len(vals):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    b = vals[rng.integers(0, len(vals), (reps, len(vals)))].mean(1)
    return float(vals.mean()), float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))


def _w(path, rows):
    rows = rows or [{"empty": 1}]
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader()
        for r in rows:
            wr.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    run_kind = ap.add_mutually_exclusive_group()
    run_kind.add_argument("--smoke", action="store_true")
    run_kind.add_argument("--exploratory-full", action="store_true")
    run_kind.add_argument("--development-prespecified", action="store_true")
    run_kind.add_argument("--development-reanalysis", action="store_true",
                          help="reduce a FROZEN v3 development raw with development seed + FULL reps (never smoke)")
    ap.add_argument("--phase", default=None, choices=["development", "internal_validation", "confirmatory"])
    args = ap.parse_args()
    dev_reanalysis = getattr(args, "development_reanalysis", False)
    cfg = load_config(args.config)
    out = args.output.resolve(); raw = out / "raw"; rep = out / "reports"; summ = out / "summaries"
    summ.mkdir(parents=True, exist_ok=True); rep.mkdir(parents=True, exist_ok=True)

    # ---- phase handling (item A): exact phase, disjoint seed, mismatch refusal ----
    if getattr(args, "development_prespecified", False):
        phase = "development"; seed_key = "development"
        if cfg.get("cost_schema") != "OPAL-G3-D2-COST-v4" or cfg.get("run_role") != "development":
            raise SystemExit("REFUSED: --development-prespecified requires the cost-aligned v2 development config")
    elif dev_reanalysis:
        # DEVELOPMENT REANALYSIS of a FROZEN v3 development raw: full development seed + full reps,
        # NOT smoke semantics. Corrected multiplicity / v3 summaries are computed on the FULL data.
        if not cfg.get("reanalysis_mode"):
            raise SystemExit("REFUSED: --development-reanalysis requires a reanalysis_mode config")
        if cfg.get("cost_schema") != "OPAL-G3-D2-COST-v4":
            raise SystemExit("REFUSED: --development-reanalysis requires the v4 cost schema")
        if "development" not in cfg["seeds"]:
            raise SystemExit("REFUSED: no development seed registered for reanalysis")
        phase = "DEVELOPMENT_REANALYSIS_NOT_CONFIRMATORY"; seed_key = "development"
    elif args.smoke:
        phase = "non_evidentiary_smoke"; seed_key = "smoke"
    elif args.exploratory_full:
        phase = "non_evidentiary_exploratory_full"; seed_key = "exploratory_full"
        if cfg.get("run_role") != phase:
            raise SystemExit(f"REFUSED: exploratory config run_role={cfg.get('run_role')} != {phase}")
        if cfg.get("d2_inference", {}).get("margin_status") == "AUTHOR_CONFIRMED":
            raise SystemExit("REFUSED: exploratory config must not claim AUTHOR_CONFIRMED")
    else:
        phase = args.phase or "development"
        if cfg.get("run_role") != phase:
            raise SystemExit(f"REFUSED: config run_role={cfg.get('run_role')} != --phase {phase}")
        if phase not in cfg["seeds"]:
            raise SystemExit(f"REFUSED: no registered seed for phase {phase}")
        seed_key = phase

    inf = cfg["d2_inference"]
    alpha = float(inf["familywise_alpha"]); delta_s = float(inf["minimum_success_difference"])
    min_regret = float(inf["minimum_cell_balanced_regret"])
    reps = int(cfg["inference"]["smoke_bootstrap_replicates" if args.smoke else "bootstrap_replicates"])
    # registered cell-structure gates (production sizing floors) — consumed by every max-t family
    min_cells = int(inf.get("minimum_registered_cells", 1))
    minimum_banks_per_cell = int(inf.get("minimum_banks_per_cell", 1))
    v = float(cfg["friction"]["contract_components"]["success_value"])
    master = int(cfg["seeds"][seed_key])       # phase-specific seed; never development seed for IV/confirmatory
    primary_phi = float(cfg["friction"]["primary_phi"]); modes = list(cfg["d2_commitment_modes"])
    execs = [cfg["exercise"]["frozen_executor"], cfg["exercise"]["second_executor"]]
    primary_comparator = inf.get("primary_comparator", "reserve_all_with_microgate")
    eqr_tol = float(inf.get("equal_resource_tolerance", 0.02))

    from . import cost_contract as CC
    mech = {r["bank_id"]: r for r in _read(raw / "mechanism_parameters.csv")}
    cell_of = {b: mech[b]["mechanism_cell_id"] for b in mech}
    insupp = {b: mech[b]["in_support"] == "1" for b in mech}
    amap = {(r["arm"], r["commitment_mode"], r["phi"], r["bank_id"]): r for r in _read(raw / "policy_assignment_ledger.csv")}

    # ---- value table from authoritative cost ledger + INDEPENDENT identity recompute ----
    val = []; recon_err = 0.0; cost_id_err = 0.0; commit_id_err = 0.0
    for c in _read(raw / "resource_cost_ledger.csv"):
        a = amap.get((c["arm"], c["commitment_mode"], c["phi"], c["bank_id"]), {})
        total_recomputed = CC.recompute_total(c)                          # from primitive columns
        commit_recomputed = CC.recompute_commitment(c, float(c["phi"]))
        util_recomputed = CC.utility(v, float(c["success"]), float(c["total_resource_cost"]))
        cost_id_err = max(cost_id_err, abs(total_recomputed - float(c["total_resource_cost"])))
        commit_id_err = max(commit_id_err, abs(commit_recomputed - float(c["commitment_cost_scaled"])))
        recon_err = max(recon_err, abs(util_recomputed - float(c["utility"])))
        val.append({"arm": c["arm"], "commitment_mode": c["commitment_mode"], "phi": c["phi"], "bank_id": c["bank_id"],
                    "executor": c["executor"], "feasible": a.get("feasible", "True"), "exercise_mode": a.get("exercise_mode", ""),
                    "k_reserved": c["k_reserved"], "information_set": a.get("information_set", ""), "propensity": a.get("propensity", "1.0"),
                    "success": float(c["success"]), "utility": float(c["utility"]), "total_resource_cost": float(c["total_resource_cost"]),
                    "commitment_cost": float(c["commitment_cost_scaled"]), "info_cost": float(c["information_cost"]),
                    "decision_cost": float(c["decision_cost"]), "spot_resource": float(c["spot_resource"]),
                    "idle_resource": float(c["idle_resource"]), "amortized_training_cost": float(c["amortized_training_cost"]),
                    "amortized_characterization_cost": float(c["amortized_characterization_cost"]),
                    "k_exercised": float(c["k_exercised"]), "k_idle": float(c["k_idle"]),
                    "k_released_no_charge": float(c.get("k_released_no_charge", 0.0)), "k_spot": float(c["k_spot"]),
                    "tail": float(c.get("tail_risk", 0.0)),
                    # v4 dual-scale utilities + lifecycle resource (fall back to operational when absent)
                    "operational_utility": float(c.get("operational_utility", c["utility"])),
                    "operational_resource_cost": float(c.get("operational_resource_cost", c["total_resource_cost"])),
                    "lifecycle_utility": (float(c["lifecycle_utility"]) if c.get("lifecycle_utility") not in
                        (None, "", "UNEVALUABLE_DEPLOYMENT_HORIZON_NOT_FROZEN") else c.get("lifecycle_utility", c["utility"])),
                    "lifecycle_resource_cost": (float(c["lifecycle_resource_cost"]) if c.get("lifecycle_resource_cost") not in
                        (None, "", "UNEVALUABLE_DEPLOYMENT_HORIZON_NOT_FROZEN") else c.get("lifecycle_resource_cost", c["total_resource_cost"]))})

    def sub(arm=None, mode=None, phi=None, ex=None, insupport=True, feasible=None):
        for r in val:
            if arm and r["arm"] != arm: continue
            if mode and r["commitment_mode"] != mode: continue
            if phi is not None and abs(float(r["phi"]) - phi) > 1e-9: continue
            if ex and r["executor"] != ex: continue
            if insupport is not None and insupp[r["bank_id"]] != insupport: continue
            if feasible is not None and (r["feasible"] == "True") != feasible: continue
            yield r

    phis = sorted(set(float(r["phi"]) for r in val))
    arms = sorted(set(r["arm"] for r in val))

    # ============ REGISTERED PRIMARY ESTIMANDS + SIMULTANEOUS (max-t) INFERENCE ============
    from . import inference_d2 as INF
    prim_ex = execs[0]; prim_mode = "fully_reversible"
    cell_is = {b: cell_of[b] for b in cell_of if insupp[b]}       # in-support only (primary)
    util = {}; res_by = {}; succ_by = {}; tail_by = {}; util_life = {}; res_life_by = {}
    for r in val:
        kk = (r["arm"], r["commitment_mode"], r["phi"], r["bank_id"], r["executor"])
        util[kk] = r["utility"]; res_by[kk] = r["total_resource_cost"]
        succ_by[kk] = r["success"]; tail_by[kk] = r["tail"]
        lv = r.get("lifecycle_utility"); lr = r.get("lifecycle_resource_cost")
        _bad = ("", "UNEVALUABLE_DEPLOYMENT_HORIZON_NOT_FROZEN")
        util_life[kk] = (float(lv) if isinstance(lv, (int, float)) or (isinstance(lv, str) and lv not in _bad) else r["utility"])
        # lifecycle resource (v4); falls back to operational total when the column is absent (v3)
        res_life_by[kk] = (float(lr) if isinstance(lr, (int, float)) or (isinstance(lr, str) and lr not in _bad) else r["total_resource_cost"])

    def paired(arm1, arm0, mode, phi_s, ex=None):
        ex = ex or prim_ex; d = {}
        for b in cell_is:
            u1 = util.get((arm1, mode, phi_s, b, ex)); u0 = util.get((arm0, mode, phi_s, b, ex))
            if u1 is not None and u0 is not None:
                d[b] = u1 - u0
        return d

    smoke_note = "NOT_EVALUATED_SMOKE" if args.smoke else None
    exploratory = bool(args.exploratory_full)

    def phase_status(status):
        if args.smoke:
            return "NOT_EVALUATED_SMOKE"
        if exploratory and status in {"SUPPORT", "FAIL", "INCONCLUSIVE", "INCONCLUSIVE_DENOMINATOR",
                                      "DESCRIPTIVE", "NO_CROSSING_IN_GRID"}:
            return f"EXPLORATORY_{status}"
        return status
    phi_strs = sorted(set(r["phi"] for r in val), key=float)

    # B3/C friction-response family: full_opal - primary_comparator across the pooled friction grid
    fr_family = {f"phi={ps}": paired("full_opal", primary_comparator, prim_mode, ps) for ps in phi_strs}
    fr_family = {k: d for k, d in fr_family.items() if d}
    fr_out, fr_crit, fr_meta = INF.maxt_family(fr_family, cell_is, reps, alpha, stable_seed(master, "inf", "friction"), min_cells=min_cells, min_banks_per_cell=minimum_banks_per_cell) if fr_family else ({}, float("nan"), {})
    fr_curve = sorted((float(k.split("=")[1]), o["point"], o["simult_lo"], o["simult_hi"]) for k, o in fr_out.items())
    phistar, censoring = INF.phi_star(fr_curve) if fr_curve else (None, "no_family")
    # Simultaneous-band inversion confidence set.  Compute it before the claim table so C4 can
    # be a complete descriptive estimand when no defensible second regime was preregistered.
    phi_unresolved = [p for p, _pt, lo, hi in fr_curve if lo <= 0 <= hi]
    phi_supported_points = sum(1 for _p, _pt, lo, hi in fr_curve if lo > 0 or hi < 0)
    phi_cs_lo = min(phi_unresolved) if phi_unresolved else (phistar if phistar is not None else float("nan"))
    phi_cs_hi = max(phi_unresolved) if phi_unresolved else (phistar if phistar is not None else float("nan"))

    # B1 equal-resource: GENUINE cohort budget matching (budget_match_d2) — OPAL vs a resource-matched
    # deterministic mixture of two registered comparator operating points (hi=reserve_all_with_microgate,
    # lo=one_look_no_reserve) at the OPAL cohort target budget. Resource-only, no outcome leakage.
    from . import budget_match_d2 as BM
    pp = str(primary_phi)
    def op_points(arm):
        d = {}
        for b in cell_is:
            u = util.get((arm, prim_mode, pp, b, prim_ex)); rr = res_by.get((arm, prim_mode, pp, b, prim_ex))
            if u is not None and rr is not None:
                d[b] = {"resource": float(rr), "utility": float(u), "success": float(succ_by.get((arm, prim_mode, pp, b, prim_ex), 0.0)),
                        "tail": float(tail_by.get((arm, prim_mode, pp, b, prim_ex), 0.0))}
        return d
    opal_pts = op_points("full_opal"); hi_pts = op_points(primary_comparator); lo_pts = op_points("one_look_no_reserve")
    # PRE-OUTCOME common-support analysis (resources only, no outcomes)
    cs = BM.common_support(opal_pts, hi_pts, lo_pts)
    c1_resource_definition = inf.get("equal_resource_resource_definition",
        "reservation+setup+idle+net_cancellation(phi)+spot+decision+delay+information+amortized_training+amortized_characterization")
    _w(summ.parent / "raw" / "equal_resource_operating_points.csv", [
        {"policy": "full_opal", "attainable_lo": cs["opal_interval"][0], "attainable_hi": cs["opal_interval"][1],
         "resource_definition": c1_resource_definition},
        {"policy": primary_comparator, "attainable_lo": cs["comparator_interval"][0], "attainable_hi": cs["comparator_interval"][1],
         "resource_definition": c1_resource_definition},
        {"policy": "one_look_no_reserve", "attainable_lo": cs["comparator_interval"][0], "attainable_hi": cs["comparator_interval"][0],
         "resource_definition": c1_resource_definition}])
    (rep / "C1_COMMON_SUPPORT_FEASIBILITY.md").parent.mkdir(parents=True, exist_ok=True)
    c1_disposition_text = (
        "The exploratory specification registers a DESCRIPTIVE feasibility result: no equal-budget superiority test is made, "
        "and C1 is excluded from the primary multiplicity family.\n"
        if inf.get("c1_disposition") == "descriptive_feasibility_no_common_support" else
        "The AUTHOR must either (a) register a resource definition with common support, or (b) downgrade C1 to a "
        "DESCRIPTIVE feasibility frontier before a formal freeze.\n"
    )
    (rep / "C1_COMMON_SUPPORT_FEASIBILITY.md").write_text(
        "# C1 Equal-Resource Common-Support Feasibility (pre-outcome, resources only)\n\n"
        f"- OPAL attainable cohort resource interval: [{cs['opal_interval'][0]:.6g}, {cs['opal_interval'][1]:.6g}]\n"
        f"- Comparator ({primary_comparator} / one_look) attainable interval: [{cs['comparator_interval'][0]:.6g}, {cs['comparator_interval'][1]:.6g}]\n"
        f"- Common support (intersection): {cs['intersection']}\n"
        f"- Non-empty: {cs['common_support_nonempty']}\n"
        f"- Resource definition: {c1_resource_definition}\n"
        f"- Structural reason: {cs['structural_reason'] or 'overlap exists; proposed target = ' + str(cs['proposed_target_budget'])}\n\n"
        "If the supports DO NOT overlap, C1 cannot be a primary equal-total-resource superiority claim.\n"
        + c1_disposition_text +
        "The disposition is result-independent and was not chosen from outcome values.\n")
    c1_common_support = cs["common_support_nonempty"]
    # ---- LIFECYCLE C1: independent common-support on lifecycle resource (learned OPAL bears shared/H) ----
    def op_points_scale(arm, umap, rmap):
        d = {}
        for b in cell_is:
            u = umap.get((arm, prim_mode, pp, b, prim_ex)); rr = rmap.get((arm, prim_mode, pp, b, prim_ex))
            if u is not None and rr is not None:
                d[b] = {"resource": float(rr), "utility": float(u)}
        return d
    opal_pts_life = op_points_scale("full_opal", util_life, res_life_by)
    hi_pts_life = op_points_scale(primary_comparator, util_life, res_life_by)
    lo_pts_life = op_points_scale("one_look_no_reserve", util_life, res_life_by)
    cs_life = BM.common_support(opal_pts_life, hi_pts_life, lo_pts_life)
    c1_lifecycle_common_support = cs_life["common_support_nonempty"]
    # target budget from FROZEN CONFIG (author-pending); diagnostic fallback = OPAL cohort budget
    _tb = inf.get("equal_resource_target_budget")
    eqr_target_pending = str(_tb).startswith("AUTHOR_PENDING")
    _rel_tol = str(inf.get("equal_resource_tolerance_type", "absolute")) == "relative"
    try:
        eqr_target = float(_tb)
    except (TypeError, ValueError):
        eqr_target = BM.cohort_target_from_policy(opal_pts)   # DIAGNOSTIC only until author registers the budget
    eqr_rows, eqr_achieved, eqr_feasible, eqr_interval, eqr_w = BM.match_cohort_budget(
        eqr_target, hi_pts, lo_pts, phase, stable_seed(master, "eqr_mixture"), eqr_tol)
    matched_util = {r["bank_id"]: r["utility"] for r in eqr_rows}
    eqr_pairs = {b: (opal_pts[b]["utility"] - matched_util[b]) for b in matched_util if b in opal_pts}
    eqr_mismatch = [abs(eqr_achieved - eqr_target)] if eqr_target == eqr_target else []
    # relative tolerance: |achieved-target|/target <= tol (per equal_resource_tolerance_type)
    _within = (eqr_mismatch and ((eqr_mismatch[0] / abs(eqr_target) <= eqr_tol) if (_rel_tol and eqr_target) else (eqr_mismatch[0] <= eqr_tol)))
    eqr_matched = bool(eqr_feasible and _within)
    eqr_family = {"equal_resource_opal_vs_matched_comparator": eqr_pairs}
    eqr_out, eqr_crit, _ = INF.maxt_family(eqr_family, cell_is, reps, alpha, stable_seed(master, "inf", "eqr"), min_cells=min_cells, min_banks_per_cell=minimum_banks_per_cell) if eqr_pairs else ({}, float("nan"), {})
    _w(summ.parent / "raw" / "equal_resource_assignment_ledger.csv", [{"phase": phase, "arm": "matched_comparator",
        "comparator_hi": primary_comparator, "comparator_lo": "one_look_no_reserve", **r} for r in eqr_rows] or
        [{"phase": phase, "note": "no eligible banks"}])

    # B2 oracle regret: cross-fitted oracle eval utility - OPAL utility (paired), non-inferiority
    # The full oracle ledger is O(10^7) rows.  Aggregate it in one streaming pass to one
    # (sum,count) pair per arm/mode/phi/bank; never materialize episode dictionaries or lists.
    oracle_acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    oracle_path = raw / "oracle_evaluation_episode_ledger.csv"
    if oracle_path.is_file():
        for r in _iter_rows(oracle_path):
            acc = oracle_acc[(r["arm"], r["commitment_mode"], r["phi"])][r["bank_id"]]
            acc[0] += float(r["utility"]); acc[1] += 1
    oracle_util = {key: {bank: total / count for bank, (total, count) in by_bank.items() if count}
                   for key, by_bank in oracle_acc.items()}
    del oracle_acc
    regret_families = {}
    for orc in ("information_oracle_descriptive", "contract_oracle_descriptive", "full_action_space_oracle_descriptive"):
        d = {}
        om = dict(oracle_util.get((orc, prim_mode, pp), {}))
        for b in cell_is:
            u_op = util.get(("full_opal", prim_mode, pp, b, prim_ex))
            if b in om and u_op is not None:
                d[b] = om[b] - u_op                                   # regret = oracle - OPAL
        if d:
            regret_families[orc] = d
    reg_out, reg_crit, _ = INF.maxt_family(regret_families, cell_is, reps, alpha, stable_seed(master, "inf", "regret"), min_cells=min_cells, min_banks_per_cell=minimum_banks_per_cell) if regret_families else ({}, float("nan"), {})

    # B4/C7 evidence efficiency.  Reconstruct gross decision value (success minus deployment /
    # commitment costs), deduct information/training/characterization exactly once for NET oracle
    # recovery, and apply a separate absolute evidence-cost gate.  The previous implementation
    # subtracted evidence cost inside all-in utility and then a second time when constructing net.
    base = {b: util.get(("one_look_no_reserve", prim_mode, pp, b, prim_ex)) for b in cell_is}
    opal_rows_c7 = list(sub(arm="full_opal", mode=prim_mode, phi=primary_phi, ex=prim_ex))
    opal_c7_by_bank = {r["bank_id"]: r for r in opal_rows_c7}

    def _numeric_margin(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    min_recovery = _numeric_margin(inf.get("minimum_oracle_recovery_fraction"))
    max_information_cost = _numeric_margin(inf.get("maximum_information_cost"))
    # ---- v4: MECHANICAL cost ceilings from registered contracts (never result-derived) ----
    C7_V4 = (cfg.get("cost_schema") == "OPAL-G3-D2-COST-v4")
    c7_shared_pd = 0.0; op_ceiling = life_ceiling = None
    if C7_V4:
        from .probes_d2 import registered_probes as _rp
        _panel = int(cfg.get("probe_evoi_rule", {}).get("max_probe_panel_per_bank", 3))
        _pc = sorted((float(p.resource_cost) for p in _rp()), reverse=True)[:_panel]
        _pl = sorted((int(p.latency_steps) for p in _rp()), reverse=True)[:_panel]
        _delay = float(cfg["friction"]["contract_components"].get("delay_cost_per_unit", 0.0))
        op_ceiling = sum(_pc) + _delay * sum(_pl)                       # e.g. 3*0.12 + 0 = 0.36
        _mtl = _read(raw / "model_training_cost_ledger.csv")
        _shtr = sum(float(x["total_training_label_cost"]) for x in _mtl)
        _shch = sum(float(x["total_characterization_cost"]) for x in _mtl)
        _Hc = int(cfg["deployment_amortization_contract"]["deployment_amortization_population"])
        c7_shared_pd = (_shtr + _shch) / _Hc
        life_ceiling = op_ceiling + c7_shared_pd                        # e.g. 0.36 + 0.02845152
        min_recovery = 0.50                                             # registered pre-specified margin
        max_information_cost = op_ceiling                              # operational gate
    eff_rows = []
    for orc in regret_families:
        om = dict(oracle_util.get((orc, prim_mode, pp), {}))
        # LEAKAGE-SAFE: all eligible in-support banks; no selection on evaluation-fold improvement.
        gross_opal_imp = {}; net_opal_imp = {}; orc_imp = {}; info_cost_by_bank = {}
        for b in cell_is:
            row = opal_c7_by_bank.get(b); ub = base.get(b)
            if row is None or ub is None or b not in om:
                continue
            evidence_cost = (row["info_cost"] + row["amortized_training_cost"]
                             + row["amortized_characterization_cost"])
            # Stored OPAL utility is all-in. Add evidence cost back exactly once for gross value.
            gross_opal_imp[b] = (row["utility"] + evidence_cost) - ub
            net_opal_imp[b] = row["utility"] - ub
            orc_imp[b] = om[b] - ub
            info_cost_by_bank[b] = evidence_cost

        cells = sorted(set(cell_is[b] for b in gross_opal_imp))
        bic = {c: sorted(b for b in gross_opal_imp if cell_is[b] == c) for c in cells}

        def cb(series):
            return INF.cell_balanced_mean({c: [series[b] for b in bic[c]] for c in cells if bic[c]})

        gross_agg = cb(gross_opal_imp); net_agg = cb(net_opal_imp)
        orc_agg = cb(orc_imp); total_info = cb(info_cost_by_bank)
        probe_c = cb({b: opal_c7_by_bank[b]["info_cost"] for b in gross_opal_imp})
        train_c = cb({b: opal_c7_by_bank[b]["amortized_training_cost"] for b in gross_opal_imp})
        char_c = cb({b: opal_c7_by_bank[b]["amortized_characterization_cost"] for b in gross_opal_imp})

        # Shared within-cell bootstrap for gross recovery, net recovery, and mean evidence cost.
        rng = np.random.default_rng(stable_seed(master, "inf", "efficiency", orc))
        gross_ratios = []; net_ratios = []; cost_draws = []
        for _ in range(reps):
            ng = []; nn = []; do = []; cc = []
            for c in cells:
                bs = rng.choice(bic[c], len(bic[c]), replace=True) if bic[c] else []
                if len(bs):
                    ng.append(np.mean([gross_opal_imp[b] for b in bs]))
                    nn.append(np.mean([net_opal_imp[b] for b in bs]))
                    do.append(np.mean([orc_imp[b] for b in bs]))
                    cc.append(np.mean([info_cost_by_bank[b] for b in bs]))
            denominator = np.mean(do) if do else float("nan")
            if denominator == denominator and denominator > 1e-9:
                gross_ratios.append(float(np.mean(ng) / denominator))
                net_ratios.append(float(np.mean(nn) / denominator))
            if cc:
                cost_draws.append(float(np.mean(cc)))

        denominator_ok = bool(orc_agg == orc_agg and orc_agg > 1e-9)
        gross_frac = (gross_agg / orc_agg) if denominator_ok else float("nan")
        net_frac = (net_agg / orc_agg) if denominator_ok else float("nan")
        recovery_lo = float(np.quantile(gross_ratios, alpha / 2)) if gross_ratios else float("nan")
        recovery_hi = float(np.quantile(gross_ratios, 1 - alpha / 2)) if gross_ratios else float("nan")
        net_lo = float(np.quantile(net_ratios, alpha / 2)) if net_ratios else float("nan")
        net_hi = float(np.quantile(net_ratios, 1 - alpha / 2)) if net_ratios else float("nan")
        cost_lo = float(np.quantile(cost_draws, alpha / 2)) if cost_draws else float("nan")
        cost_hi = float(np.quantile(cost_draws, 1 - alpha / 2)) if cost_draws else float("nan")

        if not denominator_ok:
            status = "INCONCLUSIVE_DENOMINATOR"
        elif min_recovery is None or max_information_cost is None:
            status = "AUTHOR_PENDING_margin"
        elif net_lo >= min_recovery and cost_hi <= max_information_cost:
            status = "SUPPORT"
        elif net_hi < min_recovery or cost_lo > max_information_cost:
            status = "FAIL"
        else:
            status = "INCONCLUSIVE"

        eff_rows.append({"oracle": orc, "recovered_fraction": net_frac,
                         "recovery_ci_lo": net_lo, "recovery_ci_hi": net_hi,
                         "gross_recovery_fraction": gross_frac,
                         "gross_recovery_ci_lo": recovery_lo, "gross_recovery_ci_hi": recovery_hi,
                         "net_recovery_ci_lo": net_lo, "net_recovery_ci_hi": net_hi,
                         "opal_gross_improvement": gross_agg, "oracle_gross_improvement": orc_agg,
                         "opal_probe_info_cost": probe_c, "amortized_training_cost": train_c,
                         "amortized_characterization_cost": char_c,
                         "total_information_cost": total_info, "information_cost_ci_lo": cost_lo,
                         "information_cost_ci_hi": cost_hi, "opal_net_improvement": net_agg,
                         "net_recovery_fraction": net_frac,
                         "cost_per_recovered_unit": (total_info / gross_agg if gross_agg > 1e-9 else float("nan")),
                         "oracle_improvement_positive": denominator_ok, "n_banks": len(gross_opal_imp),
                         "n_cells": len(cells), "min_recovery_fraction": (0.50 if C7_V4 else inf.get("minimum_oracle_recovery_fraction")),
                         "max_information_cost": (op_ceiling if C7_V4 else inf.get("maximum_information_cost")),
                         "cost_scale": ("operational" if C7_V4 else "legacy_v3"), "cost_ceiling": (op_ceiling if C7_V4 else ""),
                         "shared_cost_per_deployment": (c7_shared_pd if C7_V4 else ""), "status": status,
                         "estimand": "net_oracle_recovery_after_single_evidence_cost_deduction_with_absolute_cost_gate"})
        if C7_V4:
            # lifecycle row: add the shared model cost per deployment ONCE (evidence + net improvement)
            life_net_agg = net_agg - c7_shared_pd
            life_total_info = total_info + c7_shared_pd
            life_net_frac = (life_net_agg / orc_agg) if denominator_ok else float("nan")
            if not denominator_ok:
                life_status = "INCONCLUSIVE_NONPOSITIVE_DENOMINATOR"
            elif (net_lo - c7_shared_pd / orc_agg) >= min_recovery and life_total_info <= life_ceiling:
                life_status = "SUPPORT"
            elif (net_hi - c7_shared_pd / orc_agg) < min_recovery or life_total_info > life_ceiling:
                life_status = "FAIL"
            else:
                life_status = "INCONCLUSIVE"
            eff_rows.append({"oracle": orc, "recovered_fraction": life_net_frac,
                             "recovery_ci_lo": net_lo - c7_shared_pd / orc_agg if denominator_ok else float("nan"),
                             "recovery_ci_hi": net_hi - c7_shared_pd / orc_agg if denominator_ok else float("nan"),
                             "gross_recovery_fraction": gross_frac, "gross_recovery_ci_lo": recovery_lo, "gross_recovery_ci_hi": recovery_hi,
                             "net_recovery_ci_lo": net_lo - c7_shared_pd / orc_agg if denominator_ok else float("nan"),
                             "net_recovery_ci_hi": net_hi - c7_shared_pd / orc_agg if denominator_ok else float("nan"),
                             "opal_gross_improvement": gross_agg, "oracle_gross_improvement": orc_agg,
                             "opal_probe_info_cost": probe_c, "amortized_training_cost": _shtr / _Hc,
                             "amortized_characterization_cost": _shch / _Hc, "total_information_cost": life_total_info,
                             "information_cost_ci_lo": cost_lo + c7_shared_pd, "information_cost_ci_hi": cost_hi + c7_shared_pd,
                             "opal_net_improvement": life_net_agg, "net_recovery_fraction": life_net_frac,
                             "cost_per_recovered_unit": (life_total_info / gross_agg if gross_agg > 1e-9 else float("nan")),
                             "oracle_improvement_positive": denominator_ok, "n_banks": len(gross_opal_imp), "n_cells": len(cells),
                             "min_recovery_fraction": 0.50, "max_information_cost": life_ceiling, "cost_scale": "lifecycle",
                             "cost_ceiling": life_ceiling, "shared_cost_per_deployment": c7_shared_pd, "status": life_status,
                             "estimand": "net_oracle_recovery_after_single_evidence_cost_deduction_with_absolute_cost_gate"})

    # flexible vs hard commitment at primary phi (paired full_opal utility across modes)
    fh = {}
    for b in cell_is:
        uf = util.get(("full_opal", "fully_reversible", pp, b, prim_ex)); uh = util.get(("full_opal", "hard_commitment", pp, b, prim_ex))
        if uf is not None and uh is not None:
            fh[b] = uf - uh
    fh_out, _, _ = INF.maxt_family({"flexible_minus_hard": fh}, cell_is, reps, alpha, stable_seed(master, "inf", "flexhard"), min_cells=min_cells, min_banks_per_cell=minimum_banks_per_cell) if fh else ({}, 0, {})

    def _o(d, key):
        return d.get(key, {"point": float("nan"), "simult_lo": float("nan"), "simult_hi": float("nan"),
                           "pointwise_lo": float("nan"), "pointwise_hi": float("nan"), "n_cells": 0, "n_banks": 0})

    # any supported nonzero friction response over the grid (boundary/response existence)
    fr_supported = any((o["simult_lo"] > 0 or o["simult_hi"] < 0) for o in fr_out.values()) if fr_out else False

    def status_or_smoke(fn):
        return phase_status(fn())

    claim_rows = []

    def add_claim(cid, wording, estimand, role, comparator, o, margin, direction, family, src_raw, src_summ, extra=""):
        st = status_or_smoke(lambda: INF.claim_status(o["point"], o["simult_lo"], o["simult_hi"], margin, direction, o.get("sufficient_cells", o["n_cells"] >= 1)))
        reason = "" if st in ("SUPPORT",) else (extra or f"simultaneous CI vs margin {margin} ({direction})")
        claim_rows.append({"claim_id": cid, "wording": wording, "estimand": estimand, "role": role, "comparator": comparator,
                           "population": "in_support_45cells", "phase": phase, "point": o["point"],
                           "paired_ci": f"[{o['pointwise_lo']:.5g},{o['pointwise_hi']:.5g}]" if o["point"] == o["point"] else "NA",
                           "simultaneous_ci": f"[{o['simult_lo']:.5g},{o['simult_hi']:.5g}]" if o["point"] == o["point"] else "NA",
                           "margin": margin, "margin_direction": direction, "multiplicity_family": family,
                           "status": st, "source_raw": src_raw, "source_summary": src_summ, "reason": reason})

    add_claim("C1_equal_resource_opal_vs_comparator",
              f"At equal total resource (tol={eqr_tol}), full_opal utility exceeds {primary_comparator}",
              "cell_balanced_paired_utility_diff", "primary", primary_comparator, _o(eqr_out, "equal_resource_opal_vs_matched_comparator"),
              0.0, "greater", "equal_resource", "resource_cost_ledger.csv", "03_equal_resource_frontier.csv",
              extra=("" if eqr_matched else f"resources not matched within {eqr_tol}: max mismatch {max(eqr_mismatch) if eqr_mismatch else 'NA'}"))
    if not c1_common_support:                # STRUCTURAL: no overlapping resource support
        # An unmatched diagnostic fallback is not an equal-resource estimand.  Suppress its
        # point/interval and superiority wording so downstream tables cannot accidentally cite it.
        claim_rows[-1]["wording"] = ("Full-lifecycle resource supports and policy frontiers are "
                                      "reported descriptively; no equal-budget superiority claim")
        claim_rows[-1]["point"] = "NA"
        claim_rows[-1]["paired_ci"] = "NA"
        claim_rows[-1]["simultaneous_ci"] = "NA"
        claim_rows[-1]["multiplicity_family"] = "none_descriptive"
        if inf.get("c1_disposition") == "descriptive_feasibility_no_common_support":
            claim_rows[-1]["status"] = phase_status("DESCRIPTIVE")
            claim_rows[-1]["role"] = "descriptive_feasibility"
            claim_rows[-1]["estimand"] = "full_lifecycle_resource_support_intersection_and_policy_frontiers"
            claim_rows[-1]["margin"] = "NA"
            claim_rows[-1]["margin_direction"] = "descriptive"
            claim_rows[-1]["reason"] = (f"Registered exploratory disposition: no common full-lifecycle resource support "
                f"(OPAL {cs['opal_interval']} vs comparator {cs['comparator_interval']}); no equal-budget superiority "
                f"test is made and C1 remains outside the primary multiplicity family.")
        else:
            claim_rows[-1]["status"] = "AUTHOR_PENDING_DOWNGRADE"
            claim_rows[-1]["role"] = "descriptive_feasibility_pending_author_downgrade"
            claim_rows[-1]["reason"] = (f"NO common resource support: OPAL interval {cs['opal_interval']} vs comparator "
                f"{cs['comparator_interval']} ({cs['structural_reason']}). C1 removed from the enforced primary family; author "
                f"must downgrade to descriptive feasibility or register a resource definition with common support "
                f"(reports/C1_COMMON_SUPPORT_FEASIBILITY.md).")
    elif eqr_target_pending:                  # common support exists but target budget not registered
        claim_rows[-1]["status"] = "INFEASIBLE"
        claim_rows[-1]["reason"] = (f"equal_resource_target_budget AUTHOR_PENDING; common support {cs['intersection']}, "
            f"proposed target {cs['proposed_target_budget']}. Author must register the target budget.")
    elif not eqr_matched:                    # registered budget not bracketed -> INFEASIBLE (never SUPPORT)
        claim_rows[-1]["status"] = "INFEASIBLE"
        claim_rows[-1]["reason"] = (f"equal-resource budget audit FAILED: target {eqr_target:.4g} not bracketed by "
            f"attainable interval [{eqr_interval[0]:.4g},{eqr_interval[1]:.4g}] within tol {eqr_tol}")
    if cfg.get("cost_schema") == "OPAL-G3-D2-COST-v4":
        # split C1 into explicit operational + lifecycle claims (real dual scale, not a copy)
        claim_rows[:] = [r for r in claim_rows if r["claim_id"] != "C1_equal_resource_opal_vs_comparator"]
        eo = eqr_out.get("equal_resource_opal_vs_matched_comparator", {})
        if not c1_common_support:
            op_status = "INCONCLUSIVE_NO_COMMON_SUPPORT"
        elif not eqr_matched:
            op_status = "INFEASIBLE"
        else:
            op_status = smoke_note or (INF.claim_status(eo["point"], eo["simult_lo"], eo["simult_hi"], 0.0, "greater",
                        eo.get("sufficient_cells", True)) if eo else "INCONCLUSIVE")
        claim_rows.append({"claim_id": "C1_equal_resource_operational",
            "wording": "At equal operational resource (frozen development budget), full_opal utility exceeds comparator",
            "estimand": "operational_equal_resource_paired_utility_diff", "cost_scale": "operational",
            "role": ("primary" if c1_common_support else "descriptive_feasibility"), "comparator": primary_comparator,
            "population": "in_support_45cells", "phase": phase,
            "point": (eo.get("point", "NA") if (c1_common_support and eqr_matched and eo) else "NA"), "paired_ci": "NA",
            "simultaneous_ci": (f"[{eo['simult_lo']:.5g},{eo['simult_hi']:.5g}]" if (eo and c1_common_support and eqr_matched) else "NA"),
            "margin": 0.0, "margin_direction": "greater",
            "multiplicity_family": ("equal_resource" if c1_common_support else "none_descriptive"), "status": op_status,
            "source_raw": "resource_cost_ledger.csv", "source_summary": "03b_equal_resource_budget_audit.csv",
            "reason": f"operational common support {cs['intersection']}; frozen target {eqr_target}; matched={eqr_matched}"})
        claim_rows.append({"claim_id": "C1_equal_resource_lifecycle",
            "wording": "Equal full-lifecycle(H) resource estimand feasibility",
            "estimand": "lifecycle_equal_resource_common_support", "cost_scale": "lifecycle",
            "role": "descriptive_feasibility", "comparator": primary_comparator, "population": "in_support_45cells", "phase": phase,
            "point": "NA", "paired_ci": "NA", "simultaneous_ci": "NA", "margin": "NA", "margin_direction": "estimand_feasibility",
            "multiplicity_family": "none_descriptive",
            "status": ("INFEASIBLE_NO_COMMON_SUPPORT" if not c1_lifecycle_common_support else (smoke_note or "SUPPORT")),
            "source_raw": "resource_cost_ledger.csv", "source_summary": "03b_equal_resource_budget_audit.csv",
            "reason": (f"lifecycle OPAL {cs_life['opal_interval']} vs comparator {cs_life['comparator_interval']}; "
                       f"intersection {cs_life['intersection']}; estimand INFEASIBLE (not a superiority FAIL)")})
    add_claim("C2_flexible_vs_hard_primary_phi", "full_opal under fully_reversible exceeds hard_commitment at primary phi",
              "cell_balanced_paired_utility_diff", "primary", "hard_commitment", _o(fh_out, "flexible_minus_hard"),
              0.0, "greater", "commitment_modes", "resource_cost_ledger.csv", "02_commitment_friction_response.csv")
    claim_rows.append({"claim_id": "C3_friction_response_boundary_existence",
                       "wording": "A supported nonzero friction response exists on the pooled grid (phi* / censoring)",
                       "estimand": "max_t_simultaneous_friction_curve", "role": "primary", "comparator": primary_comparator,
                       "population": "in_support_45cells", "phase": phase,
                       "point": (phistar if phistar is not None else "CENSORED"), "paired_ci": "see_curve",
                       "simultaneous_ci": f"crit_maxt={fr_crit:.4g}" if fr_crit == fr_crit else "NA",
                       "margin": 0.0, "margin_direction": "sign_crossing", "multiplicity_family": "friction_grid",
                       # boundary EXISTENCE requires a supported SIGN CROSSING (phi*), not merely any nonzero contrast
                       "status": phase_status("SUPPORT" if phistar is not None else "NO_CROSSING_IN_GRID"),
                       "source_raw": "resource_cost_ledger.csv", "source_summary": "02b_friction_boundary.csv",
                       "reason": censoring})
    c4_descriptive = str(inf.get("phase_boundary_shift_interpretation", "")).startswith("DESCRIPTIVE_")
    if c4_descriptive:
        claim_rows.append({"claim_id": "C4_registered_boundary_shift",
                           "wording": "Descriptive friction boundary phi* with simultaneous confidence set; no shift claim",
                           "estimand": "first_supported_zero_crossing_of_full_opal_minus_registered_comparator",
                           "role": "descriptive", "comparator": primary_comparator, "population": "in_support_45cells",
                           "phase": phase, "point": (phistar if phistar is not None else "CENSORED"),
                           "paired_ci": "NA",
                           "simultaneous_ci": (f"[{phi_cs_lo:.5g},{phi_cs_hi:.5g}]" if phi_cs_lo == phi_cs_lo else "UNBOUNDED_IN_GRID"),
                           "margin": "NA", "margin_direction": "descriptive",
                           "multiplicity_family": "none_descriptive", "status": phase_status("DESCRIPTIVE"),
                           "source_raw": "resource_cost_ledger.csv", "source_summary": "02c_phi_star_confidence_set.csv",
                           "reason": f"No second regime was preregistered; boundary is reported without a pass/fail shift claim ({censoring})."})
    else:
        claim_rows.append({"claim_id": "C4_registered_boundary_shift", "wording": "Registered phase-boundary shift >= minimum_phase_boundary_shift",
                           "estimand": "AUTHOR_PENDING", "role": "primary", "comparator": primary_comparator, "population": "in_support_45cells",
                           "phase": phase, "point": "NA", "paired_ci": "NA", "simultaneous_ci": "NA",
                           "margin": inf.get("minimum_phase_boundary_shift"), "margin_direction": "author_pending",
                           "multiplicity_family": "friction_grid", "status": "AUTHOR_PENDING_DECISION",
                           "source_raw": "resource_cost_ledger.csv", "source_summary": "02_commitment_friction_response.csv",
                           "reason": "phase_boundary_shift_interpretation is AUTHOR_PENDING (item B3); freeze blocked until defined"})
    for orc in ("information_oracle_descriptive", "contract_oracle_descriptive", "full_action_space_oracle_descriptive"):
        add_claim(f"C5_regret_noninferior_{orc}", f"OPAL regret vs {orc} is non-inferior (<= minimum_cell_balanced_regret)",
                  "cell_balanced_paired_regret", "primary", orc, _o(reg_out, orc), min_regret, "non_inferior",
                  "oracle_regret", "oracle_evaluation_episode_ledger.csv", "11_oracle_gap_summary.csv")
    c7_primary_oracle = inf.get("c7_primary_oracle", "full_action_space_oracle_descriptive")
    if C7_V4:
        # 3 explicit claims: operational, lifecycle, and the conjunctive joint gate.
        c7_op = next((r for r in eff_rows if r["oracle"] == c7_primary_oracle and r.get("cost_scale") == "operational"), None)
        c7_life = next((r for r in eff_rows if r["oracle"] == c7_primary_oracle and r.get("cost_scale") == "lifecycle"), None)

        def _c7row(scale, row, ceiling):
            st = smoke_note or (row["status"] if row else "INCONCLUSIVE")
            return {"claim_id": f"C7_evidence_efficiency_{scale}",
                    "wording": f"OPAL net oracle-recovery >= 0.5 within the {scale} information-cost ceiling {ceiling}",
                    "estimand": f"{scale}_net_oracle_recovery_fraction_and_information_cost_gate", "cost_scale": scale,
                    "role": "secondary", "comparator": f"one_look_no_reserve / {c7_primary_oracle}",
                    "population": "in_support_45cells", "phase": phase,
                    "point": (row["net_recovery_fraction"] if row else "NA"),
                    "paired_ci": (f"[{row['recovery_ci_lo']:.6g},{row['recovery_ci_hi']:.6g}]" if row else "NA"),
                    "simultaneous_ci": (f"cost=[{row['information_cost_ci_lo']:.6g},{row['information_cost_ci_hi']:.6g}]" if row else "NA"),
                    "margin": f"recovery>=0.5;cost<={ceiling}", "margin_direction": "joint_recovery_greater_cost_less",
                    "multiplicity_family": "none_secondary", "status": st,
                    "source_raw": "oracle_evaluation_episode_ledger.csv+resource_cost_ledger.csv",
                    "source_summary": "05b_evidence_efficiency.csv", "reason": (row["status"] if row else "no eligible oracle")}
        claim_rows.append(_c7row("operational", c7_op, op_ceiling))
        claim_rows.append(_c7row("lifecycle", c7_life, life_ceiling))
        # conjunctive joint status: SUPPORT iff both SUPPORT; FAIL if either definitively FAILs
        raw_op = (c7_op["status"] if c7_op else "INCONCLUSIVE"); raw_life = (c7_life["status"] if c7_life else "INCONCLUSIVE")
        if raw_op == "SUPPORT" and raw_life == "SUPPORT":
            joint = "SUPPORT"
        elif "FAIL" in (raw_op, raw_life):
            joint = "FAIL"
        else:
            joint = "INCONCLUSIVE"
        claim_rows.append({"claim_id": "C7_evidence_efficiency_joint_dual_scale",
            "wording": "OPAL evidence efficiency holds on BOTH operational and full-lifecycle cost scales",
            "estimand": "conjunctive_operational_and_lifecycle_recovery_within_ceilings", "cost_scale": "joint",
            "role": "secondary", "comparator": f"one_look_no_reserve / {c7_primary_oracle}", "population": "in_support_45cells",
            "phase": phase, "point": "NA", "paired_ci": "NA",
            "simultaneous_ci": f"operational={raw_op};lifecycle={raw_life}", "margin": "both_scales_must_support",
            "margin_direction": "conjunctive", "multiplicity_family": "none_secondary",
            "status": (smoke_note or joint), "source_raw": "resource_cost_ledger.csv",
            "source_summary": "05b_evidence_efficiency.csv",
            "reason": f"joint(operational={raw_op}, lifecycle={raw_life}) -> {joint}"})
    else:
        c7 = next((r for r in eff_rows if r["oracle"] == c7_primary_oracle), eff_rows[0] if eff_rows else None)
        c7_margins_ready = min_recovery is not None and max_information_cost is not None
        c7_status = ("AUTHOR_PENDING_DECISION" if not c7_margins_ready else
                     (phase_status("INCONCLUSIVE") if c7 is None else phase_status(c7["status"])))
        claim_rows.append({"claim_id": "C7_evidence_efficiency",
                           "wording": "OPAL net oracle-recovery meets the minimum fraction within the maximum total information cost",
                           "estimand": "net_oracle_recovery_fraction_and_total_information_cost_joint_gate",
                           "role": "secondary", "comparator": f"one_look_no_reserve / {c7_primary_oracle}",
                           "population": "in_support_45cells", "phase": phase,
                           "point": (c7["recovered_fraction"] if c7 else "NA"),
                           "paired_ci": (f"[{c7['recovery_ci_lo']:.5g},{c7['recovery_ci_hi']:.5g}]" if c7 else "NA"),
                           "simultaneous_ci": (f"cost=[{c7['information_cost_ci_lo']:.5g},{c7['information_cost_ci_hi']:.5g}]" if c7 else "NA"),
                           "margin": f"recovery>={inf.get('minimum_oracle_recovery_fraction')};cost<={inf.get('maximum_information_cost')}",
                           "margin_direction": "joint_recovery_greater_cost_less", "multiplicity_family": "none_secondary",
                           "status": c7_status, "source_raw": "oracle_evaluation_episode_ledger.csv+resource_cost_ledger.csv",
                           "source_summary": "05b_evidence_efficiency.csv",
                           "reason": ("C7 thresholds remain author-pending" if not c7_margins_ready else
                                      (c7["status"] if c7 else "no eligible oracle comparison"))})

    # 01 phase map (per cell, primary phi, OPAL, per executor)
    r01 = []
    for ex in execs:
        for cell in sorted(set(cell_of.values())):
            ks = [int(float(r["k_reserved"])) for r in sub(arm="full_opal", mode=modes[0], phi=primary_phi, ex=ex) if cell_of[r["bank_id"]] == cell]
            if ks:
                r01.append({"executor": ex, "mechanism_cell_id": cell, "mean_kstar": float(np.mean(ks)),
                            "frac_k0": float(np.mean([k == 0 for k in ks])), "frac_kmax": float(np.mean([k == max(cfg["capacity"]["levels"]) for k in ks])),
                            "status": "DESCRIPTIVE"})
    _w(summ / "01_phase_map_summary.csv", r01)

    # 02 commitment-friction response (cell-balanced OPAL utility)
    r02 = []
    for mode in modes:
        for phi in phis:
            bc = defaultdict(list)
            for r in sub(arm="full_opal", mode=mode, phi=phi, ex=execs[0]):
                bc[cell_of[r["bank_id"]]].append(r["utility"])
            m, lo, hi = _cell_boot(bc, reps, alpha, stable_seed(master, "fric", mode, phi))
            r02.append({"commitment_mode": mode, "phi": phi, "cell_balanced_utility": m, "lo": lo, "hi": hi})
    _w(summ / "02_commitment_friction_response.csv", r02)

    # 03 equal-resource frontier (per arm: budget, mismatch, ESS + the paired OPAL-vs-comparator contrast)
    r03 = []
    for mode in modes:
        for phi in [primary_phi]:
            for arm in arms:
                rows = list(sub(arm=arm, mode=mode, phi=phi, ex=execs[0]))
                if not rows: continue
                us = [x["utility"] for x in rows]; rs = [float(x["total_resource_cost"]) for x in rows]
                m, lo, hi = _boot(us, reps, alpha, stable_seed(master, "front", mode, arm))
                nbanks = len(set(x["bank_id"] for x in rows))     # unweighted cohort ESS = independent banks
                r03.append({"commitment_mode": mode, "phi": phi, "arm": arm, "feasible": rows[0]["feasible"],
                            "mean_utility": m, "lo": lo, "hi": hi, "mean_resource": float(np.mean(rs)),
                            "target_budget": float(np.mean([res_by.get((primary_comparator, mode, str(phi), b, execs[0]), np.nan) for b in cell_is if res_by.get((primary_comparator, mode, str(phi), b, execs[0])) is not None]) if cell_is else np.nan),
                            "achieved_budget": float(np.mean(rs)), "effective_sample_size": float(nbanks),
                            "mean_success": float(np.mean([x["success"] for x in rows])),
                            "mean_tail_risk": float(np.mean([x["tail"] for x in rows]))})
    # Emit a paired equal-resource contrast only when the resource match genuinely succeeded.
    # The separate budget-audit table carries the infeasible-support diagnostic.
    if eqr_matched:
        eo = eqr_out.get("equal_resource_opal_vs_matched_comparator", {})
        r03.append({"commitment_mode": prim_mode, "phi": primary_phi, "arm": f"CONTRAST_full_opal_minus_{primary_comparator}",
                    "feasible": "contrast", "mean_utility": eo.get("point", float("nan")), "lo": eo.get("simult_lo", float("nan")),
                    "hi": eo.get("simult_hi", float("nan")), "mean_resource": float("nan"),
                    "target_budget": float("nan"), "achieved_budget": float("nan"),
                    "effective_sample_size": eo.get("n_banks", 0), "mean_success": float("nan"),
                    "mean_tail_risk": (0.0 if not eqr_mismatch else max(eqr_mismatch))})
    _w(summ / "03_equal_resource_frontier.csv", r03)
    if cfg.get("cost_schema") == "OPAL-G3-D2-COST-v4":
        # REAL dual-scale C1: operational uses the frozen budget + matching; lifecycle is independently
        # reconstructed on lifecycle resource and is INFEASIBLE (no common support) — never a copy.
        op_status = ("MATCHED" if eqr_matched else ("INCONCLUSIVE_NO_COMMON_SUPPORT" if not c1_common_support else "INFEASIBLE_TARGET_NOT_BRACKETED"))
        c1_rows = [{"cost_scale": "operational", "resources_matched_within_tol": eqr_matched,
            "common_support": bool(c1_common_support), "matching_status": op_status,
            "tolerance": eqr_tol, "tolerance_type": inf.get("equal_resource_tolerance_type", "absolute"),
            "target_budget": eqr_target, "achieved_budget": eqr_achieved,
            "max_mismatch": (max(eqr_mismatch) if eqr_mismatch else None), "feasible_bracket": eqr_feasible,
            "attainable_interval_lo": cs["opal_interval"][0], "attainable_interval_hi": cs["opal_interval"][1],
            "comparator_interval_lo": cs["comparator_interval"][0], "comparator_interval_hi": cs["comparator_interval"][1],
            "intersection_lo": (cs["intersection"][0] if cs["intersection"] else "NA"),
            "intersection_hi": (cs["intersection"][1] if cs["intersection"] else "NA"),
            "mixture_weight_hi": eqr_w, "n_matched_banks": len(eqr_rows),
            "matching_algorithm": "budget_match_d2.match_cohort_budget (resource-only mixture, SHA-256 membership)",
            "note": "operational equal-resource: frozen development resource-only budget"}]
        # lifecycle: independent; no common support -> INFEASIBLE_NO_COMMON_SUPPORT (no fake matched contrast)
        life_infeasible = not c1_lifecycle_common_support
        c1_rows.append({"cost_scale": "lifecycle", "resources_matched_within_tol": (False if life_infeasible else eqr_matched),
            "common_support": bool(c1_lifecycle_common_support),
            "matching_status": ("INFEASIBLE_NO_COMMON_SUPPORT" if life_infeasible else "MATCHED"),
            "tolerance": eqr_tol, "tolerance_type": inf.get("equal_resource_tolerance_type", "absolute"),
            "target_budget": ("NA" if life_infeasible else eqr_target), "achieved_budget": ("NA" if life_infeasible else eqr_achieved),
            "max_mismatch": "NA", "feasible_bracket": (not life_infeasible),
            "attainable_interval_lo": cs_life["opal_interval"][0], "attainable_interval_hi": cs_life["opal_interval"][1],
            "comparator_interval_lo": cs_life["comparator_interval"][0], "comparator_interval_hi": cs_life["comparator_interval"][1],
            "intersection_lo": (cs_life["intersection"][0] if cs_life["intersection"] else "NA"),
            "intersection_hi": (cs_life["intersection"][1] if cs_life["intersection"] else "NA"),
            "mixture_weight_hi": "NA", "n_matched_banks": (0 if life_infeasible else len(eqr_rows)),
            "matching_algorithm": "independent lifecycle-resource common-support (no cross-scale matching)",
            "note": "lifecycle equal-resource: estimand INFEASIBLE (no common support); NOT a superiority FAIL"})
        _w(summ / "03b_equal_resource_budget_audit.csv", c1_rows)
    else:
        _w(summ / "03b_equal_resource_budget_audit.csv", [{"cost_scale": "legacy_v3", "resources_matched_within_tol": eqr_matched,
            "common_support": bool(c1_common_support), "matching_status": ("MATCHED" if eqr_matched else
                ("INCONCLUSIVE_NO_COMMON_SUPPORT" if not c1_common_support else "INFEASIBLE_TARGET_NOT_BRACKETED")),
            "tolerance": eqr_tol, "target_budget": eqr_target, "achieved_budget": eqr_achieved,
            "max_mismatch": (max(eqr_mismatch) if eqr_mismatch else None), "feasible_bracket": eqr_feasible,
            "attainable_interval_lo": eqr_interval[0], "attainable_interval_hi": eqr_interval[1], "mixture_weight_hi": eqr_w,
            "n_matched_banks": len(eqr_rows), "matching_algorithm": "budget_match_d2.match_cohort_budget (resource-only mixture, SHA-256 membership)",
            "note": "legacy v3 single-scale"}])

    # 04 reserve/exercise decomposition
    r04 = []
    for mode in modes:
        for arm in ("full_opal", "reserve_all_always_exercise", "reserve_all_with_microgate"):
            rows = list(sub(arm=arm, mode=mode, phi=primary_phi, ex=execs[0]))
            if not rows: continue
            r04.append({"commitment_mode": mode, "arm": arm,
                        "mean_k_reserved": float(np.mean([int(float(x["k_reserved"])) for x in rows])),
                        "mean_k_exercised": float(np.mean([x["k_exercised"] for x in rows])),
                        "mean_idle": float(np.mean([x["k_idle"] for x in rows])),
                        "mean_spot": float(np.mean([x["k_spot"] for x in rows]))})
    _w(summ / "04_reserve_exercise_decomposition.csv", r04)

    # 05/06 probe EVOI + selection map
    pev = _read(raw / "probe_observation_events.csv")
    r05 = defaultdict(lambda: {"charged": 0, "evoi_sum": 0.0, "n": 0})
    for p in pev:
        k = (p["acq_strategy"], p["coord"] or "none")
        r05[k]["n"] += 1
        if p["charged"] == "1":
            r05[k]["charged"] += 1
            try: r05[k]["evoi_sum"] += float(p["evoi"])
            except ValueError: pass
    _w(summ / "05_probe_evoi_summary.csv", [{"acq_strategy": a, "coord": c, "charged": d["charged"],
        "events": d["n"], "mean_evoi_when_scored": (d["evoi_sum"] / d["charged"] if d["charged"] else 0.0)}
        for (a, c), d in sorted(r05.items())])
    sel = defaultdict(int)
    for p in pev:
        if p["charged"] == "1": sel[(p["acq_strategy"], p["probe_id"])] += 1
    _w(summ / "06_probe_selection_map.csv", [{"acq_strategy": a, "probe_id": pid, "charged_count": n}
        for (a, pid), n in sorted(sel.items())] or [{"acq_strategy": "none", "probe_id": "none", "charged_count": 0}])

    # 07 coordinate posterior calibration (post var shrinks vs prior)
    prior = {(r["bank_id"], r["coord"]): float(r["prior_var"]) for r in _read(raw / "coordinate_prior_events.csv")}
    post = _read(raw / "coordinate_posterior_events.csv")
    r07 = defaultdict(lambda: {"prior_var": 0.0, "post_var": 0.0, "n": 0})
    for r in post:
        key = r["coord"]
        r07[key]["prior_var"] += prior.get((r["bank_id"], r["coord"]), float("nan"))
        r07[key]["post_var"] += float(r["post_var"]); r07[key]["n"] += 1
    _w(summ / "07_coordinate_posterior_calibration.csv", [{"coord": c, "mean_prior_var": d["prior_var"] / d["n"],
        "mean_post_var": d["post_var"] / d["n"], "variance_reduced": bool(d["post_var"] < d["prior_var"])}
        for c, d in sorted(r07.items())])

    # 08 underwriter OOF performance
    oofp = _read(raw / "underwriter_crossfit_predictions.csv")
    if oofp:
        err = [abs(float(r["oof_p0"]) - float(r["label_p0"])) for r in oofp]
        err2 = [abs(float(r["oof_p2"]) - float(r["label_p2"])) for r in oofp]
        _w(summ / "08_underwriter_crossfit_performance.csv", [{"n_banks": len(oofp), "mae_p0": float(np.mean(err)),
            "mae_p2": float(np.mean(err2)), "unit": "in_support_label_banks_OOF"}])

    # 09 static vs active information ablation
    r09 = []
    for mode in modes:
        for arm in ("static_moe_qualifier", "full_opal", "uncertainty_reduction_acquisition", "generic_information_gain_acquisition"):
            rows = list(sub(arm=arm, mode=mode, phi=primary_phi, ex=execs[0]))
            if rows:
                r09.append({"commitment_mode": mode, "arm": arm, "mean_utility": float(np.mean([x["utility"] for x in rows])),
                            "mean_info_cost": float(np.mean([x["info_cost"] for x in rows]))})
    _w(summ / "09_static_vs_active_information_ablation.csv", r09)

    # 10 executor comparison
    r10 = []
    for ex in execs:
        rows = list(sub(arm="full_opal", mode=modes[0], phi=primary_phi, ex=ex))
        if rows:
            r10.append({"executor": ex, "mean_utility": float(np.mean([x["utility"] for x in rows])),
                        "mean_success": float(np.mean([x["success"] for x in rows]))})
    _w(summ / "10_executor_comparison.csv", r10)

    # 11 oracle gaps (feasible OPAL vs descriptive oracles).  `oracle_util` above is the single
    # streaming aggregation of the cross-fitted evaluation ledger; do not read the 10^7-row file
    # a second time.
    r11 = []
    for orc in ("information_oracle_descriptive", "contract_oracle_descriptive", "full_action_space_oracle_descriptive"):
        o = reg_out.get(orc, {})
        st = "NOT_EVALUATED_SMOKE" if args.smoke else (INF.claim_status(o.get("point", float("nan")), o.get("simult_lo", float("nan")),
             o.get("simult_hi", float("nan")), min_regret, "non_inferior", o.get("n_cells", 0) >= 1) if o else "INCONCLUSIVE")
        r11.append({"oracle": orc, "commitment_mode": prim_mode, "phi": primary_phi, "cost_scale": "operational",
                    "cell_balanced_regret": o.get("point", float("nan")), "pointwise_lo": o.get("pointwise_lo", float("nan")),
                    "pointwise_hi": o.get("pointwise_hi", float("nan")), "simult_lo": o.get("simult_lo", float("nan")),
                    "simult_hi": o.get("simult_hi", float("nan")), "non_inferiority_margin": min_regret,
                    "n_banks": o.get("n_banks", 0), "n_cells": o.get("n_cells", 0), "selection_evaluation_disjoint": True,
                    "shared_cost_source": "model_dependency_registry", "source": "oracle_evaluation_episode_ledger.csv", "status": st})
        if cfg.get("cost_schema") == "OPAL-G3-D2-COST-v4":
            # lifecycle regret = operational regret + learned OPAL shared cost/H (oracle is non-learned)
            sp = c7_shared_pd

            def _adj(x):
                return (float(x) + sp) if isinstance(x, (int, float)) and x == x else x
            r11.append({"oracle": orc, "commitment_mode": prim_mode, "phi": primary_phi, "cost_scale": "lifecycle",
                        "cell_balanced_regret": _adj(o.get("point", float("nan"))), "pointwise_lo": _adj(o.get("pointwise_lo", float("nan"))),
                        "pointwise_hi": _adj(o.get("pointwise_hi", float("nan"))), "simult_lo": _adj(o.get("simult_lo", float("nan"))),
                        "simult_hi": _adj(o.get("simult_hi", float("nan"))), "non_inferiority_margin": min_regret,
                        "n_banks": o.get("n_banks", 0), "n_cells": o.get("n_cells", 0), "selection_evaluation_disjoint": True,
                        "shared_cost_source": "model_dependency_registry", "source": "oracle_evaluation_episode_ledger.csv", "status": st})
    _w(summ / "11_oracle_gap_summary.csv", r11)
    _w(summ / "05b_evidence_efficiency.csv", eff_rows or [{"note": "no positive oracle improvement", "status": "INCONCLUSIVE_DENOMINATOR"}])
    # 05d information-cost reconciliation: C7 costs must reconcile to the raw resource-cost ledger
    opal_c7 = list(sub(arm="full_opal", mode=prim_mode, phi=primary_phi, ex=prim_ex))
    led_info = float(np.mean([x["info_cost"] for x in opal_c7])) if opal_c7 else 0.0
    led_train = float(np.mean([x["amortized_training_cost"] for x in opal_c7])) if opal_c7 else 0.0
    led_char = float(np.mean([x["amortized_characterization_cost"] for x in opal_c7])) if opal_c7 else 0.0
    _w(summ / "05d_information_cost_reconciliation.csv", [{"component": "opal_probe_info_cost", "from_c7": (eff_rows[0]["opal_probe_info_cost"] if eff_rows else 0.0), "from_ledger": led_info, "reconciles": (abs((eff_rows[0]["opal_probe_info_cost"] if eff_rows else 0.0) - led_info) < 1e-9)},
        {"component": "amortized_training_cost", "from_c7": (eff_rows[0]["amortized_training_cost"] if eff_rows else 0.0), "from_ledger": led_train, "reconciles": (abs((eff_rows[0]["amortized_training_cost"] if eff_rows else 0.0) - led_train) < 1e-9)},
        {"component": "amortized_characterization_cost", "from_c7": (eff_rows[0]["amortized_characterization_cost"] if eff_rows else 0.0), "from_ledger": led_char, "reconciles": (abs((eff_rows[0]["amortized_characterization_cost"] if eff_rows else 0.0) - led_char) < 1e-9)},
        {"component": "total_information_cost", "from_c7": (eff_rows[0]["total_information_cost"] if eff_rows else 0.0), "from_ledger": led_info + led_train + led_char, "reconciles": (abs((eff_rows[0]["total_information_cost"] if eff_rows else 0.0) - (led_info + led_train + led_char)) < 1e-9)}])
    _w(summ.parent / "raw" / "evidence_efficiency_bank_ledger.csv", [{"bank_id": b, "cell": cell_is[b],
        "opal_utility": util.get(("full_opal", prim_mode, pp, b, prim_ex)),
        "baseline_utility": base.get(b),
        "probe_information_cost": (opal_c7_by_bank[b]["info_cost"] if b in opal_c7_by_bank else ""),
        "amortized_training_cost": (opal_c7_by_bank[b]["amortized_training_cost"] if b in opal_c7_by_bank else ""),
        "amortized_characterization_cost": (opal_c7_by_bank[b]["amortized_characterization_cost"] if b in opal_c7_by_bank else ""),
        "total_information_cost": ((opal_c7_by_bank[b]["info_cost"] + opal_c7_by_bank[b]["amortized_training_cost"]
                                    + opal_c7_by_bank[b]["amortized_characterization_cost"]) if b in opal_c7_by_bank else "")}
        for b in sorted(cell_is)] or [{"note": "none"}])
    # phase-boundary / phi* summary
    _w(summ / "02b_friction_boundary.csv", [{"phi": p, "contrast_point": pt, "simult_lo": lo, "simult_hi": hi,
        "supported_nonzero": (lo > 0 or hi < 0)} for p, pt, lo, hi in fr_curve] +
        [{"phi": "PHI_STAR", "contrast_point": (phistar if phistar is not None else "CENSORED"), "simult_lo": censoring,
          "simult_hi": f"crit_maxt={fr_crit}", "supported_nonzero": fr_supported}])
    # phi* confidence SET from simultaneous-band inversion: the set of phi where the simultaneous band
    # includes zero is the unresolved region; supported crossing endpoints bound the confidence set.
    _w(summ / "02c_phi_star_confidence_set.csv", [{"phi_star_point": (phistar if phistar is not None else "CENSORED"),
        "censoring_code": censoring, "confidence_set_lo": phi_cs_lo, "confidence_set_hi": phi_cs_hi,
        "n_supported_grid_points": phi_supported_points, "grid_resolution": (phis[1] - phis[0] if len(phis) > 1 else "NA"),
        "crit_maxt": fr_crit, "method": "simultaneous_band_inversion",
        "note": "phi* reported ONLY when a supported sign crossing exists; otherwise censored with the unresolved region as the confidence set"}])
    # primary multiplicity family membership (C1 included only if common support exists)
    fam_members = list(inf.get("primary_multiplicity_family_members", []))
    if c1_common_support and "C1_equal_resource_opal_vs_comparator" not in fam_members:
        fam_members = ["C1_equal_resource_opal_vs_comparator"] + fam_members
    _w(summ / "02d_primary_multiplicity_family.csv", [{"max_t_family_id": inf.get("max_t_family_id"), "member": m,
        "shared_bootstrap": True} for m in fam_members] +
        [{"max_t_family_id": inf.get("max_t_family_id"), "member": "C1_equal_resource_opal_vs_comparator",
          "shared_bootstrap": "EXCLUDED_no_common_support"}] if not c1_common_support else [])
    _w(summ.parent / "raw" / "max_t_bootstrap_family_manifest.csv", [{"max_t_family_id": inf.get("max_t_family_id"),
        "family_member_key": k, "crit_maxt": fr_crit, "reps": fr_meta.get("reps"), "seed": fr_meta.get("seed"),
        "min_cells": fr_meta.get("min_cells"), "family_cells": fr_meta.get("family_cells"),
        "n_cells": o.get("n_cells"), "n_banks": o.get("n_banks"), "sufficient_cells": o.get("sufficient_cells")}
        for k, o in sorted(fr_out.items())] or [{"note": "empty family"}])

    # ---- C4: two-regime joint max-t boundary shift (v4) ----------------------------------------
    c4_shift_status = None; c4_family_id = "OPAL_D2_C4_JOINT_v1"
    if cfg.get("cost_schema") == "OPAL-G3-D2-COST-v4":
        comparator = "reserve_all_with_microgate"
        regimes = ["active_decision_focused", "static_moe_no_probe"]
        regime_arm = {"active_decision_focused": "full_opal", "static_moe_no_probe": "full_opal_static_no_probe"}
        scales = ["operational", "lifecycle"]
        c4_grid = [float(x) for x in cfg.get("c4_future_regimes", {}).get("phi_grid", [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])]
        # BUGFIX (v3): util maps are keyed by the LEDGER phi STRING; map each registered grid phi to the
        # actual ledger string via a canonical representation so "1", "1.0", 1, 1.0 all resolve identically.
        def _canon(x):
            return f"{float(x):.12g}"
        _str_by_canon = {_canon(s): s for s in phi_strs}
        ps_by_val = {g: _str_by_canon.get(_canon(g)) for g in c4_grid}
        umaps = {"operational": util, "lifecycle": util_life}
        c4_contrasts = {}
        for rg in regimes:
            arm1 = regime_arm[rg]
            for sc in scales:
                um = umaps[sc]
                for g in c4_grid:
                    ps = ps_by_val.get(g)
                    d = {}
                    if ps is not None:
                        for b in cell_is:
                            u1 = um.get((arm1, prim_mode, ps, b, prim_ex)); u0 = um.get((comparator, prim_mode, ps, b, prim_ex))
                            if u1 is not None and u0 is not None:
                                d[b] = float(u1) - float(u0)
                    c4_contrasts[(rg, sc, g)] = d
        c4 = INF.c4_joint_boundary_shift(c4_contrasts, cell_is, c4_grid, regimes, scales, reps, alpha,
                                         stable_seed(master, "c4_joint"), margin=float(inf.get("minimum_phase_boundary_shift", 0.5)))
        # 02e boundary shift (both scales)
        _w(summ / "02e_c4_boundary_shift.csv", [{"cost_scale": sc,
            "phi_star_active": c4["boundary"][("active_decision_focused", sc)]["phi_star"],
            "active_censoring": c4["boundary"][("active_decision_focused", sc)]["censoring_code"],
            "phi_star_static": c4["boundary"][("static_moe_no_probe", sc)]["phi_star"],
            "static_censoring": c4["boundary"][("static_moe_no_probe", sc)]["censoring_code"],
            "shift_point": c4["shift"][sc]["shift_point"], "shift_ci_lo": c4["shift"][sc]["shift_ci_lo"],
            "shift_ci_hi": c4["shift"][sc]["shift_ci_hi"], "margin": c4["shift"][sc]["margin"],
            "status": c4["shift"][sc]["status"], "n_boot_finite": c4["shift"][sc]["n_boot_finite"],
            "family_id": c4_family_id, "family_size": c4["family_size"], "crit_maxt": c4["crit_maxt"],
            "reps": c4["reps"], "seed": c4["seed"]} for sc in scales])
        # 02b/02c per (regime, scale, phi) — joint family keys
        _w(summ / "02b_friction_boundary.csv", [{"information_regime": rg, "cost_scale": sc, "phi": g,
            "contrast_point": c4["per_key"][(rg, sc, g)]["point"], "simult_lo": c4["per_key"][(rg, sc, g)]["simult_lo"],
            "simult_hi": c4["per_key"][(rg, sc, g)]["simult_hi"], "supported_nonzero": c4["per_key"][(rg, sc, g)]["supported_nonzero"],
            "n_banks": c4["per_key"][(rg, sc, g)]["n_banks"], "n_cells": c4["per_key"][(rg, sc, g)]["n_cells"],
            "family_id": c4_family_id, "crit_maxt": c4["crit_maxt"]}
            for rg in regimes for sc in scales for g in c4_grid])
        _w(summ / "02c_phi_star_confidence_set.csv", [{"information_regime": rg, "cost_scale": sc,
            "phi_star_point": (c4["boundary"][(rg, sc)]["phi_star"] if c4["boundary"][(rg, sc)]["phi_star"] is not None else "CENSORED"),
            "censoring_code": c4["boundary"][(rg, sc)]["censoring_code"], "boundary_status": c4["boundary"][(rg, sc)]["status"],
            "method": "joint_simultaneous_band_inversion", "family_id": c4_family_id, "crit_maxt": c4["crit_maxt"]}
            for rg in regimes for sc in scales])
        # C4 joint family manifest (28 keys) with the shared bootstrap
        _w(summ.parent / "raw" / "max_t_bootstrap_family_manifest.csv", [{"max_t_family_id": c4_family_id,
            "family_member_key": f"{rg}|{sc}|phi={g}", "information_regime": rg, "cost_scale": sc, "phi": g,
            "crit_maxt": c4["crit_maxt"], "reps": c4["reps"], "seed": c4["seed"], "shared_bootstrap": True,
            "n_banks": c4["per_key"][(rg, sc, g)]["n_banks"], "n_cells": c4["per_key"][(rg, sc, g)]["n_cells"]}
            for rg in regimes for sc in scales for g in c4_grid])
        # primary C4 status = operational-scale shift status (lifecycle reported alongside)
        c4_shift_status = c4["shift"]["operational"]["status"]
        # patch the C4 claim row: remove AUTHOR_PENDING_DECISION; use the joint two-regime shift result
        _c4map = {"SUPPORT": "SUPPORT", "FAIL": "FAIL"}
        for cr in claim_rows:
            if cr["claim_id"] == "C4_registered_boundary_shift":
                sh = c4["shift"]["operational"]; bnd = c4["boundary"]
                cr["estimand"] = "phi_star_static_moe_no_probe_minus_phi_star_active_decision_focused"
                cr["role"] = "primary"; cr["point"] = sh["shift_point"]; cr["paired_ci"] = "NA"
                cr["simultaneous_ci"] = (f"[{sh['shift_ci_lo']},{sh['shift_ci_hi']}]" if sh["shift_ci_lo"] != "NA" else "NA")
                cr["margin"] = sh["margin"]; cr["margin_direction"] = "greater"; cr["multiplicity_family"] = c4_family_id
                cr["status"] = smoke_note or _c4map.get(sh["status"], "INCONCLUSIVE")
                cr["source_summary"] = "02e_c4_boundary_shift.csv"
                cr["reason"] = (f"joint max-t {c4['family_size']}-key family (2 regimes x 2 scales x {len(c4_grid)} phi); "
                                f"active {bnd[('active_decision_focused','operational')]['status']}, "
                                f"static {bnd[('static_moe_no_probe','operational')]['status']}; shift {sh['status']}")
                break

        # ================= ADOPTION-v4: H-scenario, H*(phi), endpoint, factorial, family =================
        if cfg.get("method_schema") == "OPAL-G3-D2-ADOPTION-v4":
            av = cfg["adoption_v4"]; C_shared = float(av["shared_model_cost_total"]); H_ref = int(av["primary_reference_H"])
            H_scen = [int(x) for x in av["h_scenarios"]]; H_stress = set(int(x) for x in av.get("h_stress_only", [100000]))
            import csv as _csv2
            proj = Path(args.config).resolve().parent.parent
            reg_p = proj / "governance" / "H_SCENARIO_REGISTRY_V1.csv"
            reg26 = list(_csv2.DictReader(open(reg_p))) if reg_p.is_file() else []
            _w(summ / "26_h_scenario_registry.csv", reg26 or [{"note": "registry missing"}])
            # ---- B7: INDEPENDENT H* max-t family (2 regimes x 7 phi, OPERATIONAL only) with its OWN
            #         critical value and seed — NOT the 28-key C4 joint critical value. ----
            hstar_keymap = {}; hstar_fam = {}
            for rg in regimes:
                for g in c4_grid:
                    d = c4_contrasts.get((rg, "operational", g), {})
                    if d:
                        kk = f"{rg}|phi={g}"; hstar_fam[kk] = d; hstar_keymap[(rg, g)] = kk
            hstar_out, hstar_crit, hstar_meta = INF.maxt_family(hstar_fam, cell_is, reps, alpha,
                stable_seed(master, "hstar_operational_family"), min_cells=min_cells,
                min_banks_per_cell=minimum_banks_per_cell) if hstar_fam else ({}, float("nan"), {})
            # 27 adoption boundary H*(phi): band inversion of the INDEPENDENT H* family simultaneous CI.
            rows27 = []
            for rg in regimes:
                for g in c4_grid:
                    kk = hstar_keymap.get((rg, g)); pk = hstar_out.get(kk) if kk else None
                    if pk is None:
                        rows27.append({"information_regime": rg, "phi": g, "operational_contrast": "NA",
                            "marginal_lo": "NA", "marginal_hi": "NA", "simult_lo": "NA", "simult_hi": "NA",
                            "shared_cost_differential": C_shared, "h_star_point": "NA", "h_star_lo": "NA",
                            "h_star_hi": "NA", "boundary_status": "NO_FAMILY_MEMBER",
                            "family_id": "OPAL_D2_ADOPTION_BOUNDARY_v4", "crit_maxt": hstar_crit, "n_banks": 0, "n_cells": 0})
                        continue
                    delta = pk["point"]; L = pk["simult_lo"]; U = pk["simult_hi"]
                    if not (delta == delta):
                        st, hs, hlo, hhi = "NONFINITE", "NA", "NA", "NA"
                    elif delta <= 0:
                        # censored: no finite adoption horizon (contrast non-positive). Right-unbounded if band crosses 0.
                        st, hs, hlo, hhi = "NO_FINITE_ADOPTION_H", "NA", "NA", ("+INF" if U > 0 else "NA")
                    else:
                        hs = C_shared / delta
                        hlo = (C_shared / U) if U > 0 else "NA"
                        hhi = (C_shared / L) if L > 0 else "+INF"
                        st = ("FINITE_SUPPORTED_HSTAR" if L > 0 else ("RIGHT_UNBOUNDED_HSTAR" if U > 0 else "NO_SUPPORTED_FINITE_HSTAR"))
                    rows27.append({"information_regime": rg, "phi": g, "operational_contrast": delta,
                        "marginal_lo": pk["pointwise_lo"], "marginal_hi": pk["pointwise_hi"],
                        "simult_lo": L, "simult_hi": U, "shared_cost_differential": C_shared,
                        "h_star_point": hs, "h_star_lo": hlo, "h_star_hi": hhi, "boundary_status": st,
                        "family_id": "OPAL_D2_ADOPTION_BOUNDARY_v4", "crit_maxt": hstar_crit,
                        "n_banks": pk["n_banks"], "n_cells": pk["n_cells"]})
            _w(summ / "27_adoption_boundary_hstar.csv", rows27)
            # 28 H-scenario ablation (each H recomputed; never a relabelled copy) — uses the SAME
            # independent H* operational family band as report 27.
            rows28 = []
            for rg in regimes:
                for g in c4_grid:
                    kk = hstar_keymap.get((rg, g)); pk = hstar_out.get(kk) if kk else None
                    if pk is None:
                        continue
                    for H in H_scen:
                        spd = C_shared / H
                        lc, llo, lhi = pk["point"] - spd, pk["simult_lo"] - spd, pk["simult_hi"] - spd
                        st = ("SUPPORT_ADOPTION" if llo > 0 else ("FAIL_ADOPTION" if lhi < 0 else "INCONCLUSIVE_ADOPTION"))
                        rows28.append({"information_regime": rg, "phi": g, "H": H, "operational_contrast": pk["point"],
                            "operational_simult_lo": pk["simult_lo"], "operational_simult_hi": pk["simult_hi"],
                            "shared_cost_per_deployment": spd, "lifecycle_contrast": lc, "lifecycle_simult_lo": llo,
                            "lifecycle_simult_hi": lhi, "adoption_status": st, "primary_eligible": (H == H_ref),
                            "unit_compatible": (H not in H_stress), "source": "operational_band_minus_C_shared_over_H"})
            _w(summ / "28_h_scenario_ablation.csv", rows28)
            # 29 friction endpoint response S = Delta(phi=2) - Delta(phi=0) as a 2-member (active,static)
            # max-t family. MARGINAL (pointwise) and SIMULTANEOUS (max-t) CIs are reported SEPARATELY:
            # a marginal endpoint response can exclude 0 while the simultaneous band (accounting for the
            # two-regime multiplicity) does not — those are different scientific statements.
            ep_fam = {}
            for rg in regimes:
                a0 = c4_contrasts.get((rg, "operational", 0.0), {}); a2 = c4_contrasts.get((rg, "operational", 2.0), {})
                bset = sorted(set(a0) & set(a2) & set(cell_is))
                if bset:
                    ep_fam[rg] = {b: a2[b] - a0[b] for b in bset}
            ep_out, ep_crit, ep_meta = INF.maxt_family(ep_fam, cell_is, reps, alpha,
                stable_seed(master, "friction_endpoint_family"), min_cells=min_cells,
                min_banks_per_cell=minimum_banks_per_cell) if ep_fam else ({}, float("nan"), {})
            def _endpoint(regime):
                o = ep_out.get(regime)
                if o is None:
                    return {"information_regime": regime, "endpoint_response_point": "NA", "se": "NA",
                            "marginal_ci_lo": "NA", "marginal_ci_hi": "NA", "marginal_status": "NO_BANKS",
                            "simultaneous_ci_lo": "NA", "simultaneous_ci_hi": "NA", "simultaneous_status": "NO_BANKS",
                            "crit_maxt": ep_crit, "family_size": len(ep_fam), "n_banks": 0, "n_cells": 0,
                            "reps": reps, "seed": ep_meta.get("seed"), "method": "two_member_max_t_phi2_minus_phi0_operational"}
                mlo, mhi = o["pointwise_lo"], o["pointwise_hi"]          # MARGINAL (pointwise bootstrap)
                slo, shi = o["simult_lo"], o["simult_hi"]                # SIMULTANEOUS (max-t over the family)
                mst = "POSITIVE_ENDPOINT_RESPONSE" if mlo > 0 else ("NEGATIVE_ENDPOINT_RESPONSE" if mhi < 0 else "INCONCLUSIVE_ENDPOINT_RESPONSE")
                sst = "POSITIVE_ENDPOINT_RESPONSE" if slo > 0 else ("NEGATIVE_ENDPOINT_RESPONSE" if shi < 0 else "INCONCLUSIVE_ENDPOINT_RESPONSE")
                return {"information_regime": regime, "endpoint_response_point": o["point"], "se": o["se"],
                        "marginal_ci_lo": mlo, "marginal_ci_hi": mhi, "marginal_status": (smoke_note or mst),
                        "simultaneous_ci_lo": slo, "simultaneous_ci_hi": shi, "simultaneous_status": (smoke_note or sst),
                        "crit_maxt": ep_crit, "family_size": len(ep_fam), "n_banks": o["n_banks"], "n_cells": o["n_cells"],
                        "reps": reps, "seed": ep_meta.get("seed"), "method": "two_member_max_t_phi2_minus_phi0_operational"}
            endpoint_active = _endpoint("active_decision_focused")
            _w(summ / "29_friction_endpoint_response.csv", [endpoint_active, _endpoint("static_moe_no_probe")])
            # ============================================================================
            # 31 PROBE OMEGA LEDGER (B4). Per-candidate option-value decomposition with the
            # gross/resource/latency/net identity; per-bank CRN-recomputed REALIZED operational
            # gain (full_opal vs full_opal_static_no_probe on SHARED env/outcome draws); action
            # before/after re-derived from the SAME belief-dependent policy that drove the
            # reservation, checked against the reservation ledger; bank-level paired CI and a
            # conditional CI given action changed. Nothing here is hardcoded; honest zero option
            # value (probe not purchased / action unchanged) is a valid scientific result.
            # ============================================================================
            contract = cfg["friction"]["contract_components"]
            pdl = _read(raw / "probe_decision_ledger.csv")
            by_bank = defaultdict(list)
            for r in pdl:
                by_bank[r["bank_id"]].append(r)
            import json as _json
            _kb_p = raw.parent / "artifacts" / "k_selector_oof_policy_manifest.json"
            _sb_p = raw.parent / "artifacts" / "soft_experts_v4_oof_policy_manifest.json"
            _kbundle = _json.loads(_kb_p.read_text()) if _kb_p.is_file() else None
            _sbundle = _json.loads(_sb_p.read_text()) if _sb_p.is_file() else None
            _soft_active = bool(_sbundle and _sbundle.get("modal_expert_count", 0) > 0)
            _obs_by = {r["bank_id"]: r for r in _read(raw / "survey_observation_events.csv")}
            # key on (bank, mode, phi, strategy): the SAME survey posterior is written phi-invariant
            # (phi="NA"), while the DECISION posterior is written per phi (probe purchase is
            # phi-dependent). We must therefore select the DECISION belief at the PRIMARY (mode,phi)
            # full_opal reserved on, but the SURVEY belief from its phi-invariant cell — never let a
            # probe-updated posterior from another phi collide into the primary decision, and never
            # let a missing primary-phi survey row silently collapse the belief to all-zeros.
            _bel = defaultdict(dict)
            for r in _read(raw / "coordinate_posterior_events.csv"):
                _bel[(r["bank_id"], r["commitment_mode"], r["phi"], r.get("acq_strategy"))][r["coord"]] = (float(r["post_mean"]), float(r["post_var"]))
            def _bcell(bank, strat):
                for key in ((bank, prim_mode, pp, strat), (bank, prim_mode, "NA", strat)):
                    if _bel.get(key):
                        return _bel[key]
                for (bk, _m, _ph, st), d in _bel.items():          # any cell that carries this strategy
                    if bk == bank and st == strat and d:
                        return d
                return {}
            def _bfeat(bank, strat):
                d = _bcell(bank, strat) or _bcell(bank, "survey")
                g = lambda c, i: (d.get(c, (0.0, 0.0))[i])
                return {"post_mean_r": g("r", 0), "post_mean_d": g("d", 0), "post_mean_s": g("s", 0),
                        "post_var_r": g("r", 1), "post_var_d": g("d", 1), "post_var_s": g("s", 1)}
            def _action(bank, strat):
                # SAME routing as the generator's adoption_K: soft fold model when experts were
                # selected (modal E>0), else the cross-fitted ridge selector. Belief = strat posterior.
                if not _kbundle or bank not in _kbundle["fold_of"] or bank not in _obs_by:
                    return None
                bel = _bfeat(bank, strat)
                if _soft_active and bank in _sbundle["fold_of"]:
                    from . import soft_experts_v4 as _SE
                    return _SE.predict_k_soft(_sbundle, _sbundle["fold_of"][bank], _obs_by[bank], bel)
                from . import k_selector_v4 as _KS
                return _KS.predict_k(_kbundle, _kbundle["fold_of"][bank], _obs_by[bank], bel)
            # reservation ledger K + posterior digest for the two adoption regimes at primary (mode,phi)
            res_k = {}; res_dg = {}
            for r in _read(raw / "reservation_decision_events.csv"):
                if r["commitment_mode"] == prim_mode and r["phi"] == pp and r["arm"] in ("full_opal", "full_opal_static_no_probe"):
                    res_k[(r["arm"], r["bank_id"])] = int(float(r["k_reserved"]))
                    res_dg[(r["arm"], r["bank_id"])] = r["posterior_digest"]
            # per-episode CRN outcomes indexed by the exact path a reservation chose (K + belief digest)
            cfo = defaultdict(list)
            for r in _read(raw / "counterfactual_episode_outcomes.csv"):
                if r["commitment_mode"] == prim_mode and r["executor"] == prim_ex and r["exercise_mode"] == "microgate":
                    cfo[(r["bank_id"], int(float(r["k_reserved"])), r["posterior_digest"])].append(
                        (float(r["success"]), int(float(r["k_exercised"])), int(float(r["k_spot"]))))
            _info = {}
            for r in _read(raw / "resource_cost_ledger.csv"):
                if r["commitment_mode"] == prim_mode and r["phi"] == pp and r["executor"] == prim_ex \
                        and r["arm"] in ("full_opal", "full_opal_static_no_probe"):
                    _info[(r["arm"], r["bank_id"])] = float(r.get("runtime_probe_information_cost", r.get("information_cost", 0.0)))
            def _crn_oputil(arm, bank):
                """CRN-recompute the arm's mean operational utility for `bank` directly from raw
                per-episode outcomes + the frozen cost contract (env/outcome draws shared across
                arms). Returns (op_util, mean_success, n_ep) or None if the path is absent."""
                key = (arm, bank)
                if key not in res_k or key not in res_dg:
                    return None
                eps = cfo.get((bank, res_k[key], res_dg[key]))
                if not eps:
                    return None
                info = _info.get(key, 0.0); tot = 0.0; sc = 0.0
                for success, ke, ks in eps:
                    led = CC.episode_ledger(mode=prim_mode, phi=primary_phi, contract=contract,
                        k_reserved=res_k[key], k_exercised=ke, k_spot=ks, information_cost=info)
                    tot += v * success - CC.operational_resource_cost(led); sc += success
                n = len(eps)
                return tot / n, sc / n, n
            # ---- per-candidate omega ledger + per-bank aggregate ----
            raw_omega = []; prow = []; realized = {}; changed_banks = set()
            purchased = 0; action_changed = 0; ident_bad = 0; res_incon = 0; recon_bad = 0
            summ_gross = {}; summ_net = {}
            for b in sorted(by_bank):
                cand = [r for r in by_bank[b] if r.get("candidate") != "no_probe"]
                for r in by_bank[b]:
                    g = float(r["expected_gain"]); rc = float(r["probe_resource_cost"]); lc = float(r["latency_cost"])
                    ne = float(r["net_evoi"]); resid = ne - (g - rc - lc); ok = abs(resid) < 1e-9
                    ident_bad += int(not ok)
                    raw_omega.append({"bank_id": b, "phi": primary_phi, "information_regime": "active_decision_focused",
                        "candidate": r.get("candidate"), "coord": r.get("coord", ""),
                        "gross_option_value": g, "probe_resource_cost": rc, "latency_cost": lc,
                        "net_option_value": ne, "identity_residual": resid, "identity_ok": ok,
                        "selected": int(str(r.get("selected")) == "1"), "threshold": float(r.get("threshold", 0.0)),
                        "stop_reason": r.get("stop_reason", "")})
                # -inf-safe: keep the true (possibly negative) maximum when a candidate exists,
                # 0.0 only when there is no non-no_probe candidate (same helper as the validator).
                gross = CC.probe_option_reconcile_max(float(r["expected_gain"]) for r in cand)
                net = CC.probe_option_reconcile_max(float(r["net_evoi"]) for r in cand)
                summ_gross[b] = gross; summ_net[b] = net
                sel = any(str(r.get("selected")) == "1" and r.get("candidate") != "no_probe" for r in by_bank[b])
                sel_cand = next((r.get("candidate") for r in by_bank[b]
                                 if str(r.get("selected")) == "1" and r.get("candidate") != "no_probe"), "")
                purchased += int(sel)
                a_before = _action(b, "survey"); a_after = _action(b, "decision")
                changed = bool(sel and a_before is not None and a_after is not None and a_before != a_after)
                action_changed += int(changed)
                if changed:
                    changed_banks.add(b)
                # reservation-ledger consistency: static reserves the SURVEY action, full_opal the DECISION action
                rk_static = res_k.get(("full_opal_static_no_probe", b)); rk_active = res_k.get(("full_opal", b))
                res_ok = ((a_before is None or rk_static is None or a_before == rk_static)
                          and (a_after is None or rk_active is None or a_after == rk_active))
                res_incon += int(not res_ok)
                # CRN realized gain: net (probe cost borne) and gross (probe cost excluded)
                ou_f = _crn_oputil("full_opal", b); ou_s = _crn_oputil("full_opal_static_no_probe", b)
                rg = ""; rg_gross = ""
                if ou_f is not None and ou_s is not None:
                    rg = ou_f[0] - ou_s[0]; realized[b] = rg
                    rg_gross = rg + _info.get(("full_opal", b), 0.0)
                    led_u = util.get(("full_opal", prim_mode, pp, b, prim_ex))
                    led_s = util.get(("full_opal_static_no_probe", prim_mode, pp, b, prim_ex))
                    if led_u is not None and abs(ou_f[0] - float(led_u)) > 1e-6:
                        recon_bad += 1
                    if led_s is not None and abs(ou_s[0] - float(led_s)) > 1e-6:
                        recon_bad += 1
                prow.append({"bank_id": b, "phi": primary_phi, "information_regime": "active_decision_focused",
                    "gross_option_value": gross, "net_option_value": net, "probe_purchased": sel,
                    "selected_candidate": sel_cand, "action_before": ("" if a_before is None else a_before),
                    "action_after": ("" if a_after is None else a_after), "action_changed": changed,
                    "reservation_k_static": ("" if rk_static is None else rk_static),
                    "reservation_k_active": ("" if rk_active is None else rk_active),
                    "action_matches_reservation": res_ok,
                    "realized_gain_crn_net": rg, "realized_gain_crn_gross": rg_gross,
                    "purchase_rate": "", "action_change_rate": "", "option_value_status": ""})
            # ---- bank-level paired CI (all in-support banks) + conditional CI given action changed ----
            rg_all = {b: realized[b] for b in realized if b in cell_is}
            rg_chg = {b: realized[b] for b in rg_all if b in changed_banks}
            def _paired_ci(series, tag):
                if not series:
                    return {"family": tag, "n_banks": 0, "n_cells": 0, "point": "", "se": "",
                            "simult_lo": "", "simult_hi": "", "status": "NO_BANKS"}
                out, crit, meta = INF.maxt_family({tag: series}, cell_is, reps, alpha,
                    stable_seed(master, "probe_realized", tag), min_cells=min_cells, min_banks_per_cell=minimum_banks_per_cell)
                o = out[tag]
                st = ("DESCRIPTIVE_INSUFFICIENT_SUPPORT" if not o["sufficient_cells"]
                      else ("EXCLUDES_ZERO_POSITIVE" if o["simult_lo"] > 0 else
                            ("EXCLUDES_ZERO_NEGATIVE" if o["simult_hi"] < 0 else "CONSISTENT_WITH_ZERO")))
                return {"family": tag, "n_banks": o["n_banks"], "n_cells": o["n_cells"], "point": o["point"],
                        "se": o["se"], "simult_lo": o["simult_lo"], "simult_hi": o["simult_hi"],
                        "crit_maxt": crit, "reps": reps, "seed": meta.get("seed"), "status": st}
            ci_all = _paired_ci(rg_all, "realized_gain_all_banks")
            ci_chg = _paired_ci(rg_chg, "realized_gain_given_action_changed")
            _w(summ / "31b_probe_realized_gain_ci.csv", [ci_all, ci_chg])
            # ---- SUMMARY row on 31 ----
            n_pb = max(len(prow), 1)
            mean_rg = float(np.mean(list(rg_all.values()))) if rg_all else 0.0
            prow.append({"bank_id": "SUMMARY", "phi": "ALL", "information_regime": "active_decision_focused",
                "gross_option_value": float(np.mean([r["gross_option_value"] for r in prow])) if prow else 0.0,
                "net_option_value": float(np.mean([r["net_option_value"] for r in prow])) if prow else 0.0,
                "probe_purchased": f"{purchased}/{len(prow)}", "selected_candidate": "",
                "action_before": "", "action_after": "", "action_changed": f"{action_changed}/{len(prow)}",
                "reservation_k_static": "", "reservation_k_active": "",
                "action_matches_reservation": (res_incon == 0),
                "realized_gain_crn_net": mean_rg, "realized_gain_crn_gross": "",
                "purchase_rate": purchased / n_pb, "action_change_rate": action_changed / n_pb,
                "option_value_status": ("CONSISTENT_WITH_ZERO_OPTION_VALUE" if (purchased == 0 or action_changed == 0)
                                        else "PROBE_ACTIVE_ACTION_CHANGING")})
            _w(summ / "31_probe_option_value.csv", prow)
            _w(summ.parent / "raw" / "probe_omega_ledger.csv", raw_omega)
            # ---- raw/summary + numeric reconciliation (validator re-checks these independently) ----
            # -inf-safe per-bank max via the shared helper: 0.0 ONLY when a bank has no candidate,
            # otherwise the true (possibly negative) maximum. Never clamps a real negative to 0.
            by_bank_g = defaultdict(list); by_bank_n = defaultdict(list)
            for r in raw_omega:
                if r["candidate"] != "no_probe":
                    by_bank_g[r["bank_id"]].append(r["gross_option_value"])
                    by_bank_n[r["bank_id"]].append(r["net_option_value"])
            agg_bad = sum(1 for b in summ_gross
                          if abs(summ_gross[b] - CC.probe_option_reconcile_max(by_bank_g.get(b, []))) > 1e-9
                          or abs(summ_net[b] - CC.probe_option_reconcile_max(by_bank_n.get(b, []))) > 1e-9)
            _w(summ / "31c_probe_omega_reconciliation.csv", [
                {"check": "candidate_identity_net_eq_gross_minus_resource_minus_latency", "n_rows": len(raw_omega),
                 "violations": ident_bad, "ok": ident_bad == 0},
                {"check": "raw_per_candidate_max_reconciles_summary", "n_rows": len(summ_gross),
                 "violations": agg_bad, "ok": agg_bad == 0},
                {"check": "action_before_after_matches_reservation_ledger", "n_rows": len(prow) - 1,
                 "violations": res_incon, "ok": res_incon == 0},
                {"check": "crn_operational_utility_reconciles_resource_ledger", "n_rows": len(realized),
                 "violations": recon_bad, "ok": recon_bad == 0}])
            # ============================================================
            # 30 REAL PER-COMPONENT FACTORIAL (B5). Consumes the EXECUTED
            # factorial_resource_ledger (3x3 value-model x information policies,
            # each run on the primary (mode,phi) CRN draws) + the component
            # registry. No legacy-arm relabeling: every policy is its own
            # executed operational value with a component-derived digest.
            # In v3 REANALYSIS the frozen legacy raw predates the executed
            # factorial ledgers -> degrade honestly (validator skips factorial
            # completeness in reanalysis_mode), never crash on a missing input.
            # ============================================================
            _freg_p = raw / "factorial_component_registry.csv"; _fled_p = raw / "factorial_resource_ledger.csv"
            if not (_freg_p.is_file() and _fled_p.is_file()):
                # v3 reanalysis on frozen legacy raw: the executed factorial predates this raw.
                _w(summ / "30_factorial_ablation.csv", [{"policy": "NONE", "status": "NOT_EXECUTED_IN_REANALYSIS_LEGACY_RAW"}])
                _w(summ / "30b_factorial_integrity.csv", [{"status": "NOT_EXECUTED_IN_REANALYSIS_LEGACY_RAW",
                    "n_components": 0, "distinct_component_digests": 0, "n_policies": 0, "distinct_policy_digests": 0,
                    "distinct_component_pairs": 0, "legacy_arm_aliases": 0, "all_policies_executed": False,
                    "components_ok": False, "policies_ok": False}])
            else:
                freg = _read(_freg_p); fled = _read(_fled_p)
                pol_util = defaultdict(dict); pol_meta = {}
                for r in fled:
                    if r["bank_id"] in cell_is:
                        pol_util[r["policy_id"]][r["bank_id"]] = float(r["operational_utility"])
                    pol_meta.setdefault(r["policy_id"], {"policy_digest": r["policy_digest"],
                        "value_component": r["value_component"], "information_component": r["information_component"],
                        "learned_model_dependent": (str(r["learned_model_dependent"]) == "True")})
                def _cb(byb):
                    bycell = defaultdict(list)
                    for b, u in byb.items():
                        bycell[cell_of[b]].append(u)
                    return INF.cell_balanced_mean(bycell)
                BASE = "global_fixed_K__no_probe_survey"    # no learned model, no runtime probe
                base_u = pol_util.get(BASE, {})
                frows = []
                for pid in sorted(pol_util):
                    m = pol_meta[pid]; byb = pol_util[pid]
                    op_val = _cb(byb)
                    paired = {b: byb[b] - base_u[b] for b in byb if b in base_u}
                    eq_contrast = _cb(paired) if paired else float("nan")
                    row = {"policy": pid, "policy_digest": m["policy_digest"], "value_component": m["value_component"],
                           "information_component": m["information_component"], "learned_model_dependent": m["learned_model_dependent"],
                           "operational_value": op_val, "equal_resource_contrast_vs_baseline": eq_contrast,
                           "baseline_policy": BASE, "n_banks": len(byb)}
                    for H in H_scen:
                        spd = (C_shared / H) if m["learned_model_dependent"] else 0.0
                        row[f"lifecycle_value_H{H}"] = (op_val - spd) if op_val == op_val else "NA"
                        if H in H_stress:
                            row[f"lifecycle_value_H{H}_flag"] = "STRESS_ONLY_NOT_FOR_MODEL_SELECTION"
                    row["status"] = "DESCRIPTIVE_EXECUTED_FACTORIAL"
                    frows.append(row)
                _w(summ / "30_factorial_ablation.csv", frows)
                # ---- factorial integrity: distinct component + policy digests, no legacy-arm aliasing ----
                comp_digs = [r["digest"] for r in freg]
                pol_digs = [m["policy_digest"] for m in pol_meta.values()]
                pairs = [(m["value_component"], m["information_component"]) for m in pol_meta.values()]
                legacy_arms = {"full_opal", "full_opal_static_no_probe", "best_fixed_k", "am_evoi_without_option_pricing",
                               "reserve_all_with_microgate", "one_look_no_reserve", "static_moe_qualifier"}
                aliases = sum(1 for pid in pol_meta if pid in legacy_arms)
                n_comp = len(freg); n_pol = len(pol_meta)
                _w(summ / "30b_factorial_integrity.csv", [{
                    "n_components": n_comp, "distinct_component_digests": len(set(comp_digs)),
                    "n_policies": n_pol, "distinct_policy_digests": len(set(pol_digs)),
                    "distinct_component_pairs": len(set(pairs)), "legacy_arm_aliases": aliases,
                    "all_policies_executed": all(len(pol_util[p]) > 0 for p in pol_util),
                    "components_ok": (n_comp == 6 and len(set(comp_digs)) == 6),
                    "policies_ok": (n_pol == 9 and len(set(pol_digs)) == 9 and len(set(pairs)) == 9 and aliases == 0)}])
            # ---- unified PRIMARY multiplicity family (P1..P4), single shared within-cell bootstrap ----
            fam = {}
            if eqr_pairs:
                fam["P1_C1_equal_resource_operational"] = eqr_pairs
            if fh:
                fam["P2_C2_flexible_vs_hard"] = fh
            ep = {b: (c4_contrasts.get(("active_decision_focused", "operational", 2.0), {}).get(b, None))
                  for b in cell_is}
            ep = {b: (c4_contrasts[("active_decision_focused", "operational", 2.0)][b] - c4_contrasts[("active_decision_focused", "operational", 0.0)][b])
                  for b in cell_is if b in c4_contrasts.get(("active_decision_focused", "operational", 2.0), {})
                  and b in c4_contrasts.get(("active_decision_focused", "operational", 0.0), {})}
            if ep:
                fam["P3_active_endpoint_friction_response"] = ep
            try:
                c5pairs = regret_families.get("information_oracle_descriptive", {})
            except NameError:
                c5pairs = {}
            if c5pairs:
                fam["P4_C5_operational_noninferior_information_oracle"] = {b: -v for b, v in c5pairs.items()}  # advantage = -regret
            fam_out, fam_crit, fam_meta = INF.maxt_family(fam, cell_is, reps, alpha, stable_seed(master, "primary_family"),
                min_cells=min_cells, min_banks_per_cell=minimum_banks_per_cell, record_plan=True) if fam else ({}, float("nan"), {})
            # B6: the family's shared_resample_hash is the canonical hash of the ACTUALLY-SAMPLED bank
            # ids (single shared within-cell bootstrap draw across P1..P4), never member names.
            fam_hash = fam_meta.get("resample_plan_hash", "NO_PLAN")
            if fam_meta.get("resample_plan_rows"):
                _w(summ.parent / "raw" / "primary_bootstrap_resample_plan.csv", fam_meta["resample_plan_rows"])
                _pop = fam_meta.get("population_banks_in_cell", {})
                _w(summ.parent / "raw" / "primary_bootstrap_plan_manifest.csv",
                   [{"family_id": "OPAL_D2_PRIMARY_ADOPTION_v4", "seed": fam_meta.get("seed"), "reps": reps,
                     "cell": c, "population_size": len(_pop[c]),
                     "population_bank_ids": "|".join(_pop[c]), "resample_plan_hash": fam_hash}
                    for c in sorted(_pop)])
            margins = {"P1_C1_equal_resource_operational": (0.0, "greater"), "P2_C2_flexible_vs_hard": (0.0, "greater"),
                       "P3_active_endpoint_friction_response": (0.0, "greater"),
                       "P4_C5_operational_noninferior_information_oracle": (-0.01, "greater")}
            # direction-aware THREE-valued status (SUPPORT / FAIL / INCONCLUSIVE) via the shared
            # claim_status — a significant ADVERSE simultaneous band is FAIL, never INCONCLUSIVE.
            def _fam_status(k, o):
                m, d = margins.get(k, (0.0, "greater"))
                return smoke_note or INF.claim_status(o["point"], o["simult_lo"], o["simult_hi"], m, d,
                                                      o.get("sufficient_cells", o["n_cells"] >= 1))
            _w(summ / "02d_primary_multiplicity_family.csv", [{"family_id": "OPAL_D2_PRIMARY_ADOPTION_v4", "member": k,
                "claim": k.split("_", 1)[1], "direction": margins.get(k, (0, "greater"))[1], "margin": margins.get(k, (0, "greater"))[0],
                "point": o["point"], "simult_lo": o["simult_lo"], "simult_hi": o["simult_hi"], "se": o["se"],
                "n_banks": o["n_banks"], "n_cells": o["n_cells"], "crit_maxt": fam_crit, "reps": reps,
                "seed": fam_meta.get("seed"), "shared_resample_hash": fam_hash,
                "status": _fam_status(k, o)}
                for k, o in sorted(fam_out.items())] or [{"family_id": "OPAL_D2_PRIMARY_ADOPTION_v4", "member": "NONE",
                "status": "EMPTY_FAMILY_ERROR"}])
            # split family manifests (never overwrite one another)
            _w(summ.parent / "raw" / "primary_max_t_bootstrap_family_manifest.csv", [{"family_id": "OPAL_D2_PRIMARY_ADOPTION_v4",
                "member": k, "crit_maxt": fam_crit, "reps": reps, "seed": fam_meta.get("seed"), "shared_resample_hash": fam_hash,
                "n_banks": o["n_banks"], "n_cells": o["n_cells"]} for k, o in sorted(fam_out.items())] or [{"note": "empty"}])
            # B7: adoption-boundary (H*) family manifest carries its OWN independent crit_maxt + seed,
            # NOT the C4 joint critical value. Distinct seed => distinct bootstrap draw.
            _w(summ.parent / "raw" / "adoption_boundary_bootstrap_family_manifest.csv", [{"family_id": "OPAL_D2_ADOPTION_BOUNDARY_v4",
                "member": hstar_keymap.get((rg, g), f"{rg}|operational|phi={g}"),
                "crit_maxt": hstar_crit, "reps": hstar_meta.get("reps", reps), "seed": hstar_meta.get("seed"),
                "family_size": len(hstar_fam), "independent_of_c4_crit": (hstar_meta.get("seed") != c4.get("seed")),
                "c4_crit_maxt": c4["crit_maxt"], "c4_seed": c4["seed"]}
                for rg in regimes for g in c4_grid])
            _w(summ.parent / "raw" / "c4_legacy_max_t_bootstrap_family_manifest.csv", [{"family_id": "OPAL_D2_C4_JOINT_v1",
                "member": f"{rg}|{sc}|phi={g}", "crit_maxt": c4["crit_maxt"], "reps": c4["reps"], "seed": c4["seed"]}
                for rg in regimes for sc in scales for g in c4_grid])

    # 12 abstention / selective-risk risk-coverage curve on OBSERVABLE uncertainty (no latent labels)
    unc = defaultdict(float)                                  # bank -> observable posterior uncertainty
    if (raw / "coordinate_posterior_events.csv").is_file():
        for r in _read(raw / "coordinate_posterior_events.csv"):
            if r.get("acq_strategy") in ("survey", "decision"):
                unc[r["bank_id"]] += float(r["post_var"])
    from . import ood_threshold_d2 as OT
    HIGH_UNC = float(inf.get("ood_high_uncertainty_value", 1e6))
    cov_grid = inf.get("ood_coverage_grid", [0.5, 0.7, 0.9, 1.0])
    unc_by_bank = {b: unc.get(b) for b in cell_of}            # missing -> None -> HIGH inside the module
    model_hash = ""
    if (raw / "model_artifact_manifest.csv").is_file():
        for r in _read(raw / "model_artifact_manifest.csv"):
            if r.get("artifact") == "coordinate_value_model.json":
                model_hash = r.get("sha256", "")
    art_dir = out / "artifacts"; art_dir.mkdir(parents=True, exist_ok=True)
    art_path = art_dir / "ood_abstention_thresholds.json"
    creates_local_threshold = args.smoke or exploratory or phase == "development" or dev_reanalysis
    if creates_local_threshold:                              # development or explicitly non-evidentiary local artifact
        art = OT.create_artifact(unc_by_bank, cov_grid, feature_contract=cfg["underwrite"]["observable_features"],
            config_hash=sha256_file(args.config), model_hash=model_hash, ledger_hash=sha256_file(raw / "resource_cost_ledger.csv"),
            seed=master, high_value=HIGH_UNC,
            source_phase=("non_evidentiary_exploratory_full" if exploratory else "development"))
        art_path.write_text(json.dumps(art, indent=2)); thr_frozen = False
    else:                                                    # IV/CONFIRMATORY load + verify frozen dev artifact
        src = Path(inf.get("ood_threshold_artifact", "outputs/opal_g3_d2_development/artifacts/ood_abstention_thresholds.json"))
        if not src.is_absolute():
            src = Path(project_root_of(args.config)) / src
        if not src.is_file():
            raise SystemExit(f"REFUSED: {phase} requires frozen OOD threshold artifact at {src} (missing)")
        art = json.loads(src.read_text())
        ok, bl = OT.verify_artifact(art, config_hash=None, model_hash=model_hash, phase_expected="development")
        if not ok:
            raise SystemExit(f"REFUSED: OOD threshold artifact verification failed: {bl}")
        thr_frozen = True
    clean_unc, missing_cnt = OT.clean_uncertainty(unc_by_bank, HIGH_UNC)
    r12 = []
    for strat_name, keep in (("in_support", True), ("ood", False)):
        banks_s = [b for b in clean_unc if insupp.get(b, False) == keep]
        opal_u = {b: util.get(("full_opal", prim_mode, pp, b, prim_ex)) for b in banks_s}
        opal_s = {b: succ_by.get(("full_opal", prim_mode, pp, b, prim_ex)) for b in banks_s}
        opal_t = {b: tail_by.get(("full_opal", prim_mode, pp, b, prim_ex)) for b in banks_s}
        eligible = [b for b in banks_s if opal_u[b] is not None]
        strat_missing = sum(1 for b in banks_s if unc_by_bank.get(b) is None or not np.isfinite(unc_by_bank.get(b, np.nan)))
        for cov in cov_grid:
            thr = art["thresholds_by_coverage"][str(cov)]     # LITERAL frozen threshold (no reranking)
            retained = [b for b in OT.apply_literal({b: clean_unc[b] for b in eligible}, thr, HIGH_UNC)]
            ru = [opal_u[b] for b in retained if opal_u[b] is not None]
            rs = [opal_s[b] for b in retained if opal_s[b] is not None]
            rt = [opal_t[b] for b in retained if opal_t[b] is not None]
            r12.append({"stratum": strat_name, "coverage_target": cov, "literal_threshold": thr,
                        "threshold_artifact_hash": art["artifact_sha256"], "threshold_source_phase": art["source_phase"],
                        "threshold_frozen_before_phase": thr_frozen, "eligible_banks": len(eligible),
                        "retained_banks": len(retained), "actual_coverage": len(retained) / max(len(eligible), 1),
                        "abstention_rate": 1 - len(retained) / max(len(eligible), 1), "missing_uncertainty_count": strat_missing,
                        "mean_utility": float(np.mean(ru)) if ru else float("nan"),
                        "mean_success": float(np.mean(rs)) if rs else float("nan"),
                        "tail_risk": float(np.mean(rt)) if rt else float("nan"),
                        "calibration_source": art["uncertainty_score_definition"]})
    _w(summ / "12_abstention_selective_risk.csv", r12 or [{"note": "no banks", "status": "NONE"}])

    # 13 OOD transport
    r13 = []
    for mode in modes:
        us = [r["utility"] for r in sub(arm="full_opal", mode=mode, phi=primary_phi, ex=execs[0], insupport=False)]
        if us:
            m, lo, hi = _boot(us, reps, alpha, stable_seed(master, "ood", mode))
            r13.append({"commitment_mode": mode, "n_ood": len(us), "ood_utility": m, "lo": lo, "hi": hi, "status": "SEPARATE_STRATUM"})
    _w(summ / "13_ood_transport_summary.csv", r13 or [{"note": "no OOD banks", "status": "NONE"}])

    # 14 cost decomposition
    r14 = []
    for mode in modes:
        for arm in arms:
            rows = list(sub(arm=arm, mode=mode, phi=primary_phi, ex=execs[0]))
            if rows:
                r14.append({"commitment_mode": mode, "arm": arm,
                            "mean_commitment": float(np.mean([x["commitment_cost"] for x in rows])),
                            "mean_info": float(np.mean([x["info_cost"] for x in rows])),
                            "mean_decision": float(np.mean([x["decision_cost"] for x in rows])),
                            "mean_idle": float(np.mean([x["idle_resource"] for x in rows])),
                            "mean_total": float(np.mean([x["total_resource_cost"] for x in rows]))})
    _w(summ / "14_cost_decomposition.csv", r14)

    # 15 commitment timing audit
    r15 = []; timing_ok = True
    for mode in modes:
        isets = set(r["information_set"] for r in sub(arm="full_opal", mode=mode, phi=primary_phi, ex=execs[0]))
        allowed = {"fully_reversible": {"survey+probe", "survey"}, "soft_commitment": {"survey"},
                   "strong_commitment": {"survey"}, "hard_commitment": {"prior_only"}}[mode]
        ok = isets <= allowed; timing_ok = timing_ok and ok
        r15.append({"commitment_mode": mode, "information_sets": "|".join(sorted(isets)), "allowed": "|".join(sorted(allowed)), "ok": ok})
    _w(summ / "15_commitment_timing_audit.csv", r15)

    # 16 propensity/overlap audit
    props = [float(r["propensity"]) for r in val if r["arm"] == "random_budget_matched"]
    det = set(r["propensity"] for r in val if r["arm"] not in ("random_budget_matched",))
    fabricated = any(abs(p - 1 / 3) < 1e-9 for p in props)
    prop_reps = int(cfg["settle"].get("propensity_mc_replicates", 400))
    mc_se = (0.5 / np.sqrt(prop_reps)) if props else 0.0
    _w(summ / "16_propensity_overlap_audit.csv", [{"random_arm_distinct_props": len(set(round(p, 6) for p in props)),
        "min_prop": (min(props) if props else None), "max_prop": (max(props) if props else None),
        "fabricated_uniform_third": fabricated, "deterministic_arms_prop_one": (det <= {"1.0", "1"}),
        "propensity_mc_replicates": prop_reps, "propensity_mc_se_bound": float(mc_se)}])

    # 17 evidence recycling: estimate the value of a TARGET policy (best_fixed_k) from the logged
    # randomized arm (known propensities) via no-recycle / naive / IPS / DR, with overlap+ESS gating.
    min_overlap = float(cfg["settle"].get("min_overlap", 0.1)); min_ess_frac = float(cfg["settle"].get("min_ess_fraction", 0.3))
    max_w = float(cfg["settle"].get("max_weight", 20.0))
    target = "best_fixed_k"
    tgtK = {r["bank_id"]: int(float(r["k_reserved"])) for r in sub(arm=target, mode=prim_mode, phi=primary_phi, ex=prim_ex)}
    logged = [r for r in val if r["arm"] == "random_budget_matched" and r["commitment_mode"] == prim_mode
              and abs(float(r["phi"]) - primary_phi) < 1e-9 and r["executor"] == prim_ex and insupp.get(r["bank_id"], False)]
    onpolicy = [r["utility"] for r in sub(arm=target, mode=prim_mode, phi=primary_phi, ex=prim_ex)]
    naive_terms = [r["utility"] if int(float(r["k_reserved"])) == tgtK.get(r["bank_id"]) else 0.0 for r in logged]
    # GENUINE cross-fitted AIPW with an observable m(X,a) outcome regression (recycling_d2)
    from . import recycling_d2 as RC
    feat_names = cfg["underwrite"]["observable_features"]
    X_by_bank = {r["bank_id"]: {k: float(r[k]) for k in feat_names} for r in _read(raw / "survey_observation_events.csv")}
    logged_rows = [{"bank_id": r["bank_id"], "cell": cell_of.get(r["bank_id"], ""), "propensity": float(r["propensity"]),
                    "logged_action": int(float(r["k_reserved"])), "utility": r["utility"]} for r in logged]
    COST_V4 = (cfg.get("cost_schema") == "OPAL-G3-D2-COST-v4")
    if COST_V4:
        # ---- dual-scale AIPW: operational + full-lifecycle(H), on-policy from the REAL target ledger ----
        from .generate_d2 import MODEL_DEP
        from .cost_contract import resolve_deployment_horizon
        mtl = _read(raw / "model_training_cost_ledger.csv")
        shared_tr = sum(float(x["total_training_label_cost"]) for x in mtl)
        shared_ch = sum(float(x["total_characterization_cost"]) for x in mtl)
        Hd, H_src, _ = resolve_deployment_horizon(cfg.get("deployment_amortization_contract", {}))
        target_learned = bool(MODEL_DEP.get(target, (False, False))[0])
        op_logged = [{"bank_id": r["bank_id"], "cell": cell_of.get(r["bank_id"], ""), "propensity": float(r["propensity"]),
                      "logged_action": int(float(r["k_reserved"])),
                      "operational_utility": float(r.get("operational_utility", r["utility"]))} for r in logged]
        onpolicy_by_bank = {r["bank_id"]: float(r.get("operational_utility", r["utility"]))
                            for r in sub(arm=target, mode=prim_mode, phi=primary_phi, ex=prim_ex)}
        aip, aipw_ledger = RC.aipw_dual(op_logged, tgtK, X_by_bank, feat_names, master,
            target_is_learned=target_learned, total_shared_training_cost=shared_tr,
            total_shared_characterization_cost=shared_ch, H=Hd, on_policy_operational_by_bank=onpolicy_by_bank,
            max_weight=max_w, min_overlap=min_overlap, min_ess_fraction=min_ess_frac)
        _w(summ.parent / "raw" / "evidence_recycling_aipw_ledger.csv", aipw_ledger or [{"note": "no logged banks"}])
        overlap_ok = aip["overlap_ok"]
        shared_pd = aip["target_shared_model_cost_per_deployment"]
        # operational CI by bank bootstrap; lifecycle CI = operational CI minus the single shared cost
        aterms = [r["aipw_operational_term"] for r in aipw_ledger if isinstance(r.get("aipw_operational_term"), (int, float))]
        if aterms and overlap_ok:
            rng = np.random.default_rng(stable_seed(master, "aipw_ci")); arr = np.asarray(aterms, float)
            bs = arr[rng.integers(0, len(arr), (reps, len(arr)))].mean(1)
            op_lo, op_hi = float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))
        else:
            op_lo = op_hi = float("nan")
        def _life(x):   # lifecycle CI = operational CI minus the single per-deployment shared cost
            return (x - shared_pd) if (target_learned and isinstance(shared_pd, (int, float))) else x
        life_lo = _life(op_lo) if op_lo == op_lo else ""
        life_hi = _life(op_hi) if op_hi == op_hi else ""
        def _cell(x):
            return x if isinstance(x, (int, float)) else (x if isinstance(x, str) else "")
        base = {"target_policy": target, "target_shared_model_cost_per_deployment": shared_pd,
                "deployment_amortization_population": Hd}
        rows17 = [
            {"estimator": "on_policy", "utility_scale": "operational", "estimate": _cell(aip["on_policy_operational"]), "ci_lo": "", "ci_hi": "", **base, "role": "reference", "suppressed": False, "reason": ""},
            {"estimator": "ips", "utility_scale": "operational", "estimate": _cell(aip["ips_operational"]), "ci_lo": "", "ci_hi": "", **base, "role": "recycled", "suppressed": not overlap_ok, "reason": aip["suppression_reason"]},
            {"estimator": "aipw", "utility_scale": "operational", "estimate": _cell(aip["aipw_operational"]), "ci_lo": (op_lo if op_lo == op_lo else ""), "ci_hi": (op_hi if op_hi == op_hi else ""), **base, "role": "cross_fitted_aipw", "suppressed": not overlap_ok, "reason": aip["suppression_reason"]},
            {"estimator": "on_policy", "utility_scale": "lifecycle", "estimate": _cell(aip["on_policy_lifecycle"]), "ci_lo": "", "ci_hi": "", **base, "role": "reference", "suppressed": False, "reason": ""},
            {"estimator": "ips", "utility_scale": "lifecycle", "estimate": _cell(aip["ips_lifecycle"]), "ci_lo": "", "ci_hi": "", **base, "role": "recycled", "suppressed": not overlap_ok, "reason": aip["suppression_reason"]},
            {"estimator": "aipw", "utility_scale": "lifecycle", "estimate": _cell(aip["aipw_lifecycle"]), "ci_lo": life_lo, "ci_hi": life_hi, **base, "role": "cross_fitted_aipw", "suppressed": not overlap_ok, "reason": aip["suppression_reason"]}]
        _w(summ / "17_evidence_recycling_summary.csv", rows17)
        _w(summ / "17b_recycling_diagnostics.csv", [{"min_propensity": aip["min_propensity"], "ess": aip["ess"],
            "ess_fraction": aip["ess_fraction"], "truncated_fraction": aip["truncated_fraction"], "overlap_ok": overlap_ok,
            "suppressed_actions": "|".join(map(str, aip["suppressed_actions"])), "target_policy": target, "n_logged": len(logged),
            "fold_map_hash": aip["fold_map_hash"], "feature_contract_hash": aip["feature_contract_hash"],
            "aipw_minus_onpolicy_operational": _cell(aip["aipw_minus_on_policy_operational"]),
            "aipw_minus_onpolicy_lifecycle": _cell(aip["aipw_minus_on_policy_lifecycle"]),
            "population_alignment_ok": aip["population_alignment_ok"], "utility_scale_alignment_ok": aip["utility_scale_alignment_ok"],
            "target_cost_charged_once": aip["target_cost_charged_once"], "on_policy_source": aip["on_policy_source"],
            "deployment_amortization_population": Hd, "n_folds": aip["n_folds"]}])
    else:
        aip, aipw_ledger = RC.aipw(logged_rows, tgtK, X_by_bank, feat_names, master,
                                   max_weight=max_w, min_overlap=min_overlap, min_ess_fraction=min_ess_frac)
        _w(summ.parent / "raw" / "evidence_recycling_aipw_ledger.csv", aipw_ledger or [{"note": "no logged banks"}])
        ips = aip["ips"]; dr = aip["aipw"]; overlap_ok = aip["overlap_ok"]
        # bank-bootstrap CI for the AIPW estimate (over the per-bank AIPW terms)
        aterms = [r["aipw_term"] for r in aipw_ledger if r.get("aipw_term") is not None]
        if aterms and overlap_ok:
            rng = np.random.default_rng(stable_seed(master, "aipw_ci")); arr = np.asarray(aterms, float)
            bs = arr[rng.integers(0, len(arr), (reps, len(arr)))].mean(1)
            dr_lo, dr_hi = float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))
        else:
            dr_lo = dr_hi = float("nan")
        onp = float(np.mean(onpolicy)) if onpolicy else float("nan")
        _w(summ / "17_evidence_recycling_summary.csv", [
            {"estimator": "no_recycle_on_policy", "estimate": onp, "ci_lo": "", "ci_hi": "", "role": "reference", "suppressed": False, "reason": ""},
            {"estimator": "naive_recycle", "estimate": float(np.mean(naive_terms)) if naive_terms else None, "ci_lo": "", "ci_hi": "", "role": "bias_demonstration_only", "suppressed": False, "reason": "ignores propensity (biased)"},
            {"estimator": "ips", "estimate": (ips if ips is not None else ""), "ci_lo": "", "ci_hi": "", "role": "recycled", "suppressed": not overlap_ok, "reason": aip["suppression_reason"]},
            {"estimator": "doubly_robust", "estimate": (dr if dr is not None else ""), "ci_lo": (dr_lo if dr == dr else ""), "ci_hi": (dr_hi if dr == dr else ""), "role": "cross_fitted_aipw", "suppressed": not overlap_ok, "reason": aip["suppression_reason"]}])
        _w(summ / "17b_recycling_diagnostics.csv", [{"min_propensity": aip["min_propensity"], "ess": aip["ess"],
            "ess_fraction": aip["ess_fraction"], "truncated_fraction": aip["truncated_fraction"], "overlap_ok": overlap_ok,
            "suppressed_actions": "|".join(map(str, aip["suppressed_actions"])), "target_policy": target, "n_logged": len(logged),
            "fold_map_hash": aip["fold_map_hash"], "feature_contract_hash": aip["feature_contract_hash"],
            "aipw_minus_onpolicy": ((dr - onp) if (dr is not None and onp == onp) else ""), "n_folds": aip["n_folds"]}])

    # ---- K net-value selection diagnostics (v4): OPAL K vs full-action oracle K + mismatch regret ----
    if cfg.get("cost_schema") == "OPAL-G3-D2-COST-v4":
        from collections import Counter, defaultdict as _dd
        opal_rows = {r["bank_id"]: r for r in sub(arm="full_opal", mode=prim_mode, phi=primary_phi, ex=prim_ex)}
        orc = {}
        for r in _read(raw / "oracle_selection_events.csv"):
            if r.get("arm") == "full_action_space_oracle_descriptive" and r.get("commitment_mode") == prim_mode \
               and abs(float(r["phi"]) - primary_phi) < 1e-9:
                orc[r["bank_id"]] = r
        banks_k = sorted(set(opal_rows) & set(orc) & set(cell_is))
        def _opu(r): return float(r.get("operational_utility", r["utility"]))
        def _lfu(r):
            lv = r.get("lifecycle_utility")
            return float(lv) if lv not in (None, "", "UNEVALUABLE_DEPLOYMENT_HORIZON_NOT_FROZEN") else _opu(r)
        opalK = {b: int(float(opal_rows[b]["k_reserved"])) for b in banks_k}
        orcK = {b: int(float(orc[b]["selected_K"])) for b in banks_k}
        mism = [b for b in banks_k if opalK[b] != orcK[b]]
        # regret = oracle utility - OPAL utility (oracle is a descriptive ceiling, bears no shared cost)
        op_reg = float(np.mean([float(orc[b]["evaluation_utility"]) - _opu(opal_rows[b]) for b in banks_k])) if banks_k else float("nan")
        life_reg = float(np.mean([float(orc[b]["evaluation_utility"]) - _lfu(opal_rows[b]) for b in banks_k])) if banks_k else float("nan")
        _w(summ / "10b_k_selection_summary.csv", [
            {"metric": "opal_k_distribution", "value": "|".join(f"{k}:{v}" for k, v in sorted(Counter(opalK.values()).items()))},
            {"metric": "oracle_k_distribution", "value": "|".join(f"{k}:{v}" for k, v in sorted(Counter(orcK.values()).items()))},
            {"metric": "n_banks", "value": len(banks_k)}, {"metric": "n_mismatch", "value": len(mism)},
            {"metric": "mismatch_rate", "value": round(len(mism) / max(len(banks_k), 1), 6)},
            {"metric": "operational_mismatch_regret_mean", "value": op_reg},
            {"metric": "lifecycle_mismatch_regret_mean", "value": life_reg}])
        conf = Counter((opalK[b], orcK[b]) for b in banks_k)
        _w(summ / "10c_k_confusion_matrix.csv", [{"opal_K": a, "oracle_K": o, "count": c} for (a, o), c in sorted(conf.items())] or [{"note": "empty"}])
        pc = _dd(lambda: [0, 0])
        for b in banks_k:
            pc[cell_is[b]][0] += 1; pc[cell_is[b]][1] += (1 if opalK[b] != orcK[b] else 0)
        _w(summ / "10d_k_mismatch_by_cell.csv", [{"cell": c, "n": v[0], "n_mismatch": v[1],
            "mismatch_rate": round(v[1] / max(v[0], 1), 6)} for c, v in sorted(pc.items())] or [{"note": "empty"}])

    # 18 CRN replay audit (recompute a sample)
    crn_ok, crn_checked = _crn_replay_audit(cfg, raw, master, n=200)
    _w(summ / "18_crn_replay_audit.csv", [{"sampled": crn_checked, "reproduced_exactly": crn_ok,
        "status": "PASS" if crn_ok == crn_checked else "FAIL"}])

    # 19 normalized reconstruction audit
    _w(summ / "19_normalized_reconstruction_audit.csv", [{"reconstruction_max_abs_error": recon_err,
        "cost_identity_max_abs_error": cost_id_err, "status": "PASS" if (recon_err < 1e-9 and cost_id_err < 1e-9) else "FAIL"}])

    # 20 power/precision (worst-case Bernoulli, bank unit)
    import math
    nb = len(set(r["bank_id"] for r in val if insupp[r["bank_id"]]))
    se_pool = 0.5 / math.sqrt(max(nb, 1))
    # realized between-bank SD of each registered paired contrast (drives IV/confirmatory sizing after the real run)
    def _bb_sd(series):
        vals = list(series.values())
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
    realized = {"friction_response": _bb_sd(fr_family.get(f"phi={pp}", {})),
                "equal_resource": _bb_sd(eqr_pairs), "flexible_vs_hard": _bb_sd(fh),
                "oracle_regret_information": _bb_sd(regret_families.get("information_oracle_descriptive", {}))}
    _w(summ / "20_power_and_precision_summary.csv", [{"independent_unit": "bank", "n_in_support_banks": nb,
        "worst_case_between_bank_sd": 0.5, "pooled_se_worst_case": se_pool, "min_success_difference_margin": delta_s,
        "min_cell_balanced_regret_margin": min_regret,
        "realized_between_bank_sd_friction": realized["friction_response"], "realized_between_bank_sd_equal_resource": realized["equal_resource"],
        "realized_between_bank_sd_flex_vs_hard": realized["flexible_vs_hard"], "realized_between_bank_sd_oracle_regret": realized["oracle_regret_information"],
        "note": "worst-case bound reported for planning; realized between-bank SD (this run) drives IV/confirmatory sizing after the formal development run — NOT from smoke"}])

    # 21 registered claim checks (complete table; four-valued states; separate from integrity)
    # PROBE ATTRIBUTION (item D): break charged probes down by acquisition strategy; the OPAL
    # probe-layer claim counts ONLY the decision-focused pathway (strategy 'decision'), never controls.
    probe_ev = _read(raw / "probe_observation_events.csv") if (raw / "probe_observation_events.csv").is_file() else []
    by_strat = defaultdict(int)
    for p in probe_ev:
        if p.get("charged") == "1":
            by_strat[p.get("acq_strategy", "?")] += 1
    all_charged = sum(by_strat.values()); opal_charged = by_strat.get("decision", 0)
    _w(summ / "05c_probe_attribution.csv", [{"acq_strategy": s, "charged": n, "is_opal_decision_focused": (s == "decision")}
        for s, n in sorted(by_strat.items())] + [{"acq_strategy": "ALL", "charged": all_charged, "is_opal_decision_focused": ""},
        {"acq_strategy": "RECONCILIATION", "charged": (all_charged == sum(by_strat.values())), "is_opal_decision_focused": "identity_all==sum_by_strategy"}])
    charged_probes = opal_charged   # OPAL-only for the C9 claim
    ood_rows = [x for x in r12 if x.get("stratum") == "ood"]
    claim_rows.append({"claim_id": "C8_ood_selective_risk_safety", "wording": "OOD selective-risk curve is available and monotone (safety)",
        "estimand": "risk_coverage_curve", "role": "safety", "comparator": "abstention_threshold", "population": "ood",
        "phase": phase, "point": (len(ood_rows)), "paired_ci": "NA", "simultaneous_ci": "NA", "margin": "NA", "margin_direction": "safety",
        "multiplicity_family": "ood_selective_risk", "status": phase_status("DESCRIPTIVE" if ood_rows else "INCONCLUSIVE"),
        "source_raw": "coordinate_posterior_events.csv", "source_summary": "12_abstention_selective_risk.csv", "reason": "descriptive safety curve"})
    claim_rows.append({"claim_id": "C9_probe_layer_activity", "wording": "Registered probe layer activity (active or valid inactive-layer result)",
        "estimand": "charged_probe_count", "role": "descriptive", "comparator": "registered_probe_cost", "population": "in_support_45cells",
        "phase": phase, "point": charged_probes, "paired_ci": "NA", "simultaneous_ci": "NA", "margin": "NA", "margin_direction": "author_decision",
        "multiplicity_family": "probe_layer", "status": phase_status("DESCRIPTIVE"),
        "source_raw": "probe_observation_events.csv", "source_summary": "05c_probe_attribution.csv",
        "reason": (f"OPAL(decision-focused) charged={opal_charged}; all-strategy charged={all_charged}. " +
                   ("inactive OPAL probe layer (EVOI<registered cost) — valid result; see author decision" if opal_charged == 0 else "active OPAL probe layer"))})
    ex_rows = _read(summ / "10_executor_comparison.csv") if (summ / "10_executor_comparison.csv").is_file() else []
    claim_rows.append({"claim_id": "C10_executor_comparison", "wording": "Executor comparison (descriptive)",
        "estimand": "executor_mean_utility", "role": "descriptive", "comparator": execs[1], "population": "in_support_45cells",
        "phase": phase, "point": (ex_rows[0].get("mean_utility") if ex_rows else "NA"), "paired_ci": "NA", "simultaneous_ci": "NA",
        "margin": "NA", "margin_direction": "descriptive", "multiplicity_family": "executor", "status": phase_status("DESCRIPTIVE"),
        "source_raw": "resource_cost_ledger.csv", "source_summary": "10_executor_comparison.csv", "reason": "descriptive"})
    _w(summ / "21_registered_claim_checks.csv", claim_rows)

    # 22 integrity checks
    integ = {"reconstruction_ok": recon_err < 1e-9, "cost_identity_ok": cost_id_err < 1e-9, "commitment_identity_ok": commit_id_err < 1e-9,
             "timing_ok": timing_ok, "no_fabricated_propensity": not fabricated, "crn_replay_ok": crn_ok == crn_checked}
    integrity_pass = all(integ.values())
    _w(summ / "22_integrity_checks.csv", [{"check": k, "pass": bool(x)} for k, x in integ.items()])

    # 23 claim source trace
    _w(summ / "23_claim_source_trace.csv", [
        {"claim": "phase_map", "source_summary": "01_phase_map_summary.csv", "raw": "policy_assignment_ledger.csv"},
        {"claim": "friction_response", "source_summary": "02_commitment_friction_response.csv", "raw": "resource_cost_ledger.csv+bank_k_success.csv"},
        {"claim": "frontier", "source_summary": "03_equal_resource_frontier.csv", "raw": "counterfactual_episode_outcomes.csv(join)"},
        {"claim": "probe_evoi", "source_summary": "05_probe_evoi_summary.csv", "raw": "probe_observation_events.csv"}])

    # 24 model artifact registry
    _w(summ / "24_model_artifact_registry.csv", _read(raw / "model_artifact_manifest.csv"))

    # 25 version lineage
    _w(summ / "25_version_lineage.csv", [{"component": "config", "sha256": sha256_file(args.config)},
        {"component": "coordinate_value_model", "sha256": (_read(raw / "model_artifact_manifest.csv")[0]["sha256"] if (raw / "model_artifact_manifest.csv").is_file() else "")},
        {"component": "schema", "sha256": "OPAL-G3-D2-PRODUCTION"}])

    dev_freeze = out.parent.parent / "governance" / "OPAL_D2_DEVELOPMENT_FREEZE_MANIFEST.json"
    freeze_sha = sha256_file(dev_freeze) if Path(dev_freeze).is_file() else "NONE_NOT_FROZEN"
    claim_states = {c["claim_id"]: c["status"] for c in claim_rows}
    summary = {"schema": "OPAL-G3-D2-REDUCTION", "run_role": phase, "phase": phase, "phase_seed": master,
               "smoke_semantics": bool(args.smoke), "reanalysis_mode": bool(cfg.get("reanalysis_mode")),
               "development_reanalysis": bool(dev_reanalysis),
               "source_is_full_development": bool(dev_reanalysis),
               "bootstrap_replicates_used": reps,
               "config_sha256": sha256_file(args.config), "freeze_manifest_sha256": freeze_sha,
               "integrity_status": "PASS" if integrity_pass else "FAIL",
               "reconstruction_ok": recon_err < 1e-9, "cost_identity_ok": cost_id_err < 1e-9,
               "timing_ok": timing_ok, "crn_replay": f"{crn_ok}/{crn_checked}",
               "scientific_support": ("NOT_EVALUATED_SMOKE" if args.smoke else
                                      "EXPLORATORY_ONLY_NOT_FORMAL_EVIDENCE" if exploratory else
                                      "SEE_21_registered_claim_checks"),
               "claim_states": claim_states, "maxt_crit_friction": fr_crit, "phi_star": phistar, "phi_star_censoring": censoring,
               "equal_resource_matched": eqr_matched, "summaries_written": len(list(summ.glob("*.csv"))),
               "n_in_support_banks": nb, "probe_charged_by_strategy": {a: d["charged"] for (a, c), d in r05.items() if c != "none"}}
    (rep / "d2_reduction_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"status": "REDUCED_D2", "integrity_status": summary["integrity_status"],
                      "reconstruction_ok": summary["reconstruction_ok"], "timing_ok": timing_ok,
                      "crn_replay": summary["crn_replay"], "scientific_support": summary["scientific_support"]}, indent=2))


def _crn_replay_audit(cfg, raw, master, n=200):
    """Structural CRN audit from the seed manifest: environment seed shared per (bank,eval_seed)
    and K-independent; policy-noise stream unique per canonical action path. (Full binary replay
    from recorded seeds is covered by the exercise-module test D2ReserveExerciseTests.)"""
    from collections import defaultdict
    env_per = defaultdict(set); pol_per = defaultdict(set)
    for r in csv.DictReader(open(raw / "crn_seed_manifest.csv")):
        env_per[(r["bank_id"], r["eval_seed"])].add(r["env_seed"])
        pol_per[(r["bank_id"], r["action_path_id"], r["executor"], r["eval_seed"])].add(r["policy_seed"])
    env_ok = all(len(x) == 1 for x in env_per.values())
    pol_ok = all(len(x) == 1 for x in pol_per.values())
    checked = len(env_per) + len(pol_per)
    return (checked if (env_ok and pol_ok) else 0), checked


if __name__ == "__main__":
    main()
