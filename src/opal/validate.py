"""OPAL-G3 validator: independent recomputation + fail-closed integrity rules.

Separates integrity status from scientific-claim status. Scientific FAIL/null/
right-censored are valid outcomes and never become integrity failures.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .governance import load_config, project_root_of


def validate(output: Path, config_path: Path, phase: str) -> dict:
    cfg = load_config(config_path)
    raw = output / "raw"
    summ = output / "summaries"
    checks = []
    # true run role comes from the generation manifest (smoke vs development)
    run_role = cfg["run_role"]
    man = output / "reports" / "generation_manifest.json"
    if man.is_file():
        run_role = json.loads(man.read_text()).get("run_role", run_role)
    is_smoke = run_role == "non_evidentiary_smoke"

    def check(name, ok, detail="", smoke_soft=False):
        if ok:
            status = "PASS"
        elif smoke_soft and is_smoke:
            status = "WARN"   # degenerate small-sample smoke; hard FAIL for real runs
        else:
            status = "FAIL"
        checks.append({"check": name, "status": status, "detail": str(detail)})

    oracle = pd.read_csv(raw / "oracle_counterfactuals.csv")
    check("binary_outcomes", set(np.unique(oracle["success"])).issubset({0, 1}), "success is 0/1")
    check("tail_binary", set(np.unique(oracle["tail_risk_event"])).issubset({0, 1}), "tail is 0/1")

    # rate reconstruction from binary events
    grp = oracle.groupby(["bank_id", "k"])["success"].mean()
    check("rate_reconstructable", np.isfinite(grp.values).all(), "success rates reconstruct from events")

    # seed independence / no arithmetic ramp
    seeds = sorted(oracle["crn_id"].unique())
    ramp = len(seeds) > 2 and len(set(np.diff(seeds))) == 1
    check("no_seed_ramp", not ramp, f"distinct_seeds={len(seeds)}")

    # different seeds -> different rates (not deterministic)
    per_seed = oracle.groupby(["bank_id", "eval_seed", "k"])["success"].mean().reset_index()
    var_across_seed = per_seed.groupby(["bank_id", "k"])["success"].std().fillna(0)
    check("seed_variation_present", float(var_across_seed.mean()) > 0, "success varies across seeds")

    # CORRECTED utility identity: U = v*success - c_reservation - c_exercise - c_information - c_delay
    val = pd.read_csv(raw / "policy_value_by_friction.csv")
    v = float(cfg["friction"]["contract_components"]["success_value"])
    resid = (val["utility"] - (v * val["success"] - val["c_reservation"] - val["c_exercise"] - val["c_information"] - val["c_delay"])).abs()
    check("utility_identity", bool((resid < 1e-9).all()), f"max_resid={float(resid.max()):.2e}")
    # success value is NOT scaled by phi: at fixed success/K, only c_reservation varies with phi
    fixed = val[(val.arm == "reserve_all_mrad")]
    ok_val = True
    for (bid, ex), g in fixed.groupby(["bank_id", "executor"]):
        sv = (v * g["success"]).round(9)
        if sv.nunique() != 1:  # success value must be constant across phi for fixed K/success
            ok_val = False
    check("success_value_not_scaled_by_phi", ok_val, "v*P(Y=1) constant across phi for fixed policy")
    check("commitment_scales_with_phi", _commitment_monotone(val), "c_reservation non-decreasing in phi for K>0")
    # friction-dependent policy: full_opal K may change across phi (soft; registered anchors may be weak)
    opal = pd.read_csv(raw / "reservation_events.csv")
    opal = opal[opal.arm == "full_opal"]
    k_by_phi = opal.groupby("phi")["k_reserved"].mean()
    check("full_opal_k_friction_responsive", k_by_phi.nunique() > 1,
          f"K mean varies across phi (registered anchors weak -> soft)", smoke_soft=True)

    # K=0 identity: one_look arm has k_reserved 0 and no commitment cost beyond phi*0
    res = pd.read_csv(raw / "reservation_events.csv")
    ol = res[res["arm"] == "one_look_no_reserve"]
    check("k0_identity", bool((ol["k_reserved"] == 0).all()), "one-look reserves K=0")

    # capacity limit
    check("capacity_limit", bool((res["k_reserved"] <= cfg["capacity"]["max_level"]).all()), "K within max level")

    # policy non-aliasing: arms produce different value profiles
    # Non-aliasing applies to FEASIBLE arms only. A descriptive/oracle comparator
    # (e.g. class_only, which routes purely on latent family) coinciding with a
    # feasible arm is a reported scientific finding, not an integrity defect.
    v0 = val[val.executor == cfg["exercise"]["frozen_executor"]]
    feasible = [a for a in v0["arm"].unique() if not ("oracle" in a or "descriptive" in a)]
    prof = v0[v0["arm"].isin(feasible)].pivot_table(index="phi", columns="arm", values="utility", aggfunc="mean")
    dup = _has_duplicate_columns(prof)
    # record any feasible==descriptive coincidences as an informational note (not FAIL)
    prof_all = v0.pivot_table(index="phi", columns="arm", values="utility", aggfunc="mean")
    check("policy_non_aliasing", not dup,
          "no two FEASIBLE arms are exact aliases (descriptive-arm coincidences reported separately)",
          smoke_soft=True)
    desc_alias = []
    for a in v0["arm"].unique():
        if "oracle" in a or "descriptive" in a:
            for f in feasible:
                if np.allclose(prof_all[a], prof_all[f], atol=1e-12):
                    desc_alias.append(f"{a}=={f}")
    check("descriptive_arm_coincidence_reported", True,
          f"descriptive comparator coincidences (finding, not defect): {desc_alias}")

    # second executor is genuinely executed (different outcomes from MRAD)
    ex_means = val.groupby("executor")["success"].mean()
    check("second_executor_distinct", ex_means.nunique() > 1, f"executor success means differ")

    # true propensities: deterministic policies have propensity 1, random has < 1
    prop = pd.read_csv(raw / "action_propensity_log.csv")
    det_ok = bool((prop[prop.arm != "random_budget_matched"]["propensity"] == 1.0).all())
    rand_ok = bool((prop[prop.arm == "random_budget_matched"]["propensity"] < 1.0).all())
    check("true_propensities", det_ok and rand_ok, "deterministic=1, random<1 (no fabricated 0.9)")

    # budget-matched: full_opal and random reserve the same cohort total per phi
    res = pd.read_csv(raw / "reservation_events.csv")
    tot = res[res.arm.isin(["full_opal", "random_budget_matched"])].groupby(["phi", "arm"])["k_reserved"].sum().unstack()
    check("cohort_budget_conservation", bool(np.allclose(tot["full_opal"], tot["random_budget_matched"])), "random matches OPAL total reserved K")

    # latent-family comparator is labelled oracle/descriptive (not feasible)
    arms_present = set(res["arm"].unique())
    check("latent_family_comparator_labelled",
          all(("oracle" in a or "descriptive" in a) for a in arms_present if "class_only" in a),
          "class_only arm marked oracle/descriptive")

    # episode-level binary replay
    if (raw / "policy_episode_outcomes.csv").is_file():
        epi = pd.read_csv(raw / "policy_episode_outcomes.csv")
        check("episode_replay_binary", set(np.unique(epi["success"])).issubset({0, 1}), "episode success is 0/1")

    # mechanism axis influence: success differs across families
    banks = pd.read_csv(raw / "bank_manifest.csv")
    fam = oracle.merge(banks[["bank_id", "family"]], on="bank_id").groupby("family")["success"].mean()
    check("mechanism_axis_influence", float(fam.std()) > 1e-3, f"family success spread={float(fam.std()):.3f}")

    # forbidden feature hygiene: underwriter features exclude latent/class/outcome
    forb = {"family", "latent", "class", "counterfactual", "oracle", "success"}
    uw_feats = set(cfg["underwrite"]["observable_features"])
    check("no_forbidden_features", not any(any(k in f.lower() for k in forb) for f in uw_feats), "observable features only")

    # governance: external evaluation must be gated (fail-closed) in development
    check("external_gate_closed", not cfg["governance"].get("external_evaluation_authorized", False),
          "external evaluation not authorized in development config")

    # every summary present and non-empty
    needed = ["friction_response_summary", "phi_star_summary", "oracle_gap_summary",
              "probe_evoi_summary", "cost_identity_summary", "registered_claim_checks",
              "safety_risk_summary", "evidence_recycling_summary"]
    missing = [n for n in needed if not (summ / f"{n}.csv").is_file()]
    check("required_summaries_present", not missing, f"missing={missing}")

    integrity = not any(c["status"] == "FAIL" for c in checks)
    pd.DataFrame(checks).to_csv(summ / "validation_checks.csv", index=False)
    # claim source trace
    _write_claim_trace(summ)
    result = {"integrity_status": "PASS" if integrity else "FAIL", "phase": phase,
              "run_role": cfg["run_role"], "scientific_status": "outcome_neutral_reported_as_is",
              "checks": {c["check"]: c["status"] for c in checks},
              "failed": [c for c in checks if c["status"] == "FAIL"]}
    (output / "reports").mkdir(exist_ok=True)
    (output / "reports" / "validation_overview.json").write_text(json.dumps(result, indent=2))
    return result


def _commitment_monotone(val):
    ok = True
    sub = val[(val["k_reserved"] > 0) & (val["executor"] == val["executor"].iloc[0])]
    for (arm, bid), gb in sub.groupby(["arm", "bank_id"]):
        gb = gb.sort_values("phi")
        # for a FIXED reserved K, c_reservation is non-decreasing in phi
        if gb["k_reserved"].nunique() == 1 and not np.all(np.diff(gb["c_reservation"].values) >= -1e-9):
            ok = False
    return ok


def _has_duplicate_columns(df):
    cols = df.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if np.allclose(df[cols[i]].values, df[cols[j]].values, atol=1e-12):
                return True
    return False


def _write_claim_trace(summ):
    rows = []
    if (summ / "registered_claim_checks.csv").is_file():
        cc = pd.read_csv(summ / "registered_claim_checks.csv")
        for r in cc.itertuples():
            rows.append({"claim": r.claim, "role": r.role, "status": r.status,
                         "source_summary": "registered_claim_checks.csv",
                         "upstream_raw": "policy_value_by_friction.csv,oracle_counterfactuals.csv"})
    pd.DataFrame(rows).to_csv(summ / "claim_source_trace.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--phase", default="development")
    args = ap.parse_args()
    r = validate(args.output.resolve(), args.config.resolve(), args.phase)
    print(json.dumps(r, indent=2))
    if r["integrity_status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
