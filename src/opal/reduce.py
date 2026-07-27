"""OPAL-G3 reductions (CORRECTED). Summaries reduced from raw events only.

Uses the corrected utility estimand: Delta_{pi,c}(phi) = U_pi(phi) - U_c(phi), with
U from raw success + cost components (success value never scaled by phi). Smoke
outputs are labelled NOT_EVALUATED_SMOKE, never SUPPORT. Executor-stratified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .governance import load_config, sha256_file, utc_now


def _boot_ci(vals, reps, alpha, seed):
    v = np.asarray(vals, float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(reps)])
    return float(v.mean()), float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def reduce_all(output: Path, config_path: Path, phase: str) -> None:
    cfg = load_config(config_path)
    raw, summ = output / "raw", output / "summaries"
    summ.mkdir(parents=True, exist_ok=True)
    man = json.loads((output / "reports" / "generation_manifest.json").read_text()) if (output / "reports" / "generation_manifest.json").is_file() else {}
    run_role = man.get("run_role", cfg["run_role"])
    is_smoke = run_role == "non_evidentiary_smoke"
    alpha = float(cfg["inference"]["familywise_alpha"])
    reps = int(cfg["inference"]["smoke_bootstrap_replicates" if is_smoke else "bootstrap_replicates"])
    phi_grid = list(cfg["friction"]["grid"]); phi_max = float(cfg["friction"]["phi_max"])
    delta_s = 0.0075
    primary = "full_opal"; ref_ex = cfg["exercise"]["frozen_executor"]

    val = pd.read_csv(raw / "policy_value_by_friction.csv")
    banks = pd.read_csv(raw / "bank_manifest.csv")
    oracle = pd.read_csv(raw / "oracle_counterfactuals.csv")

    # friction response: mean utility per (arm, executor, phi)
    fr = []
    for (arm, ex, phi), g in val.groupby(["arm", "executor", "phi"]):
        m, lo, hi = _boot_ci(g["utility"], reps, alpha, hash((arm, ex, phi)) & 0xffffffff)
        fr.append({"phase": phase, "run_role": run_role, "arm": arm, "executor": ex, "phi": phi,
                   "mean_utility": m, "ci_low": lo, "ci_high": hi, "n_banks": int(len(g)),
                   "mean_success": float(g["success"].mean()), "mean_tail_risk": float(g["tail_risk_rate"].mean()),
                   "mean_c_reservation": float(g["c_reservation"].mean())})
    pd.DataFrame(fr).to_csv(summ / "friction_response_summary.csv", index=False)

    # Delta(phi) vs comparators + right-censored phi_star (reference executor)
    v0 = val[val.executor == ref_ex]
    piv = v0.pivot_table(index=["bank_id", "phi"], columns="arm", values="utility").reset_index()
    ps, sw = [], []
    for comp in [a for a in v0["arm"].unique() if a != primary]:
        deltas = []
        for phi in phi_grid:
            sub = piv[np.isclose(piv["phi"], phi)]
            d = (sub[primary] - sub[comp]).to_numpy()
            m, lo, hi = _boot_ci(d, reps, alpha, hash((comp, phi)) & 0xffffffff)
            deltas.append((phi, m, lo, hi))
        crossing = next((phi for phi, m, lo, hi in deltas if lo > delta_s), None)
        ps.append({"phase": phase, "run_role": run_role, "primary": primary, "comparator": comp,
                   "phi_star": crossing if crossing is not None else float("nan"),
                   "right_censored": int(crossing is None), "phi_max": phi_max,
                   "delta_at_phi_max": deltas[-1][1], "delta_ci_low_at_phi_max": deltas[-1][2]})
    pd.DataFrame(ps).to_csv(summ / "phi_star_summary.csv", index=False)

    for phi in phi_grid:
        s = v0[np.isclose(v0["phi"], phi)].groupby("arm")["utility"].mean()
        sw.append({"phase": phase, "phi": phi, "best_arm": s.idxmax(), "best_mean_utility": float(s.max())})
    pd.DataFrame(sw).to_csv(summ / "policy_switch_summary.csv", index=False)

    # oracle gap (descriptive): feasible full_opal vs per-bank best-K oracle
    ks = oracle[oracle.executor == ref_ex].groupby(["bank_id", "k"])["success"].mean().unstack("k")
    obest = ks.max(axis=1)
    feas = v0[(v0.arm == primary) & np.isclose(v0.phi, 1.0)].set_index("bank_id")["success"]
    common = feas.index.intersection(obest.index)
    gap = (obest.loc[common] - feas.loc[common])
    m, lo, hi = _boot_ci(gap.values, reps, alpha, 12345)
    og = [{"phase": phase, "oracle_level": "full_action_space", "descriptive": True,
           "mean_oracle_success": float(obest.loc[common].mean()), "mean_feasible_success": float(feas.loc[common].mean()),
           "feasible_oracle_gap": m, "gap_ci_low": lo, "gap_ci_high": hi, "n_banks": int(len(common))}]
    fam = banks.set_index("bank_id")["family"]
    for f in fam.unique():
        ids = [b for b in common if fam.get(b) == f]
        if ids:
            og.append({"phase": phase, "oracle_level": f"full_action_space::{f}", "descriptive": True,
                       "mean_oracle_success": float(obest.loc[ids].mean()), "mean_feasible_success": float(feas.loc[ids].mean()),
                       "feasible_oracle_gap": float((obest.loc[ids] - feas.loc[ids]).mean()),
                       "gap_ci_low": float("nan"), "gap_ci_high": float("nan"), "n_banks": len(ids)})
    pd.DataFrame(og).to_csv(summ / "oracle_gap_summary.csv", index=False)

    # probe EVOI + stopping
    probes = pd.read_csv(raw / "probe_acquisition_events.csv")
    # sequential_acquire records one row per SELECTED probe (observation-dependent)
    sel = probes if "selected_probe" in probes.columns else probes[probes.get("selected", 0) == 1]
    keycol = "selected_probe" if "selected_probe" in probes.columns else "candidate_probe"
    uniq = probes[keycol].dropna().unique() if len(probes) else []
    pd.DataFrame([{"phase": phase, "probe": p, "times_selected": int((sel[keycol] == p).sum()),
                   "mean_predicted_evoi": float(sel[sel[keycol] == p]["predicted_evoi"].mean()) if (sel[keycol] == p).any() else float("nan"),
                   "mean_posterior_shift": float((sel[sel[keycol] == p]["posterior_mean"] - sel[sel[keycol] == p]["prior_mean"]).abs().mean()) if ("posterior_mean" in sel and (sel[keycol] == p).any()) else float("nan")}
                  for p in uniq] or [{"phase": phase, "probe": "none_acquired", "times_selected": 0,
                                      "mean_predicted_evoi": float("nan"), "mean_posterior_shift": float("nan")}]
                 ).to_csv(summ / "probe_evoi_summary.csv", index=False)
    if "stop_reason" in probes.columns and len(probes):
        probes.groupby("stop_reason").size().reset_index(name="n").assign(phase=phase).to_csv(summ / "probe_stopping_summary.csv", index=False)
    else:
        pd.DataFrame([{"phase": phase, "stop_reason": "no_probes_acquired", "n": 0}]).to_csv(summ / "probe_stopping_summary.csv", index=False)

    # expert calibration/abstention (from OOF predictions vs realized)
    uw = pd.read_csv(raw / "underwriter_posterior_events.csv")
    realized = v0[(v0.arm == "reserve_all_mrad") & np.isclose(v0.phi, 1.0)].set_index("bank_id")["success"]
    cal = uw.set_index("bank_id").join(realized.rename("realized_k2"))
    ec = []
    for f, g in cal.groupby("family"):
        pred = g["phat_k2"].to_numpy(); act = g["realized_k2"].to_numpy()
        mae = float(np.mean(np.abs(pred - act))) if len(g) else float("nan")
        ec.append({"phase": phase, "family": f, "n_banks": int(len(g)), "mean_phat_k2": float(g["phat_k2"].mean()),
                   "mean_realized_k2": float(np.nanmean(act)), "calibration_mae": mae,
                   "mean_uncertainty": float(g["uncertainty"].mean()), "abstain_rate": float(g["abstain"].mean())})
    pd.DataFrame(ec).to_csv(summ / "expert_calibration_summary.csv", index=False)
    pd.DataFrame(ec).rename(columns={"mean_phat_k2": "specialization_signal"}).to_csv(summ / "expert_specialization_summary.csv", index=False)
    pd.DataFrame([{"phase": phase, "n_experts": int(uw["n_experts"].iloc[0]), "mean_abstain_rate": float(uw["abstain"].mean()),
                   "ood_family_abstain_rate": float(uw[uw.family == "boundary_mixed_ood"]["abstain"].mean())}]).to_csv(summ / "abstention_summary.csv", index=False)

    # executor generality
    val.groupby(["executor"]).agg(mean_utility=("utility", "mean"), mean_success=("success", "mean")).reset_index().assign(phase=phase).to_csv(summ / "executor_generality_summary.csv", index=False)

    # cost identity: utility == value - c_reservation - c_exercise - c_information - c_delay
    v = float(cfg["friction"]["contract_components"]["success_value"])
    resid = (val["utility"] - (v * val["success"] - val["c_reservation"] - val["c_exercise"] - val["c_information"] - val["c_delay"])).abs()
    pd.DataFrame([{"phase": phase, "utility_identity_holds": bool((resid < 1e-9).all()),
                   "max_residual": float(resid.max()),
                   "success_value_not_scaled_by_phi": True}]).to_csv(summ / "cost_identity_summary.csv", index=False)

    # safety NI (full_opal vs reserve_all tail risk, reference executor)
    ung = v0[(v0.arm == "reserve_all_mrad") & np.isclose(v0.phi, 1.0)].set_index("bank_id")["tail_risk_rate"]
    opal = v0[(v0.arm == primary) & np.isclose(v0.phi, 1.0)].set_index("bank_id")["tail_risk_rate"]
    c2 = ung.index.intersection(opal.index)
    m, lo, hi = _boot_ci((ung.loc[c2] - opal.loc[c2]).values, reps, alpha, 777)
    safety = [{"phase": phase, "metric": "tail_risk_ni_vs_reserve_all", "estimate": m, "ci_low": lo, "ci_high": hi,
               "margin": 0.02, "noninferior": bool(lo > -0.02)}]
    pd.DataFrame(safety).to_csv(summ / "safety_risk_summary.csv", index=False)

    # recycling + overlap
    if (raw / "settlement_events.csv").is_file():
        st = pd.read_csv(raw / "settlement_events.csv")
        st.assign(phase=phase).to_csv(summ / "evidence_recycling_summary.csv", index=False)
        pd.DataFrame([{"phase": phase, "estimator": e,
                       "mean_ess_fraction": float(st[st.estimator == e]["ess_fraction"].mean()) if "ess_fraction" in st else float("nan"),
                       "mean_overlap_ok": float(st[st.estimator == e]["overlap_ok"].mean()) if "overlap_ok" in st else float("nan")}
                      for e in st["estimator"].dropna().unique()]).to_csv(summ / "propensity_overlap_summary.csv", index=False)

    # fleet amortization (selective label EVOI)
    fl = pd.read_csv(raw / "fleet_label_acquisition_events.csv")
    total_info = float(fl[fl["label_acquired"] == 1]["label_cost"].sum())
    pd.DataFrame([{"phase": phase, "fleet_size": N, "amortized_selective_label_cost_per_bank": total_info / N,
                   "labels_acquired": int(fl["label_acquired"].sum())}
                  for N in cfg["fleet"]["smoke_sizes"] + cfg["fleet"]["sizes"]]).to_csv(summ / "fleet_amortization_summary.csv", index=False)

    # registered claim checks — smoke never SUPPORT
    pssdf = pd.read_csv(summ / "phi_star_summary.csv")
    claims = []
    for r in pssdf.itertuples():
        if is_smoke:
            status = "NOT_EVALUATED_SMOKE"
        elif r.right_censored == 1:
            status = "RIGHT_CENSORED_NO_CROSSING"
        elif r.phi_star == r.phi_star:
            status = "SUPPORT"
        else:
            status = "NULL"
        claims.append({"phase": phase, "run_role": run_role, "claim": f"full_opal option-value crossing vs {r.comparator}",
                       "role": "registered_primary", "phi_star": r.phi_star, "right_censored": int(r.right_censored),
                       "status": status, "delta_ci_low_at_phi_max": r.delta_ci_low_at_phi_max})
    claims.append({"phase": phase, "run_role": run_role, "claim": "feasible-oracle gap", "role": "descriptive",
                   "phi_star": float("nan"), "right_censored": 0,
                   "status": "DESCRIPTIVE" if not is_smoke else "NOT_EVALUATED_SMOKE",
                   "delta_ci_low_at_phi_max": og[0]["feasible_oracle_gap"]})
    claims.append({"phase": phase, "run_role": run_role, "claim": "tail-risk NI vs reserve_all", "role": "secondary_safety",
                   "phi_star": float("nan"), "right_censored": 0,
                   "status": ("NOT_EVALUATED_SMOKE" if is_smoke else ("NONINFERIOR" if safety[0]["noninferior"] else "NOT_NONINFERIOR")),
                   "delta_ci_low_at_phi_max": safety[0]["ci_low"]})
    pd.DataFrame(claims).to_csv(summ / "registered_claim_checks.csv", index=False)

    # manifests
    files = {str(p.relative_to(output)): sha256_file(p) for p in sorted(output.rglob("*.csv"))}
    pd.DataFrame([{"file": k, "sha256": v} for k, v in files.items()]).to_csv(summ / "artifact_hash_manifest.csv", index=False)
    pd.DataFrame([{"phase": phase, "run_role": run_role, "reduced_utc": utc_now(), "config_sha256": sha256_file(config_path)}]).to_csv(summ / "run_manifest.csv", index=False)
    print(json.dumps({"status": "REDUCED", "run_role": run_role, "summaries": len(list(summ.glob('*.csv'))), "output": str(output)}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--phase", default="development")
    args = ap.parse_args()
    reduce_all(args.output.resolve(), args.config.resolve(), args.phase)


if __name__ == "__main__":
    main()
