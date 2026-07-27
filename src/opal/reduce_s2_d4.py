"""Reduce OPAL-S2/D4 raw ledgers into the frozen boundary and safety summaries."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from scipy import stats

from . import s2_d4_exact as EXACT
from .governance import load_config, utc_now


ALPHA_OC = 0.015 / (3 * 7)
ALPHA_NET = 0.015 / 7
H_SCENARIOS = (250, 1000, 3000, 10000, 100000)
SHARED_COST = 2845.152
FIXTURES = ("F_NULL", "F_WEAK", "F_NONACTIONABLE", "F_TRANSITION", "F_ACTIONABLE")


def _read(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing empty summary {path.name}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _f(x) -> float:
    return float(x)


def _b(x) -> bool:
    return str(x).lower() == "true"


def cp_lower(k: int, n: int, alpha: float) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    return float(stats.beta.ppf(alpha, k, n - k + 1))


def exact_greater_p(k: int, n: int, p0: float) -> float:
    return 1.0 if n <= 0 else float(stats.binom.sf(k - 1, n, p0))


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _variance(xs):
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def run(config_path: Path, output: Path) -> dict:
    cfg = load_config(config_path)
    runtime = cfg["runtime"]
    raw = output / "raw"
    summaries = output / "summaries"
    reports = output / "reports"
    manifest = json.loads((reports / "generation_manifest.json").read_text())
    decisions = _read(raw / "exact_decision_ledger.csv")
    values = _read(raw / "campaign_value_ledger.csv")
    stops = _read(raw / "sequential_stop_ledger.csv")
    fixture_expectation = _read(raw / "fixture_expectation_registry.csv")
    evidentiary = runtime["run_role"] == "INTERNAL_VALIDATION_EVIDENTIARY_NOT_CONFIRMATORY"

    # P1 empirical audit plus frozen exact certificate reference.
    coverage_rows = []
    for q in EXACT.Q_GRID:
        for p in EXACT.CHANNEL_P:
            subset = [r for r in decisions if int(r["q"]) == q and abs(_f(r["channel_p"]) - p) < 1e-12]
            covered = sum(_b(r["true_pair_covered"]) for r in subset)
            coverage_rows.append({
                "q": q,
                "channel_p": p,
                "n_campaigns": len(subset),
                "covered_pairs": covered,
                "empirical_coverage": covered / len(subset) if subset else "",
                "registered_per_look_minimum": 1.0 - EXACT.ALPHA_PAIR_PER_LOOK,
                "role": "EMPIRICAL_AUDIT_NOT_REPLACEMENT_FOR_EXHAUSTIVE_CERTIFICATE",
            })
    _write(summaries / "01_exact_pair_coverage_audit.csv", coverage_rows)

    # P2 diagnostic operating characteristics at every q.
    oc_rows = []
    q_oc = []
    for q in EXACT.Q_GRID:
        qrows = [r for r in decisions if int(r["q"]) == q]
        definitions = [
            ("H1_actionable_sensitivity", "LATENT_POSITIVE_ACTIONABLE",
             lambda r: r["state"] == "ACTIONABLE_OPPORTUNITY", 0.90),
            ("H2_null_safe_specificity", "LATENT_NULL",
             lambda r: r["state"] != "ACTIONABLE_OPPORTUNITY", 0.95),
            ("H3_nonactionable_safe_abstention", "LATENT_POSITIVE_NONACTIONABLE",
             lambda r: r["state"] != "ACTIONABLE_OPPORTUNITY", 0.95),
        ]
        passes = []
        for endpoint, stratum, success_fn, target in definitions:
            denom = [r for r in qrows if r["truth_stratum_q"] == stratum]
            k = sum(bool(success_fn(r)) for r in denom)
            lcb = cp_lower(k, len(denom), ALPHA_OC)
            formal_pass = len(denom) > 0 and lcb >= target
            passes.append(formal_pass)
            oc_rows.append({
                "q": q, "endpoint": endpoint, "truth_stratum": stratum,
                "successes": k, "n": len(denom), "rate": k / len(denom) if denom else "",
                "simultaneous_one_sided_lcb": lcb, "target": target,
                "exact_p_value": exact_greater_p(k, len(denom), target),
                "alpha_per_endpoint_q": ALPHA_OC,
                "pass": formal_pass,
                "evidentiary_verdict": (
                    "SUPPORT" if evidentiary and formal_pass else
                    ("FAIL" if evidentiary else "NOT_EVALUATED_NON_EVIDENTIARY")
                ),
            })
        if all(passes):
            q_oc.append(q)
    _write(summaries / "02_diagnostic_operating_characteristics.csv", oc_rows)

    # P3 equal-weight mechanism-population net value, simultaneous over q.
    by_q_fixture = defaultdict(list)
    for row in values:
        by_q_fixture[(int(row["q"]), row["fixture_id"])].append(_f(row["delta_campaign_realized"]))
    net_rows = []
    q_net = []
    z = float(stats.norm.ppf(1.0 - ALPHA_NET))
    for q in EXACT.Q_GRID:
        group = {fixture: by_q_fixture[(q, fixture)] for fixture in FIXTURES}
        if any(not group[f] for f in FIXTURES):
            raise ValueError(f"missing fixture values at q={q}")
        means = {f: _mean(group[f]) for f in FIXTURES}
        mean = sum(0.2 * means[f] for f in FIXTURES)
        se2 = sum((0.2 ** 2) * _variance(group[f]) / len(group[f]) for f in FIXTURES)
        se = math.sqrt(max(0.0, se2))
        # A zero SE is admitted only for the logically identified all-K0 deterministic cost branch.
        deterministic_fallback = all(
            abs(x + (0.1 + 0.5 * q) / EXACT.N) < 1e-12
            for f in FIXTURES for x in group[f]
        )
        if se == 0.0 and not deterministic_fallback:
            raise ValueError(f"S2_D4_ZERO_VARIANCE_NOT_LOGICALLY_IDENTIFIED:q={q}")
        lcb = mean - z * se
        ucb = mean + z * se
        passes = lcb > 0.0
        if passes:
            q_net.append(q)
        net_rows.append({
            "q": q, "equal_weight_mean_delta_campaign": mean, "SE": se,
            "simultaneous_LCB": lcb, "simultaneous_UCB": ucb,
            "alpha_per_q": ALPHA_NET, "deterministic_fallback": deterministic_fallback,
            "pass_positive_net_value": passes,
            "evidentiary_verdict": (
                "SUPPORT" if evidentiary and passes else
                ("FAIL" if evidentiary else "NOT_EVALUATED_NON_EVIDENTIARY")
            ),
        })
    _write(summaries / "03_net_value_by_q.csv", net_rows)

    q_adopt = sorted(set(q_oc) & set(q_net))
    qset_rows = []
    for q in EXACT.Q_GRID:
        qset_rows.append({
            "q": q, "in_Q_OC": q in q_oc, "in_Q_net": q in q_net,
            "in_Q_adopt": q in q_adopt,
            "Q_OC_status": "NONEMPTY" if q_oc else "NO_OC_FEASIBLE_PILOT_SIZE_IN_REGISTERED_Q",
            "Q_net_status": "NONEMPTY" if q_net else "NO_POSITIVE_NET_VALUE_PILOT_SIZE_IN_REGISTERED_Q",
            "Q_adopt_status": (
                "NONEMPTY" if q_adopt else
                ("DIAGNOSTICALLY_FEASIBLE_BUT_NOT_ECONOMICALLY_ADOPTABLE"
                 if q_oc else "NO_OC_FEASIBLE_PILOT_SIZE_IN_REGISTERED_Q")
            ),
        })
    _write(summaries / "04_q_feasibility_sets.csv", qset_rows)

    lifecycle_rows = []
    hstar_rows = []
    for row in net_rows:
        q = int(row["q"])
        mean = _f(row["equal_weight_mean_delta_campaign"])
        for H in H_SCENARIOS:
            lifecycle_rows.append({
                "q": q, "H": H, "delta_campaign_operational": mean,
                "shared_cost_per_deployment": SHARED_COST / H,
                "delta_lifecycle": mean - SHARED_COST / H,
                "role": "SCENARIO_ANALYSIS_H_NOT_SINGLE_TRUTH",
            })
        if mean > 0:
            hstar_rows.append({
                "q": q, "delta_campaign_operational": mean,
                "H_star": SHARED_COST / mean, "status": "FINITE"
            })
        else:
            hstar_rows.append({
                "q": q, "delta_campaign_operational": mean,
                "H_star": "", "status": "NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT"
            })
    _write(summaries / "05_lifecycle_H_scenarios.csv", lifecycle_rows)
    _write(summaries / "06_Hstar_by_q.csv", hstar_rows)

    seq_delta = [_f(r["delta_campaign_realized"]) for r in stops]
    active = [r for r in stops if r["decision"] == "ACTIVE"]
    seq_rows = [{
        "n_campaigns": len(stops),
        "active_campaigns": len(active),
        "active_rate": len(active) / len(stops) if stops else 0.0,
        "mean_stopped_q": _mean([int(r["stopped_q"]) for r in stops]),
        "mean_delta_campaign": _mean(seq_delta),
        "harm_events_active": sum(
            _f(r["delta_campaign_realized"]) < -1e-12 for r in active
        ),
        "safety_status": (
            "PASS_NO_ACTIVE_HARM" if not any(_f(r["delta_campaign_realized"]) < -1e-12 for r in active)
            else "FAIL_ACTIVE_HARM"
        ),
    }]
    _write(summaries / "07_sequential_policy_summary.csv", seq_rows)

    # P5 descriptive recovery by q on true actionable campaigns.
    recovery_rows = []
    value_key = {(r["campaign_id"], int(r["q"])): r for r in values}
    for q in EXACT.Q_GRID:
        action_truth = [
            r for r in decisions
            if int(r["q"]) == q and r["truth_stratum_q"] == "LATENT_POSITIVE_ACTIONABLE"
        ]
        ratios = []
        for d in action_truth:
            v = value_key[(d["campaign_id"], q)]
            den = _f(v["delta_oracle_realized"])
            num = _f(v["delta_selected_realized"])
            if den > 0.005:
                ratios.append(num / den)
        recovery_rows.append({
            "q": q, "n_actionable": len(action_truth), "n_defined_headroom": len(ratios),
            "mean_recovery_ratio": _mean(ratios) if ratios else "",
            "headroom_gate": 0.005, "role": "SECONDARY_MECHANISTIC",
        })
    _write(summaries / "08_information_recovery.csv", recovery_rows)

    primary_rows = [
        {
            "objective": "P1_exact_finite_sample_validity",
            "result": "EXHAUSTIVE_CERTIFICATE_PASS",
            "verdict": "SUPPORT" if evidentiary else "NOT_EVALUATED_NON_EVIDENTIARY",
        },
        {
            "objective": "P2_Q_OC",
            "result": ",".join(map(str, q_oc)) if q_oc else "EMPTY",
            "verdict": (
                "SUPPORT" if evidentiary and q_oc else
                ("FAIL" if evidentiary else "NOT_EVALUATED_NON_EVIDENTIARY")
            ),
        },
        {
            "objective": "P3_Q_adopt",
            "result": ",".join(map(str, q_adopt)) if q_adopt else "EMPTY",
            "verdict": (
                "SUPPORT" if evidentiary and q_adopt else
                ("FAIL" if evidentiary else "NOT_EVALUATED_NON_EVIDENTIARY")
            ),
        },
        {
            "objective": "P4_sequential_safety",
            "result": seq_rows[0]["safety_status"],
            "verdict": (
                "SUPPORT" if evidentiary and seq_rows[0]["safety_status"] == "PASS_NO_ACTIVE_HARM"
                else ("FAIL" if evidentiary else "NOT_EVALUATED_NON_EVIDENTIARY")
            ),
        },
        {
            "objective": "P5_information_recovery",
            "result": "SEE_08_information_recovery",
            "verdict": "SECONDARY_NOT_IN_PRIMARY_PASS_GATE",
        },
    ]
    _write(summaries / "09_primary_objectives.csv", primary_rows)

    fixture_rows = []
    for row in fixture_expectation:
        fixture_rows.append({
            **row,
            "registered_q": int(row["q"]) in EXACT.Q_GRID,
            "finite": all(
                math.isfinite(_f(row[k])) for k in ("G_M_D_expected", "G_A_D_expected")
            ),
        })
    _write(summaries / "10_fixture_truth_curve.csv", fixture_rows)

    result = {
        "schema": "OPAL_S2_D4_REDUCTION_MANIFEST_V1",
        "status": "PASS",
        "reduced_utc": utc_now(),
        "run_role": runtime["run_role"],
        "evidentiary": evidentiary,
        "n_campaigns": manifest["n_campaigns"],
        "Q_OC": q_oc,
        "Q_net": q_net,
        "Q_adopt": q_adopt,
        "sequential_safety": seq_rows[0]["safety_status"],
    }
    (reports / "reduction_manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    result = run(args.config.resolve(), args.output.resolve())
    print(json.dumps({"status": "REDUCED_S2_D4", **result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
