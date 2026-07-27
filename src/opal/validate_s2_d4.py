"""Fail-closed independent validator for OPAL-S2/D4."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from scipy import stats

from . import d3_cost as COST
from . import d3_crn as CRN
from . import s2_d4_exact as EXACT
from .governance import load_config, stable_hash, stable_seed, utc_now


ROOT = Path(__file__).resolve().parents[2]
DESIGN_MANIFEST = ROOT / "governance/OPAL_S2_D4_DESIGN_FREEZE_MANIFEST_V1.json"
IMPLEMENTATION_MANIFEST = ROOT / "governance/OPAL_S2_D4_IMPLEMENTATION_FREEZE_MANIFEST_V1.json"
FIXTURE_PATH = ROOT / "governance/OPAL_S2_D4_FIXTURE_REGISTRY_V1.json"
TOL = 1e-9


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _f(x):
    return float(x)


def _b(x):
    return str(x).lower() == "true"


def _close(a, b, tol=TOL):
    return abs(float(a) - float(b)) <= tol


def _hash_manifest_ok(path: Path):
    if not path.is_file():
        return False, [f"MISSING:{path.name}"]
    data = json.loads(path.read_text())
    failures = []
    for row in data["frozen_files"]:
        p = ROOT / row["path"]
        if not p.is_file():
            failures.append(f"MISSING:{row['path']}")
        elif _sha(p) != row["sha256"]:
            failures.append(f"HASH_DRIFT:{row['path']}")
    return not failures, failures


def _survey(master: int, campaign_id: str, bank_id: str, kstar: int, p: float):
    u = stable_seed(master, "s2_d4_survey", campaign_id, bank_id) % 1_000_000_000 / 1_000_000_000
    probs = [(1.0 - p) / 3.0] * 3
    probs[kstar] += p
    cumulative = 0.0
    for s, prob in enumerate(probs):
        cumulative += prob
        if u < cumulative:
            return s, u
    return 2, u


def _clean_csvs(directories):
    bad = []
    for directory in directories:
        for path in Path(directory).glob("*.csv"):
            text = path.read_text()
            upper = text.upper()
            if "AUTHOR_PENDING" in upper or "AUTHOR_PENDING_DECISION" in upper:
                bad.append(f"PLACEHOLDER:{path.name}")
            for token in ("NAN", "+INF", "-INF", "INFINITY"):
                if token in upper:
                    bad.append(f"NONFINITE:{path.name}:{token}")
    return bad


def validated_tree_digest(output: Path) -> str:
    rows = []
    for directory in ("raw", "summaries"):
        for path in sorted((output / directory).rglob("*")):
            if path.is_file():
                rows.append((str(path.relative_to(output)), _sha(path)))
    return stable_hash(rows)


def run(config_path: Path, output: Path) -> dict:
    cfg = load_config(config_path)
    runtime = cfg["runtime"]
    raw = output / "raw"
    summaries = output / "summaries"
    reports = output / "reports"
    generation = json.loads((reports / "generation_manifest.json").read_text())
    reduction = json.loads((reports / "reduction_manifest.json").read_text())
    fixtures = json.loads(FIXTURE_PATH.read_text())
    prior_support = tuple(tuple(x) for x in fixtures["policy"]["prior_support_M"])
    checks = {}
    details = {}

    ok, failures = _hash_manifest_ok(DESIGN_MANIFEST)
    checks["01_design_freeze_hashes"] = ok
    details["01_design_freeze_hashes"] = failures
    ok, failures = _hash_manifest_ok(IMPLEMENTATION_MANIFEST)
    checks["02_implementation_freeze_hashes"] = ok
    details["02_implementation_freeze_hashes"] = failures
    checks["03_fixture_hash_matches_manifest"] = (
        generation["fixture_registry_sha256"] == _sha(FIXTURE_PATH)
    )
    checks["04_config_hashes"] = (
        generation["config_file_sha256"] == _sha(config_path)
        and generation["resolved_config_sha256"] == stable_hash(cfg)
    )
    checks["05_role_and_evidence_flags"] = (
        generation["run_role"] == runtime["run_role"]
        and generation["smoke"] == bool(runtime["smoke"])
        and generation["scientific_claims_evaluated"] == bool(runtime["scientific_claims_evaluated"])
        and (
            runtime["run_role"] == "INTERNAL_VALIDATION_EVIDENTIARY_NOT_CONFIRMATORY"
            or generation["scientific_claims_evaluated"] is False
        )
    )
    cert = json.loads((ROOT / "design/opal_s2_d4_exact_coverage_certificate_v1.json").read_text())
    power = json.loads((ROOT / "design/opal_s2_d4_power_compute_report_v1.json").read_text())
    checks["06_design_certificates_pass"] = cert["all_rows_pass"] and power["all_checks_pass"]

    campaigns = _read(raw / "campaign_registry.csv")
    banks = _read(raw / "bank_registry.csv")
    pilot = _read(raw / "pilot_observation_ledger.csv")
    decisions = _read(raw / "exact_decision_ledger.csv")
    values = _read(raw / "campaign_value_ledger.csv")
    stops = _read(raw / "sequential_stop_ledger.csv")
    expected_n = sum(int(v) for v in runtime["campaigns_by_fixture"].values())
    checks["07_raw_row_counts"] = (
        len(campaigns) == expected_n
        and len(banks) == expected_n * EXACT.N
        and len(pilot) == expected_n * EXACT.N
        and len(decisions) == expected_n * len(EXACT.Q_GRID)
        and len(values) == expected_n * len(EXACT.Q_GRID)
        and len(stops) == expected_n
        and generation["n_campaigns"] == expected_n
    )

    campaign_by_id = {r["campaign_id"]: r for r in campaigns}
    banks_by_campaign = defaultdict(list)
    bank_by_id = {}
    for row in banks:
        banks_by_campaign[row["campaign_id"]].append(row)
        bank_by_id[row["bank_id"]] = row
    fixture_by_id = {f["fixture_id"]: f for f in fixtures["fixtures"]}
    bad_campaign = 0
    bad_pilot = 0
    bad_survey = 0
    master = int(runtime["master_seed"])
    for campaign_id, camp in campaign_by_id.items():
        rows = banks_by_campaign[campaign_id]
        fixture = fixture_by_id[camp["fixture_id"]]
        got_M = tuple(sum(int(r["kstar"]) == j for r in rows) for j in EXACT.LEVELS)
        ranks = sorted(int(r["pilot_rank"]) for r in rows)
        order = [
            r["bank_id"] for r in sorted(rows, key=lambda x: int(x["pilot_rank"]))
        ]
        replay_order = sorted(
            [r["bank_id"] for r in rows],
            key=lambda bank: stable_seed(master, campaign_id, bank, "pilot_order")
        )
        if (
            got_M != tuple(fixture["M"])
            or ranks != list(range(1, EXACT.N + 1))
            or stable_hash(order) != camp["pilot_order_digest"]
        ):
            bad_campaign += 1
        if order != replay_order:
            bad_pilot += 1
        for row in rows:
            survey, u = _survey(
                master, campaign_id, row["bank_id"], int(row["kstar"]), float(row["channel_p"])
            )
            if survey != int(row["survey"]) or not _close(u, row["survey_uniform"], 1e-12):
                bad_survey += 1
    checks["08_campaign_composition_and_ranks"] = bad_campaign == 0
    checks["09_pilot_hash_selection_replay"] = bad_pilot == 0
    checks["10_survey_channel_replay"] = bad_survey == 0

    # Fixture truth is frozen analytically before any run.
    fixture_bad = 0
    for fixture in fixtures["fixtures"]:
        curve = [
            EXACT.expected_fixture_truth(
                tuple(fixture["M"]), float(fixture["channel_p"]), q, prior_support
            )["expected_stratum"]
            for q in EXACT.Q_GRID
        ]
        design = fixture["design_stratum"]
        if design == "LATENT_POSITIVE_TRANSITION":
            if "LATENT_POSITIVE_TRANSITION" not in curve:
                fixture_bad += 1
        elif any(x != design for x in curve):
            fixture_bad += 1
    checks["11_fixture_truth_curve_contract"] = fixture_bad == 0

    decision_by_key = {}
    decision_bad = 0
    coverage_bad = 0
    for row in decisions:
        campaign = campaign_by_id[row["campaign_id"]]
        q = int(row["q"])
        p = float(row["channel_p"])
        M = (int(campaign["M0"]), int(campaign["M1"]), int(campaign["M2"]))
        H = (int(row["H0"]), int(row["H1"]), int(row["H2"]))
        S = (int(row["S0"]), int(row["S1"]), int(row["S2"]))
        replay = EXACT.exact_decision(q, p, S, prior_support)
        truth = EXACT.true_quantities(M, H, replay["selected_action"])
        pair_covered = (M, H) in EXACT.confidence_pairs(q, p, S)
        integer_keys = ("selected_action", "deployed_action", "n_pairs", "n_complements")
        float_keys = (
            "gain_lcb", "gain_ucb", "G_A_lcb", "G_A_ucb", "G_M_lcb", "G_M_ucb",
            "eta_lcb", "eta_ucb", "C_info_total", "delta_lcb", "delta_ucb"
        )
        if (
            any(int(row[k]) != int(replay[k]) for k in integer_keys)
            or any(not _close(row[k], replay[k]) for k in float_keys)
            or _b(row["active"]) != bool(replay["active"])
            or row["state"] != replay["state"]
            or tuple(int(row[f"R{j}"]) for j in EXACT.LEVELS) != truth["R"]
            or not _close(row["G_M_D_true"], truth["G_M_D_true"])
            or not _close(row["G_A_D_true"], truth["G_A_D_true"])
            or row["truth_stratum_q"] != truth["truth_stratum_q"]
            or _b(row["true_pair_covered"]) != pair_covered
        ):
            decision_bad += 1
        if _b(row["true_pair_covered"]) and not pair_covered:
            coverage_bad += 1
        expected_cost = 0.1 + 0.5 * q
        if not _close(row["C_info_total"], expected_cost):
            decision_bad += 1
        decision_by_key[(row["campaign_id"], q)] = row
    checks["12_exact_decision_full_recompute"] = decision_bad == 0
    checks["13_pair_coverage_flag_not_forged"] = coverage_bad == 0
    checks["14_cost_identity"] = all(
        _close(r["C_info_total"], 0.1 + 0.5 * int(r["q"])) for r in decisions
    )

    # Stream every potential-outcome row and independently replay CRN.
    utility_sum = defaultdict(float)
    utility_n = defaultdict(int)
    crn_triplets = defaultdict(set)
    potential_rows = 0
    crn_bad = 0
    for part in sorted((raw / "potential_outcome_ledger").glob("part-*.csv")):
        with part.open(newline="") as handle:
            for row in csv.DictReader(handle):
                potential_rows += 1
                bank = row["bank_id"]
                action = int(row["K"])
                episode = int(row["episode"])
                kstar = int(row["kstar"])
                base = CRN.episode_seed(master, bank)
                u = CRN.uniform(base, episode)
                prob = COST.success_prob(action, kstar)
                success = CRN.success(u, prob)
                op_cost = COST.op_cost(action, EXACT.VC)
                utility = success - op_cost
                if (
                    int(row["crn_base_seed"]) != base
                    or not _close(row["common_uniform"], u, 1e-12)
                    or not _close(row["success_probability"], prob, 1e-12)
                    or int(row["success"]) != success
                    or not _close(row["operational_cost"], op_cost, 1e-12)
                    or not _close(row["utility"], utility, 1e-12)
                ):
                    crn_bad += 1
                utility_sum[(bank, action)] += utility
                utility_n[(bank, action)] += 1
                crn_triplets[(bank, episode)].add(round(_f(row["common_uniform"]), 12))
    expected_potential = expected_n * EXACT.N * int(runtime["episodes_per_bank"]) * 3
    checks["15_potential_outcome_row_count"] = (
        potential_rows == expected_potential == generation["n_potential_outcome_rows"]
    )
    checks["16_crn_full_replay"] = crn_bad == 0
    checks["17_same_uniform_all_K"] = (
        len(crn_triplets) == expected_n * EXACT.N * int(runtime["episodes_per_bank"])
        and all(len(v) == 1 for v in crn_triplets.values())
    )

    means = {key: utility_sum[key] / utility_n[key] for key in utility_sum}
    value_bad = 0
    for row in values:
        campaign_id = row["campaign_id"]
        q = int(row["q"])
        d = decision_by_key[(campaign_id, q)]
        bank_rows = banks_by_campaign[campaign_id]
        deploy = [r for r in bank_rows if int(r["pilot_rank"]) > q]
        selected = int(row["selected_action"])
        deployed = int(row["deployed_action"])
        gross_selected = sum(
            means[(b["bank_id"], selected)] - means[(b["bank_id"], EXACT.K0)] for b in deploy
        ) / len(deploy)
        gross_deployed = sum(
            means[(b["bank_id"], deployed)] - means[(b["bank_id"], EXACT.K0)] for b in deploy
        ) / len(deploy)
        gross_oracle = sum(
            means[(b["bank_id"], COST.oracle_k(int(b["kstar"]), EXACT.VC, EXACT.LEVELS))]
            - means[(b["bank_id"], EXACT.K0)] for b in deploy
        ) / len(deploy)
        cost = 0.1 + 0.5 * q
        delta = ((EXACT.N - q) / EXACT.N) * gross_deployed - cost / EXACT.N
        delta_selected = ((EXACT.N - q) / EXACT.N) * gross_selected - cost / EXACT.N
        delta_oracle = ((EXACT.N - q) / EXACT.N) * gross_oracle - cost / EXACT.N
        if (
            selected != int(d["selected_action"]) or deployed != int(d["deployed_action"])
            or not _close(row["gross_gain_selected_realized"], gross_selected)
            or not _close(row["gross_gain_deployed_realized"], gross_deployed)
            or not _close(row["gross_gain_oracle_realized"], gross_oracle)
            or not _close(row["delta_campaign_realized"], delta)
            or not _close(row["delta_selected_realized"], delta_selected)
            or not _close(row["delta_oracle_realized"], delta_oracle)
            or int(row["deployment_banks"]) != EXACT.N - q
        ):
            value_bad += 1
    checks["18_campaign_value_full_recompute"] = value_bad == 0

    # Reducer summary contracts and q-set reconstruction.
    oc = _read(summaries / "02_diagnostic_operating_characteristics.csv")
    net = _read(summaries / "03_net_value_by_q.csv")
    qsets = _read(summaries / "04_q_feasibility_sets.csv")
    oc_bad = 0
    q_oc = []
    for q in EXACT.Q_GRID:
        qrows = [r for r in decisions if int(r["q"]) == q]
        specs = {
            "H1_actionable_sensitivity": ("LATENT_POSITIVE_ACTIONABLE",
                lambda r: r["state"] == "ACTIONABLE_OPPORTUNITY", 0.90),
            "H2_null_safe_specificity": ("LATENT_NULL",
                lambda r: r["state"] != "ACTIONABLE_OPPORTUNITY", 0.95),
            "H3_nonactionable_safe_abstention": ("LATENT_POSITIVE_NONACTIONABLE",
                lambda r: r["state"] != "ACTIONABLE_OPPORTUNITY", 0.95),
        }
        pass_q = []
        for endpoint, (stratum, fn, target) in specs.items():
            den = [r for r in qrows if r["truth_stratum_q"] == stratum]
            k = sum(fn(r) for r in den)
            lcb = 0.0 if not den or k == 0 else float(stats.beta.ppf(0.015 / 21, k, len(den) - k + 1))
            observed = next(r for r in oc if int(r["q"]) == q and r["endpoint"] == endpoint)
            passed = bool(den) and lcb >= target
            pass_q.append(passed)
            if int(observed["successes"]) != k or int(observed["n"]) != len(den) or not _close(
                observed["simultaneous_one_sided_lcb"], lcb
            ) or _b(observed["pass"]) != passed:
                oc_bad += 1
        if all(pass_q):
            q_oc.append(q)
    checks["19_OC_summary_recompute"] = oc_bad == 0

    q_net = [int(r["q"]) for r in net if _b(r["pass_positive_net_value"])]
    q_adopt = sorted(set(q_oc) & set(q_net))
    checks["20_q_sets_recompute"] = all(
        _b(r["in_Q_OC"]) == (int(r["q"]) in q_oc)
        and _b(r["in_Q_net"]) == (int(r["q"]) in q_net)
        and _b(r["in_Q_adopt"]) == (int(r["q"]) in q_adopt)
        for r in qsets
    )
    lifecycle = _read(summaries / "05_lifecycle_H_scenarios.csv")
    checks["21_lifecycle_identity"] = all(
        _close(r["delta_lifecycle"], _f(r["delta_campaign_operational"]) - 2845.152 / int(r["H"]))
        for r in lifecycle
    )
    hstar = _read(summaries / "06_Hstar_by_q.csv")
    checks["22_Hstar_censoring_identity"] = all(
        (
            _f(r["delta_campaign_operational"]) > 0
            and r["status"] == "FINITE"
            and _close(r["H_star"], 2845.152 / _f(r["delta_campaign_operational"]))
        ) or (
            _f(r["delta_campaign_operational"]) <= 0
            and r["status"] == "NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT"
            and r["H_star"] == ""
        )
        for r in hstar
    )
    primary = _read(summaries / "09_primary_objectives.csv")
    checks["23_non_evidentiary_not_upgraded"] = (
        runtime["run_role"] == "INTERNAL_VALIDATION_EVIDENTIARY_NOT_CONFIRMATORY"
        or all(
            r["verdict"] in ("NOT_EVALUATED_NON_EVIDENTIARY", "SECONDARY_NOT_IN_PRIMARY_PASS_GATE")
            for r in primary
        )
    )
    clean_bad = _clean_csvs([raw, summaries])
    checks["24_no_placeholder_or_nonfinite"] = not clean_bad
    details["24_no_placeholder_or_nonfinite"] = clean_bad
    checks["25_reduction_manifest_consistent"] = (
        reduction["status"] == "PASS"
        and reduction["n_campaigns"] == expected_n
        and reduction["Q_OC"] == q_oc
        and reduction["Q_net"] == q_net
        and reduction["Q_adopt"] == q_adopt
    )
    checks["26_stop_ledger_complete"] = (
        len({r["campaign_id"] for r in stops}) == expected_n
        and all(int(r["stopped_q"]) in EXACT.Q_GRID for r in stops)
    )

    failed = [name for name, passed in checks.items() if not passed]
    result = {
        "schema": "OPAL_S2_D4_VALIDATION_REPORT_V1",
        "status": "PASS" if not failed else "FAIL",
        "validated_utc": utc_now(),
        "run_role": runtime["run_role"],
        "development_permitted": not failed,
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed": failed,
        "checks": checks,
        "details": details,
        "validated_tree_sha256": validated_tree_digest(output),
    }
    (reports / "validation_report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if failed:
        raise SystemExit("S2_D4_VALIDATION_FAILED:" + ",".join(failed))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    result = run(args.config.resolve(), args.output.resolve())
    print(json.dumps({
        "status": result["status"],
        "n_checks": result["n_checks"],
        "n_failed": result["n_failed"],
        "failed": result["failed"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
