"""Deterministic, network-incapable Remote Lab offline implementation.

The synthetic fixture exercises the complete prospective data flow.  It is
implementation evidence only: no row produced here is a physical observation
and no result is eligible for a scientific claim.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from opal.remote_lab_offline import common as C
from opal.remote_lab_offline.api_contract import (
    build_candidate_protocol,
    package_contract_audit,
)
from opal.remote_lab_offline.power import build_power_scenarios


PROTECTED_PATHS = {
    "d6_independent_validation":
        C.ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1",
    "d6_validation_seal":
        C.ROOT / "governance" /
        "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_SEAL_V1.json",
    "study4p_outputs":
        C.ROOT / "outputs" / "opal_study4p_public_physical_constructibility_v1",
    "study4p_seal":
        C.ROOT / "governance" / "OPAL_STUDY4P_RESULTS_SEAL_V1.json",
    "hte_public_audit":
        C.ROOT / "reports" / "opal_hte_public_source_compatibility_v1",
    "hte_public_seal":
        C.ROOT / "governance" /
        "OPAL_HTE_PUBLIC_ARCHIVE_DISPOSITION_SEAL_V1.json",
    "manuscript_v6": C.ROOT.parent / "manuscript_v6",
}


def protected_snapshot() -> dict:
    return {
        name: {
            "path": str(path),
            "exists": path.exists(),
            **C.tree_hash(path),
        }
        for name, path in PROTECTED_PATHS.items()
    }


def freeze_protected_baseline() -> dict:
    if C.BASELINE.exists():
        return C.read_json(C.BASELINE)
    payload = {
        "schema": "OPAL_REMOTE_LAB_OFFLINE_PROTECTED_BASELINE_V1",
        "status": "FROZEN_BEFORE_REMOTE_LAB_OFFLINE_SMOKE",
        "protected": protected_snapshot(),
    }
    C.write_json(C.BASELINE, payload)
    return payload


def protected_history_check() -> dict:
    if not C.BASELINE.exists():
        return {"status": "BASELINE_MISSING", "unchanged": False, "drift": []}
    expected = C.read_json(C.BASELINE)["protected"]
    current = protected_snapshot()
    drift = [
        name for name in expected
        if expected[name]["exists"] != current[name]["exists"]
        or expected[name]["tree_sha256"] != current[name]["tree_sha256"]
    ]
    return {
        "status": "PROTECTED_HISTORY_UNCHANGED" if not drift else
            "PROTECTED_HISTORY_DRIFT",
        "unchanged": not drift,
        "drift": drift,
        "current": current,
    }


def implementation_tree_hash() -> dict:
    paths = [
        C.ROOT / "src" / "opal" / "remote_lab_offline",
        C.CONFIG,
        C.ROOT / "config" / "opal_remote_lab_capabilities.template.json",
        C.PROTOCOL,
        C.ROOT / "run_opal_remote_lab_offline.sh",
        C.ROOT / "tests" / "test_remote_lab_offline.py",
        C.PACKAGE / "pyproject.toml",
        C.PACKAGE / "LICENSE.txt",
        C.PACKAGE / "causalchamber" / "lab" / "lab.py",
        C.PACKAGE / "causalchamber" / "lab" / "chamber.py",
    ]
    entries = {}
    for path in paths:
        relative = str(path.relative_to(C.ROOT))
        entries[relative] = C.tree_hash(path)
    return {"n_entries": len(entries), "tree_sha256": C.sha256_obj(entries)}


def write_protocol_audit() -> dict:
    report = package_contract_audit()
    C.write_json(C.REPORT_ROOT / "public_client_contract.json", report)
    return report


def write_power_scenarios() -> dict:
    report = build_power_scenarios()
    C.write_json(C.REPORT_ROOT / "pre_access_power_scenarios.json", report)
    rows = (
        report["family_level_risk_scenarios"]
        + report["randomized_value_scenarios"]
        + report["quota_scenarios"]
    )
    C.write_csv(C.REPORT_ROOT / "pre_access_power_scenarios.csv", rows)
    return report


def _feature(row: dict) -> np.ndarray:
    return np.asarray([
        1.0,
        float(row["target_value"]),
        float(row["baseline_response"]),
        float(row["pilot_contrast"]),
        float(row["context_code"]),
    ])


def _ridge_fit(x: np.ndarray, y: np.ndarray, ridge_alpha: float) -> np.ndarray:
    penalty = np.eye(x.shape[1]) * ridge_alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def _synthetic_family(
    rng: np.random.Generator, family_id: str, partition: str, cfg: dict
) -> tuple[dict, dict, dict]:
    probabilities = cfg["smoke_fixture"]["stratum_probabilities"]
    strata = list(probabilities)
    p = np.asarray([probabilities[s] for s in strata], dtype=float)
    stratum = str(rng.choice(strata, p=p / p.sum()))
    context = int(rng.integers(0, 2))
    if stratum == "NULL":
        baseline = rng.normal(0.60, 0.025)
        contrast = rng.normal(0.00, 0.018)
        raw = {"K0": 0.60, "K1": 0.60, "K2": 0.55}
    elif stratum == "POSITIVE":
        baseline = rng.normal(0.35, 0.025)
        contrast = rng.normal(0.34, 0.025)
        raw = {"K0": 0.35, "K1": 0.50, "K2": 0.95}
    else:
        baseline = rng.normal(0.50, 0.025)
        contrast = rng.normal(0.12, 0.025)
        raw = {"K0": 0.50, "K1": 0.62, "K2": 0.80}
    target = float(np.clip(0.58 + rng.normal(0, 0.04), 0.35, 0.80))
    observables = {
        "family_id": family_id,
        "partition": partition,
        "target_value": target,
        "baseline_response": float(baseline),
        "pilot_contrast": float(contrast),
        "context_code": context,
        "decision_information_set": "S_DEP_ONLY",
        "physical_measurement": False,
        "synthetic_fixture": True,
        "run_role": C.OFFLINE_ROLE,
    }
    costs = C.action_costs(cfg)
    potential = {}
    for index, action in enumerate(C.action_order(cfg)):
        shared_noise = rng.normal(0, 0.012)
        response = float(raw[action] + 0.012 * context + shared_noise)
        potential[action] = {
            "response": response,
            "net_value": response - costs[action]
            - float(cfg["deployment_information_contract"][
                "information_cost_normalized"
            ]),
        }
    fixed_truth = potential["K0"]["net_value"]
    oracle_action = max(potential, key=lambda a: potential[a]["net_value"])
    headroom = potential[oracle_action]["net_value"] - fixed_truth
    g0 = float(cfg["smoke_fixture"]["g0"])
    g1 = float(cfg["smoke_fixture"]["g1"])
    truth_class = "NULL" if headroom <= g0 else (
        "POSITIVE" if headroom >= g1 else "AMBIGUOUS"
    )
    truth = {
        "family_id": family_id,
        "partition": partition,
        "generator_stratum": stratum,
        "truth_stratum": truth_class,
        "oracle_action": oracle_action,
        "oracle_headroom": float(headroom),
        **{
            f"{action.lower()}_response": potential[action]["response"]
            for action in potential
        },
        **{
            f"{action.lower()}_net_value": potential[action]["net_value"]
            for action in potential
        },
        "evaluation_only": True,
        "physical_measurement": False,
        "synthetic_fixture": True,
        "run_role": C.OFFLINE_ROLE,
    }
    registry = {
        "family_id": family_id,
        "partition": partition,
        "randomization_unit": "synthetic_campaign_family",
        "independently_reset": True,
        "physical_measurement": False,
        "synthetic_fixture": True,
        "run_role": C.OFFLINE_ROLE,
    }
    return registry, observables, truth


def _predict(models: dict[str, np.ndarray], observable: dict) -> dict[str, float]:
    x = _feature(observable)
    return {action: float(x @ beta) for action, beta in models.items()}


def _recommend(
    models: dict[str, np.ndarray],
    observable: dict,
    fixed_action: str,
    tau: float,
    support: dict[str, tuple[float, float]],
) -> dict:
    x = _feature(observable)
    raw = x[1:]
    ood = any(
        raw[i] < support[str(i)][0] or raw[i] > support[str(i)][1]
        for i in range(len(raw))
    )
    predictions = _predict(models, observable)
    best = max(predictions, key=predictions.get)
    gain = predictions[best] - predictions[fixed_action]
    fallback = (
        ood or not math.isfinite(gain) or best == fixed_action or gain <= tau
    )
    action = fixed_action if fallback else best
    return {
        "recommended_action": action,
        "unconstrained_action": best,
        "predicted_gain": float(gain),
        "fallback": bool(fallback),
        "fallback_reason": (
            "OOD" if ood else
            "NONFINITE" if not math.isfinite(gain) else
            "FIXED_BEST" if best == fixed_action else
            "BELOW_THRESHOLD" if gain <= tau else
            "ACTIVE"
        ),
        "predictions": predictions,
    }


def run_synthetic_smoke(output: Path = C.SMOKE_ROOT) -> dict:
    cfg = C.load_config()
    freeze_protected_baseline()
    client_audit = write_protocol_audit()
    power_report = write_power_scenarios()
    if client_audit["status"] != "REMOTE_LAB_PUBLIC_CLIENT_CONTRACT_PASS":
        raise C.RemoteLabContractError("official public client contract audit failed")
    rng = np.random.default_rng(int(cfg["smoke_fixture"]["seed"]))
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "raw"
    summary_dir = output / "summary"
    reports = output / "reports"
    for directory in (raw, summary_dir, reports):
        directory.mkdir(parents=True, exist_ok=True)

    counts = {
        "DEVELOPMENT": int(cfg["smoke_fixture"]["n_development_families"]),
        "CALIBRATION": int(cfg["smoke_fixture"]["n_calibration_families"]),
        "LOCKED_VALIDATION":
            int(cfg["smoke_fixture"]["n_locked_validation_families"]),
    }
    registry_rows, observable_rows, truth_rows = [], [], []
    family_number = 0
    for partition in ("DEVELOPMENT", "CALIBRATION", "LOCKED_VALIDATION"):
        for _ in range(counts[partition]):
            family_id = f"RLV1_{family_number:05d}"
            family_number += 1
            registry, observable, truth = _synthetic_family(
                rng, family_id, partition, cfg
            )
            registry_rows.append(registry)
            observable_rows.append(observable)
            truth_rows.append(truth)
    observables = {row["family_id"]: row for row in observable_rows}
    truth = {row["family_id"]: row for row in truth_rows}
    actions = C.action_order(cfg)
    costs = C.action_costs(cfg)

    # Development/calibration outcomes are assigned before they are read.
    forced_rows, assignment_rows, measurement_rows = [], [], []
    assignment_sequence = 10
    for row in registry_rows:
        if row["partition"] not in {"DEVELOPMENT", "CALIBRATION"}:
            continue
        action = str(rng.choice(actions))
        family_id = row["family_id"]
        forced_rows.append({
            "family_id": family_id,
            "partition": row["partition"],
            "assigned_action": action,
            "propensity": 1.0 / len(actions),
            "assignment_method": "UNIFORM_FORCED_EXPLORATION_OVER_K",
            "assignment_sequence": assignment_sequence,
            "physical_measurement": False,
            "synthetic_fixture": True,
            "run_role": C.OFFLINE_ROLE,
        })
        assignment_rows.append({
            "family_id": family_id,
            "partition": row["partition"],
            "policy_arm": "FORCED_EXPLORATION",
            "assigned_action": action,
            "propensity": 1.0 / len(actions),
            "assignment_sequence": assignment_sequence,
            "measurement_sequence": assignment_sequence + 1,
            "assignment_precedes_measurement": True,
            "physical_measurement": False,
            "synthetic_fixture": True,
            "run_role": C.OFFLINE_ROLE,
        })
        measurement_rows.append({
            "family_id": family_id,
            "partition": row["partition"],
            "measurement_role": "EXECUTED_ASSIGNED_ACTION",
            "action": action,
            "response": truth[family_id][f"{action.lower()}_response"],
            "net_value": truth[family_id][f"{action.lower()}_net_value"],
            "measurement_sequence": assignment_sequence + 1,
            "physical_measurement": False,
            "synthetic_fixture": True,
            "run_role": C.OFFLINE_ROLE,
        })
        assignment_sequence += 3

    # Fixed action and value models are learned from DEVELOPMENT assigned outcomes.
    dev_forced = [row for row in forced_rows if row["partition"] == "DEVELOPMENT"]
    action_means = {}
    models = {}
    ridge_alpha = float(cfg["policy"]["ridge_alpha"])
    for action in actions:
        selected = [row for row in dev_forced if row["assigned_action"] == action]
        x = np.vstack([_feature(observables[row["family_id"]]) for row in selected])
        y = np.asarray([
            truth[row["family_id"]][f"{action.lower()}_net_value"]
            for row in selected
        ])
        action_means[action] = float(y.mean())
        models[action] = _ridge_fit(x, y, ridge_alpha)
    fixed_action = max(action_means, key=action_means.get)
    development_observables = [
        observables[row["family_id"]] for row in registry_rows
        if row["partition"] == "DEVELOPMENT"
    ]
    development_matrix = np.vstack([_feature(row)[1:] for row in development_observables])
    support = {
        str(i): (
            float(np.min(development_matrix[:, i])),
            float(np.max(development_matrix[:, i])),
        )
        for i in range(development_matrix.shape[1])
    }

    # One score estimator; calibration varies only its frozen threshold.
    threshold_rows = []
    calibration_ids = [
        row["family_id"] for row in registry_rows
        if row["partition"] == "CALIBRATION"
    ]
    eligible = []
    for tau in cfg["policy"]["tau_grid"]:
        decisions = {
            family_id: _recommend(
                models, observables[family_id], fixed_action, float(tau), support
            )
            for family_id in calibration_ids
        }
        null_ids = [
            family_id for family_id in calibration_ids
            if truth[family_id]["truth_stratum"] == "NULL"
        ]
        positive_ids = [
            family_id for family_id in calibration_ids
            if truth[family_id]["truth_stratum"] == "POSITIVE"
        ]
        k_null = sum(
            decisions[family_id]["recommended_action"] != fixed_action
            for family_id in null_ids
        )
        null_ucb = C.cp_upper(
            k_null, len(null_ids), float(cfg["policy"]["risk_alpha"])
        )
        deltas = [
            truth[family_id][
                f"{decisions[family_id]['recommended_action'].lower()}_net_value"
            ] - truth[family_id][f"{fixed_action.lower()}_net_value"]
            for family_id in positive_ids
        ]
        row = {
            "tau": float(tau),
            "score_estimator_hash": C.sha256_obj({
                action: models[action].tolist() for action in actions
            }),
            "n_null": len(null_ids),
            "null_false_activations": k_null,
            "null_false_activation_ucb": null_ucb,
            "risk_target": float(cfg["policy"]["null_false_activation_target"]),
            "risk_eligible": null_ucb <=
                float(cfg["policy"]["null_false_activation_target"]),
            "n_positive": len(positive_ids),
            "positive_active_rate": float(np.mean([
                decisions[family_id]["recommended_action"] != fixed_action
                for family_id in positive_ids
            ])) if positive_ids else float("nan"),
            "positive_mean_realized_delta": float(np.mean(deltas))
                if deltas else float("nan"),
            "run_role": C.OFFLINE_ROLE,
        }
        threshold_rows.append(row)
        if row["risk_eligible"]:
            eligible.append(row)
    if eligible:
        selected_row = max(
            eligible,
            key=lambda row: (
                row["positive_mean_realized_delta"],
                row["positive_active_rate"],
                row["tau"],
            ),
        )
        selected_tau = float(selected_row["tau"])
        tau_status = "SELECTED_RISK_ELIGIBLE"
    else:
        selected_tau = float("inf")
        tau_status = "NO_RISK_ELIGIBLE_THRESHOLD_FALLBACK_ONLY"
    for row in threshold_rows:
        row["selected"] = math.isclose(row["tau"], selected_tau) \
            if math.isfinite(selected_tau) else False

    # Locked policy arm assignment is generated before any locked response lookup.
    validation_ids = [
        row["family_id"] for row in registry_rows
        if row["partition"] == "LOCKED_VALIDATION"
    ]
    propensity_rows, executed_rows, decision_rows = [], [], []
    selected_tau_for_decision = selected_tau
    for index, family_id in enumerate(validation_ids):
        decision = _recommend(
            models, observables[family_id], fixed_action,
            selected_tau_for_decision, support,
        )
        arm = "ARM_OPAL" if int(rng.integers(0, 2)) == 1 else "ARM_FIXED"
        assigned_action = (
            decision["recommended_action"] if arm == "ARM_OPAL" else fixed_action
        )
        sequence = 100000 + 3 * index
        assignment_rows.append({
            "family_id": family_id,
            "partition": "LOCKED_VALIDATION",
            "policy_arm": arm,
            "assigned_action": assigned_action,
            "propensity": 0.5,
            "assignment_sequence": sequence,
            "measurement_sequence": sequence + 1,
            "assignment_precedes_measurement": True,
            "physical_measurement": False,
            "synthetic_fixture": True,
            "run_role": C.OFFLINE_ROLE,
        })
        propensity_rows.append({
            "family_id": family_id,
            "partition": "LOCKED_VALIDATION",
            "policy_arm": arm,
            "propensity": 0.5,
            "randomization_unit": "synthetic_campaign_family",
            "assignment_hash": C.sha256_obj([family_id, arm, sequence]),
            "run_role": C.OFFLINE_ROLE,
        })
        measurement_rows.append({
            "family_id": family_id,
            "partition": "LOCKED_VALIDATION",
            "measurement_role": "EXECUTED_RANDOMIZED_ARM_ACTION",
            "action": assigned_action,
            "response": truth[family_id][f"{assigned_action.lower()}_response"],
            "net_value": truth[family_id][f"{assigned_action.lower()}_net_value"],
            "measurement_sequence": sequence + 1,
            "physical_measurement": False,
            "synthetic_fixture": True,
            "run_role": C.OFFLINE_ROLE,
        })
        decision_rows.append({
            "family_id": family_id,
            "partition": "LOCKED_VALIDATION",
            "fixed_action": fixed_action,
            "recommended_action": decision["recommended_action"],
            "unconstrained_action": decision["unconstrained_action"],
            "predicted_gain": decision["predicted_gain"],
            "tau": selected_tau if math.isfinite(selected_tau) else "INF",
            "fallback": decision["fallback"],
            "fallback_reason": decision["fallback_reason"],
            "decision_input_hash": C.sha256_obj({
                key: observables[family_id][key]
                for key in cfg["deployment_information_contract"][
                    "decision_observables"
                ]
            }),
            "physical_measurement": False,
            "synthetic_fixture": True,
            "run_role": C.OFFLINE_ROLE,
        })
        value = truth[family_id][f"{assigned_action.lower()}_net_value"]
        executed_rows.append({
            "family_id": family_id,
            "policy_arm": arm,
            "assigned_action": assigned_action,
            "executed_net_value": value,
            "propensity": 0.5,
            "ipw_opal_component": 2.0 * value if arm == "ARM_OPAL" else 0.0,
            "ipw_fixed_component": 2.0 * value if arm == "ARM_FIXED" else 0.0,
            "physical_measurement": False,
            "synthetic_fixture": True,
            "run_role": C.OFFLINE_ROLE,
        })

    # Candidate protocols are serialised, but the builder cannot submit them.
    protocol_rows, cost_rows = [], []
    all_assigned = {row["family_id"]: row["assigned_action"] for row in assignment_rows}
    for row in registry_rows:
        family_id = row["family_id"]
        action = all_assigned[family_id]
        for characterization in (False, True):
            record = build_candidate_protocol(
                cfg, family_id, action, characterization=characterization
            )
            protocol_rows.append({
                "family_id": family_id,
                "partition": row["partition"],
                "protocol_role": record["protocol_role"],
                "capacity_action": record["capacity_action"],
                "n_physical_settings": record["n_physical_settings"],
                "instructions_json": json.dumps(record["instructions"]),
                "instruction_sha256": record["instruction_sha256"],
                "submission_supported": False,
                "live_api_called": False,
                "physical_measurement": False,
                "synthetic_fixture": True,
                "run_role": C.OFFLINE_ROLE,
            })
        cost_rows.append({
            "family_id": family_id,
            "partition": row["partition"],
            "executed_action": action,
            "executed_action_cost": costs[action],
            "information_cost":
                cfg["deployment_information_contract"]["information_cost_normalized"],
            "characterization_action": "K2",
            "characterization_cost": costs["K2"],
            "characterization_evaluation_only": True,
            "physical_cost_incurred": False,
            "synthetic_fixture": True,
            "run_role": C.OFFLINE_ROLE,
        })

    # Separate full-action characterization is never a decision input.
    characterization_rows = []
    for row in truth_rows:
        for action in actions:
            characterization_rows.append({
                "family_id": row["family_id"],
                "partition": row["partition"],
                "action": action,
                "response": row[f"{action.lower()}_response"],
                "net_value": row[f"{action.lower()}_net_value"],
                "evaluation_only": True,
                "available_to_policy": False,
                "physical_measurement": False,
                "synthetic_fixture": True,
                "run_role": C.OFFLINE_ROLE,
            })

    null_validation_ids = [
        family_id for family_id in validation_ids
        if truth[family_id]["truth_stratum"] == "NULL"
    ]
    positive_validation_ids = [
        family_id for family_id in validation_ids
        if truth[family_id]["truth_stratum"] == "POSITIVE"
    ]
    decisions_by_id = {row["family_id"]: row for row in decision_rows}
    null_active = sum(
        decisions_by_id[family_id]["recommended_action"] != fixed_action
        for family_id in null_validation_ids
    )
    null_ucb = C.cp_upper(
        null_active, len(null_validation_ids),
        float(cfg["policy"]["risk_alpha"]),
    )
    positive_active = sum(
        decisions_by_id[family_id]["recommended_action"] != fixed_action
        for family_id in positive_validation_ids
    )
    ipw_delta = float(np.mean([
        row["ipw_opal_component"] - row["ipw_fixed_component"]
        for row in executed_rows
    ]))
    summary = {
        "schema": "OPAL_REMOTE_LAB_SYNTHETIC_SMOKE_SUMMARY_V1",
        "status": "NON_EVIDENTIARY_SYNTHETIC_SMOKE_COMPLETE",
        "formal_physical_evaluation_permitted": False,
        "scientific_evidence_eligible": False,
        "live_api_called": False,
        "physical_measurements_observed": 0,
        "run_role": C.OFFLINE_ROLE,
        "n_families": len(registry_rows),
        "partition_counts": counts,
        "fixed_action": fixed_action,
        "selected_tau": selected_tau if math.isfinite(selected_tau) else "INF",
        "tau_status": tau_status,
        "validation_n_null": len(null_validation_ids),
        "validation_null_false_activations": null_active,
        "validation_null_false_activation_ucb": null_ucb,
        "validation_n_positive": len(positive_validation_ids),
        "validation_positive_active": positive_active,
        "validation_positive_active_rate": (
            positive_active / len(positive_validation_ids)
            if positive_validation_ids else float("nan")
        ),
        "randomized_executed_value_ipw_delta_opal_minus_fixed": ipw_delta,
        "interpretation": (
            "Implementation fixture only; it is not evidence about a physical "
            "system or expected Remote Lab performance."
        ),
    }

    files = {
        "family_registry.csv": registry_rows,
        "decision_observable_ledger.csv": observable_rows,
        "forced_exploration_ledger.csv": forced_rows,
        "action_assignment_ledger.csv": assignment_rows,
        "policy_decision_ledger.csv": decision_rows,
        "instruction_protocol_ledger.csv": protocol_rows,
        "propensity_ledger.csv": propensity_rows,
        "synthetic_measurement_ledger.csv": measurement_rows,
        "truth_characterization_ledger.csv": characterization_rows,
        "synthetic_truth_ledger.csv": truth_rows,
        "cost_ledger.csv": cost_rows,
        "threshold_calibration_ledger.csv": threshold_rows,
        "executed_value_ledger.csv": executed_rows,
    }
    for name, rows in files.items():
        C.write_csv(raw / name, rows)
    C.write_json(summary_dir / "remote_lab_smoke_summary.json", summary)
    C.write_csv(summary_dir / "remote_lab_smoke_summary.csv", [summary])
    seed_rows = [{
        "seed_role": "SYNTHETIC_SMOKE_ONLY",
        "seed_commitment_sha256": C.sha256_obj([
            "remote-lab-offline-smoke", cfg["smoke_fixture"]["seed"]
        ]),
        "raw_seed_stored": False,
        "formal_evidence_eligible": False,
        "run_role": C.OFFLINE_ROLE,
    }]
    C.write_csv(raw / "seed_commitment_ledger.csv", seed_rows)
    manifest = {
        "schema": "OPAL_REMOTE_LAB_SYNTHETIC_SMOKE_MANIFEST_V1",
        "run_role": C.OFFLINE_ROLE,
        "formal_physical_evaluation_permitted": False,
        "scientific_evidence_eligible": False,
        "live_api_called": False,
        "network_accessed": False,
        "physical_measurements_observed": 0,
        "config_sha256": C.sha256_file(C.CONFIG),
        "protocol_sha256": C.sha256_file(C.PROTOCOL),
        "official_client_contract_status": client_audit["status"],
        "power_scenario_status": power_report["status"],
        "file_hashes": {
            str(path.relative_to(output)): C.sha256_file(path)
            # Validator and manifest are generated after this seal.  Bind only
            # the immutable scientific/data-flow payload, never a previous
            # validation report left by a deterministic rerun.
            for directory in (raw, summary_dir)
            for path in sorted(directory.rglob("*")) if path.is_file()
        },
    }
    C.write_json(reports / "manifest.json", manifest)
    return summary
