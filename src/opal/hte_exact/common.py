"""Shared contracts and numerical routines for the OPAL HTE evidence layer.

The deployment/evaluation separation is the central invariant:

* decision_observables.csv contains only information available before a
  decision;
* policy_assignment.csv is produced without access to locked-evaluation
  outcomes;
* unit_action_outcomes.csv is opened only by the compatibility auditor and the
  exact evaluator after assignments have been sealed.

The HTE archive can identify an offline policy value without logged
propensities only when every registered action was physically measured for
every evaluation unit.  This is exact counterfactual lookup, not online
deployment and not a claim about temporal or interference-free counterfactuals
unless the dataset-specific contract establishes those assumptions.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE_ROLE = "OFFLINE_EXACT_COUNTERFACTUAL_MEASURED_HTE"
NON_EVIDENTIARY_ROLE = "NON_EVIDENTIARY_SYNTHETIC_HTE_SMOKE"

OUTCOME_FILE = "unit_action_outcomes.csv"
OBSERVABLE_FILE = "decision_observables.csv"
SOURCE_MANIFEST = "source_manifest.json"
ASSIGNMENT_FILE = "policy_assignment.csv"

OUTCOME_REQUIRED = {
    "dataset_id", "family_id", "partition", "unit_id", "stratum",
    "action_id", "outcome", "action_cost", "measured", "source_row_sha256",
}
OBSERVABLE_REQUIRED = {
    "dataset_id", "family_id", "partition", "unit_id", "feature_name",
    "feature_value", "available_before_decision", "source_stage",
}
ASSIGNMENT_REQUIRED = {
    "dataset_id", "family_id", "partition", "unit_id", "policy_id",
    "selected_action", "fallback", "decision_input_sha256",
    "produced_before_outcome_join",
}
PARTITIONS = {"DEVELOPMENT", "CALIBRATION", "LOCKED_EVALUATION"}


class HTEContractError(RuntimeError):
    """Raised when the canonical HTE contract is violated."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default))


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{k: row.get(k, "") for k in columns} for row in rows])


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(type(value))


def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise HTEContractError(f"not a Boolean value: {value!r}")


def as_float(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise HTEContractError(f"{name} is not numeric: {value!r}") from exc
    if not math.isfinite(number):
        raise HTEContractError(f"{name} is not finite: {value!r}")
    return number


def unit_key(row: dict) -> tuple[str, str, str]:
    return str(row["dataset_id"]), str(row["family_id"]), str(row["unit_id"])


def unit_action_key(row: dict) -> tuple[str, str, str, str]:
    return (*unit_key(row), str(row["action_id"]))


def load_canonical(canonical_dir: str | Path) -> tuple[list[dict], list[dict], dict]:
    canonical_dir = Path(canonical_dir)
    outcomes = read_csv(canonical_dir / OUTCOME_FILE)
    observables = read_csv(canonical_dir / OBSERVABLE_FILE)
    manifest = read_json(canonical_dir / SOURCE_MANIFEST)
    return outcomes, observables, manifest


def feature_rows_hash(rows: list[dict]) -> str:
    canonical = [
        {
            "dataset_id": r["dataset_id"], "family_id": r["family_id"],
            "partition": r["partition"], "unit_id": r["unit_id"],
            "feature_name": r["feature_name"],
            "feature_value": format(float(r["feature_value"]), ".17g"),
            "available_before_decision": str(as_bool(r["available_before_decision"])).lower(),
            "source_stage": r["source_stage"],
        }
        for r in rows
    ]
    canonical.sort(key=lambda r: tuple(str(r[k]) for k in (
        "dataset_id", "family_id", "unit_id", "feature_name"
    )))
    return sha256_obj(canonical)


def feature_matrix(
    observable_rows: list[dict],
    units: list[tuple[str, str, str]] | None = None,
    required_features: list[str] | None = None,
) -> tuple[list[tuple[str, str, str]], list[str], np.ndarray]:
    """Convert the long pre-decision ledger to a deterministic wide matrix."""
    by_unit: dict[tuple[str, str, str], dict[str, float]] = {}
    for row in observable_rows:
        if not as_bool(row["available_before_decision"]):
            continue
        key = unit_key(row)
        name = str(row["feature_name"])
        value = as_float(row["feature_value"], f"feature_value[{key},{name}]")
        if name in by_unit.setdefault(key, {}):
            raise HTEContractError(f"duplicate feature {name!r} for unit {key}")
        by_unit[key][name] = value
    ordered_units = sorted(by_unit) if units is None else list(units)
    features = (
        sorted({name for values in by_unit.values() for name in values})
        if required_features is None else list(required_features)
    )
    if not ordered_units or not features:
        raise HTEContractError("empty unit or feature set")
    matrix = np.empty((len(ordered_units), len(features)), dtype=float)
    for i, key in enumerate(ordered_units):
        if key not in by_unit:
            raise HTEContractError(f"unit {key} has no pre-decision observables")
        missing = [name for name in features if name not in by_unit[key]]
        if missing:
            raise HTEContractError(f"unit {key} is missing features {missing}")
        matrix[i] = [by_unit[key][name] for name in features]
    if not np.isfinite(matrix).all():
        raise HTEContractError("non-finite feature matrix")
    return ordered_units, features, matrix


def outcome_tables(
    outcome_rows: list[dict], actions: list[str], outcome_orientation: str
) -> tuple[dict[tuple[str, str, str], dict[str, float]], dict[tuple[str, str, str], dict[str, float]]]:
    """Return measured utility and action-cost tables, one row per unit/action."""
    sign = 1.0 if outcome_orientation == "higher_is_better" else -1.0
    values: dict[tuple[str, str, str], dict[str, float]] = {}
    costs: dict[tuple[str, str, str], dict[str, float]] = {}
    for row in outcome_rows:
        key = unit_key(row)
        action = str(row["action_id"])
        if action not in actions:
            continue
        if action in values.setdefault(key, {}):
            raise HTEContractError(f"duplicate unit/action row: {key + (action,)}")
        if not as_bool(row["measured"]):
            raise HTEContractError(f"unmeasured unit/action row: {key + (action,)}")
        values[key][action] = sign * as_float(row["outcome"], "outcome")
        cost = as_float(row["action_cost"], "action_cost")
        if cost < 0:
            raise HTEContractError("action_cost must be non-negative")
        costs.setdefault(key, {})[action] = cost
    expected = set(actions)
    for key in values:
        if set(values[key]) != expected:
            raise HTEContractError(
                f"incomplete action support for {key}: observed={sorted(values[key])}, expected={actions}"
            )
    return values, costs


def select_fixed_action(
    outcome_rows: list[dict], actions: list[str], outcome_orientation: str
) -> tuple[str, dict[str, float]]:
    """Select K0 on DEVELOPMENT rows only; lower registered order breaks ties."""
    if any(r["partition"] != "DEVELOPMENT" for r in outcome_rows):
        raise HTEContractError("fixed-action selection received a non-development outcome")
    values, costs = outcome_tables(outcome_rows, actions, outcome_orientation)
    means = {
        action: float(np.mean([values[key][action] - costs[key][action] for key in values]))
        for action in actions
    }
    fixed = max(actions, key=lambda a: (means[a], -actions.index(a)))
    return fixed, means


@dataclass
class RidgeValuePolicy:
    actions: list[str]
    fixed_action: str
    features: list[str]
    mean: np.ndarray
    scale: np.ndarray
    coefficients: dict[str, np.ndarray]
    alpha: float
    tau: float
    fallback_on_degenerate: bool = True

    def as_dict(self) -> dict:
        return {
            "schema": "OPAL_HTE_RIDGE_VALUE_POLICY_V1",
            "actions": self.actions, "fixed_action": self.fixed_action,
            "features": self.features, "mean": self.mean, "scale": self.scale,
            "coefficients": self.coefficients, "alpha": self.alpha,
            "tau": self.tau, "fallback_on_degenerate": self.fallback_on_degenerate,
        }

    @classmethod
    def from_dict(cls, obj: dict) -> "RidgeValuePolicy":
        return cls(
            actions=list(obj["actions"]), fixed_action=obj["fixed_action"],
            features=list(obj["features"]), mean=np.asarray(obj["mean"], float),
            scale=np.asarray(obj["scale"], float),
            coefficients={k: np.asarray(v, float) for k, v in obj["coefficients"].items()},
            alpha=float(obj["alpha"]), tau=float(obj["tau"]),
            fallback_on_degenerate=bool(obj.get("fallback_on_degenerate", True)),
        )


def fit_ridge_value_policy(
    development_outcomes: list[dict],
    development_observables: list[dict],
    actions: list[str],
    outcome_orientation: str,
    alpha: float,
    tau: float,
) -> RidgeValuePolicy:
    """Fit action-specific value models using DEVELOPMENT families only."""
    if any(r["partition"] != "DEVELOPMENT" for r in development_outcomes + development_observables):
        raise HTEContractError("policy fit received data outside DEVELOPMENT")
    fixed, _ = select_fixed_action(development_outcomes, actions, outcome_orientation)
    values, costs = outcome_tables(development_outcomes, actions, outcome_orientation)
    units = sorted(values)
    obs_units, features, x = feature_matrix(development_observables, units)
    if obs_units != units:
        raise HTEContractError("development outcome/observable unit mismatch")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale <= 1e-12] = 1.0
    z = (x - mean) / scale
    design = np.column_stack([np.ones(len(z)), z])
    penalty = alpha * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    coefficients = {}
    for action in actions:
        y = np.asarray([values[key][action] - costs[key][action] for key in units])
        coefficients[action] = np.linalg.solve(
            design.T @ design + penalty, design.T @ y
        )
    return RidgeValuePolicy(
        actions=actions, fixed_action=fixed, features=features, mean=mean,
        scale=scale, coefficients=coefficients, alpha=float(alpha), tau=float(tau),
    )


def assign_policy(
    policy: RidgeValuePolicy,
    observable_rows: list[dict],
    policy_id: str = "HTE_SAFE_VALUE",
) -> list[dict]:
    """Create assignments using only the pre-decision observable ledger."""
    units, features, x = feature_matrix(
        observable_rows, required_features=policy.features
    )
    if features != policy.features:
        raise HTEContractError("feature order drift")
    z = (x - policy.mean) / policy.scale
    design = np.column_stack([np.ones(len(z)), z])
    predicted = {
        action: design @ policy.coefficients[action] for action in policy.actions
    }
    rows_by_unit: dict[tuple[str, str, str], list[dict]] = {}
    for row in observable_rows:
        rows_by_unit.setdefault(unit_key(row), []).append(row)
    out = []
    for index, key in enumerate(units):
        fixed_value = float(predicted[policy.fixed_action][index])
        candidate = max(
            policy.actions,
            key=lambda a: (float(predicted[a][index]), -policy.actions.index(a)),
        )
        gain = float(predicted[candidate][index] - fixed_value)
        degenerate = not math.isfinite(gain)
        fallback = degenerate or candidate == policy.fixed_action or gain <= policy.tau
        selected = policy.fixed_action if fallback else candidate
        rows = rows_by_unit[key]
        partitions = {r["partition"] for r in rows}
        if len(partitions) != 1:
            raise HTEContractError(f"unit spans partitions: {key}")
        out.append({
            "dataset_id": key[0], "family_id": key[1],
            "partition": next(iter(partitions)), "unit_id": key[2],
            "policy_id": policy_id, "selected_action": selected,
            "fallback": bool(fallback),
            "fallback_reason": (
                "DEGENERATE_SCORE" if degenerate else
                "NO_PREDICTED_GAIN_ABOVE_TAU" if fallback else "ACTIVE"
            ),
            "predicted_gain": gain,
            "decision_input_sha256": feature_rows_hash(rows),
            "produced_before_outcome_join": True,
        })
    return out


def calibrate_tau(
    policy: RidgeValuePolicy,
    calibration_observables: list[dict],
    calibration_outcomes: list[dict],
    tau_grid: list[float],
    outcome_orientation: str,
    g0: float,
    g1: float,
    information_cost_per_unit: float,
    risk_target: float,
    risk_alpha: float,
) -> tuple[RidgeValuePolicy, list[dict], dict]:
    """Choose one threshold on CALIBRATION families under a NULL-risk constraint.

    The score model and fixed action stay unchanged.  Every candidate is only a
    different threshold applied to the same predicted-gain score.  Among
    candidates whose exact Clopper--Pearson upper bound for false activation is
    at most ``risk_target``, choose the one with the largest mean measured
    improvement in the POSITIVE stratum; ties choose the larger (safer)
    threshold.  If no candidate qualifies, the returned policy always falls
    back to the fixed action.
    """
    if any(r["partition"] != "CALIBRATION" for r in calibration_observables + calibration_outcomes):
        raise HTEContractError("tau calibration received data outside CALIBRATION")
    candidate_rows = []
    candidates = sorted({float(t) for t in tau_grid})
    eligible: list[tuple[float, float]] = []
    for tau in candidates:
        candidate = RidgeValuePolicy.from_dict({**policy.as_dict(), "tau": tau})
        assignments = assign_policy(candidate, calibration_observables, policy_id=f"CAL_TAU_{tau:.12g}")
        units, summary = evaluate_assignments(
            calibration_outcomes, assignments, candidate.actions,
            candidate.fixed_action, outcome_orientation, g0, g1,
            information_cost_per_unit, interval_alpha=risk_alpha,
            expected_partition="CALIBRATION",
        )
        null = next(r for r in summary if r["truth_stratum"] == "NULL")
        positive = next(r for r in summary if r["truth_stratum"] == "POSITIVE")
        null_ucb = null.get("false_activation_cp_upper")
        valid = (
            null["n_units"] > 0 and null_ucb is not None
            and math.isfinite(float(null_ucb)) and float(null_ucb) <= risk_target
        )
        objective = (
            float(positive["mean_delta_vs_fixed"])
            if positive["n_units"] > 0 else float("-inf")
        )
        candidate_rows.append({
            "tau": tau, "same_score_family": True,
            "null_n": null["n_units"],
            "null_false_activation_count": null.get("false_activation_count"),
            "null_false_activation_cp_upper": null_ucb,
            "risk_target": risk_target, "risk_alpha": risk_alpha,
            "risk_eligible": valid, "positive_n": positive["n_units"],
            "positive_mean_delta_vs_fixed": (
                positive["mean_delta_vs_fixed"] if positive["n_units"] > 0 else None
            ),
            "selected": False,
        })
        if valid:
            eligible.append((objective, tau))
    if eligible:
        _, selected_tau = max(eligible, key=lambda item: (item[0], item[1]))
        status = "SELECTED_RISK_ELIGIBLE"
    else:
        selected_tau = float("inf")
        status = "NO_RISK_ELIGIBLE_THRESHOLD_ALWAYS_FALLBACK"
    for row in candidate_rows:
        row["selected"] = bool(math.isfinite(selected_tau) and row["tau"] == selected_tau)
    selected = RidgeValuePolicy.from_dict({**policy.as_dict(), "tau": selected_tau})
    return selected, candidate_rows, {
        "selection_status": status, "selected_tau": selected_tau,
        "n_candidates": len(candidate_rows),
        "n_risk_eligible": sum(bool(r["risk_eligible"]) for r in candidate_rows),
    }


def cp_upper(k: int, n: int, alpha: float) -> float:
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    return float(beta.ppf(1 - alpha, k + 1, n - k))


def cp_interval(k: int, n: int, alpha: float) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def evaluate_assignments(
    locked_outcomes: list[dict],
    assignments: list[dict],
    actions: list[str],
    fixed_action: str,
    outcome_orientation: str,
    g0: float,
    g1: float,
    information_cost_per_unit: float,
    interval_alpha: float = 0.05,
    expected_partition: str = "LOCKED_EVALUATION",
) -> tuple[list[dict], list[dict]]:
    """Exact measured-outcome lookup after policy assignment has been sealed."""
    if expected_partition not in {"CALIBRATION", "LOCKED_EVALUATION"}:
        raise HTEContractError(f"unsupported evaluation partition {expected_partition}")
    if any(r["partition"] != expected_partition for r in locked_outcomes):
        raise HTEContractError(f"evaluator received outcomes outside {expected_partition}")
    if any(r["partition"] != expected_partition for r in assignments):
        raise HTEContractError(f"evaluator received assignments outside {expected_partition}")
    values, costs = outcome_tables(locked_outcomes, actions, outcome_orientation)
    by_assignment = {unit_key(r): r for r in assignments}
    if len(by_assignment) != len(assignments):
        raise HTEContractError("duplicate policy assignment")
    if set(by_assignment) != set(values):
        raise HTEContractError("assignment/outcome unit mismatch")
    unit_rows = []
    for key in sorted(values):
        assignment = by_assignment[key]
        if not as_bool(assignment["produced_before_outcome_join"]):
            raise HTEContractError("assignment was not sealed before outcome join")
        selected = assignment["selected_action"]
        if selected not in actions:
            raise HTEContractError(f"unregistered selected action {selected}")
        net = {a: values[key][a] - costs[key][a] for a in actions}
        fixed_value = net[fixed_action]
        oracle_action = max(actions, key=lambda a: (net[a], -actions.index(a)))
        oracle_value = net[oracle_action]
        opportunity = oracle_value - fixed_value
        truth = "NULL" if opportunity <= g0 else "POSITIVE" if opportunity >= g1 else "AMBIGUOUS"
        selected_value = net[selected] - information_cost_per_unit
        unit_rows.append({
            "dataset_id": key[0], "family_id": key[1],
            "partition": expected_partition, "unit_id": key[2],
            "policy_id": assignment["policy_id"],
            "fixed_action": fixed_action, "selected_action": selected,
            "oracle_action": oracle_action, "fallback": as_bool(assignment["fallback"]),
            "truth_stratum": truth, "measured_fixed_value": fixed_value,
            "measured_selected_value_before_information_cost": net[selected],
            "information_cost": information_cost_per_unit,
            "measured_selected_value": selected_value,
            "measured_oracle_value": oracle_value,
            "delta_vs_fixed": selected_value - fixed_value,
            "oracle_headroom": opportunity,
            "active": selected != fixed_action,
            "exact_counterfactual_lookup": True,
        })
    summary = summarize_unit_evaluation(unit_rows, alpha=interval_alpha)
    return unit_rows, summary


def summarize_unit_evaluation(unit_rows: list[dict], alpha: float = 0.05) -> list[dict]:
    """Produce population and truth-stratum summaries without pseudoreplication."""
    groups: list[tuple[str, list[dict]]] = [("ALL", unit_rows)]
    groups.extend(
        (stratum, [r for r in unit_rows if r["truth_stratum"] == stratum])
        for stratum in ("NULL", "AMBIGUOUS", "POSITIVE")
    )
    output = []
    for stratum, rows in groups:
        n = len(rows)
        if not n:
            output.append({
                "truth_stratum": stratum, "n_units": 0,
                "active_rate": None, "fallback_rate": None,
                "mean_delta_vs_fixed": None, "mean_oracle_headroom": None,
                "recovered_fraction": None, "recovered_fraction_status": "NOT_IDENTIFIED_EMPTY",
            })
            continue
        active = sum(bool(r["active"]) for r in rows)
        fallback = sum(bool(r["fallback"]) for r in rows)
        deltas = np.asarray([float(r["delta_vs_fixed"]) for r in rows])
        headroom = np.asarray([float(r["oracle_headroom"]) for r in rows])
        denominator = float(headroom.mean())
        recovered = float(deltas.mean() / denominator) if denominator > 0 else None
        alo, ahi = cp_interval(active, n, alpha)
        output.append({
            "truth_stratum": stratum, "n_units": n,
            "active_count": active, "active_rate": active / n,
            "active_rate_ci_lo": alo, "active_rate_ci_hi": ahi,
            "fallback_count": fallback, "fallback_rate": fallback / n,
            "mean_delta_vs_fixed": float(deltas.mean()),
            "mean_oracle_headroom": denominator,
            "recovered_fraction": recovered,
            "recovered_fraction_status": (
                "DEFINED_POSITIVE_HEADROOM" if recovered is not None
                else "NOT_DEFINED_NONPOSITIVE_HEADROOM"
            ),
            "false_activation_count": active if stratum == "NULL" else None,
            "false_activation_cp_upper": cp_upper(active, n, alpha) if stratum == "NULL" else None,
        })
    return output
