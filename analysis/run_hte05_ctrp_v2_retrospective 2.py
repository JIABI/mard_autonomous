#!/usr/bin/env python3
"""Retrospective nested cross-fitting for CTRP observable-only policy v2.

This analysis intentionally starts after HTE04 outcome opening.  It never
invokes or mutates the HTE04 runner, assignments, seals or outputs, and no
result is eligible for an independent-lock or confirmatory interpretation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import beta as beta_distribution
from scipy.stats import t as student_t
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "opal_hte05_ctrp_retrospective_policy_v2.json"
PROTOCOL = (
    ROOT / "protocol" / "OPAL_HTE05_CTRP_RETROSPECTIVE_POLICY_V2_PROTOCOL_V1.md"
)
DEFAULT_OUTPUT = (
    ROOT / "outputs" / "opal_hte05_ctrp_v2_retrospective_nested_cv_v1"
)
HTE04_PROTECTED = [
    ROOT / "run_opal_hte04_ctrp.sh",
    ROOT / "governance" / "OPAL_HTE04_CTRP_ASSIGNMENT_FREEZE_V1.json",
    ROOT / "governance" / "OPAL_HTE04_CTRP_IMPLEMENTATION_FREEZE_V1.json",
    ROOT / "governance" / "OPAL_HTE04_CTRP_INDEPENDENT_EVALUATION_SEAL_V1.json",
    ROOT / "outputs" / "opal_hte04_ctrp_assignment_v1",
    ROOT / "outputs" / "opal_hte04_ctrp_independent_evaluation_v1",
]

ACTION_ORDER = ["K1", "K2", "K4"]
ACTION_INDEX = {action: index for index, action in enumerate(ACTION_ORDER)}


class HTE05Error(RuntimeError):
    """Fail-closed retrospective policy-v2 analysis error."""


@dataclass(frozen=True)
class ModelSpec:
    feature_set: str
    model: str
    parameter_name: str
    parameter_value: float
    complexity_rank: int

    @property
    def spec_id(self) -> str:
        value = str(self.parameter_value).replace(".", "p")
        return (
            f"{self.feature_set}__{self.model}__"
            f"{self.parameter_name}_{value}"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "feature_set": self.feature_set,
            "model": self.model,
            "parameter_name": self.parameter_name,
            "parameter_value": self.parameter_value,
            "complexity_rank": self.complexity_rank,
        }


@dataclass
class FittedPolicy:
    spec: ModelSpec
    transformer: ColumnTransformer
    value_model: Any
    feature_names: list[str]
    lambda_value: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_obj(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=json_default
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(type(value))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=json_default) + "\n"
    )


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    materialized = list(rows)
    if not materialized:
        path.write_text("")
        return
    columns: list[str] = []
    for row in materialized:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in materialized:
            writer.writerow({key: row.get(key, "") for key in columns})


def tree_hash(paths: list[Path]) -> str:
    members: list[dict[str, str]] = []
    for target in paths:
        if target.is_file():
            members.append(
                {
                    "path": str(target.relative_to(ROOT)),
                    "sha256": sha256_file(target),
                }
            )
        elif target.is_dir():
            for path in sorted(item for item in target.rglob("*") if item.is_file()):
                members.append(
                    {
                        "path": str(path.relative_to(ROOT)),
                        "sha256": sha256_file(path),
                    }
                )
        else:
            raise HTE05Error(f"protected HTE04 path missing: {target}")
    return sha256_obj(members)


def deterministic_seed(base: int, *parts: Any) -> int:
    digest = hashlib.sha256(
        "|".join([str(base), *(str(part) for part in parts)]).encode()
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def stable_folds(
    family_ids: list[str],
    strata: list[str],
    n_folds: int,
    namespace: str,
) -> np.ndarray:
    if len(family_ids) != len(strata) or len(family_ids) < n_folds:
        raise HTE05Error("invalid fold inputs")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, stratum in enumerate(strata):
        groups[str(stratum)].append(index)
    folds = np.full(len(family_ids), -1, dtype=int)
    load = [0] * n_folds
    for stratum in sorted(groups, key=lambda key: (-len(groups[key]), key)):
        members = sorted(
            groups[stratum],
            key=lambda index: hashlib.sha256(
                f"{namespace}|{family_ids[index]}".encode()
            ).hexdigest(),
        )
        offset = int(
            hashlib.sha256(f"{namespace}|{stratum}".encode()).hexdigest(), 16
        ) % n_folds
        for local, index in enumerate(members):
            candidates = sorted(
                range(n_folds),
                key=lambda fold: (
                    load[fold],
                    (fold - offset - local) % n_folds,
                    fold,
                ),
            )
            selected = candidates[0]
            folds[index] = selected
            load[selected] += 1
    if np.any(folds < 0) or set(folds) != set(range(n_folds)):
        raise HTE05Error("fold construction failed")
    return folds


def load_data(
    cfg: dict[str, Any],
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    list[str],
    dict[str, str],
]:
    inputs = {
        role: ROOT / relative for role, relative in cfg["inputs"].items()
    }
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        raise HTE05Error(f"missing CTRP policy-v2 inputs: {missing}")
    input_hashes = {role: sha256_file(path) for role, path in inputs.items()}

    registry = pd.read_csv(
        inputs["family_registry"], dtype=str, keep_default_na=False
    )
    observables = pd.read_csv(
        inputs["observables"], dtype=str, keep_default_na=False
    )
    panel = pd.read_csv(
        inputs["panel_registry"], dtype=str, keep_default_na=False
    )
    panel_ids = panel["master_cpd_id"].astype(str).tolist()
    if len(panel_ids) != 4 or len(set(panel_ids)) != 4:
        raise HTE05Error("the frozen four-compound panel is invalid")

    registry = registry[["family_id", "partition"]].copy()
    registry["family_id"] = registry["family_id"].astype(str)
    observables["family_id"] = observables["family_id"].astype(str)
    if observables["family_id"].duplicated().any():
        raise HTE05Error("duplicate observable family")
    if set(registry["family_id"]) - set(observables["family_id"]):
        raise HTE05Error("family registry not covered by observables")
    data = registry.merge(
        observables.drop(columns=["partition"], errors="ignore"),
        on="family_id",
        how="left",
        validate="one_to_one",
    )
    data = data.sort_values("family_id", kind="mergesort").reset_index(drop=True)

    outcome_frames = []
    for role in (
        "development_outcomes",
        "calibration_outcomes",
        "hte04_outcomes",
    ):
        frame = pd.read_csv(
            inputs[role],
            dtype={"family_id": str, "master_cpd_id": str},
            keep_default_na=False,
        )
        required = {"family_id", "master_cpd_id", "efficacy"}
        if not required.issubset(frame.columns):
            raise HTE05Error(f"{role} outcome columns missing")
        outcome_frames.append(frame[list(required)].copy())
    outcomes = pd.concat(outcome_frames, ignore_index=True)
    outcomes["family_id"] = outcomes["family_id"].astype(str)
    outcomes["master_cpd_id"] = outcomes["master_cpd_id"].astype(str)
    outcomes["efficacy"] = pd.to_numeric(outcomes["efficacy"], errors="raise")
    if outcomes.duplicated(["family_id", "master_cpd_id"]).any():
        raise HTE05Error("duplicate family-compound outcome")
    expected_pairs = len(data) * len(panel_ids)
    if len(outcomes) != expected_pairs:
        raise HTE05Error(
            f"incomplete outcome ledger: {len(outcomes)} != {expected_pairs}"
        )
    efficacy_table = outcomes.pivot(
        index="family_id", columns="master_cpd_id", values="efficacy"
    ).reindex(index=data["family_id"], columns=panel_ids)
    if efficacy_table.isna().any().any():
        raise HTE05Error("incomplete efficacy matrix")
    efficacy = efficacy_table.to_numpy(dtype=float)
    if not np.isfinite(efficacy).all():
        raise HTE05Error("non-finite efficacy matrix")
    if len(data) != 623:
        raise HTE05Error(f"unexpected corrected CTRP family count: {len(data)}")

    development_rankings = pd.read_csv(
        inputs["development_rankings"], dtype=str, keep_default_na=False
    )
    development_rankings = development_rankings[
        development_rankings["action"] == "K4"
    ][["family_id", "selected_compound_ids_oof"]].rename(
        columns={"selected_compound_ids_oof": "ranked_compound_ids"}
    )
    calibration_rankings = pd.read_csv(
        inputs["calibration_rankings"], dtype=str, keep_default_na=False
    )[["family_id", "ranked_compound_ids"]]
    hte04_rankings = pd.read_csv(
        inputs["hte04_rankings"], dtype=str, keep_default_na=False
    )[["family_id", "ranked_compound_ids"]]
    ranking_rows = pd.concat(
        [development_rankings, calibration_rankings, hte04_rankings],
        ignore_index=True,
    )
    ranking_rows["family_id"] = ranking_rows["family_id"].astype(str)
    if (
        len(ranking_rows) != len(data)
        or ranking_rows["family_id"].duplicated().any()
        or set(ranking_rows["family_id"]) != set(data["family_id"])
    ):
        raise HTE05Error("pre-outcome v1 ranking registry is incomplete")
    panel_index = {compound: index for index, compound in enumerate(panel_ids)}
    ranking_map: dict[str, list[int]] = {}
    for row in ranking_rows.itertuples(index=False):
        compounds = str(row.ranked_compound_ids).split("|")
        if len(compounds) != 4 or set(compounds) != set(panel_ids):
            raise HTE05Error(f"invalid v1 ranking for family {row.family_id}")
        ranking_map[str(row.family_id)] = [panel_index[item] for item in compounds]
    ranking = np.asarray(
        [ranking_map[family] for family in data["family_id"].astype(str)],
        dtype=int,
    )
    return data, efficacy, ranking, panel_ids, input_hashes


def model_specs(cfg: dict[str, Any], quick: bool = False) -> list[ModelSpec]:
    preference = {
        model: rank
        for rank, model in enumerate(
            cfg["development_selection"]["complexity_preference"]
        )
    }
    specs: list[ModelSpec] = []
    feature_sets = list(cfg["feature_sets"])
    for feature_set in feature_sets:
        for alpha in cfg["model_grid"]["ridge"]["alpha"]:
            specs.append(
                ModelSpec(
                    feature_set,
                    "ridge",
                    "alpha",
                    float(alpha),
                    preference["ridge"],
                )
            )
        for model in ("extra_trees", "random_forest"):
            for leaf in cfg["model_grid"][model]["min_samples_leaf"]:
                specs.append(
                    ModelSpec(
                        feature_set,
                        model,
                        "min_samples_leaf",
                        float(leaf),
                        preference[model],
                    )
                )
    if quick:
        keep = {
            "CORE_ALL__ridge__alpha_10p0",
            "COARSE__extra_trees__min_samples_leaf_15p0",
        }
        specs = [spec for spec in specs if spec.spec_id in keep]
    if not specs:
        raise HTE05Error("empty model grid")
    return specs


def feature_frame(
    data: pd.DataFrame, feature_cfg: dict[str, list[str]]
) -> pd.DataFrame:
    columns = feature_cfg["categorical"] + feature_cfg["numeric"]
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise HTE05Error(f"observable feature columns missing: {missing}")
    frame = data[columns].copy()
    for column in feature_cfg["categorical"]:
        frame[column] = frame[column].astype(str)
    for column in feature_cfg["numeric"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def make_transformer(
    feature_cfg: dict[str, list[str]],
) -> ColumnTransformer:
    categorical = feature_cfg["categorical"]
    numeric = feature_cfg["numeric"]
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=2,
                    sparse_output=False,
                ),
                categorical,
            ),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def make_model(
    spec: ModelSpec,
    cfg: dict[str, Any],
    seed: int,
    quick: bool,
) -> Any:
    if spec.model == "ridge":
        return Ridge(alpha=float(spec.parameter_value))
    model_cfg = cfg["model_grid"][spec.model]
    n_estimators = 16 if quick else int(model_cfg["n_estimators"])
    common = {
        "n_estimators": n_estimators,
        "min_samples_leaf": int(spec.parameter_value),
        "max_features": float(model_cfg["max_features"]),
        "random_state": int(seed),
        "n_jobs": int(cfg["runtime"]["parallel_jobs"]),
    }
    if spec.model == "extra_trees":
        return ExtraTreesRegressor(**common)
    if spec.model == "random_forest":
        return RandomForestRegressor(**common)
    raise HTE05Error(f"unknown model family: {spec.model}")


def rank_compounds(predictions: np.ndarray) -> np.ndarray:
    return np.argsort(-np.asarray(predictions), axis=1, kind="mergesort")


def capacity_values(
    efficacy: np.ndarray,
    ranking: np.ndarray,
    cfg: dict[str, Any],
) -> np.ndarray:
    result = np.empty((len(efficacy), len(ACTION_ORDER)), dtype=float)
    slots = cfg["actions"]["slots"]
    lambda_value = float(cfg["actions"]["lambda"])
    for action_index, action in enumerate(ACTION_ORDER):
        count = int(slots[action])
        selected = ranking[:, :count]
        chosen = np.take_along_axis(efficacy, selected, axis=1)
        result[:, action_index] = (
            np.max(chosen, axis=1) - lambda_value * (count - 1)
        )
    return result


def fit_policy(
    train_data: pd.DataFrame,
    train_efficacy: np.ndarray,
    train_ranking: np.ndarray,
    spec: ModelSpec,
    cfg: dict[str, Any],
    seed: int,
    quick: bool,
) -> FittedPolicy:
    feature_cfg = cfg["feature_sets"][spec.feature_set]
    train_frame = feature_frame(train_data, feature_cfg)
    transformer = make_transformer(feature_cfg)
    matrix = np.asarray(transformer.fit_transform(train_frame), dtype=float)
    if not np.isfinite(matrix).all():
        raise HTE05Error("non-finite training feature matrix")
    train_values = capacity_values(train_efficacy, train_ranking, cfg)
    value_model = make_model(
        spec, cfg, deterministic_seed(seed, spec.spec_id, "value"), quick
    )
    value_model.fit(matrix, train_values)
    feature_names = transformer.get_feature_names_out().astype(str).tolist()
    return FittedPolicy(
        spec=spec,
        transformer=transformer,
        value_model=value_model,
        feature_names=feature_names,
        lambda_value=float(cfg["actions"]["lambda"]),
    )


def predict_policy(
    fitted: FittedPolicy,
    test_data: pd.DataFrame,
    test_efficacy: np.ndarray,
    test_ranking: np.ndarray,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    feature_cfg = cfg["feature_sets"][fitted.spec.feature_set]
    matrix = np.asarray(
        fitted.transformer.transform(feature_frame(test_data, feature_cfg)),
        dtype=float,
    )
    actual_values = capacity_values(test_efficacy, test_ranking, cfg)
    predicted_values = np.asarray(fitted.value_model.predict(matrix), dtype=float)
    if (
        predicted_values.shape != actual_values.shape
        or not np.isfinite(predicted_values).all()
    ):
        raise HTE05Error("invalid action-value predictions")
    fixed_index = ACTION_INDEX[cfg["actions"]["fixed_comparator"]]
    g0 = float(cfg["truth_strata"]["g0"])
    g1 = float(cfg["truth_strata"]["g1"])
    truth_tolerance = float(cfg["truth_strata"]["floating_tolerance"])
    rows: list[dict[str, Any]] = []
    for index, family in enumerate(test_data["family_id"].astype(str)):
        candidate_index = int(np.argmax(predicted_values[index]))
        candidate = ACTION_ORDER[candidate_index]
        contrast = float(
            predicted_values[index, candidate_index]
            - predicted_values[index, fixed_index]
        )
        if candidate == cfg["actions"]["fixed_comparator"]:
            contrast = 0.0
        headroom = float(
            np.max(actual_values[index]) - actual_values[index, fixed_index]
        )
        if headroom <= g0 + truth_tolerance:
            truth = "NULL"
        elif headroom >= g1 - truth_tolerance:
            truth = "POSITIVE"
        else:
            truth = "AMBIGUOUS"
        row: dict[str, Any] = {
            "family_id": family,
            "original_partition_provenance": str(
                test_data.iloc[index]["partition"]
            ),
            "candidate_action": candidate,
            "score": contrast,
            "truth_stratum_evaluation_only": truth,
            "oracle_headroom_evaluation_only": headroom,
        }
        for action_index, action in enumerate(ACTION_ORDER):
            row[f"predicted_value_{action}"] = float(
                predicted_values[index, action_index]
            )
            row[f"measured_value_{action}"] = float(
                actual_values[index, action_index]
            )
            selected_ids = test_ranking[
                index, : int(cfg["actions"]["slots"][action])
            ]
            row[f"rank_indices_{action}"] = "|".join(
                str(int(item)) for item in selected_ids
            )
        rows.append(row)
    return rows


def cross_fitted_predictions(
    data: pd.DataFrame,
    efficacy: np.ndarray,
    ranking: np.ndarray,
    spec: ModelSpec,
    folds: np.ndarray,
    cfg: dict[str, Any],
    namespace: str,
    quick: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base_seed = int(cfg["runtime"]["random_seed"])
    for fold in sorted(set(int(value) for value in folds)):
        train = folds != fold
        test = folds == fold
        fitted = fit_policy(
            data.loc[train].reset_index(drop=True),
            efficacy[train],
            ranking[train],
            spec,
            cfg,
            deterministic_seed(base_seed, namespace, fold),
            quick,
        )
        predictions = predict_policy(
            fitted,
            data.loc[test].reset_index(drop=True),
            efficacy[test],
            ranking[test],
            cfg,
        )
        for row in predictions:
            row["crossfit_fold"] = fold
            row["model_spec_id"] = spec.spec_id
        rows.extend(predictions)
    result = pd.DataFrame(rows)
    result = result.sort_values("family_id", kind="mergesort").reset_index(
        drop=True
    )
    expected = data["family_id"].astype(str).sort_values(
        kind="mergesort"
    ).tolist()
    if result["family_id"].tolist() != expected:
        raise HTE05Error("cross-fitted predictions are incomplete")
    return result


def clopper_pearson_upper(x: int, n: int, alpha: float) -> float:
    if n <= 0:
        return float("nan")
    if x >= n:
        return 1.0
    return float(beta_distribution.ppf(1.0 - alpha, x + 1, n - x))


def clopper_pearson_interval(
    x: int, n: int, alpha: float
) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    lower = (
        0.0
        if x == 0
        else float(beta_distribution.ppf(alpha / 2.0, x, n - x + 1))
    )
    upper = (
        1.0
        if x == n
        else float(beta_distribution.ppf(1.0 - alpha / 2.0, x + 1, n - x))
    )
    return lower, upper


def paired_t_lower(values: np.ndarray, alpha: float) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, float("nan"), float("nan")
    sd = float(values.std(ddof=1))
    se = sd / math.sqrt(len(values))
    if sd == 0.0:
        return mean, sd, mean
    lower = mean - float(student_t.ppf(1.0 - alpha, len(values) - 1)) * se
    return mean, sd, float(lower)


def policy_family_rows(
    predictions: pd.DataFrame,
    policy: str,
    cfg: dict[str, Any],
    threshold: float | None,
    force_fallback: bool = False,
) -> list[dict[str, Any]]:
    fixed = cfg["actions"]["fixed_comparator"]
    rows: list[dict[str, Any]] = []
    for row in predictions.to_dict("records"):
        if policy == "always-K2" or force_fallback:
            selected = fixed
        elif policy == "always-K4":
            selected = "K4"
        else:
            if threshold is None:
                raise HTE05Error(f"threshold missing for policy {policy}")
            active = (
                row["candidate_action"] != fixed
                and float(row["score"]) > float(threshold)
            )
            selected = row["candidate_action"] if active else fixed
        gain = float(row[f"measured_value_{selected}"]) - float(
            row[f"measured_value_{fixed}"]
        )
        active = selected != fixed
        rows.append(
            {
                "family_id": row["family_id"],
                "original_partition_provenance": row[
                    "original_partition_provenance"
                ],
                "crossfit_fold": row["crossfit_fold"],
                "model_spec_id": row["model_spec_id"],
                "policy": policy,
                "threshold": "" if threshold is None else threshold,
                "candidate_action": row["candidate_action"],
                "selected_action": selected,
                "active": active,
                "fallback": not active,
                "score": row["score"],
                "truth_stratum_evaluation_only": row[
                    "truth_stratum_evaluation_only"
                ],
                "oracle_headroom_evaluation_only": row[
                    "oracle_headroom_evaluation_only"
                ],
                "paired_gain_vs_K2": gain,
                "selected_slots": int(cfg["actions"]["slots"][selected]),
                "incremental_action_cost_vs_K2": float(cfg["actions"]["lambda"])
                * (
                    int(cfg["actions"]["slots"][selected])
                    - int(cfg["actions"]["slots"][fixed])
                ),
            }
        )
    return rows


def summarize_policy_rows(
    rows: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    n = len(frame)
    null = frame["truth_stratum_evaluation_only"] == "NULL"
    positive = frame["truth_stratum_evaluation_only"] == "POSITIVE"
    ambiguous = frame["truth_stratum_evaluation_only"] == "AMBIGUOUS"
    active = frame["active"].astype(bool)
    n_null = int(null.sum())
    false = int((null & active).sum())
    n_positive = int(positive.sum())
    positive_active = int((positive & active).sum())
    n_ambiguous = int(ambiguous.sum())
    ambiguous_active = int((ambiguous & active).sum())
    risk_upper = clopper_pearson_upper(
        false, n_null, float(cfg["reporting"]["risk_alpha"])
    )
    sens_interval = clopper_pearson_interval(
        positive_active,
        n_positive,
        float(cfg["reporting"]["sensitivity_interval_alpha"]),
    )
    gains = frame["paired_gain_vs_K2"].to_numpy(dtype=float)
    mean_gain, sd_gain, lcb = paired_t_lower(
        gains, float(cfg["reporting"]["paired_value_alpha"])
    )
    active_gains = frame.loc[active, "paired_gain_vs_K2"].to_numpy(dtype=float)
    active_mean = (
        float(active_gains.mean()) if len(active_gains) else float("nan")
    )
    harmful = int(np.sum(active_gains < 0.0))
    return {
        "policy": str(frame.iloc[0]["policy"]),
        "threshold": frame.iloc[0]["threshold"],
        "n_families": n,
        "truth_counts": {
            "NULL": n_null,
            "AMBIGUOUS": n_ambiguous,
            "POSITIVE": n_positive,
        },
        "false_activation": f"{false}/{n_null}",
        "false_activation_count": false,
        "false_activation_rate": false / n_null if n_null else float("nan"),
        "false_activation_cp_upper_99_5": risk_upper,
        "activation": f"{int(active.sum())}/{n}",
        "activation_count": int(active.sum()),
        "activation_coverage": float(active.mean()),
        "fallback_frequency": float((~active).mean()),
        "positive_sensitivity": f"{positive_active}/{n_positive}",
        "positive_sensitivity_point": (
            positive_active / n_positive if n_positive else float("nan")
        ),
        "positive_sensitivity_ci95": list(sens_interval),
        "ambiguous_activation": f"{ambiguous_active}/{n_ambiguous}",
        "mean_executed_gain": mean_gain,
        "sd_executed_gain": sd_gain,
        "paired_t_lcb_97_5": lcb,
        "total_executed_gain": float(gains.sum()),
        "activated_mean_gain": active_mean,
        "harmful_activation": f"{harmful}/{int(active.sum())}",
        "harmful_activation_fraction": (
            harmful / int(active.sum()) if int(active.sum()) else float("nan")
        ),
        "mean_selected_slots": float(frame["selected_slots"].mean()),
        "mean_incremental_action_cost_vs_K2": float(
            frame["incremental_action_cost_vs_K2"].mean()
        ),
        "gain_standard_error": (
            sd_gain / math.sqrt(n) if math.isfinite(sd_gain) else float("nan")
        ),
    }


def threshold_ledger(
    predictions: pd.DataFrame,
    spec: ModelSpec,
    cfg: dict[str, Any],
    outer_label: str,
) -> list[dict[str, Any]]:
    ledger: list[dict[str, Any]] = []
    select_cfg = cfg["development_selection"]
    for threshold in cfg["gate"]["threshold_grid"]:
        family_rows = policy_family_rows(
            predictions,
            policy="candidate-threshold",
            cfg=cfg,
            threshold=float(threshold),
        )
        summary = summarize_policy_rows(family_rows, cfg)
        n_null = summary["truth_counts"]["NULL"]
        risk_eligible = (
            n_null >= int(select_cfg["minimum_null_families"])
            and summary["false_activation_cp_upper_99_5"]
            <= float(select_cfg["risk_target"])
        )
        joint_eligible = (
            risk_eligible
            and summary["activation_coverage"]
            >= float(select_cfg["minimum_activation_coverage"])
            and summary["positive_sensitivity_point"]
            >= float(select_cfg["minimum_positive_sensitivity_point"])
            and (
                not bool(select_cfg["require_positive_mean_executed_gain"])
                or summary["mean_executed_gain"] > 0.0
            )
        )
        selection_score = (
            summary["mean_executed_gain"] - summary["gain_standard_error"]
        )
        ledger.append(
            {
                "outer_label": outer_label,
                **spec.as_dict(),
                "threshold": float(threshold),
                "n_families": summary["n_families"],
                "n_null": n_null,
                "n_positive": summary["truth_counts"]["POSITIVE"],
                "false_activation_count": summary["false_activation_count"],
                "false_activation_cp_upper_99_5": summary[
                    "false_activation_cp_upper_99_5"
                ],
                "activation_count": summary["activation_count"],
                "activation_coverage": summary["activation_coverage"],
                "positive_sensitivity_point": summary[
                    "positive_sensitivity_point"
                ],
                "mean_executed_gain": summary["mean_executed_gain"],
                "gain_standard_error": summary["gain_standard_error"],
                "selection_score_mean_minus_se": selection_score,
                "risk_eligible": risk_eligible,
                "joint_eligible": joint_eligible,
            }
        )
    return ledger


def select_joint_candidate(
    ledger: list[dict[str, Any]],
) -> dict[str, Any] | None:
    eligible = [row for row in ledger if bool(row["joint_eligible"])]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (
            row["selection_score_mean_minus_se"],
            row["positive_sensitivity_point"],
            row["activation_coverage"],
            -row["threshold"],
            -row["complexity_rank"],
            row["spec_id"],
        ),
    )


def select_shared_candidate(
    ledger: list[dict[str, Any]],
) -> dict[str, Any]:
    risk = [row for row in ledger if bool(row["risk_eligible"])]
    pool = risk if risk else ledger
    return max(
        pool,
        key=lambda row: (
            bool(row["risk_eligible"]),
            row["selection_score_mean_minus_se"],
            row["positive_sensitivity_point"],
            row["activation_coverage"],
            -row["threshold"],
            -row["complexity_rank"],
            row["spec_id"],
        ),
    )


def select_risk_threshold(
    ledger: list[dict[str, Any]], spec_id: str
) -> float | None:
    eligible = [
        row
        for row in ledger
        if row["spec_id"] == spec_id and bool(row["risk_eligible"])
    ]
    if not eligible:
        return None
    return float(min(row["threshold"] for row in eligible))


def spec_lookup(specs: list[ModelSpec]) -> dict[str, ModelSpec]:
    return {spec.spec_id: spec for spec in specs}


def nested_outer_evaluation(
    data: pd.DataFrame,
    efficacy: np.ndarray,
    ranking: np.ndarray,
    specs: list[ModelSpec],
    cfg: dict[str, Any],
    quick: bool,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    families = data["family_id"].astype(str).tolist()
    strata = [
        "|".join(
            str(data.iloc[index][name])
            for name in cfg["family"]["fold_strata_observables"]
        )
        for index in range(len(data))
    ]
    outer_folds = stable_folds(
        families,
        strata,
        3 if quick else int(cfg["family"]["outer_folds"]),
        cfg["family"]["outer_namespace"] + ("|QUICK" if quick else ""),
    )
    lookup = spec_lookup(specs)
    all_family_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    inner_ledger_all: list[dict[str, Any]] = []

    for outer in sorted(set(int(value) for value in outer_folds)):
        print(f"[HTE05] outer fold {outer}: tuning {len(specs)} specs", flush=True)
        train = outer_folds != outer
        test = outer_folds == outer
        train_data = data.loc[train].reset_index(drop=True)
        train_efficacy = efficacy[train]
        train_ranking = ranking[train]
        train_families = train_data["family_id"].astype(str).tolist()
        train_strata = [
            "|".join(
                str(train_data.iloc[index][name])
                for name in cfg["family"]["fold_strata_observables"]
            )
            for index in range(len(train_data))
        ]
        inner_folds = stable_folds(
            train_families,
            train_strata,
            3 if quick else int(cfg["family"]["inner_folds"]),
            f"{cfg['family']['inner_namespace']}|OUTER_{outer}"
            + ("|QUICK" if quick else ""),
        )
        outer_ledger: list[dict[str, Any]] = []
        for spec_index, spec in enumerate(specs, start=1):
            print(
                f"[HTE05] outer {outer} spec {spec_index}/{len(specs)} "
                f"{spec.spec_id}",
                flush=True,
            )
            inner_predictions = cross_fitted_predictions(
                train_data,
                train_efficacy,
                train_ranking,
                spec,
                inner_folds,
                cfg,
                f"OUTER_{outer}|{spec.spec_id}",
                quick,
            )
            outer_ledger.extend(
                threshold_ledger(
                    inner_predictions, spec, cfg, f"OUTER_{outer}"
                )
            )
        inner_ledger_all.extend(outer_ledger)
        joint = select_joint_candidate(outer_ledger)
        shared = joint if joint is not None else select_shared_candidate(outer_ledger)
        selected_spec = lookup[shared["spec_id"]]
        risk_threshold = select_risk_threshold(
            outer_ledger, selected_spec.spec_id
        )
        fitted = fit_policy(
            train_data,
            train_efficacy,
            train_ranking,
            selected_spec,
            cfg,
            deterministic_seed(
                int(cfg["runtime"]["random_seed"]), "OUTER_FINAL", outer
            ),
            quick,
        )
        test_predictions = pd.DataFrame(
            predict_policy(
                fitted,
                data.loc[test].reset_index(drop=True),
                efficacy[test],
                ranking[test],
                cfg,
            )
        )
        test_predictions["crossfit_fold"] = outer
        test_predictions["model_spec_id"] = selected_spec.spec_id

        policies = [
            ("always-K2", None, False),
            ("always-K4", None, False),
            ("ENB tau=0", 0.0, False),
            ("simple margin tau=0.01", 0.01, False),
            (
                "risk-only calibrated gate",
                risk_threshold,
                risk_threshold is None,
            ),
            (
                "OPAL-v2 joint development gate",
                None if joint is None else float(joint["threshold"]),
                joint is None,
            ),
        ]
        for policy, threshold, force_fallback in policies:
            all_family_rows.extend(
                policy_family_rows(
                    test_predictions,
                    policy,
                    cfg,
                    threshold,
                    force_fallback=force_fallback,
                )
            )
        selection_rows.append(
            {
                "outer_fold": outer,
                "n_outer_train": int(train.sum()),
                "n_outer_test": int(test.sum()),
                "selected_shared_spec_id": selected_spec.spec_id,
                "joint_candidate_found": joint is not None,
                "joint_spec_id": "" if joint is None else joint["spec_id"],
                "joint_threshold": "" if joint is None else joint["threshold"],
                "joint_inner_risk_ucb": (
                    ""
                    if joint is None
                    else joint["false_activation_cp_upper_99_5"]
                ),
                "joint_inner_coverage": (
                    "" if joint is None else joint["activation_coverage"]
                ),
                "joint_inner_sensitivity": (
                    ""
                    if joint is None
                    else joint["positive_sensitivity_point"]
                ),
                "joint_inner_mean_gain": (
                    "" if joint is None else joint["mean_executed_gain"]
                ),
                "risk_only_threshold": (
                    "" if risk_threshold is None else risk_threshold
                ),
                "outer_fallback_to_K2": joint is None,
            }
        )
    return all_family_rows, selection_rows, inner_ledger_all


def full_development_selection(
    data: pd.DataFrame,
    efficacy: np.ndarray,
    ranking: np.ndarray,
    specs: list[ModelSpec],
    cfg: dict[str, Any],
    quick: bool,
) -> tuple[
    dict[str, Any] | None,
    dict[str, Any],
    list[dict[str, Any]],
    pd.DataFrame,
]:
    families = data["family_id"].astype(str).tolist()
    strata = [
        "|".join(
            str(data.iloc[index][name])
            for name in cfg["family"]["fold_strata_observables"]
        )
        for index in range(len(data))
    ]
    folds = stable_folds(
        families,
        strata,
        3 if quick else int(cfg["family"]["outer_folds"]),
        cfg["family"]["outer_namespace"] + "|FULL_DEVELOPMENT"
        + ("|QUICK" if quick else ""),
    )
    ledger: list[dict[str, Any]] = []
    prediction_cache: dict[str, pd.DataFrame] = {}
    for index, spec in enumerate(specs, start=1):
        print(
            f"[HTE05] full development spec {index}/{len(specs)} "
            f"{spec.spec_id}",
            flush=True,
        )
        predictions = cross_fitted_predictions(
            data,
            efficacy,
            ranking,
            spec,
            folds,
            cfg,
            f"FULL_DEVELOPMENT|{spec.spec_id}",
            quick,
        )
        prediction_cache[spec.spec_id] = predictions
        ledger.extend(
            threshold_ledger(predictions, spec, cfg, "FULL_DEVELOPMENT")
        )
    joint = select_joint_candidate(ledger)
    shared = joint if joint is not None else select_shared_candidate(ledger)
    selected_predictions = prediction_cache[shared["spec_id"]]
    return joint, shared, ledger, selected_predictions


def flatten_summary(summary: dict[str, Any]) -> dict[str, Any]:
    result = {
        key: value
        for key, value in summary.items()
        if not isinstance(value, (dict, list))
    }
    for key, value in summary["truth_counts"].items():
        result[f"n_{key.lower()}"] = value
    interval = summary["positive_sensitivity_ci95"]
    result["positive_sensitivity_ci95_lower"] = interval[0]
    result["positive_sensitivity_ci95_upper"] = interval[1]
    return result


def output_hashes(output: Path) -> dict[str, str]:
    result = {}
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        relative = str(path.relative_to(output))
        if relative == "reports/manifest.json":
            continue
        result[relative] = sha256_file(path)
    return result


def run(
    config_path: Path,
    output: Path,
    quick: bool,
) -> dict[str, Any]:
    if output.exists():
        raise HTE05Error(
            f"refusing to overwrite existing versioned output: {output}"
        )
    cfg = read_json(config_path)
    if cfg["governance"]["old_hte04_runner_permitted"] is not False:
        raise HTE05Error("config does not prohibit the old HTE04 runner")
    if cfg["reporting"]["confirmatory_claim_permitted"] is not False:
        raise HTE05Error("retrospective run improperly permits confirmation")
    if sklearn.__version__ != cfg["runtime"]["required_sklearn_version"]:
        raise HTE05Error(
            f"scikit-learn version drift: {sklearn.__version__} "
            f"!= {cfg['runtime']['required_sklearn_version']}"
        )
    protected_before = tree_hash(HTE04_PROTECTED)
    data, efficacy, ranking, panel_ids, input_hashes = load_data(cfg)
    specs = model_specs(cfg, quick=quick)

    family_rows, selection_rows, inner_ledger = nested_outer_evaluation(
        data, efficacy, ranking, specs, cfg, quick
    )
    policy_order = cfg["reporting"]["comparators"]
    summaries = []
    for policy in policy_order:
        rows = [row for row in family_rows if row["policy"] == policy]
        if len(rows) != len(data):
            raise HTE05Error(f"nested result incomplete for {policy}")
        summaries.append(summarize_policy_rows(rows, cfg))

    joint, shared, full_ledger, full_predictions = full_development_selection(
        data, efficacy, ranking, specs, cfg, quick
    )
    lookup = spec_lookup(specs)
    selected_spec = lookup[shared["spec_id"]]
    selected_threshold = (
        None if joint is None else float(joint["threshold"])
    )
    fitted = fit_policy(
        data,
        efficacy,
        ranking,
        selected_spec,
        cfg,
        deterministic_seed(
            int(cfg["runtime"]["random_seed"]), "FULL_FIT", selected_spec.spec_id
        ),
        quick,
    )

    raw = output / "raw"
    reports = output / "reports"
    models = output / "models"
    raw.mkdir(parents=True, exist_ok=False)
    reports.mkdir(parents=True, exist_ok=False)
    models.mkdir(parents=True, exist_ok=False)
    write_csv(raw / "nested_oof_policy_family_results.csv", family_rows)
    write_csv(raw / "outer_fold_selection.csv", selection_rows)
    write_csv(raw / "inner_candidate_threshold_ledger.csv", inner_ledger)
    write_csv(raw / "full_development_candidate_ledger.csv", full_ledger)
    full_predictions.to_csv(
        raw / "full_development_selected_spec_oof_predictions.csv",
        index=False,
    )
    write_json(reports / "nested_oof_policy_metrics.json", summaries)
    write_csv(
        reports / "nested_oof_policy_metrics.csv",
        [flatten_summary(summary) for summary in summaries],
    )

    model_path = models / "policy_v2_development_candidate.joblib"
    joblib.dump(
        {
            "evidence_status": cfg["evidence_status"],
            "spec": selected_spec.as_dict(),
            "selected_threshold": selected_threshold,
            "joint_development_candidate_found": joint is not None,
            "transformer": fitted.transformer,
            "value_model": fitted.value_model,
            "feature_names": fitted.feature_names,
            "frozen_v1_response_ranker_bundle_path": cfg["inputs"][
                "frozen_v1_response_ranker_bundle"
            ],
            "frozen_v1_response_ranker_bundle_sha256": input_hashes[
                "frozen_v1_response_ranker_bundle"
            ],
            "panel_ids": panel_ids,
            "action_order": ACTION_ORDER,
            "fixed_comparator": cfg["actions"]["fixed_comparator"],
            "lambda": cfg["actions"]["lambda"],
            "config_sha256": sha256_file(config_path),
            "protocol_sha256": sha256_file(PROTOCOL),
        },
        model_path,
    )

    protected_after = tree_hash(HTE04_PROTECTED)
    if protected_after != protected_before:
        raise HTE05Error("protected HTE04 history changed during HTE05 run")
    summary = {
        "schema": "OPAL_HTE05_CTRP_RETROSPECTIVE_POLICY_V2_SUMMARY_V1",
        "status": (
            "RETROSPECTIVE_POLICY_V2_CANDIDATE_SELECTED"
            if joint is not None
            else "NO_JOINTLY_ELIGIBLE_POLICY_V2_ALWAYS_K2"
        ),
        "evidence_status": cfg["evidence_status"],
        "quick_smoke": quick,
        "n_families": len(data),
        "original_partition_counts": data["partition"].value_counts().to_dict(),
        "panel_ids": panel_ids,
        "model_grid_size": len(specs),
        "nested_outer_selections": selection_rows,
        "nested_oof_policy_metrics": summaries,
        "full_development_joint_candidate_found": joint is not None,
        "full_development_selected_spec": selected_spec.as_dict(),
        "full_development_selected_threshold": selected_threshold,
        "full_development_selection_row": joint,
        "confirmatory_claim_permitted": False,
        "independent_lock_claim_permitted": False,
        "old_hte04_rerun": False,
        "protected_hte04_tree_sha256_before": protected_before,
        "protected_hte04_tree_sha256_after": protected_after,
    }
    write_json(reports / "run_summary.json", summary)
    manifest = {
        "schema": "OPAL_HTE05_CTRP_RETROSPECTIVE_POLICY_V2_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": summary["status"],
        "evidence_status": cfg["evidence_status"],
        "command_role": (
            "NON_EVIDENTIARY_QUICK_SMOKE"
            if quick
            else "RETROSPECTIVE_NESTED_CROSSFIT_POLICY_DEVELOPMENT"
        ),
        "config_sha256": sha256_file(config_path),
        "protocol_sha256": sha256_file(PROTOCOL),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
        "input_hashes": input_hashes,
        "protected_hte04_tree_sha256": protected_after,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "output_hashes": output_hashes(output),
    }
    write_json(reports / "manifest.json", manifest)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a reduced non-evidentiary smoke analysis.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = run(
            args.config.resolve(),
            args.output.resolve(),
            bool(args.quick),
        )
    except Exception as exc:
        print(f"HTE05 failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, default=json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
