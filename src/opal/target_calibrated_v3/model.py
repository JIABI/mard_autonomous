"""Outcome-separated two-part expected-net-benefit score model for OPAL v3."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .common import (
    V3ContractError,
    canonical_token,
    parse_bool,
    read_json,
    sha256_file,
    write_json,
)
from .inference import truth_from_net_gain


MODEL_SPEC_SCHEMA = "OPAL_V3_MODEL_FEATURE_SPEC_V1"
DEVELOPMENT_BASE_COLUMNS = {"unit_id", "dataset", "truth", "gain"}
TARGET_BASE_COLUMNS = {"unit_id", "partition", "feature_complete"}


def _validate_spec(
    spec: dict[str, Any], cfg: dict[str, Any]
) -> tuple[list[str], list[str]]:
    if spec.get("schema") != MODEL_SPEC_SCHEMA:
        raise V3ContractError("invalid v3 model feature spec")
    numeric = [str(item) for item in spec.get("numeric_features", [])]
    categorical = [str(item) for item in spec.get("categorical_features", [])]
    if not numeric and not categorical:
        raise V3ContractError("model feature allowlist is empty")
    if len(set([*numeric, *categorical])) != len([*numeric, *categorical]):
        raise V3ContractError("duplicate or cross-typed model feature")
    forbidden = {
        canonical_token(item)
        for item in cfg["schema_lock"]["forbidden_column_tokens"]
    }
    violations = [
        column
        for column in [*numeric, *categorical]
        if any(
            canonical_token(column) == token
            or canonical_token(column).startswith(f"{token}_")
            or f"_{token}_" in f"_{canonical_token(column)}_"
            for token in forbidden
        )
    ]
    if violations:
        raise V3ContractError(
            f"outcome-derived fields entered feature allowlist: {violations}"
        )
    if not parse_bool(
        spec.get("all_features_available_before_decision", False),
        label="all_features_available_before_decision",
    ):
        raise V3ContractError("feature spec lacks decision-time attestation")
    return numeric, categorical


def _make_transformer(
    numeric: list[str], categorical: list[str]
) -> ColumnTransformer:
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="median", keep_empty_features=True
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=2,
                    sparse_output=False,
                ),
                categorical,
            )
        )
    return ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )


def _feature_frame(
    data: pd.DataFrame, numeric: list[str], categorical: list[str]
) -> pd.DataFrame:
    frame = data[[*numeric, *categorical]].copy()
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in categorical:
        frame[column] = (
            frame[column].fillna("").astype(str).replace("", "<MISSING>")
        )
    return frame


def _positive_probability(model: Any, matrix: np.ndarray) -> np.ndarray:
    classes = [int(item) for item in model.classes_]
    if 1 not in classes:
        return np.zeros(len(matrix), dtype=float)
    probabilities = np.asarray(model.predict_proba(matrix), dtype=float)
    return probabilities[:, classes.index(1)]


def _classifier(
    matrix: np.ndarray,
    labels: np.ndarray,
    cfg: dict[str, Any],
    *,
    seed_offset: int,
) -> Any:
    model_cfg = cfg["model_contract"]
    if len(np.unique(labels)) < 2:
        return DummyClassifier(strategy="constant", constant=int(labels[0])).fit(
            matrix, labels
        )
    return ExtraTreesClassifier(
        n_estimators=int(model_cfg["n_estimators"]),
        min_samples_leaf=int(model_cfg["min_samples_leaf"]),
        max_features=model_cfg["max_features"],
        class_weight="balanced",
        criterion="entropy",
        random_state=int(model_cfg["seed"]) + seed_offset,
        n_jobs=-1,
    ).fit(matrix, labels)


def _regressor(
    matrix: np.ndarray,
    values: np.ndarray,
    cfg: dict[str, Any],
    *,
    seed_offset: int,
) -> Any:
    model_cfg = cfg["model_contract"]
    if len(values) < max(5, int(model_cfg["min_samples_leaf"])):
        return DummyRegressor(strategy="mean").fit(matrix, values)
    return ExtraTreesRegressor(
        n_estimators=int(model_cfg["n_estimators"]),
        min_samples_leaf=int(model_cfg["min_samples_leaf"]),
        max_features=model_cfg["max_features"],
        criterion="squared_error",
        random_state=int(model_cfg["seed"]) + seed_offset,
        n_jobs=-1,
    ).fit(matrix, values)


def fit_development_model(
    development_path: Path,
    feature_spec_path: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Fit only on explicitly opened development outcomes."""
    development_path = development_path.resolve()
    feature_spec_path = feature_spec_path.resolve()
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise V3ContractError(f"refusing to overwrite non-empty output: {output_dir}")
    cfg = read_json(config_path)
    spec = read_json(feature_spec_path)
    numeric, categorical = _validate_spec(spec, cfg)
    development = pd.read_csv(development_path, keep_default_na=False)
    expected = DEVELOPMENT_BASE_COLUMNS | set(numeric) | set(categorical)
    if set(development.columns) != expected:
        raise V3ContractError(
            "development model table does not exactly match the feature allowlist"
        )
    if development["unit_id"].astype(str).duplicated().any():
        raise V3ContractError("duplicate development unit_id")
    allowed_datasets = set(
        cfg["model_contract"]["development_datasets_allowed"]
    )
    if not set(development["dataset"].astype(str)).issubset(allowed_datasets):
        raise V3ContractError("unregistered development dataset")
    truth = (
        development["truth"].astype(str).str.strip().str.upper().to_numpy()
    )
    if not set(truth).issubset({"NULL", "POSITIVE", "AMBIGUOUS"}):
        raise V3ContractError("invalid development truth stratum")
    gains = pd.to_numeric(development["gain"], errors="raise").to_numpy(
        dtype=float
    )
    if not np.isfinite(gains).all():
        raise V3ContractError("development gain is not finite")
    lower, upper = [
        float(item) for item in cfg["joint_contract"]["executed_gain_bounds"]
    ]
    if gains.min() < lower - 1e-12 or gains.max() > upper + 1e-12:
        raise V3ContractError(
            "development gain violates the v3 bounded endpoint"
        )
    outcome_contract = cfg["outcome_contract"]
    expected_truth = np.asarray(
        [
            truth_from_net_gain(
                value,
                float(outcome_contract["null_gain_upper_inclusive"]),
                float(outcome_contract["positive_gain_lower_inclusive"]),
            )
            for value in gains
        ],
        dtype=str,
    )
    if not np.array_equal(truth, expected_truth):
        raise V3ContractError(
            "development truth stratum does not match the frozen net-gain rule"
        )
    frame = _feature_frame(development, numeric, categorical)
    transformer = _make_transformer(numeric, categorical)
    matrix = np.asarray(transformer.fit_transform(frame), dtype=float)
    null_labels = (truth == "NULL").astype(int)
    margin = float(outcome_contract["positive_gain_lower_inclusive"])
    if margin != float(cfg["model_contract"]["strict_positive_gain_margin"]):
        raise V3ContractError(
            "model positive-gain margin disagrees with the outcome contract"
        )
    positive_gain = (gains >= margin).astype(int)
    null_model = _classifier(matrix, null_labels, cfg, seed_offset=1)
    positive_gain_model = _classifier(
        matrix, positive_gain, cfg, seed_offset=2
    )
    positive_index = positive_gain == 1
    nonpositive_index = ~positive_index
    if not positive_index.any() or not nonpositive_index.any():
        raise V3ContractError(
            "two-part ENB model requires positive and non-positive gain examples"
        )
    positive_magnitude_model = _regressor(
        matrix[positive_index],
        gains[positive_index],
        cfg,
        seed_offset=3,
    )
    nonpositive_magnitude_model = _regressor(
        matrix[nonpositive_index],
        gains[nonpositive_index],
        cfg,
        seed_offset=4,
    )
    components = min(
        int(cfg["model_contract"]["ood_pca_components"]),
        matrix.shape[0] - 1,
        matrix.shape[1],
    )
    if components < 1:
        raise V3ContractError("insufficient development matrix for OOD model")
    pca = PCA(
        n_components=components,
        random_state=int(cfg["model_contract"]["seed"]) + 5,
    )
    projected = pca.fit_transform(matrix)
    neighbours = min(
        int(cfg["model_contract"]["ood_neighbours"]) + 1,
        len(projected),
    )
    neighbour_model = NearestNeighbors(n_neighbors=neighbours).fit(projected)
    distances = neighbour_model.kneighbors(
        projected, return_distance=True
    )[0]
    reference_distances = np.sort(distances[:, 1:].mean(axis=1))
    bundle = {
        "schema": "OPAL_V3_TWO_PART_ENB_MODEL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "transformer": transformer,
        "null_model": null_model,
        "positive_gain_model": positive_gain_model,
        "positive_magnitude_model": positive_magnitude_model,
        "nonpositive_magnitude_model": nonpositive_magnitude_model,
        "ood_pca": pca,
        "ood_neighbour_model": neighbour_model,
        "ood_reference_distances": reference_distances,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "strict_positive_gain_margin": margin,
        "development_outcomes_used": True,
        "target_outcomes_used": False,
        "config_sha256": sha256_file(config_path),
        "feature_spec_sha256": sha256_file(feature_spec_path),
        "development_sha256": sha256_file(development_path),
        "sklearn_version": sklearn.__version__,
    }
    output_dir.mkdir(parents=True)
    bundle_path = output_dir / "v3_two_part_enb_model.joblib"
    result_path = output_dir / "development_model_result.json"
    seal_path = output_dir / "development_model_seal.json"
    joblib.dump(bundle, bundle_path)
    result = {
        "schema": "OPAL_V3_DEVELOPMENT_MODEL_RESULT_V1",
        "status": "DEVELOPMENT_MODEL_FIT",
        "n_development": len(development),
        "n_null": int(null_labels.sum()),
        "n_strict_positive_gain": int(positive_gain.sum()),
        "n_nonpositive_gain": int(nonpositive_index.sum()),
        "target_outcomes_used": False,
        "confirmatory_evidence_created": False,
    }
    write_json(result_path, result)
    seal = {
        "schema": "OPAL_V3_DEVELOPMENT_MODEL_SEAL_V1",
        "status": "DEVELOPMENT_ONLY",
        "hashes": {
            "config": sha256_file(config_path),
            "feature_spec": sha256_file(feature_spec_path),
            "development": sha256_file(development_path),
            "implementation": sha256_file(Path(__file__).resolve()),
            "model_bundle": sha256_file(bundle_path),
            "result": sha256_file(result_path),
        },
    }
    write_json(seal_path, seal)
    result["model_bundle_sha256"] = sha256_file(bundle_path)
    result["model_seal_sha256"] = sha256_file(seal_path)
    return result


def score_target_observables(
    model_path: Path,
    target_observables_path: Path,
    feature_spec_path: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Score target observables without accepting any target outcome column."""
    model_path = model_path.resolve()
    target_observables_path = target_observables_path.resolve()
    feature_spec_path = feature_spec_path.resolve()
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise V3ContractError(f"refusing to overwrite non-empty output: {output_dir}")
    cfg = read_json(config_path)
    spec = read_json(feature_spec_path)
    numeric, categorical = _validate_spec(spec, cfg)
    target = pd.read_csv(target_observables_path, keep_default_na=False)
    expected = TARGET_BASE_COLUMNS | set(numeric) | set(categorical)
    if set(target.columns) != expected:
        raise V3ContractError(
            "target observable table has extra, missing or outcome-derived columns"
        )
    if target["unit_id"].astype(str).duplicated().any():
        raise V3ContractError("duplicate target observable unit_id")
    bundle = joblib.load(model_path)
    if (
        bundle.get("schema") != "OPAL_V3_TWO_PART_ENB_MODEL_V1"
        or bundle.get("target_outcomes_used")
        or bundle.get("config_sha256") != sha256_file(config_path)
        or bundle.get("feature_spec_sha256") != sha256_file(feature_spec_path)
        or bundle.get("numeric_features") != numeric
        or bundle.get("categorical_features") != categorical
    ):
        raise V3ContractError("development model hash/schema chain failed")
    feature_complete = np.asarray(
        [
            parse_bool(value, label="feature_complete")
            for value in target["feature_complete"]
        ],
        dtype=bool,
    )
    frame = _feature_frame(target, numeric, categorical)
    matrix = np.asarray(bundle["transformer"].transform(frame), dtype=float)
    predicted_null = _positive_probability(bundle["null_model"], matrix)
    predicted_positive_gain = _positive_probability(
        bundle["positive_gain_model"], matrix
    )
    predicted_positive_magnitude = np.asarray(
        bundle["positive_magnitude_model"].predict(matrix), dtype=float
    )
    predicted_nonpositive_magnitude = np.asarray(
        bundle["nonpositive_magnitude_model"].predict(matrix), dtype=float
    )
    predicted_enb = (
        predicted_positive_gain * predicted_positive_magnitude
        + (1.0 - predicted_positive_gain) * predicted_nonpositive_magnitude
    )
    projected = bundle["ood_pca"].transform(matrix)
    neighbours = min(
        int(cfg["model_contract"]["ood_neighbours"]),
        len(bundle["ood_reference_distances"]),
    )
    distances = bundle["ood_neighbour_model"].kneighbors(
        projected, n_neighbors=neighbours, return_distance=True
    )[0].mean(axis=1)
    reference = np.asarray(bundle["ood_reference_distances"], dtype=float)
    ood = np.searchsorted(reference, distances, side="right") / len(reference)
    scores = pd.DataFrame(
        {
            "unit_id": target["unit_id"].astype(str),
            "partition": target["partition"].astype(str),
            "feature_complete": feature_complete,
            "predicted_null_probability": predicted_null,
            "predicted_net_benefit": predicted_enb,
            "ood_percentile": ood,
        }
    )
    output_dir.mkdir(parents=True)
    score_path = output_dir / "target_decision_time_scores.csv"
    result_path = output_dir / "target_scoring_result.json"
    seal_path = output_dir / "target_scoring_seal.json"
    scores.to_csv(score_path, index=False)
    result = {
        "schema": "OPAL_V3_TARGET_SCORING_RESULT_V1",
        "status": "TARGET_OBSERVABLES_SCORED",
        "n_units": len(scores),
        "partition_counts": scores["partition"].value_counts().to_dict(),
        "n_feature_complete": int(feature_complete.sum()),
        "target_outcomes_used": False,
        "truth_strata_used": False,
    }
    write_json(result_path, result)
    seal = {
        "schema": "OPAL_V3_TARGET_SCORING_SEAL_V1",
        "status": "OUTCOME_FREE",
        "hashes": {
            "config": sha256_file(config_path),
            "feature_spec": sha256_file(feature_spec_path),
            "model_bundle": sha256_file(model_path),
            "target_observables": sha256_file(target_observables_path),
            "implementation": sha256_file(Path(__file__).resolve()),
            "scores": sha256_file(score_path),
            "result": sha256_file(result_path),
        },
    }
    write_json(seal_path, seal)
    result["score_sha256"] = sha256_file(score_path)
    result["score_seal_sha256"] = sha256_file(seal_path)
    return result
