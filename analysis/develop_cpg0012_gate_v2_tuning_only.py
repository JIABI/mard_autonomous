#!/usr/bin/env python3
"""Opened-tuning-only development of a multimodal cpg0012 gate.

This script is deliberately unable to decrypt either the certification or
final partitions.  It uses the already exposed TARGET_TUNING profiles after
the frozen v1 rule family returned TUNING_NO_GO.  Any rule developed here is
exploratory until it is separately frozen and independently certified.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from cpg0012_self_blind_pipeline import (
    apply_ood_bundle,
    build_partition_data,
    expected_units,
    fit_preprocessor,
    ood_scores,
    probability_one,
    read_exposed_shards,
    read_json,
    sha256_file,
    verify_freeze,
    write_json,
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    feature_set: str
    family: str
    parameter: float


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_metadata_features(
    expected: pd.DataFrame,
    stage_a_dir: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    registry = pd.read_csv(
        stage_a_dir / "unit_registry.csv", keep_default_na=False
    )
    roles = pd.read_csv(
        stage_a_dir / "replicate_role_manifest.csv", keep_default_na=False
    )
    wells = pd.read_csv(
        stage_a_dir / "planned_well_manifest.csv", keep_default_na=False
    )
    base = roles.loc[
        roles["replicate_role"].eq("DECISION_TIME_BASE"),
        [
            "unit_id",
            "planned_well_id",
            "assay_plate_barcode",
            "plate_map_name",
            "well_position",
        ],
    ]
    base = base.merge(
        wells[
            [
                "planned_well_id",
                "planned_concentration_mM",
                "solvent",
            ]
        ],
        on="planned_well_id",
        how="left",
        validate="one_to_one",
    )
    frame = expected[["unit_id"]].merge(
        registry[
            [
                "unit_id",
                "smiles",
                "source_name",
                "cpd_name_type",
            ]
        ],
        on="unit_id",
        how="left",
        validate="one_to_one",
    )
    frame = frame.merge(base, on="unit_id", how="left", validate="one_to_one")
    smiles = frame["smiles"].fillna("").astype(str).tolist()
    structure_vectorizer = HashingVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        n_features=512,
        alternate_sign=False,
        norm="l2",
        lowercase=False,
    )
    structure = structure_vectorizer.transform(smiles).toarray().astype(
        np.float32
    )
    metadata_tokens: list[list[str]] = []
    for row in frame.itertuples(index=False):
        well = str(row.well_position)
        row_token = well[:1] if well else ""
        col_token = well[1:] if len(well) > 1 else ""
        barcode = str(row.assay_plate_barcode)
        plate_bin = barcode[:3]
        metadata_tokens.append(
            [
                f"source={row.source_name}",
                f"name_type={row.cpd_name_type}",
                f"platemap={row.plate_map_name}",
                f"well_row={row_token}",
                f"well_col={col_token}",
                f"plate_bin={plate_bin}",
                f"solvent={row.solvent}",
            ]
        )
    metadata_hasher = FeatureHasher(
        n_features=128, input_type="string", alternate_sign=False
    )
    categorical = metadata_hasher.transform(metadata_tokens).toarray().astype(
        np.float32
    )
    concentration = pd.to_numeric(
        frame["planned_concentration_mM"], errors="coerce"
    ).to_numpy(dtype=float)
    finite = np.isfinite(concentration)
    median = float(np.nanmedian(concentration)) if finite.any() else 0.0
    concentration = np.where(finite, concentration, median)
    scale = float(np.nanmedian(np.abs(concentration - median)))
    if not math.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    concentration = np.clip((concentration - median) / scale, -10, 10)
    numeric = concentration.reshape(-1, 1).astype(np.float32)
    matrix = np.concatenate([structure, categorical, numeric], axis=1)
    manifest = {
        "structure_encoding": {
            "family": "stateless character n-gram HashingVectorizer",
            "ngram_range": [2, 5],
            "features": 512,
            "alternate_sign": False,
        },
        "metadata_encoding": {
            "family": "stateless FeatureHasher",
            "features": 128,
            "tokens": [
                "source_name",
                "cpd_name_type",
                "plate_map_name",
                "well_row",
                "well_column",
                "plate_barcode_prefix",
                "solvent",
            ],
        },
        "numeric_metadata": {
            "planned_concentration_mM": {
                "median": median,
                "mad_scale": scale,
                "clip": [-10.0, 10.0],
            }
        },
        "total_features": int(matrix.shape[1]),
        "unit_order_sha256": sha256_text(
            "\n".join(expected["unit_id"].astype(str))
        ),
    }
    return matrix, manifest


def engineered_morphology_features(matrix: np.ndarray) -> np.ndarray:
    absolute = np.abs(matrix)
    features = np.column_stack(
        [
            np.mean(matrix, axis=1),
            np.std(matrix, axis=1),
            np.mean(absolute, axis=1),
            np.sqrt(np.mean(np.square(matrix), axis=1)),
            np.quantile(absolute, 0.50, axis=1),
            np.quantile(absolute, 0.75, axis=1),
            np.quantile(absolute, 0.90, axis=1),
            np.quantile(absolute, 0.95, axis=1),
            np.mean(absolute >= 2.0, axis=1),
            np.mean(absolute >= 3.0, axis=1),
            np.max(absolute, axis=1),
        ]
    )
    return features.astype(np.float32)


def fit_predict_extra(
    train_x: np.ndarray,
    test_x: np.ndarray,
    train_truth: np.ndarray,
    train_gain: np.ndarray,
    *,
    leaf: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    common = {
        "n_estimators": 400,
        "min_samples_leaf": leaf,
        "max_features": "sqrt",
        "n_jobs": -1,
        "random_state": seed,
    }
    null_model = ExtraTreesClassifier(
        **common, class_weight="balanced", criterion="entropy"
    )
    positive_model = ExtraTreesClassifier(
        **common, class_weight="balanced", criterion="entropy"
    )
    gain_model = ExtraTreesRegressor(**common)
    null_model.fit(train_x, (train_truth == "NULL").astype(int))
    positive_model.fit(train_x, (train_truth == "POSITIVE").astype(int))
    gain_model.fit(train_x, train_gain)
    return (
        probability_one(null_model, test_x),
        probability_one(positive_model, test_x),
        gain_model.predict(test_x).astype(float),
    )


def fit_predict_linear(
    train_x: np.ndarray,
    test_x: np.ndarray,
    train_truth: np.ndarray,
    train_gain: np.ndarray,
    *,
    c_value: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_x)
    test_scaled = scaler.transform(test_x)
    common = {
        "C": c_value,
        "class_weight": "balanced",
        "max_iter": 2500,
        "solver": "liblinear",
        "random_state": seed,
    }
    null_model = LogisticRegression(**common)
    positive_model = LogisticRegression(**common)
    gain_model = Ridge(alpha=1.0 / c_value)
    null_model.fit(train_scaled, (train_truth == "NULL").astype(int))
    positive_model.fit(train_scaled, (train_truth == "POSITIVE").astype(int))
    gain_model.fit(train_scaled, train_gain)
    return (
        null_model.predict_proba(test_scaled)[:, 1],
        positive_model.predict_proba(test_scaled)[:, 1],
        gain_model.predict(test_scaled).astype(float),
    )


def crossfit_model(
    spec: ModelSpec,
    matrix: np.ndarray,
    morphology: np.ndarray,
    trainable: np.ndarray,
    truth: np.ndarray,
    gain: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = np.flatnonzero(trainable)
    x = matrix[trainable]
    morph = morphology[trainable]
    pnull = np.ones(len(matrix), dtype=float)
    ppositive = np.zeros(len(matrix), dtype=float)
    predicted_gain = np.full(len(matrix), -1.02, dtype=float)
    ood = np.ones(len(matrix), dtype=float)
    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=int(config["model_contract"]["seed"]),
    )
    for fold, (train, test) in enumerate(splitter.split(x, truth)):
        seed = int(config["model_contract"]["seed"]) + 5000 + fold
        if spec.family == "extra":
            fold_scores = fit_predict_extra(
                x[train],
                x[test],
                truth[train],
                gain[train],
                leaf=int(spec.parameter),
                seed=seed,
            )
        else:
            fold_scores = fit_predict_linear(
                x[train],
                x[test],
                truth[train],
                gain[train],
                c_value=float(spec.parameter),
                seed=seed,
            )
        target = indices[test]
        pnull[target], ppositive[target], predicted_gain[target] = fold_scores
        fold_ood, _ = ood_scores(
            morph[train],
            morph[test],
            config,
            seed + 100,
        )
        ood[target] = fold_ood
    return pnull, ppositive, predicted_gain, ood


def point_metrics(
    active: np.ndarray,
    truth: np.ndarray,
    gain: np.ndarray,
    measured: np.ndarray,
) -> dict[str, Any]:
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    ambiguous = truth == "AMBIGUOUS"
    missing = ~measured
    false = active & (null | missing)
    null_denominator = int(null.sum() + (active & missing).sum())
    positive_denominator = int(positive.sum() + ((~active) & missing).sum())
    n_active = int(active.sum())
    executed = np.zeros(len(active), dtype=float)
    executed[active] = np.where(
        measured[active] & np.isfinite(gain[active]), gain[active], -1.02
    )
    return {
        "n_active": n_active,
        "activation_coverage": float(active.mean()),
        "false_activations": int(false.sum()),
        "false_activation_rate": (
            float(false.sum() / null_denominator)
            if null_denominator
            else 1.0
        ),
        "false_discovery_proportion": (
            float(false.sum() / n_active) if n_active else 1.0
        ),
        "positive_activations": int((active & positive).sum()),
        "ambiguous_activations": int((active & ambiguous).sum()),
        "positive_sensitivity": (
            float((active & positive).sum() / positive_denominator)
            if positive_denominator
            else 0.0
        ),
        "conditional_active_mean_gain": (
            float(executed[active].mean()) if n_active else None
        ),
        "mean_executed_gain": float(executed.mean()),
    }


def point_contract(metrics: dict[str, Any]) -> bool:
    return bool(
        metrics["n_active"] >= 20
        and metrics["activation_coverage"] >= 0.02
        and metrics["false_activation_rate"] <= 0.05
        and metrics["false_discovery_proportion"] <= 0.25
        and metrics["positive_sensitivity"] >= 0.25
        and metrics["mean_executed_gain"] >= 0.005
    )


def quantile_thresholds(
    values: np.ndarray,
    *,
    direction: str,
) -> list[float]:
    finite = values[np.isfinite(values)]
    probabilities = np.linspace(0.0, 1.0, 21)
    result = set(float(value) for value in np.quantile(finite, probabilities))
    if direction == "max":
        result.add(1.0)
    else:
        result.update({-1.02, 0.0})
    return sorted(result)


def search_rules(
    model_id: str,
    pnull: np.ndarray,
    ppositive: np.ndarray,
    predicted_gain: np.ndarray,
    ood: np.ndarray,
    truth: np.ndarray,
    gain: np.ndarray,
    measured: np.ndarray,
) -> pd.DataFrame:
    trainable = measured
    pnull_grid = quantile_thresholds(pnull[trainable], direction="max")
    positive_grid = quantile_thresholds(
        ppositive[trainable], direction="min"
    )
    gain_grid = quantile_thresholds(
        predicted_gain[trainable], direction="min"
    )
    ood_grid = [0.50, 0.70, 0.85, 0.95, 1.00]
    rows: list[dict[str, Any]] = []
    complete = measured.copy()
    for pnull_max in pnull_grid:
        risk_mask = complete & (pnull <= pnull_max)
        for positive_min in positive_grid:
            positive_mask = risk_mask & (ppositive >= positive_min)
            for gain_min in gain_grid:
                value_mask = positive_mask & (predicted_gain >= gain_min)
                for ood_max in ood_grid:
                    active = value_mask & (ood <= ood_max)
                    metrics = point_metrics(
                        active, truth, gain, measured
                    )
                    rows.append(
                        {
                            "model_id": model_id,
                            "pnull_max": pnull_max,
                            "ppositive_min": positive_min,
                            "predicted_gain_min": gain_min,
                            "ood_max": ood_max,
                            **metrics,
                            "point_contract_met": point_contract(metrics),
                        }
                    )
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> int:
    started = time.time()
    verify_freeze(args.freeze, args.config, args.stage_a_dir)
    v1_status = read_json(args.v1_tuning_dir / "tuning_freeze.json")
    if v1_status.get("status") != "TUNING_NO_GO":
        raise RuntimeError("v2 development requires the recorded v1 TUNING_NO_GO")
    if v1_status.get("certification_profiles_accessed"):
        raise RuntimeError("certification was accessed before v2 development")
    if v1_status.get("final_outcome_profiles_accessed"):
        raise RuntimeError("final outcome was accessed before v2 development")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(args.config)
    profiles = read_exposed_shards(
        args.extraction_dir / "exposed/target_tuning"
    )
    expected = expected_units(args.stage_a_dir, "TARGET_TUNING")
    feature_names = read_json(
        args.extraction_dir / "feature_name_schema.json"
    )["features"]
    expanded_config = copy.deepcopy(config)
    expanded_config["preprocessing"]["maximum_selected_features"] = 512
    expanded_preprocessing = fit_preprocessor(
        profiles, feature_names, expanded_config
    )
    expanded_outcome, expanded_morphology = build_partition_data(
        profiles,
        expected,
        expanded_preprocessing,
        expanded_config,
    )
    endpoint_preprocessing = read_json(
        args.v1_tuning_dir / "preprocessing.json"
    )
    outcome, endpoint_morphology = build_partition_data(
        profiles,
        expected,
        endpoint_preprocessing,
        config,
    )
    if not outcome["unit_id"].astype(str).equals(
        expanded_outcome["unit_id"].astype(str)
    ):
        raise RuntimeError("expanded predictor matrix changed the unit order")
    measured = (
        outcome["outcome_status"].astype(str).to_numpy() == "MEASURED"
    )
    complete = (
        outcome["feature_complete"].astype(bool).to_numpy()
        & expanded_outcome["feature_complete"].astype(bool).to_numpy()
    )
    trainable = measured & complete
    truth = outcome["truth"].fillna("").astype(str).to_numpy()
    gain = pd.to_numeric(outcome["gain"], errors="coerce").to_numpy()
    metadata, metadata_manifest = build_metadata_features(
        expected, args.stage_a_dir
    )
    engineered = engineered_morphology_features(expanded_morphology)
    multimodal = np.concatenate(
        [
            expanded_morphology.astype(np.float32),
            engineered,
            metadata,
        ],
        axis=1,
    )
    feature_sets = {
        "morphology": (
            endpoint_morphology.astype(np.float32),
            endpoint_morphology.astype(np.float32),
        ),
        "multimodal": (
            multimodal,
            expanded_morphology.astype(np.float32),
        ),
    }
    specs = [
        ModelSpec("MORPH_EXTRA_LEAF8", "morphology", "extra", 8),
        ModelSpec("MULTI_EXTRA_LEAF2", "multimodal", "extra", 2),
        ModelSpec("MULTI_EXTRA_LEAF8", "multimodal", "extra", 8),
        ModelSpec("MULTI_EXTRA_LEAF20", "multimodal", "extra", 20),
        ModelSpec("MULTI_LINEAR_C0_1", "multimodal", "linear", 0.1),
        ModelSpec("MULTI_LINEAR_C1", "multimodal", "linear", 1.0),
    ]
    summaries: list[dict[str, Any]] = []
    candidate_tables: list[pd.DataFrame] = []
    for spec in specs:
        matrix, ood_morphology = feature_sets[spec.feature_set]
        model_truth = truth[trainable]
        model_gain = gain[trainable]
        pnull, ppositive, predicted_gain, ood = crossfit_model(
            spec,
            matrix,
            ood_morphology,
            trainable,
            model_truth,
            model_gain,
            config,
        )
        measured_truth = truth[trainable]
        positive_target = (measured_truth == "POSITIVE").astype(int)
        null_target = (measured_truth == "NULL").astype(int)
        summary = {
            "model_id": spec.model_id,
            "feature_set": spec.feature_set,
            "family": spec.family,
            "parameter": spec.parameter,
            "positive_auc": float(
                roc_auc_score(positive_target, ppositive[trainable])
            ),
            "positive_average_precision": float(
                average_precision_score(
                    positive_target, ppositive[trainable]
                )
            ),
            "null_auc": float(
                roc_auc_score(null_target, pnull[trainable])
            ),
            "gain_spearman": float(
                pd.Series(model_gain).corr(
                    pd.Series(predicted_gain[trainable]),
                    method="spearman",
                )
            ),
        }
        score_frame = pd.DataFrame(
            {
                "unit_id": expected["unit_id"].astype(str),
                "outcome_status": outcome["outcome_status"].astype(str),
                "truth": truth,
                "gain": gain,
                "pnull": pnull,
                "ppositive": ppositive,
                "predicted_gain": predicted_gain,
                "ood": ood,
            }
        )
        score_frame.to_csv(
            output / f"{spec.model_id.lower()}_oof.csv", index=False
        )
        candidates = search_rules(
            spec.model_id,
            pnull,
            ppositive,
            predicted_gain,
            ood,
            truth,
            gain,
            measured,
        )
        strict = candidates.loc[candidates["point_contract_met"]].copy()
        risk_pure = candidates.loc[
            (candidates["false_activation_rate"] <= 0.05)
            & (candidates["false_discovery_proportion"] <= 0.25)
        ].copy()
        summary["candidate_count"] = int(len(candidates))
        summary["strict_point_rules"] = int(len(strict))
        if len(strict):
            selected = strict.sort_values(
                [
                    "mean_executed_gain",
                    "positive_sensitivity",
                    "activation_coverage",
                    "false_discovery_proportion",
                ],
                ascending=[False, False, False, True],
                kind="mergesort",
            ).iloc[0]
            summary["best_strict_rule"] = selected.to_dict()
        else:
            summary["best_strict_rule"] = None
        if len(risk_pure):
            best_risk_pure = risk_pure.sort_values(
                [
                    "positive_sensitivity",
                    "mean_executed_gain",
                    "activation_coverage",
                ],
                ascending=False,
                kind="mergesort",
            ).iloc[0]
            summary["best_risk_pure_rule"] = best_risk_pure.to_dict()
        else:
            summary["best_risk_pure_rule"] = None
        summaries.append(summary)
        candidate_tables.append(candidates)
    combined = pd.concat(candidate_tables, ignore_index=True)
    strict_all = combined.loc[combined["point_contract_met"]].copy()
    risk_all = combined.loc[
        (combined["false_activation_rate"] <= 0.05)
        & (combined["false_discovery_proportion"] <= 0.25)
    ].copy()
    if len(strict_all):
        selected = strict_all.sort_values(
            [
                "mean_executed_gain",
                "positive_sensitivity",
                "activation_coverage",
                "false_discovery_proportion",
                "model_id",
            ],
            ascending=[False, False, False, True, True],
            kind="mergesort",
        ).iloc[0]
        status = "V2_TUNING_GO_CANDIDATE_REQUIRES_SEPARATE_FREEZE"
        selected_rule = selected.to_dict()
    else:
        status = "V2_TUNING_NO_GO"
        selected_rule = None
    if len(risk_all):
        risk_all.sort_values(
            [
                "positive_sensitivity",
                "mean_executed_gain",
                "activation_coverage",
            ],
            ascending=False,
            kind="mergesort",
        ).head(250).to_csv(
            output / "top_risk_pure_candidate_rules.csv", index=False
        )
    pd.DataFrame(summaries).drop(
        columns=["best_strict_rule", "best_risk_pure_rule"]
    ).to_csv(output / "model_summary.csv", index=False)
    write_json(
        output / "expanded_predictor_preprocessing.json",
        expanded_preprocessing,
    )
    write_json(output / "metadata_feature_manifest.json", metadata_manifest)
    result = {
        "schema": "OPAL_CPG0012_OPENED_TUNING_GATE_V2_DEVELOPMENT_V1",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "status": status,
        "evidence_status": (
            "opened TARGET_TUNING development only; not certification"
        ),
        "v1_status": v1_status["status"],
        "certification_profiles_accessed": False,
        "final_outcome_profiles_accessed": False,
        "expected_units": int(len(expected)),
        "measured_trainable_units": int(trainable.sum()),
        "missing_or_unevaluable_units": int((~trainable).sum()),
        "truth_counts": {
            key: int((truth == key).sum())
            for key in ("NULL", "AMBIGUOUS", "POSITIVE")
        },
        "feature_dimensions": {
            "fixed_endpoint_morphology": int(endpoint_morphology.shape[1]),
            "expanded_predictor_morphology": int(
                expanded_morphology.shape[1]
            ),
            "engineered_morphology": int(engineered.shape[1]),
            "structure_and_metadata": int(metadata.shape[1]),
            "multimodal_total": int(multimodal.shape[1]),
        },
        "models": summaries,
        "selected_rule": selected_rule,
        "elapsed_seconds": float(time.time() - started),
        "hashes": {
            "config_v1": sha256_file(args.config),
            "preprofile_freeze_v1": sha256_file(args.freeze),
            "v1_tuning_freeze": sha256_file(
                args.v1_tuning_dir / "tuning_freeze.json"
            ),
            "v1_tuning_ledger": sha256_file(
                args.v1_tuning_dir / "tuning_rule_ledger.csv"
            ),
            "fixed_endpoint_preprocessing": sha256_file(
                args.v1_tuning_dir / "preprocessing.json"
            ),
        },
    }
    write_json(output / "v2_tuning_development_result.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if selected_rule is not None else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--stage-a-dir", type=Path, required=True)
    parser.add_argument("--extraction-dir", type=Path, required=True)
    parser.add_argument("--v1-tuning-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
