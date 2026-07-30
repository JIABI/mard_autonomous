#!/usr/bin/env python3
"""Frozen v2 selective-authorization certification and final pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import bootstrap, t as student_t
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import HashingVectorizer

from cpg0012_self_blind_pipeline import (
    apply_ood_bundle,
    build_partition_data,
    expected_units,
    ood_scores,
    probability_one,
    read_encrypted_shards,
    read_exposed_shards,
    read_json,
    require_empty_output,
    sha256_file,
    transform_profiles,
    verify_freeze,
    write_json,
)
from opal.target_calibrated_v3.inference import (
    clopper_pearson_lower,
    clopper_pearson_upper,
    empirical_bernstein_lower_bound,
    hoeffding_lower_bound,
)


SCRIPT = Path(__file__).resolve()


class V2Error(RuntimeError):
    """Fail-closed v2 pipeline error."""


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def metadata_frame(
    expected: pd.DataFrame,
    stage_a_dir: Path,
) -> pd.DataFrame:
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
    return frame.merge(
        base, on="unit_id", how="left", validate="one_to_one"
    )


def fit_metadata_manifest(frame: pd.DataFrame) -> dict[str, Any]:
    concentration = pd.to_numeric(
        frame["planned_concentration_mM"], errors="coerce"
    ).to_numpy(dtype=float)
    finite = np.isfinite(concentration)
    median = float(np.nanmedian(concentration)) if finite.any() else 0.0
    scale = float(np.nanmedian(np.abs(concentration[finite] - median)))
    if not math.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return {
        "structure_hash_features": 512,
        "metadata_hash_features": 128,
        "structure_ngram_range": [2, 5],
        "concentration_median": median,
        "concentration_mad_scale": scale,
        "concentration_clip": [-10.0, 10.0],
        "tuning_unit_order_sha256": sha256_text(
            "\n".join(frame["unit_id"].astype(str))
        ),
    }


def transform_metadata(
    frame: pd.DataFrame,
    manifest: dict[str, Any],
) -> np.ndarray:
    structure_vectorizer = HashingVectorizer(
        analyzer="char",
        ngram_range=tuple(manifest["structure_ngram_range"]),
        n_features=int(manifest["structure_hash_features"]),
        alternate_sign=False,
        norm="l2",
        lowercase=False,
    )
    structure = structure_vectorizer.transform(
        frame["smiles"].fillna("").astype(str).tolist()
    ).toarray().astype(np.float32)
    tokens: list[list[str]] = []
    for row in frame.itertuples(index=False):
        well = str(row.well_position)
        row_token = well[:1] if well else ""
        col_token = well[1:] if len(well) > 1 else ""
        barcode = str(row.assay_plate_barcode)
        tokens.append(
            [
                f"source={row.source_name}",
                f"name_type={row.cpd_name_type}",
                f"platemap={row.plate_map_name}",
                f"well_row={row_token}",
                f"well_col={col_token}",
                f"plate_bin={barcode[:3]}",
                f"solvent={row.solvent}",
            ]
        )
    hasher = FeatureHasher(
        n_features=int(manifest["metadata_hash_features"]),
        input_type="string",
        alternate_sign=False,
    )
    categorical = hasher.transform(tokens).toarray().astype(np.float32)
    concentration = pd.to_numeric(
        frame["planned_concentration_mM"], errors="coerce"
    ).to_numpy(dtype=float)
    median = float(manifest["concentration_median"])
    scale = float(manifest["concentration_mad_scale"])
    concentration = np.where(np.isfinite(concentration), concentration, median)
    concentration = np.clip(
        (concentration - median) / scale,
        float(manifest["concentration_clip"][0]),
        float(manifest["concentration_clip"][1]),
    ).reshape(-1, 1)
    return np.concatenate(
        [structure, categorical, concentration.astype(np.float32)], axis=1
    )


def engineered_morphology(matrix: np.ndarray) -> np.ndarray:
    absolute = np.abs(matrix)
    return np.column_stack(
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
    ).astype(np.float32)


def multimodal_matrix(
    morphology: np.ndarray,
    metadata: np.ndarray,
) -> np.ndarray:
    return np.concatenate(
        [
            morphology.astype(np.float32),
            engineered_morphology(morphology),
            metadata.astype(np.float32),
        ],
        axis=1,
    )


def fit_models(
    matrix: np.ndarray,
    truth: np.ndarray,
    gain: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    predictor = config["predictor"]
    common = {
        "n_estimators": int(predictor["n_estimators"]),
        "min_samples_leaf": int(predictor["min_samples_leaf"]),
        "max_features": predictor["max_features"],
        "n_jobs": -1,
        "random_state": int(predictor["seed"]),
    }
    null_model = ExtraTreesClassifier(
        **common, class_weight="balanced", criterion="entropy"
    )
    positive_model = ExtraTreesClassifier(
        **common, class_weight="balanced", criterion="entropy"
    )
    gain_model = ExtraTreesRegressor(**common)
    null_model.fit(matrix, (truth == "NULL").astype(int))
    positive_model.fit(matrix, (truth == "POSITIVE").astype(int))
    gain_model.fit(matrix, gain)
    return {
        "null": null_model,
        "positive": positive_model,
        "gain": gain_model,
    }


def predictor_data_from_full_profiles(
    profiles: pd.DataFrame,
    expected: pd.DataFrame,
    expanded_preprocessing: dict[str, Any],
    metadata_manifest: dict[str, Any],
    v1_config: dict[str, Any],
    stage_a_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    expanded_outcome, morphology = build_partition_data(
        profiles,
        expected,
        expanded_preprocessing,
        v1_config,
    )
    complete = expanded_outcome["feature_complete"].astype(bool).to_numpy()
    metadata = transform_metadata(
        metadata_frame(expected, stage_a_dir), metadata_manifest
    )
    return multimodal_matrix(morphology, metadata), complete


def predictor_data_from_base_profiles(
    base_profiles: pd.DataFrame,
    expected: pd.DataFrame,
    expanded_preprocessing: dict[str, Any],
    metadata_manifest: dict[str, Any],
    stage_a_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if base_profiles["unit_id"].astype(str).duplicated().any():
        raise V2Error("duplicate final base profile unit_id")
    rows = base_profiles.set_index("unit_id").reindex(
        expected["unit_id"].astype(str)
    )
    complete = rows["replicate_role"].notna().to_numpy()
    morphology = transform_profiles(rows, expanded_preprocessing)
    metadata = transform_metadata(
        metadata_frame(expected, stage_a_dir), metadata_manifest
    )
    return multimodal_matrix(morphology, metadata), morphology, complete


def predict(
    matrix: np.ndarray,
    morphology: np.ndarray,
    complete: np.ndarray,
    bundle: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = np.flatnonzero(complete)
    pnull = np.ones(len(matrix), dtype=float)
    ppositive = np.zeros(len(matrix), dtype=float)
    predicted_gain = np.full(len(matrix), -1.02, dtype=float)
    ood = np.ones(len(matrix), dtype=float)
    if len(indices):
        models = bundle["models"]
        pnull[indices] = probability_one(models["null"], matrix[indices])
        ppositive[indices] = probability_one(
            models["positive"], matrix[indices]
        )
        predicted_gain[indices] = models["gain"].predict(
            matrix[indices]
        ).astype(float)
        ood[indices] = apply_ood_bundle(
            morphology[indices], bundle["ood"]
        )
    return pnull, ppositive, predicted_gain, ood


def apply_rule(
    complete: np.ndarray,
    pnull: np.ndarray,
    ppositive: np.ndarray,
    predicted_gain: np.ndarray,
    ood: np.ndarray,
    rule: dict[str, Any],
) -> np.ndarray:
    return (
        complete
        & (
            pnull
            <= float(rule["predicted_null_probability_max"])
        )
        & (
            ppositive
            >= float(rule["predicted_positive_probability_min"])
        )
        & (predicted_gain >= float(rule["predicted_gain_min"]))
        & (ood <= float(rule["ood_percentile_max"]))
    )


def bca_lower_bound(
    values: np.ndarray,
    *,
    confidence: float,
    resamples: int,
    seed: int,
) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()) if len(values) else 0.0
    if np.all(values == values[0]):
        return float(values[0])
    result = bootstrap(
        (values,),
        np.mean,
        confidence_level=confidence,
        n_resamples=resamples,
        method="BCa",
        alternative="greater",
        random_state=np.random.default_rng(seed),
        batch=500,
    )
    lower = float(result.confidence_interval.low)
    if not math.isfinite(lower):
        raise V2Error("non-finite BCa lower confidence bound")
    return lower


def t_lower_bound(values: np.ndarray, confidence: float) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()) if len(values) else 0.0
    standard_error = float(values.std(ddof=1) / math.sqrt(len(values)))
    return float(
        values.mean()
        - student_t.ppf(confidence, len(values) - 1) * standard_error
    )


def summarize(
    outcome: pd.DataFrame,
    active: np.ndarray,
    config: dict[str, Any],
    *,
    bootstrap_seed_offset: int = 0,
) -> dict[str, Any]:
    active = np.asarray(active, dtype=bool)
    truth = outcome["truth"].fillna("").astype(str).to_numpy()
    measured = outcome["outcome_status"].astype(str).eq("MEASURED").to_numpy()
    gain = pd.to_numeric(outcome["gain"], errors="coerce").to_numpy(dtype=float)
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    ambiguous = truth == "AMBIGUOUS"
    missing = ~measured
    false = active & (null | missing)
    false_count = int(false.sum())
    null_denominator = int(null.sum() + (active & missing).sum())
    positive_denominator = int(
        positive.sum() + ((~active) & missing).sum()
    )
    positive_active = int((active & positive).sum())
    n_active = int(active.sum())
    lower, upper = map(float, config["endpoint"]["gain_bounds"])
    active_gain = np.where(
        measured[active] & np.isfinite(gain[active]),
        gain[active],
        lower,
    )
    executed = np.zeros(len(outcome), dtype=float)
    executed[active] = active_gain
    contract = config["primary_contract"]
    alpha = float(contract["alpha"])
    confidence = 1.0 - alpha
    fpr_ucb = clopper_pearson_upper(
        false_count, null_denominator, alpha
    )
    fdp_ucb = clopper_pearson_upper(false_count, n_active, alpha)
    sensitivity_lcb = clopper_pearson_lower(
        positive_active, positive_denominator, alpha
    )
    value_bca_lcb = bca_lower_bound(
        executed,
        confidence=confidence,
        resamples=int(contract["bootstrap_resamples"]),
        seed=int(contract["bootstrap_seed"]) + bootstrap_seed_offset,
    )
    result = {
        "n_primary": int(len(outcome)),
        "n_active": n_active,
        "activation_coverage": float(active.mean()),
        "observed_null": int(null.sum()),
        "worst_case_null_denominator": null_denominator,
        "worst_case_false_activations": false_count,
        "false_activation_rate": (
            float(false_count / null_denominator)
            if null_denominator
            else 1.0
        ),
        "false_activation_95_ucb": fpr_ucb,
        "false_discovery_proportion": (
            float(false_count / n_active) if n_active else 1.0
        ),
        "false_discovery_95_ucb": fdp_ucb,
        "observed_positive": int(positive.sum()),
        "observed_positive_activations": positive_active,
        "positive_sensitivity": (
            float(positive_active / positive_denominator)
            if positive_denominator
            else 0.0
        ),
        "positive_sensitivity_95_lcb": sensitivity_lcb,
        "observed_ambiguous": int(ambiguous.sum()),
        "observed_ambiguous_activations": int((active & ambiguous).sum()),
        "mean_executed_gain_worst_case": float(executed.mean()),
        "executed_value_95_bca_lcb": value_bca_lcb,
        "executed_value_95_t_lcb": t_lower_bound(executed, confidence),
        "conditional_active_mean_gain_worst_case": (
            float(active_gain.mean()) if n_active else None
        ),
        "missing_fraction": float(missing.mean()),
        "fallback_fraction": float((~active).mean()),
        "additional_wells_authorized": 2 * n_active,
        "additional_fields_authorized": 12 * n_active,
        "additional_channel_images_authorized": 60 * n_active,
    }
    checks = {
        "false_activation": bool(
            fpr_ucb <= float(contract["false_activation_ucb_max"])
        ),
        "false_discovery": bool(
            fdp_ucb <= float(contract["false_discovery_ucb_max"])
        ),
        "executed_value": bool(
            value_bca_lcb
            > float(contract["executed_value_lcb_min_strict"])
        ),
        "positive_sensitivity": bool(
            sensitivity_lcb
            >= float(contract["positive_sensitivity_lcb_min"])
        ),
        "minimum_activation_count": bool(
            n_active >= int(contract["minimum_activation_count"])
        ),
        "minimum_activation_coverage": bool(
            active.mean()
            >= float(contract["minimum_activation_coverage"])
        ),
        "maximum_missing_fraction": bool(
            missing.mean() <= float(contract["maximum_missing_fraction"])
        ),
    }
    result["primary_checks"] = checks
    result["primary_contract_met"] = bool(all(checks.values()))
    strict = config["secondary_stress_test"]
    result["secondary_stress_test"] = {
        "false_activation_ucb": clopper_pearson_upper(
            false_count,
            null_denominator,
            1.0 - float(strict["false_activation_confidence"]),
        ),
        "false_discovery_ucb": clopper_pearson_upper(
            false_count,
            n_active,
            1.0 - float(strict["false_discovery_confidence"]),
        ),
        "positive_sensitivity_lcb": clopper_pearson_lower(
            positive_active,
            positive_denominator,
            1.0 - float(strict["positive_sensitivity_confidence"]),
        ),
        "executed_value_empirical_bernstein_lcb": (
            empirical_bernstein_lower_bound(
                executed,
                lower,
                upper,
                1.0 - float(strict["executed_value_confidence"]),
            )
        ),
        "executed_value_hoeffding_lcb": hoeffding_lower_bound(
            executed,
            lower,
            upper,
            1.0 - float(strict["executed_value_confidence"]),
        ),
    }
    result["secondary_stress_test_met"] = bool(
        result["secondary_stress_test"]["false_activation_ucb"]
        <= float(strict["false_activation_ucb_max"])
        and result["secondary_stress_test"]["false_discovery_ucb"]
        <= float(strict["false_discovery_ucb_max"])
        and result["secondary_stress_test"]["positive_sensitivity_lcb"]
        >= float(strict["positive_sensitivity_lcb_min"])
        and result["secondary_stress_test"][
            "executed_value_empirical_bernstein_lcb"
        ]
        >= float(strict["executed_value_empirical_bernstein_lcb_min"])
    )
    return result


def score_frame(
    expected: pd.DataFrame,
    complete: np.ndarray,
    pnull: np.ndarray,
    ppositive: np.ndarray,
    predicted_gain: np.ndarray,
    ood: np.ndarray,
    active: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unit_id": expected["unit_id"].astype(str),
            "partition": expected["partition"].astype(str),
            "feature_complete": complete,
            "predicted_null_probability": pnull,
            "predicted_positive_probability": ppositive,
            "predicted_gain": predicted_gain,
            "ood_percentile": ood,
            "opal_selective_v2_active": active,
        }
    )


def comparator_assignments(
    complete: np.ndarray,
    pnull: np.ndarray,
    predicted_gain: np.ndarray,
    ood: np.ndarray,
    active: np.ndarray,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    comparator = config["comparators"]
    rule = config["selected_rule"]
    return {
        "always_fallback": np.zeros(len(active), dtype=bool),
        "forced_activation": np.ones(len(active), dtype=bool),
        "simple_uncertainty_gate": (
            complete
            & (
                ood
                <= float(comparator["simple_uncertainty_ood_max"])
            )
            & (
                predicted_gain
                >= float(comparator["expected_net_benefit_min"])
            )
        ),
        "expected_net_benefit": (
            complete
            & (
                predicted_gain
                >= float(comparator["expected_net_benefit_min"])
            )
        ),
        "risk_only_gate": (
            complete
            & (
                pnull
                <= float(rule["predicted_null_probability_max"])
            )
            & (ood <= float(rule["ood_percentile_max"]))
        ),
        "opal_selective_v2": active,
    }


def verify_v2_freeze(
    freeze_path: Path,
    config_path: Path,
    protocol_path: Path,
    model_path: Path,
) -> dict[str, Any]:
    freeze = read_json(freeze_path)
    if freeze.get("status") != "V2_FROZEN_BEFORE_CERTIFICATION":
        raise V2Error("v2 freeze status is not sealed")
    observed = {
        "config_v2": sha256_file(config_path),
        "protocol_v2": sha256_file(protocol_path),
        "pipeline_v2": sha256_file(SCRIPT),
        "model_bundle": sha256_file(model_path),
    }
    for key, value in observed.items():
        if freeze["hashes"].get(key) != value:
            raise V2Error(f"v2 freeze hash mismatch: {key}")
    return freeze


def run_freeze(args: argparse.Namespace) -> int:
    verify_freeze(
        args.preprofile_freeze, args.v1_config, args.stage_a_dir
    )
    output = args.output.resolve()
    require_empty_output(output)
    config = read_json(args.config)
    v1_config = read_json(args.v1_config)
    development = read_json(
        args.v2_development_dir / "v2_tuning_development_result.json"
    )
    if development.get("certification_profiles_accessed"):
        raise V2Error("development record indicates certification access")
    if development.get("final_outcome_profiles_accessed"):
        raise V2Error("development record indicates final outcome access")
    v1_tuning = read_json(args.v1_tuning_dir / "tuning_freeze.json")
    if v1_tuning.get("certification_profiles_accessed"):
        raise V2Error("v1 record indicates certification access")
    if v1_tuning.get("final_outcome_profiles_accessed"):
        raise V2Error("v1 record indicates final outcome access")
    profiles = read_exposed_shards(
        args.extraction_dir / "exposed/target_tuning"
    )
    expected = expected_units(args.stage_a_dir, "TARGET_TUNING")
    endpoint_preprocessing = read_json(
        args.v1_tuning_dir / "preprocessing.json"
    )
    expanded_preprocessing = read_json(
        args.v2_development_dir
        / "expanded_predictor_preprocessing.json"
    )
    outcome, _ = build_partition_data(
        profiles,
        expected,
        endpoint_preprocessing,
        v1_config,
    )
    metadata_source = metadata_frame(expected, args.stage_a_dir)
    metadata_manifest = fit_metadata_manifest(metadata_source)
    matrix, predictor_complete = predictor_data_from_full_profiles(
        profiles,
        expected,
        expanded_preprocessing,
        metadata_manifest,
        v1_config,
        args.stage_a_dir,
    )
    if len(endpoint_preprocessing["features"]) != 256:
        raise V2Error("registered endpoint is not the frozen 256-feature endpoint")
    if len(expanded_preprocessing["features"]) != int(
        config["predictor"]["morphology_features"]
    ):
        raise V2Error("expanded morphology dimension does not match v2 config")
    if matrix.shape[1] != int(config["predictor"]["total_features"]):
        raise V2Error("multimodal predictor dimension does not match v2 config")
    measured = outcome["outcome_status"].astype(str).eq("MEASURED").to_numpy()
    trainable = measured & predictor_complete
    truth = outcome.loc[trainable, "truth"].astype(str).to_numpy()
    gain = pd.to_numeric(
        outcome.loc[trainable, "gain"], errors="raise"
    ).to_numpy(dtype=float)
    models = fit_models(matrix[trainable], truth, gain, config)
    expanded_outcome, morphology = build_partition_data(
        profiles,
        expected,
        expanded_preprocessing,
        v1_config,
    )
    _, ood_bundle = ood_scores(
        morphology[trainable],
        morphology[trainable][:1],
        v1_config,
        int(config["predictor"]["seed"]) + 100,
    )
    bundle = {
        "schema": "OPAL_CPG0012_SELECTIVE_V2_MODEL_BUNDLE",
        "models": models,
        "ood": ood_bundle,
        "endpoint_preprocessing": endpoint_preprocessing,
        "expanded_predictor_preprocessing": expanded_preprocessing,
        "metadata_manifest": metadata_manifest,
        "selected_rule": config["selected_rule"],
        "training_units": int(trainable.sum()),
    }
    model_path = output / "frozen_model_bundle.joblib"
    joblib.dump(bundle, model_path, compress=3)
    write_json(output / "metadata_manifest.json", metadata_manifest)
    oof = pd.read_csv(
        args.v2_development_dir / "multi_extra_leaf2_oof.csv",
        keep_default_na=False,
    )
    if not oof["unit_id"].astype(str).equals(
        expected["unit_id"].astype(str)
    ):
        raise V2Error("v2 OOF unit order differs from frozen tuning partition")
    rule = config["selected_rule"]
    oof_complete = oof["outcome_status"].astype(str).eq("MEASURED").to_numpy()
    oof_active = apply_rule(
        oof_complete,
        pd.to_numeric(oof["pnull"], errors="raise").to_numpy(),
        pd.to_numeric(oof["ppositive"], errors="raise").to_numpy(),
        pd.to_numeric(oof["predicted_gain"], errors="raise").to_numpy(),
        pd.to_numeric(oof["ood"], errors="raise").to_numpy(),
        rule,
    )
    tuning_outcome = oof[
        ["unit_id", "outcome_status", "truth", "gain"]
    ].copy()
    tuning_metrics = summarize(
        tuning_outcome,
        oof_active,
        config,
        bootstrap_seed_offset=0,
    )
    if not tuning_metrics["primary_contract_met"]:
        raise V2Error("selected v2 rule does not meet relaxed tuning contract")
    write_json(output / "tuning_eligibility_metrics.json", tuning_metrics)
    seal = {
        "schema": "OPAL_CPG0012_SELECTIVE_V2_FREEZE",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "status": "V2_FROZEN_BEFORE_CERTIFICATION",
        "evidence_status": (
            "contract amended after opened tuning; certification and final "
            "outcomes not accessed"
        ),
        "certification_profiles_accessed": False,
        "final_outcome_profiles_accessed": False,
        "selected_rule": rule,
        "tuning_primary_contract_met": True,
        "hashes": {
            "config_v2": sha256_file(args.config),
            "protocol_v2": sha256_file(args.protocol),
            "pipeline_v2": sha256_file(SCRIPT),
            "model_bundle": sha256_file(model_path),
            "metadata_manifest": sha256_file(
                output / "metadata_manifest.json"
            ),
            "tuning_eligibility_metrics": sha256_file(
                output / "tuning_eligibility_metrics.json"
            ),
            "preprofile_freeze_v1": sha256_file(
                args.preprofile_freeze
            ),
            "v1_config": sha256_file(args.v1_config),
            "v1_tuning_freeze": sha256_file(
                args.v1_tuning_dir / "tuning_freeze.json"
            ),
            "v2_development_result": sha256_file(
                args.v2_development_dir
                / "v2_tuning_development_result.json"
            ),
            "v2_oof": sha256_file(
                args.v2_development_dir / "multi_extra_leaf2_oof.csv"
            ),
            "extraction_manifest": sha256_file(
                args.extraction_dir / "extraction_manifest.json"
            ),
            "unit_partitions": sha256_file(
                args.stage_a_dir / "unit_partitions.csv"
            ),
        },
    }
    write_json(output / "v2_freeze.json", seal)
    print(json.dumps(seal, indent=2, sort_keys=True))
    return 0


def evaluate_comparators(
    outcome: pd.DataFrame,
    assignments: dict[str, np.ndarray],
    config: dict[str, Any],
) -> pd.DataFrame:
    rows = []
    for index, (method, active) in enumerate(assignments.items()):
        rows.append(
            {
                "method": method,
                **summarize(
                    outcome,
                    active,
                    config,
                    bootstrap_seed_offset=100 + index,
                ),
            }
        )
    return pd.DataFrame(rows)


def run_certify(args: argparse.Namespace) -> int:
    verify_freeze(
        args.preprofile_freeze, args.v1_config, args.stage_a_dir
    )
    model_path = args.freeze_dir / "frozen_model_bundle.joblib"
    freeze = verify_v2_freeze(
        args.freeze_dir / "v2_freeze.json",
        args.config,
        args.protocol,
        model_path,
    )
    if freeze.get("certification_profiles_accessed"):
        raise V2Error("freeze record already indicates certification access")
    output = args.output.resolve()
    require_empty_output(output)
    config = read_json(args.config)
    v1_config = read_json(args.v1_config)
    bundle = joblib.load(model_path)
    certification_profiles = read_encrypted_shards(
        args.extraction_dir / "sealed/target_certification",
        args.extraction_dir / "keys/certification.key",
        "TARGET_CERTIFICATION",
    )
    expected = expected_units(args.stage_a_dir, "TARGET_CERTIFICATION")
    outcome, _ = build_partition_data(
        certification_profiles,
        expected,
        bundle["endpoint_preprocessing"],
        v1_config,
    )
    matrix, complete = predictor_data_from_full_profiles(
        certification_profiles,
        expected,
        bundle["expanded_predictor_preprocessing"],
        bundle["metadata_manifest"],
        v1_config,
        args.stage_a_dir,
    )
    expanded_outcome, morphology = build_partition_data(
        certification_profiles,
        expected,
        bundle["expanded_predictor_preprocessing"],
        v1_config,
    )
    complete = complete & expanded_outcome["feature_complete"].astype(bool).to_numpy()
    pnull, ppositive, predicted_gain, ood = predict(
        matrix, morphology, complete, bundle
    )
    active = apply_rule(
        complete,
        pnull,
        ppositive,
        predicted_gain,
        ood,
        bundle["selected_rule"],
    )
    scores = score_frame(
        expected,
        complete,
        pnull,
        ppositive,
        predicted_gain,
        ood,
        active,
    )
    scores.to_csv(output / "certification_scores.csv", index=False)
    outcome.to_csv(output / "certification_outcomes.csv", index=False)
    assignments = comparator_assignments(
        complete,
        pnull,
        predicted_gain,
        ood,
        active,
        config,
    )
    comparison = evaluate_comparators(outcome, assignments, config)
    comparison.to_csv(
        output / "certification_comparator_battery.csv", index=False
    )
    primary = summarize(outcome, active, config, bootstrap_seed_offset=1)
    write_json(output / "certification_primary_metrics.json", primary)
    status = (
        "V2_CERTIFICATION_GO"
        if primary["primary_contract_met"]
        else "V2_CERTIFICATION_NO_GO"
    )
    reasons: list[str] = []
    final_preoutcome: dict[str, Any] | None = None
    if status == "V2_CERTIFICATION_GO":
        final_base = read_exposed_shards(
            args.extraction_dir / "exposed/final_lock_base"
        )
        final_expected = expected_units(args.stage_a_dir, "FINAL_LOCK")
        final_matrix, final_morphology, final_complete = (
            predictor_data_from_base_profiles(
                final_base,
                final_expected,
                bundle["expanded_predictor_preprocessing"],
                bundle["metadata_manifest"],
                args.stage_a_dir,
            )
        )
        fpnull, fppositive, fpredicted_gain, food = predict(
            final_matrix,
            final_morphology,
            final_complete,
            bundle,
        )
        final_active = apply_rule(
            final_complete,
            fpnull,
            fppositive,
            fpredicted_gain,
            food,
            bundle["selected_rule"],
        )
        final_scores = score_frame(
            final_expected,
            final_complete,
            fpnull,
            fppositive,
            fpredicted_gain,
            food,
            final_active,
        )
        final_methods = comparator_assignments(
            final_complete,
            fpnull,
            fpredicted_gain,
            food,
            final_active,
            config,
        )
        for method, method_active in final_methods.items():
            final_scores[f"{method}_active"] = method_active
        final_scores.to_csv(
            output / "final_preoutcome_scores_and_assignments.csv",
            index=False,
        )
        contract = config["primary_contract"]
        final_preoutcome = {
            "n_final_units": int(len(final_active)),
            "n_active": int(final_active.sum()),
            "activation_coverage": float(final_active.mean()),
            "base_missing_fraction": float((~final_complete).mean()),
            "minimum_activation_count": int(
                contract["minimum_activation_count"]
            ),
            "minimum_activation_coverage": float(
                contract["minimum_activation_coverage"]
            ),
            "maximum_missing_fraction": float(
                contract["maximum_missing_fraction"]
            ),
        }
        final_preoutcome["nontriviality_met"] = bool(
            final_preoutcome["n_active"]
            >= final_preoutcome["minimum_activation_count"]
            and final_preoutcome["activation_coverage"]
            >= final_preoutcome["minimum_activation_coverage"]
            and final_preoutcome["base_missing_fraction"]
            <= final_preoutcome["maximum_missing_fraction"]
        )
        if not final_preoutcome["nontriviality_met"]:
            status = "V2_FINAL_PREOUTCOME_NO_GO"
            reasons.append("FINAL_PREOUTCOME_NONTRIVIALITY_FAILED")
    else:
        reasons.append("INDEPENDENT_CERTIFICATION_FAILED")
    seal = {
        "schema": "OPAL_CPG0012_SELECTIVE_V2_CERTIFICATION_SEAL",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "status": status,
        "reasons": reasons,
        "certification_profiles_accessed_once": True,
        "final_outcome_profiles_accessed": False,
        "primary": primary,
        "final_preoutcome": final_preoutcome,
        "hashes": {
            "v2_freeze": sha256_file(
                args.freeze_dir / "v2_freeze.json"
            ),
            "model_bundle": sha256_file(model_path),
            "certification_scores": sha256_file(
                output / "certification_scores.csv"
            ),
            "certification_outcomes": sha256_file(
                output / "certification_outcomes.csv"
            ),
            "certification_primary_metrics": sha256_file(
                output / "certification_primary_metrics.json"
            ),
            "certification_comparator_battery": sha256_file(
                output / "certification_comparator_battery.csv"
            ),
        },
    }
    assignment_path = (
        output / "final_preoutcome_scores_and_assignments.csv"
    )
    if assignment_path.is_file():
        seal["hashes"]["final_preoutcome_assignments"] = sha256_file(
            assignment_path
        )
    write_json(output / "v2_certification_seal.json", seal)
    print(json.dumps(seal, indent=2, sort_keys=True))
    return (
        0
        if status == "V2_CERTIFICATION_GO"
        and final_preoutcome
        and final_preoutcome["nontriviality_met"]
        else 2
    )


def run_final(args: argparse.Namespace) -> int:
    verify_freeze(
        args.preprofile_freeze, args.v1_config, args.stage_a_dir
    )
    model_path = args.freeze_dir / "frozen_model_bundle.joblib"
    verify_v2_freeze(
        args.freeze_dir / "v2_freeze.json",
        args.config,
        args.protocol,
        model_path,
    )
    certification = read_json(
        args.certification_dir / "v2_certification_seal.json"
    )
    if certification.get("status") != "V2_CERTIFICATION_GO":
        raise V2Error("certification did not authorize final outcome access")
    if not certification.get("final_preoutcome", {}).get(
        "nontriviality_met"
    ):
        raise V2Error("final preoutcome nontriviality did not pass")
    assignment_path = (
        args.certification_dir
        / "final_preoutcome_scores_and_assignments.csv"
    )
    if (
        certification["hashes"].get("final_preoutcome_assignments")
        != sha256_file(assignment_path)
    ):
        raise V2Error("final assignment hash mismatch")
    output = args.output.resolve()
    require_empty_output(output)
    config = read_json(args.config)
    v1_config = read_json(args.v1_config)
    bundle = joblib.load(model_path)
    final_base = read_exposed_shards(
        args.extraction_dir / "exposed/final_lock_base"
    )
    final_outcome_profiles = read_encrypted_shards(
        args.extraction_dir / "sealed/final_lock_outcome",
        args.extraction_dir / "keys/final_lock.key",
        "FINAL_LOCK_OUTCOME",
    )
    profiles = pd.concat(
        [final_base, final_outcome_profiles], ignore_index=True
    )
    expected = expected_units(args.stage_a_dir, "FINAL_LOCK")
    outcome, _ = build_partition_data(
        profiles,
        expected,
        bundle["endpoint_preprocessing"],
        v1_config,
    )
    scores = pd.read_csv(assignment_path, keep_default_na=False)
    if not scores["unit_id"].astype(str).equals(
        expected["unit_id"].astype(str)
    ):
        raise V2Error("final assignment unit order mismatch")
    assignments = {
        method: scores[f"{method}_active"]
        .astype(str)
        .eq("True")
        .to_numpy()
        for method in config["comparators"]["methods"]
    }
    comparison = evaluate_comparators(outcome, assignments, config)
    comparison.to_csv(
        output / "final_comparator_battery.csv", index=False
    )
    outcome.to_csv(output / "final_outcomes.csv", index=False)
    primary = summarize(
        outcome,
        assignments["opal_selective_v2"],
        config,
        bootstrap_seed_offset=2,
    )
    write_json(output / "final_primary_metrics.json", primary)
    status = (
        "V2_FINAL_PRIMARY_CONTRACT_MET"
        if primary["primary_contract_met"]
        else "V2_FINAL_PRIMARY_CONTRACT_NOT_MET"
    )
    result = {
        "schema": "OPAL_CPG0012_SELECTIVE_V2_FINAL_RESULT",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "status": status,
        "evidence_label": config["evidence_label"],
        "primary": primary,
        "certification_primary": certification["primary"],
        "final_outcome_profiles_accessed_once": True,
        "hashes": {
            "v2_freeze": sha256_file(
                args.freeze_dir / "v2_freeze.json"
            ),
            "certification_seal": sha256_file(
                args.certification_dir / "v2_certification_seal.json"
            ),
            "final_preoutcome_assignments": sha256_file(assignment_path),
            "final_comparator_battery": sha256_file(
                output / "final_comparator_battery.csv"
            ),
            "final_outcomes": sha256_file(
                output / "final_outcomes.csv"
            ),
            "final_primary_metrics": sha256_file(
                output / "final_primary_metrics.json"
            ),
        },
    }
    write_json(output / "v2_final_result.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if primary["primary_contract_met"] else 2


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser()
    sub = main.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, required=True)
    common.add_argument("--protocol", type=Path, required=True)
    common.add_argument("--v1-config", type=Path, required=True)
    common.add_argument("--preprofile-freeze", type=Path, required=True)
    common.add_argument("--stage-a-dir", type=Path, required=True)
    common.add_argument("--extraction-dir", type=Path, required=True)

    freeze = sub.add_parser("freeze", parents=[common])
    freeze.add_argument("--v1-tuning-dir", type=Path, required=True)
    freeze.add_argument("--v2-development-dir", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.set_defaults(function=run_freeze)

    certify = sub.add_parser("certify", parents=[common])
    certify.add_argument("--freeze-dir", type=Path, required=True)
    certify.add_argument("--output", type=Path, required=True)
    certify.set_defaults(function=run_certify)

    final = sub.add_parser("final", parents=[common])
    final.add_argument("--freeze-dir", type=Path, required=True)
    final.add_argument("--certification-dir", type=Path, required=True)
    final.add_argument("--output", type=Path, required=True)
    final.set_defaults(function=run_final)
    return main


def main() -> int:
    args = parser().parse_args()
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
