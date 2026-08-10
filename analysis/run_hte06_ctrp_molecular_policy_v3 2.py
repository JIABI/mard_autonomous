#!/usr/bin/env python3
"""Retrospective nested cross-fitting for CTRP molecular policy v3.

The response ranker, action bundles, cost contract and truth margins remain
those of HTE05.  This script adds fold-fitted DepMap 24Q4 expression,
damaging/hotspot mutation and copy-number representations.  It never invokes
or mutates HTE04 and does not support an independent-lock claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.decomposition import PCA

import run_hte05_ctrp_v2_retrospective as h5


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "opal_hte06_ctrp_molecular_policy_v3.json"
PROTOCOL = (
    ROOT
    / "protocol"
    / "OPAL_HTE06_CTRP_MOLECULAR_POLICY_V3_PROTOCOL_V1.md"
)
DEFAULT_OUTPUT = (
    ROOT / "outputs" / "opal_hte06_ctrp_molecular_policy_v3_nested_cv_v1"
)
HTE05_PROTECTED = [
    ROOT / "analysis" / "run_hte05_ctrp_v2_retrospective.py",
    ROOT / "config" / "opal_hte05_ctrp_retrospective_policy_v2.json",
    ROOT
    / "protocol"
    / "OPAL_HTE05_CTRP_RETROSPECTIVE_POLICY_V2_PROTOCOL_V1.md",
    ROOT / "outputs" / "opal_hte05_ctrp_v2_retrospective_nested_cv_v1",
]

ACTION_ORDER = h5.ACTION_ORDER
ACTION_INDEX = h5.ACTION_INDEX


class HTE06Error(RuntimeError):
    """Fail-closed retrospective molecular policy-v3 error."""


@dataclass
class MolecularComponentProjection:
    modality: str
    selected_indices: np.ndarray
    selected_feature_names: list[str]
    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    pca: PCA
    output_names: list[str]
    mutation_channel_split: int | None = None
    burden_medians: np.ndarray | None = None
    burden_means: np.ndarray | None = None
    burden_scales: np.ndarray | None = None

    def transform(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float32)
        missing = (~np.isfinite(raw).any(axis=1)).astype(float)[:, None]
        selected = raw[:, self.selected_indices].astype(float, copy=True)
        selected = np.where(
            np.isfinite(selected), selected, self.medians[None, :]
        )
        selected = (selected - self.means[None, :]) / self.scales[None, :]
        pieces = [np.asarray(self.pca.transform(selected), dtype=float)]

        if self.modality == "mutation":
            if (
                self.mutation_channel_split is None
                or self.burden_medians is None
                or self.burden_means is None
                or self.burden_scales is None
            ):
                raise HTE06Error("incomplete mutation burden transform")
            split = self.mutation_channel_split
            burden = mutation_burdens(raw, split)
            burden = np.where(
                np.isfinite(burden), burden, self.burden_medians[None, :]
            )
            burden = (
                burden - self.burden_means[None, :]
            ) / self.burden_scales[None, :]
            pieces.append(burden)

        pieces.append(missing)
        result = np.concatenate(pieces, axis=1)
        if not np.isfinite(result).all():
            raise HTE06Error(
                f"non-finite projected {self.modality} features"
            )
        return result


@dataclass
class HTE06FittedPolicy:
    spec: h5.ModelSpec
    metadata_transformer: Any
    molecular_projections: dict[str, MolecularComponentProjection]
    value_model: Any
    feature_names: list[str]
    lambda_value: float


def mutation_burdens(raw: np.ndarray, split: int) -> np.ndarray:
    burdens = []
    for channel in (raw[:, :split], raw[:, split:]):
        observed = np.isfinite(channel)
        denominator = observed.sum(axis=1)
        positive = np.logical_and(observed, channel > 0).sum(axis=1)
        burden = np.divide(
            positive,
            denominator,
            out=np.full(len(raw), np.nan, dtype=float),
            where=denominator > 0,
        )
        burdens.append(burden)
    return np.column_stack(burdens)


class MolecularFeatureStore:
    """Selected CTRP rows from large DepMap matrices plus fold-fit caches."""

    def __init__(self, data: pd.DataFrame, cfg: dict[str, Any]):
        self.cfg = cfg
        self.family_ids = data["family_id"].astype(str).tolist()
        self.family_to_row = {
            family: index for index, family in enumerate(self.family_ids)
        }
        crosswalk_path = ROOT / cfg["inputs"]["depmap_crosswalk"]
        crosswalk = pd.read_csv(
            crosswalk_path, dtype=str, keep_default_na=False
        ).set_index("family_id", verify_integrity=True)
        crosswalk = crosswalk.reindex(self.family_ids)
        if crosswalk["mapping_method"].isna().any():
            raise HTE06Error("crosswalk does not cover all 623 families")
        self.model_ids = crosswalk["DepMap_ID"].astype(str).tolist()
        self.coverage = {
            "mapped": int(crosswalk["DepMap_ID"].ne("").sum()),
            "expression": int(
                crosswalk["has_expression"].str.lower().eq("true").sum()
            ),
            "mutation": int(
                crosswalk["has_mutation"].str.lower().eq("true").sum()
            ),
            "copy_number": int(
                crosswalk["has_copy_number"].str.lower().eq("true").sum()
            ),
            "all_three": int(
                crosswalk["has_all_three_modalities"]
                .str.lower()
                .eq("true")
                .sum()
            ),
        }
        self.raw: dict[str, np.ndarray] = {}
        self.feature_names: dict[str, list[str]] = {}
        self.mutation_channel_split: int | None = None
        self.projection_cache: dict[
            tuple[str, tuple[str, ...]], MolecularComponentProjection
        ] = {}
        self.transform_cache: dict[
            tuple[str, tuple[str, ...], tuple[str, ...]], np.ndarray
        ] = {}
        self._load_all()

    def _load_selected_matrix(
        self, path: Path, label: str
    ) -> tuple[np.ndarray, list[str]]:
        target_models = {item for item in self.model_ids if item}
        selected_chunks = []
        print(f"[HTE06] loading selected rows from {path.name}", flush=True)
        header = pd.read_csv(path, nrows=0)
        if len(header.columns) < 2:
            raise HTE06Error(f"invalid molecular matrix header: {path.name}")
        numeric_dtypes = {
            str(column): np.float32 for column in header.columns[1:]
        }
        for chunk in pd.read_csv(
            path,
            index_col=0,
            dtype=numeric_dtypes,
            chunksize=128,
        ):
            chunk.index = chunk.index.astype(str)
            keep = chunk.index.isin(target_models)
            if bool(keep.any()):
                selected_chunks.append(chunk.loc[keep])
        if not selected_chunks:
            raise HTE06Error(f"no selected models found in {path.name}")
        selected = pd.concat(selected_chunks, axis=0)
        if selected.index.duplicated().any():
            raise HTE06Error(f"duplicate selected model in {path.name}")
        features = [f"{label}|{column}" for column in selected.columns]
        matrix = np.full(
            (len(self.family_ids), selected.shape[1]),
            np.nan,
            dtype=np.float32,
        )
        model_to_position = {
            model_id: index for index, model_id in enumerate(selected.index)
        }
        values = selected.to_numpy(dtype=np.float32, copy=False)
        for family_index, model_id in enumerate(self.model_ids):
            position = model_to_position.get(model_id)
            if position is not None:
                matrix[family_index] = values[position]
        del selected_chunks, selected, values
        print(
            f"[HTE06] {label}: {matrix.shape[0]} families x "
            f"{matrix.shape[1]} features",
            flush=True,
        )
        return matrix, features

    def _load_all(self) -> None:
        expression, expression_names = self._load_selected_matrix(
            ROOT / self.cfg["inputs"]["expression"], "EXP"
        )
        damaging, damaging_names = self._load_selected_matrix(
            ROOT / self.cfg["inputs"]["mutation_damaging"], "DAM"
        )
        hotspot, hotspot_names = self._load_selected_matrix(
            ROOT / self.cfg["inputs"]["mutation_hotspot"], "HOT"
        )
        copy_number, copy_number_names = self._load_selected_matrix(
            ROOT / self.cfg["inputs"]["copy_number"], "CN"
        )
        self.raw["expression"] = expression
        self.feature_names["expression"] = expression_names
        self.mutation_channel_split = damaging.shape[1]
        self.raw["mutation"] = np.concatenate(
            [damaging, hotspot], axis=1
        )
        self.feature_names["mutation"] = damaging_names + hotspot_names
        self.raw["copy_number"] = copy_number
        self.feature_names["copy_number"] = copy_number_names

    def rows(self, family_ids: list[str]) -> np.ndarray:
        try:
            return np.asarray(
                [self.family_to_row[family] for family in family_ids],
                dtype=int,
            )
        except KeyError as exc:
            raise HTE06Error(f"unknown family in molecular store: {exc}") from exc

    def raw_for(self, modality: str, family_ids: list[str]) -> np.ndarray:
        return self.raw[modality][self.rows(family_ids)]

    def get_projection(
        self, modality: str, train_ids: list[str]
    ) -> MolecularComponentProjection:
        train_key = tuple(sorted(train_ids))
        key = (modality, train_key)
        if key not in self.projection_cache:
            raw_train = self.raw_for(modality, train_ids)
            self.projection_cache[key] = self._fit_projection(
                modality, raw_train, train_key
            )
        return self.projection_cache[key]

    def project(
        self,
        modality: str,
        train_ids: list[str],
        target_ids: list[str],
    ) -> tuple[np.ndarray, MolecularComponentProjection]:
        train_key = tuple(sorted(train_ids))
        target_key = tuple(target_ids)
        cache_key = (modality, train_key, target_key)
        projection = self.get_projection(modality, train_ids)
        if cache_key not in self.transform_cache:
            self.transform_cache[cache_key] = projection.transform(
                self.raw_for(modality, target_ids)
            )
        return self.transform_cache[cache_key], projection

    def _fit_projection(
        self,
        modality: str,
        raw_train: np.ndarray,
        train_key: tuple[str, ...],
    ) -> MolecularComponentProjection:
        prep = self.cfg["molecular_preprocessing"][modality]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            medians_all = np.nanmedian(raw_train, axis=0)
        medians_all = np.where(np.isfinite(medians_all), medians_all, 0.0)
        imputed = np.where(
            np.isfinite(raw_train), raw_train, medians_all[None, :]
        ).astype(np.float32, copy=False)
        variances = np.var(imputed, axis=0, dtype=np.float64)

        if modality == "mutation":
            positive_count = np.sum(imputed > 0, axis=0)
            observed_rows = np.sum(np.isfinite(raw_train), axis=0)
            positive_fraction = np.divide(
                positive_count,
                observed_rows,
                out=np.zeros_like(variances),
                where=observed_rows > 0,
            )
            eligible = np.flatnonzero(
                (
                    positive_count
                    >= int(prep["minimum_positive_training_models"])
                )
                & (
                    positive_fraction
                    <= float(prep["maximum_positive_fraction"])
                )
                & (variances > 0)
            )
            maximum = int(prep["maximum_recurrent_features"])
        else:
            eligible = np.flatnonzero(variances > 0)
            maximum = int(prep["top_variance_features"])
        if len(eligible) == 0:
            raise HTE06Error(
                f"no eligible {modality} feature in training fold"
            )
        order = np.argsort(-variances[eligible], kind="mergesort")
        selected_indices = eligible[order[: min(maximum, len(order))]]
        selected = imputed[:, selected_indices].astype(float, copy=False)
        medians = medians_all[selected_indices].astype(float)
        means = selected.mean(axis=0)
        scales = selected.std(axis=0)
        scales = np.where(scales > 0.0, scales, 1.0)
        standardized = (selected - means[None, :]) / scales[None, :]

        n_components = min(
            int(prep["principal_components"]),
            len(raw_train) - 1,
            standardized.shape[1],
        )
        if n_components < 1:
            raise HTE06Error(f"invalid {modality} PCA dimension")
        seed = h5.deterministic_seed(
            int(self.cfg["runtime"]["random_seed"]),
            "MOLECULAR_PCA",
            modality,
            hashlib.sha256("|".join(train_key).encode()).hexdigest(),
        )
        pca = PCA(
            n_components=n_components,
            svd_solver="randomized",
            random_state=seed,
        )
        pca.fit(standardized)
        output_names = [
            f"{modality}__PC{index + 1:02d}"
            for index in range(n_components)
        ]

        burden_medians = burden_means = burden_scales = None
        if modality == "mutation":
            if self.mutation_channel_split is None:
                raise HTE06Error("mutation channel split is unavailable")
            burdens = mutation_burdens(
                raw_train, self.mutation_channel_split
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                burden_medians = np.nanmedian(burdens, axis=0)
            burden_medians = np.where(
                np.isfinite(burden_medians), burden_medians, 0.0
            )
            burdens = np.where(
                np.isfinite(burdens), burdens, burden_medians[None, :]
            )
            burden_means = burdens.mean(axis=0)
            burden_scales = burdens.std(axis=0)
            burden_scales = np.where(
                burden_scales > 0.0, burden_scales, 1.0
            )
            output_names += [
                "mutation__damaging_burden",
                "mutation__hotspot_burden",
            ]
        output_names.append(f"{modality}__missing")
        return MolecularComponentProjection(
            modality=modality,
            selected_indices=selected_indices,
            selected_feature_names=[
                self.feature_names[modality][index]
                for index in selected_indices
            ],
            medians=medians,
            means=means,
            scales=scales,
            pca=pca,
            output_names=output_names,
            mutation_channel_split=(
                self.mutation_channel_split
                if modality == "mutation"
                else None
            ),
            burden_medians=burden_medians,
            burden_means=burden_means,
            burden_scales=burden_scales,
        )


STORE: MolecularFeatureStore | None = None


def require_store() -> MolecularFeatureStore:
    if STORE is None:
        raise HTE06Error("molecular feature store has not been initialized")
    return STORE


def fit_policy(
    train_data: pd.DataFrame,
    train_efficacy: np.ndarray,
    train_ranking: np.ndarray,
    spec: h5.ModelSpec,
    cfg: dict[str, Any],
    seed: int,
    quick: bool,
) -> HTE06FittedPolicy:
    store = require_store()
    feature_cfg = cfg["feature_sets"][spec.feature_set]
    metadata_frame = h5.feature_frame(train_data, feature_cfg)
    metadata_transformer = h5.make_transformer(feature_cfg)
    metadata = np.asarray(
        metadata_transformer.fit_transform(metadata_frame), dtype=float
    )
    family_ids = train_data["family_id"].astype(str).tolist()
    pieces = [metadata]
    projections: dict[str, MolecularComponentProjection] = {}
    feature_names = (
        metadata_transformer.get_feature_names_out().astype(str).tolist()
    )
    for modality in feature_cfg["molecular_modalities"]:
        projected, projection = store.project(
            modality, family_ids, family_ids
        )
        pieces.append(projected)
        projections[modality] = projection
        feature_names.extend(projection.output_names)
    matrix = np.concatenate(pieces, axis=1)
    if not np.isfinite(matrix).all():
        raise HTE06Error("non-finite training policy matrix")
    train_values = h5.capacity_values(train_efficacy, train_ranking, cfg)
    value_model = h5.make_model(
        spec, cfg, h5.deterministic_seed(seed, spec.spec_id, "value"), quick
    )
    value_model.fit(matrix, train_values)
    return HTE06FittedPolicy(
        spec=spec,
        metadata_transformer=metadata_transformer,
        molecular_projections=projections,
        value_model=value_model,
        feature_names=feature_names,
        lambda_value=float(cfg["actions"]["lambda"]),
    )


def predict_policy(
    fitted: HTE06FittedPolicy,
    test_data: pd.DataFrame,
    test_efficacy: np.ndarray,
    test_ranking: np.ndarray,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    store = require_store()
    feature_cfg = cfg["feature_sets"][fitted.spec.feature_set]
    metadata = np.asarray(
        fitted.metadata_transformer.transform(
            h5.feature_frame(test_data, feature_cfg)
        ),
        dtype=float,
    )
    target_ids = test_data["family_id"].astype(str).tolist()
    pieces = [metadata]
    for modality in feature_cfg["molecular_modalities"]:
        projection = fitted.molecular_projections[modality]
        pieces.append(
            projection.transform(store.raw_for(modality, target_ids))
        )
    matrix = np.concatenate(pieces, axis=1)
    actual_values = h5.capacity_values(test_efficacy, test_ranking, cfg)
    predicted_values = np.asarray(
        fitted.value_model.predict(matrix), dtype=float
    )
    if (
        predicted_values.shape != actual_values.shape
        or not np.isfinite(predicted_values).all()
    ):
        raise HTE06Error("invalid molecular action-value predictions")

    fixed_index = ACTION_INDEX[cfg["actions"]["fixed_comparator"]]
    g0 = float(cfg["truth_strata"]["g0"])
    g1 = float(cfg["truth_strata"]["g1"])
    tolerance = float(cfg["truth_strata"]["floating_tolerance"])
    rows: list[dict[str, Any]] = []
    for index, family in enumerate(target_ids):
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
        if headroom <= g0 + tolerance:
            truth = "NULL"
        elif headroom >= g1 - tolerance:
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


def model_specs(
    cfg: dict[str, Any], quick: bool
) -> list[h5.ModelSpec]:
    specs = h5.model_specs(cfg, quick=False)
    if quick:
        keep = {
            "META_ONLY_CONTROL__ridge__alpha_10p0",
            (
                "META_ALL_MOLECULAR__extra_trees__"
                "min_samples_leaf_15p0"
            ),
        }
        specs = [spec for spec in specs if spec.spec_id in keep]
    if not specs:
        raise HTE06Error("empty HTE06 model grid")
    return specs


def rename_v3_policy(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row["policy"] == "OPAL-v2 joint development gate":
            row["policy"] = "OPAL-v3 molecular joint development gate"


def output_hashes(output: Path) -> dict[str, str]:
    result = {}
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        relative = str(path.relative_to(output))
        if relative == "reports/manifest.json":
            continue
        result[relative] = h5.sha256_file(path)
    return result


def run(config_path: Path, output: Path, quick: bool) -> dict[str, Any]:
    global STORE
    if output.exists():
        raise HTE06Error(
            f"refusing to overwrite existing versioned output: {output}"
        )
    cfg = h5.read_json(config_path)
    if cfg["governance"]["old_hte04_runner_permitted"] is not False:
        raise HTE06Error("config does not prohibit the old HTE04 runner")
    if cfg["reporting"]["confirmatory_claim_permitted"] is not False:
        raise HTE06Error("retrospective HTE06 improperly permits confirmation")
    if sklearn.__version__ != cfg["runtime"]["required_sklearn_version"]:
        raise HTE06Error(
            f"scikit-learn version drift: {sklearn.__version__} "
            f"!= {cfg['runtime']['required_sklearn_version']}"
        )
    hte04_before = h5.tree_hash(h5.HTE04_PROTECTED)
    hte05_before = h5.tree_hash(HTE05_PROTECTED)

    data, efficacy, ranking, panel_ids, input_hashes = h5.load_data(cfg)
    STORE = MolecularFeatureStore(data, cfg)
    specs = model_specs(cfg, quick)

    original_fit = h5.fit_policy
    original_predict = h5.predict_policy
    h5.fit_policy = fit_policy
    h5.predict_policy = predict_policy
    try:
        family_rows, selection_rows, inner_ledger = (
            h5.nested_outer_evaluation(
                data, efficacy, ranking, specs, cfg, quick
            )
        )
        rename_v3_policy(family_rows)
        summaries = []
        for policy in cfg["reporting"]["comparators"]:
            rows = [row for row in family_rows if row["policy"] == policy]
            if len(rows) != len(data):
                raise HTE06Error(
                    f"nested result incomplete for comparator {policy}"
                )
            summaries.append(h5.summarize_policy_rows(rows, cfg))

        joint, shared, full_ledger, full_predictions = (
            h5.full_development_selection(
                data, efficacy, ranking, specs, cfg, quick
            )
        )
        lookup = h5.spec_lookup(specs)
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
            h5.deterministic_seed(
                int(cfg["runtime"]["random_seed"]),
                "FULL_FIT",
                selected_spec.spec_id,
            ),
            quick,
        )
    finally:
        h5.fit_policy = original_fit
        h5.predict_policy = original_predict

    raw = output / "raw"
    reports = output / "reports"
    models = output / "models"
    raw.mkdir(parents=True, exist_ok=False)
    reports.mkdir(parents=True, exist_ok=False)
    models.mkdir(parents=True, exist_ok=False)
    h5.write_csv(raw / "nested_oof_policy_family_results.csv", family_rows)
    h5.write_csv(raw / "outer_fold_selection.csv", selection_rows)
    h5.write_csv(raw / "inner_candidate_threshold_ledger.csv", inner_ledger)
    h5.write_csv(raw / "full_development_candidate_ledger.csv", full_ledger)
    full_predictions.to_csv(
        raw / "full_development_selected_spec_oof_predictions.csv",
        index=False,
    )
    h5.write_json(reports / "nested_oof_policy_metrics.json", summaries)
    h5.write_csv(
        reports / "nested_oof_policy_metrics.csv",
        [h5.flatten_summary(summary) for summary in summaries],
    )

    model_path = models / "policy_v3_molecular_development_candidate.joblib"
    joblib.dump(
        {
            "evidence_status": cfg["evidence_status"],
            "spec": selected_spec.as_dict(),
            "selected_threshold": selected_threshold,
            "joint_development_candidate_found": joint is not None,
            "metadata_transformer": fitted.metadata_transformer,
            "molecular_projections": fitted.molecular_projections,
            "value_model": fitted.value_model,
            "feature_names": fitted.feature_names,
            "frozen_v1_response_ranker_bundle_path": cfg["inputs"][
                "frozen_v1_response_ranker_bundle"
            ],
            "frozen_v1_response_ranker_bundle_sha256": input_hashes[
                "frozen_v1_response_ranker_bundle"
            ],
            "depmap_release": cfg["molecular_preprocessing"]["release"],
            "depmap_doi": cfg["molecular_preprocessing"]["doi"],
            "depmap_crosswalk_sha256": input_hashes["depmap_crosswalk"],
            "panel_ids": panel_ids,
            "action_order": ACTION_ORDER,
            "fixed_comparator": cfg["actions"]["fixed_comparator"],
            "lambda": cfg["actions"]["lambda"],
            "config_sha256": h5.sha256_file(config_path),
            "protocol_sha256": h5.sha256_file(PROTOCOL),
        },
        model_path,
    )

    hte04_after = h5.tree_hash(h5.HTE04_PROTECTED)
    hte05_after = h5.tree_hash(HTE05_PROTECTED)
    if hte04_after != hte04_before:
        raise HTE06Error("protected HTE04 history changed during HTE06")
    if hte05_after != hte05_before:
        raise HTE06Error("protected HTE05 history changed during HTE06")

    summary = {
        "schema": "OPAL_HTE06_CTRP_MOLECULAR_POLICY_V3_SUMMARY_V1",
        "status": (
            "RETROSPECTIVE_MOLECULAR_POLICY_V3_CANDIDATE_SELECTED"
            if joint is not None
            else "NO_JOINTLY_ELIGIBLE_MOLECULAR_POLICY_V3_ALWAYS_K2"
        ),
        "evidence_status": cfg["evidence_status"],
        "quick_smoke": quick,
        "n_families": len(data),
        "original_partition_counts": data["partition"].value_counts().to_dict(),
        "molecular_release": cfg["molecular_preprocessing"]["release"],
        "molecular_doi": cfg["molecular_preprocessing"]["doi"],
        "molecular_coverage": require_store().coverage,
        "panel_ids": panel_ids,
        "model_grid_size": len(specs),
        "nested_outer_selections": selection_rows,
        "nested_oof_policy_metrics": summaries,
        "full_development_joint_candidate_found": joint is not None,
        "full_development_selected_spec": selected_spec.as_dict(),
        "full_development_selected_modalities": cfg["feature_sets"][
            selected_spec.feature_set
        ]["molecular_modalities"],
        "full_development_selected_threshold": selected_threshold,
        "full_development_selection_row": joint,
        "confirmatory_claim_permitted": False,
        "independent_lock_claim_permitted": False,
        "old_hte04_rerun": False,
        "protected_hte04_tree_sha256_before": hte04_before,
        "protected_hte04_tree_sha256_after": hte04_after,
        "protected_hte05_tree_sha256_before": hte05_before,
        "protected_hte05_tree_sha256_after": hte05_after,
    }
    h5.write_json(reports / "run_summary.json", summary)
    manifest = {
        "schema": "OPAL_HTE06_CTRP_MOLECULAR_POLICY_V3_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": summary["status"],
        "evidence_status": cfg["evidence_status"],
        "command_role": (
            "NON_EVIDENTIARY_QUICK_SMOKE"
            if quick
            else "RETROSPECTIVE_NESTED_CROSSFIT_MOLECULAR_POLICY_DEVELOPMENT"
        ),
        "config_sha256": h5.sha256_file(config_path),
        "protocol_sha256": h5.sha256_file(PROTOCOL),
        "implementation_sha256": h5.sha256_file(Path(__file__).resolve()),
        "input_hashes": input_hashes,
        "protected_hte04_tree_sha256": hte04_after,
        "protected_hte05_tree_sha256": hte05_after,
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
    h5.write_json(reports / "manifest.json", manifest)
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
        print(
            f"HTE06 failure: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(summary, indent=2, default=h5.json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
