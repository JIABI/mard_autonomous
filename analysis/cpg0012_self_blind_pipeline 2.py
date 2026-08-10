#!/usr/bin/env python3
"""Frozen cpg0012 adaptive-replicate self-blind evaluation pipeline."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from scipy.stats import beta as beta_distribution
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opal.target_calibrated_v3.calibration import (  # noqa: E402
    AuthorizationRule,
    apply_rule,
    select_rule,
    summarize_rule,
)
from opal.target_calibrated_v3.inference import (  # noqa: E402
    clopper_pearson_lower,
    clopper_pearson_upper,
    empirical_bernstein_lower_bound,
    hoeffding_lower_bound,
    truth_from_net_gain,
)


ARCHIVE_URL = (
    "https://cellpainting-gallery.s3.amazonaws.com/"
    "cpg0012-wawer-bioactivecompoundprofiling/broad/workspace/"
    "gigascience_profiles/CDRP.tar.gz"
)
MAGIC = b"OPALCPG1"
ROLES = [
    "DECISION_TIME_BASE",
    "AUTHORIZED_INCREMENT_1",
    "AUTHORIZED_INCREMENT_2",
    "HELDOUT_VERIFIER",
]


class PipelineError(RuntimeError):
    """Fail-closed cpg0012 pipeline error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PipelineError(f"expected JSON object: {path}")
    return value


def require_empty_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise PipelineError(f"refusing to overwrite non-empty output: {path}")
    path.mkdir(parents=True, exist_ok=True)


def verify_freeze(freeze_path: Path, config_path: Path, stage_a_dir: Path) -> None:
    freeze = read_json(freeze_path)
    if freeze.get("status") != "PRE_PROFILE_FREEZE_SEALED":
        raise PipelineError("pre-profile freeze is not sealed")
    expected = freeze["hashes"]
    observed = {
        "config": sha256_file(config_path),
        "stage_a_design_seal": sha256_file(stage_a_dir / "stage_a_design_seal.json"),
        "replicate_role_manifest": sha256_file(
            stage_a_dir / "replicate_role_manifest.csv"
        ),
        "unit_partitions": sha256_file(stage_a_dir / "unit_partitions.csv"),
        "pipeline": sha256_file(Path(__file__).resolve()),
    }
    if any(expected.get(key) != value for key, value in observed.items()):
        raise PipelineError("pre-profile freeze hash mismatch")


def normalize_well(value: Any) -> str:
    token = str(value).strip().upper().replace("-", "")
    match = re.fullmatch(r"([A-P])0*([1-9]|1[0-9]|2[0-4])", token)
    if not match:
        return token
    return f"{match.group(1)}{int(match.group(2)):02d}"


def download_archive(args: argparse.Namespace) -> int:
    config = read_json(args.config)
    verify_freeze(args.freeze, args.config, args.stage_a_dir)
    destination = args.destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_size = int(config["profile_extraction"]["archive_size"])
    expected_md5 = str(config["profile_extraction"]["archive_etag"])
    if destination.is_file():
        if destination.stat().st_size != expected_size:
            raise PipelineError("existing archive has unexpected size")
        if md5_file(destination) != expected_md5:
            raise PipelineError("existing archive ETag/MD5 mismatch")
    else:
        temporary = destination.with_suffix(destination.suffix + ".partial")
        request = urllib.request.Request(
            ARCHIVE_URL,
            headers={"User-Agent": "OPAL-cpg0012-frozen-download/1.0"},
        )
        digest_md5 = hashlib.md5()
        digest_sha = hashlib.sha256()
        size = 0
        with urllib.request.urlopen(request, timeout=120) as response:
            with temporary.open("wb") as handle:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    handle.write(block)
                    digest_md5.update(block)
                    digest_sha.update(block)
                    size += len(block)
        if size != expected_size or digest_md5.hexdigest() != expected_md5:
            raise PipelineError(
                f"downloaded archive mismatch: size={size}, md5={digest_md5.hexdigest()}"
            )
        temporary.replace(destination)
    result = {
        "schema": "OPAL_CPG0012_ARCHIVE_DOWNLOAD_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "object_url": ARCHIVE_URL,
        "path": str(destination),
        "size": destination.stat().st_size,
        "md5": md5_file(destination),
        "sha256": sha256_file(destination),
        "profile_values_inspected_by_download_step": False,
        "freeze_sha256": sha256_file(args.freeze),
    }
    write_json(destination.parent / "archive_download_manifest.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def encrypt_bytes(payload: bytes, key: bytes, aad: bytes) -> bytes:
    nonce = os.urandom(12)
    return MAGIC + nonce + AESGCM(key).encrypt(nonce, payload, aad)


def decrypt_bytes(payload: bytes, key: bytes, aad: bytes) -> bytes:
    if not payload.startswith(MAGIC) or len(payload) < len(MAGIC) + 12 + 16:
        raise PipelineError("invalid encrypted shard")
    offset = len(MAGIC)
    nonce = payload[offset : offset + 12]
    ciphertext = payload[offset + 12 :]
    return AESGCM(key).decrypt(nonce, ciphertext, aad)


def frame_to_parquet_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False, compression="zstd")
    return buffer.getvalue()


def parquet_bytes_to_frame(payload: bytes) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(payload))


def name_allowed_features(columns: list[str], config: dict[str, Any]) -> list[str]:
    contract = config["profile_extraction"]
    prefixes = tuple(contract["feature_prefix_allowlist"])
    blocked = tuple(contract["feature_name_block_tokens"])
    return [
        column
        for column in columns
        if column.startswith(prefixes)
        and not any(token.lower() in column.lower() for token in blocked)
    ]


def choose_well_column(columns: list[str], config: dict[str, Any]) -> str:
    for column in config["profile_extraction"]["well_column_priority"]:
        if column in columns:
            return column
    raise PipelineError(
        "profile schema has no frozen candidate well column; observed first columns "
        + repr(columns[:30])
    )


def extract_and_seal(args: argparse.Namespace) -> int:
    config = read_json(args.config)
    verify_freeze(args.freeze, args.config, args.stage_a_dir)
    archive = args.archive.resolve()
    if (
        not archive.is_file()
        or archive.stat().st_size != int(config["profile_extraction"]["archive_size"])
        or md5_file(archive) != str(config["profile_extraction"]["archive_etag"])
    ):
        raise PipelineError("archive integrity check failed")
    output = args.output.resolve()
    require_empty_output(output)
    roles = pd.read_csv(args.stage_a_dir / "replicate_role_manifest.csv", dtype=str)
    if roles["planned_well_id"].duplicated().any():
        raise PipelineError("duplicate role planned_well_id")
    roles["well_position"] = roles["well_position"].map(normalize_well)
    expected_by_plate = {
        plate: frame.copy()
        for plate, frame in roles.groupby("assay_plate_barcode", sort=True)
    }
    expected_plates = set(expected_by_plate)
    cert_key = AESGCM.generate_key(bit_length=256)
    final_key = AESGCM.generate_key(bit_length=256)
    keys_dir = output / "keys"
    keys_dir.mkdir()
    cert_key_path = keys_dir / "certification.key"
    final_key_path = keys_dir / "final_lock.key"
    cert_key_path.write_bytes(cert_key)
    final_key_path.write_bytes(final_key)
    os.chmod(cert_key_path, 0o600)
    os.chmod(final_key_path, 0o600)
    exposed_tuning = output / "exposed/target_tuning"
    sealed_cert = output / "sealed/target_certification"
    exposed_final_base = output / "exposed/final_lock_base"
    sealed_final_outcome = output / "sealed/final_lock_outcome"
    for directory in (
        exposed_tuning,
        sealed_cert,
        exposed_final_base,
        sealed_final_outcome,
    ):
        directory.mkdir(parents=True)

    selected_features: list[str] | None = None
    well_column: str | None = None
    observed_plates: set[str] = set()
    extracted_role_ids: set[str] = set()
    shard_manifest = []
    suffix = str(config["profile_extraction"]["profile_member_suffix"])
    pattern = re.compile(r"^CDRP/(\d+)/\1_normalized\.csv$")
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            if not member.isfile() or not member.name.endswith(suffix):
                continue
            match = pattern.fullmatch(member.name)
            if not match:
                raise PipelineError(f"unexpected normalized profile path: {member.name}")
            plate = match.group(1)
            if plate not in expected_plates:
                continue
            handle = bundle.extractfile(member)
            if handle is None:
                raise PipelineError(f"cannot read archive member: {member.name}")
            frame = pd.read_csv(handle, low_memory=False)
            if selected_features is None:
                well_column = choose_well_column(frame.columns.tolist(), config)
                selected_features = name_allowed_features(
                    frame.columns.tolist(), config
                )
                if len(selected_features) < 100:
                    raise PipelineError(
                        f"too few frozen-name morphology columns: {len(selected_features)}"
                    )
            assert well_column is not None and selected_features is not None
            missing_features = sorted(set(selected_features) - set(frame.columns))
            if missing_features:
                raise PipelineError(
                    f"plate {plate} is missing frozen feature columns: "
                    f"{missing_features[:10]}"
                )
            frame["_well"] = frame[well_column].map(normalize_well)
            if frame["_well"].duplicated().any():
                raise PipelineError(f"duplicate per-well profile row on plate {plate}")
            expected = expected_by_plate[plate]
            subset = expected.merge(
                frame[["_well", *selected_features]],
                left_on="well_position",
                right_on="_well",
                how="inner",
                validate="one_to_one",
            )
            subset = subset.drop(columns=["_well"])
            for feature in selected_features:
                subset[feature] = pd.to_numeric(subset[feature], errors="coerce")
            observed_plates.add(plate)
            extracted_role_ids.update(subset["planned_well_id"].astype(str))
            for partition in (
                "TARGET_TUNING",
                "TARGET_CERTIFICATION",
                "FINAL_LOCK",
            ):
                part = subset.loc[subset["partition"] == partition].copy()
                if part.empty:
                    continue
                if partition == "FINAL_LOCK":
                    base = part.loc[
                        part["replicate_role"] == "DECISION_TIME_BASE"
                    ].copy()
                    outcome = part.loc[
                        part["replicate_role"] != "DECISION_TIME_BASE"
                    ].copy()
                    if not base.empty:
                        path = exposed_final_base / f"plate_{plate}.parquet"
                        base.to_parquet(path, index=False, compression="zstd")
                        shard_manifest.append(
                            {
                                "scope": "EXPOSED_FINAL_BASE",
                                "plate": plate,
                                "path": str(path),
                                "rows": len(base),
                                "sha256": sha256_file(path),
                            }
                        )
                    if not outcome.empty:
                        path = sealed_final_outcome / f"plate_{plate}.parquet.aesgcm"
                        aad = f"FINAL_LOCK_OUTCOME|{plate}".encode()
                        path.write_bytes(
                            encrypt_bytes(
                                frame_to_parquet_bytes(outcome),
                                final_key,
                                aad,
                            )
                        )
                        shard_manifest.append(
                            {
                                "scope": "SEALED_FINAL_OUTCOME",
                                "plate": plate,
                                "path": str(path),
                                "rows": len(outcome),
                                "sha256": sha256_file(path),
                            }
                        )
                elif partition == "TARGET_TUNING":
                    path = exposed_tuning / f"plate_{plate}.parquet"
                    part.to_parquet(path, index=False, compression="zstd")
                    shard_manifest.append(
                        {
                            "scope": "EXPOSED_TUNING",
                            "plate": plate,
                            "path": str(path),
                            "rows": len(part),
                            "sha256": sha256_file(path),
                        }
                    )
                else:
                    path = sealed_cert / f"plate_{plate}.parquet.aesgcm"
                    aad = f"TARGET_CERTIFICATION|{plate}".encode()
                    path.write_bytes(
                        encrypt_bytes(
                            frame_to_parquet_bytes(part),
                            cert_key,
                            aad,
                        )
                    )
                    shard_manifest.append(
                        {
                            "scope": "SEALED_CERTIFICATION",
                            "plate": plate,
                            "path": str(path),
                            "rows": len(part),
                            "sha256": sha256_file(path),
                        }
                    )
    if selected_features is None or well_column is None:
        raise PipelineError("no design-mapped normalized profile was extracted")
    missing_role_ids = sorted(set(roles["planned_well_id"]) - extracted_role_ids)
    pd.DataFrame({"planned_well_id": missing_role_ids}).to_csv(
        output / "profile_missingness_ledger.csv", index=False
    )
    manifest = {
        "schema": "OPAL_CPG0012_EXTRACT_AND_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "archive_sha256": sha256_file(archive),
        "freeze_sha256": sha256_file(args.freeze),
        "well_column": well_column,
        "name_allowlisted_feature_count": len(selected_features),
        "observed_design_mapped_profile_plates": len(observed_plates),
        "expected_design_mapped_profile_plates": len(expected_plates),
        "expected_role_rows": len(roles),
        "extracted_role_rows": len(extracted_role_ids),
        "missing_role_rows": len(missing_role_ids),
        "certification_key_sha256": hashlib.sha256(cert_key).hexdigest(),
        "final_key_sha256": hashlib.sha256(final_key).hexdigest(),
        "outcome_values_printed_or_summarized": False,
        "shards": shard_manifest,
    }
    write_json(output / "feature_name_schema.json", {"features": selected_features})
    write_json(output / "extraction_manifest.json", manifest)
    print(
        json.dumps(
            {
                key: value
                for key, value in manifest.items()
                if key != "shards"
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def read_exposed_shards(directory: Path) -> pd.DataFrame:
    paths = sorted(directory.glob("*.parquet"))
    if not paths:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def read_encrypted_shards(directory: Path, key_path: Path, scope: str) -> pd.DataFrame:
    key = key_path.read_bytes()
    frames = []
    for path in sorted(directory.glob("*.parquet.aesgcm")):
        match = re.fullmatch(r"plate_(\d+)\.parquet\.aesgcm", path.name)
        if not match:
            raise PipelineError(f"unexpected encrypted shard name: {path.name}")
        plate = match.group(1)
        aad = f"{scope}|{plate}".encode()
        frames.append(parquet_bytes_to_frame(decrypt_bytes(path.read_bytes(), key, aad)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def expected_units(stage_a_dir: Path, partition: str) -> pd.DataFrame:
    units = pd.read_csv(stage_a_dir / "unit_partitions.csv", dtype=str)
    return units.loc[units["partition"] == partition].copy().reset_index(drop=True)


def fit_preprocessor(
    tuning_profiles: pd.DataFrame,
    feature_names: list[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    base = tuning_profiles.loc[
        tuning_profiles["replicate_role"] == "DECISION_TIME_BASE"
    ].copy()
    matrix = base.reindex(columns=feature_names).apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    finite_fraction = np.isfinite(matrix).mean(axis=0)
    variance = np.nanvar(matrix, axis=0)
    contract = config["preprocessing"]
    eligible = np.flatnonzero(
        (finite_fraction >= float(contract["minimum_finite_fraction"]))
        & np.isfinite(variance)
        & (variance >= float(contract["minimum_variance"]))
    )
    ordered = sorted(
        eligible.tolist(),
        key=lambda index: (-float(variance[index]), feature_names[index]),
    )
    selected_indices = ordered[: int(contract["maximum_selected_features"])]
    if len(selected_indices) < 20:
        raise PipelineError("fewer than 20 usable morphology features")
    selected = [feature_names[index] for index in selected_indices]
    selected_matrix = matrix[:, selected_indices]
    medians = np.nanmedian(selected_matrix, axis=0)
    q25 = np.nanquantile(selected_matrix, 0.25, axis=0)
    q75 = np.nanquantile(selected_matrix, 0.75, axis=0)
    scale = np.maximum(q75 - q25, 1e-6)
    return {
        "features": selected,
        "median": medians.tolist(),
        "scale": scale.tolist(),
        "clip_lower": float(contract["winsorized_z_bounds"][0]),
        "clip_upper": float(contract["winsorized_z_bounds"][1]),
        "fit_base_rows": len(base),
    }


def transform_profiles(frame: pd.DataFrame, preprocessing: dict[str, Any]) -> np.ndarray:
    features = preprocessing["features"]
    matrix = frame.reindex(columns=features).apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    median = np.asarray(preprocessing["median"], dtype=float)
    scale = np.asarray(preprocessing["scale"], dtype=float)
    matrix = np.where(np.isfinite(matrix), matrix, median)
    matrix = (matrix - median) / scale
    return np.clip(
        matrix,
        float(preprocessing["clip_lower"]),
        float(preprocessing["clip_upper"]),
    )


def cosine_utility(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    numerator = np.sum(left * right, axis=1)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    cosine = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator > 0,
    )
    return np.clip((1.0 + cosine) / 2.0, 0.0, 1.0)


def build_partition_data(
    profiles: pd.DataFrame,
    expected: pd.DataFrame,
    preprocessing: dict[str, Any],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray]:
    by_role: dict[str, pd.DataFrame] = {}
    for role in ROLES:
        part = profiles.loc[profiles["replicate_role"] == role].copy()
        if part["unit_id"].duplicated().any():
            raise PipelineError(f"duplicate profile for role {role}")
        by_role[role] = part.set_index("unit_id")
    unit_ids = expected["unit_id"].astype(str).tolist()
    base_rows = by_role["DECISION_TIME_BASE"].reindex(unit_ids)
    base_matrix = transform_profiles(base_rows, preprocessing)
    role_present = {
        role: by_role[role].reindex(unit_ids)["replicate_role"].notna().to_numpy()
        for role in ROLES
    }
    complete = np.logical_and.reduce([role_present[role] for role in ROLES])
    base_present = role_present["DECISION_TIME_BASE"]
    outcome = pd.DataFrame(
        {
            "unit_id": unit_ids,
            "partition": expected["partition"].astype(str),
            "feature_complete": base_present,
            "outcome_status": np.where(
                complete, "MEASURED", "TECHNICAL_FAILURE"
            ),
            "truth": "",
            "gain": np.nan,
        }
    )
    if complete.any():
        indices = np.flatnonzero(complete)
        transformed = {
            role: transform_profiles(
                by_role[role].reindex(unit_ids).iloc[indices],
                preprocessing,
            )
            for role in ROLES
        }
        base = transformed["DECISION_TIME_BASE"]
        authorized = (
            base
            + transformed["AUTHORIZED_INCREMENT_1"]
            + transformed["AUTHORIZED_INCREMENT_2"]
        ) / 3.0
        verifier = transformed["HELDOUT_VERIFIER"]
        base_utility = cosine_utility(base, verifier)
        authorized_utility = cosine_utility(authorized, verifier)
        cost = float(
            config["endpoint_candidate"]["primary_normalized_incremental_cost"]
        )
        gain = authorized_utility - base_utility - cost
        outcome.loc[indices, "gain"] = gain
        null_upper = float(config["outcome_contract"]["null_gain_upper_inclusive"])
        positive_lower = float(
            config["outcome_contract"]["positive_gain_lower_inclusive"]
        )
        outcome.loc[indices, "truth"] = [
            truth_from_net_gain(value, null_upper, positive_lower)
            for value in gain
        ]
    return outcome, base_matrix


def probability_one(model: ExtraTreesClassifier, matrix: np.ndarray) -> np.ndarray:
    classes = model.classes_.astype(int).tolist()
    if 1 not in classes:
        return np.zeros(len(matrix), dtype=float)
    return model.predict_proba(matrix)[:, classes.index(1)]


def ood_scores(
    train: np.ndarray,
    test: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    components = min(
        int(config["model_contract"]["ood_pca_components"]),
        train.shape[0] - 1,
        train.shape[1],
    )
    pca = PCA(n_components=max(1, components), random_state=seed)
    train_p = pca.fit_transform(train)
    test_p = pca.transform(test)
    neighbours = min(
        int(config["model_contract"]["ood_neighbours"]),
        max(1, len(train_p) - 1),
    )
    nn = NearestNeighbors(n_neighbors=neighbours + 1).fit(train_p)
    train_distance = nn.kneighbors(train_p)[0][:, 1:].mean(axis=1)
    test_nn = NearestNeighbors(n_neighbors=neighbours).fit(train_p)
    test_distance = test_nn.kneighbors(test_p)[0].mean(axis=1)
    scores = np.searchsorted(
        np.sort(train_distance), test_distance, side="right"
    ) / len(train_distance)
    return scores.astype(float), {
        "pca": pca,
        "train_projected": train_p,
        "train_distance_sorted": np.sort(train_distance),
        "neighbours": neighbours,
    }


def apply_ood_bundle(
    matrix: np.ndarray,
    bundle: dict[str, Any],
) -> np.ndarray:
    projected = bundle["pca"].transform(matrix)
    neighbours = int(bundle["neighbours"])
    model = NearestNeighbors(n_neighbors=neighbours).fit(
        bundle["train_projected"]
    )
    distance = model.kneighbors(projected)[0].mean(axis=1)
    return (
        np.searchsorted(
            bundle["train_distance_sorted"], distance, side="right"
        )
        / len(bundle["train_distance_sorted"])
    ).astype(float)


def fit_heads(
    matrix: np.ndarray,
    truth: np.ndarray,
    gain: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    common = {
        "n_estimators": int(config["model_contract"]["n_estimators"]),
        "min_samples_leaf": int(config["model_contract"]["min_samples_leaf"]),
        "max_features": config["model_contract"]["max_features"],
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
    null_model.fit(matrix, (truth == "NULL").astype(int))
    positive_model.fit(matrix, (truth == "POSITIVE").astype(int))
    gain_model.fit(matrix, gain)
    return {
        "null": null_model,
        "positive": positive_model,
        "gain": gain_model,
    }


def predict_heads(models: dict[str, Any], matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        probability_one(models["null"], matrix),
        probability_one(models["positive"], matrix),
        models["gain"].predict(matrix).astype(float),
    )


def score_frame(
    expected: pd.DataFrame,
    outcome: pd.DataFrame,
    matrix: np.ndarray,
    valid_prediction_indices: np.ndarray,
    pnull: np.ndarray,
    enb: np.ndarray,
    ood: np.ndarray,
) -> pd.DataFrame:
    n = len(expected)
    scores = pd.DataFrame(
        {
            "unit_id": expected["unit_id"].astype(str),
            "partition": expected["partition"].astype(str),
            "feature_complete": outcome["feature_complete"].astype(bool),
            "predicted_null_probability": np.ones(n),
            "predicted_net_benefit": np.full(n, -1.02),
            "ood_percentile": np.ones(n),
        }
    )
    scores.loc[valid_prediction_indices, "predicted_null_probability"] = pnull
    scores.loc[valid_prediction_indices, "predicted_net_benefit"] = enb
    scores.loc[valid_prediction_indices, "ood_percentile"] = ood
    return scores.merge(
        outcome[
            [
                "unit_id",
                "outcome_status",
                "truth",
                "gain",
            ]
        ],
        on="unit_id",
        validate="one_to_one",
    )


def run_tuning(args: argparse.Namespace) -> int:
    config = read_json(args.config)
    verify_freeze(args.freeze, args.config, args.stage_a_dir)
    extraction = read_json(args.extraction_dir / "extraction_manifest.json")
    output = args.output.resolve()
    require_empty_output(output)
    tuning_profiles = read_exposed_shards(
        args.extraction_dir / "exposed/target_tuning"
    )
    feature_names = read_json(
        args.extraction_dir / "feature_name_schema.json"
    )["features"]
    preprocessing = fit_preprocessor(tuning_profiles, feature_names, config)
    expected = expected_units(args.stage_a_dir, "TARGET_TUNING")
    outcome, base_matrix = build_partition_data(
        tuning_profiles, expected, preprocessing, config
    )
    measured = outcome["outcome_status"].to_numpy() == "MEASURED"
    feature_complete = outcome["feature_complete"].to_numpy(dtype=bool)
    trainable = measured & feature_complete
    truth = outcome.loc[trainable, "truth"].astype(str).to_numpy()
    gain = outcome.loc[trainable, "gain"].to_numpy(dtype=float)
    matrix = base_matrix[trainable]
    if len(matrix) < 150 or min(pd.Series(truth).value_counts()) < 5:
        raise PipelineError("insufficient measured tuning classes for frozen cross-fit")
    folds = int(config["model_contract"]["crossfit_folds"])
    seed = int(config["model_contract"]["seed"])
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof_pnull = np.zeros(len(matrix))
    oof_positive = np.zeros(len(matrix))
    oof_enb = np.zeros(len(matrix))
    oof_ood = np.zeros(len(matrix))
    for fold, (train, test) in enumerate(splitter.split(matrix, truth)):
        models = fit_heads(
            matrix[train], truth[train], gain[train], config, seed + fold
        )
        pnull, positive, enb = predict_heads(models, matrix[test])
        ood, _ = ood_scores(
            matrix[train], matrix[test], config, seed + 100 + fold
        )
        oof_pnull[test] = pnull
        oof_positive[test] = positive
        oof_enb[test] = enb
        oof_ood[test] = ood
    trainable_indices = np.flatnonzero(trainable)
    tuning_frame = score_frame(
        expected,
        outcome,
        base_matrix,
        trainable_indices,
        oof_pnull,
        oof_enb,
        oof_ood,
    )
    selected, ledger = select_rule(tuning_frame, config)
    ledger.to_csv(output / "tuning_rule_ledger.csv", index=False)
    tuning_frame.to_csv(output / "tuning_oof_scores_and_outcomes.csv", index=False)
    write_json(output / "preprocessing.json", preprocessing)
    reasons = []
    if selected is None:
        reasons.append("NO_TUNING_RULE_MEETS_POINT_CONTRACT")
    else:
        models = fit_heads(matrix, truth, gain, config, seed + 1000)
        _, ood_bundle = ood_scores(matrix, matrix[:1], config, seed + 1100)
        bundle = {
            "models": models,
            "ood": ood_bundle,
            "preprocessing": preprocessing,
            "selected_rule": asdict(selected),
            "selected_rule_id": selected.rule_id,
        }
        joblib.dump(bundle, output / "frozen_tuning_model.joblib", compress=3)
        write_json(
            output / "selected_rule.json",
            {"rule_id": selected.rule_id, **asdict(selected)},
        )
    status = "TUNING_RULE_FROZEN" if selected is not None else "TUNING_NO_GO"
    result = {
        "schema": "OPAL_CPG0012_TUNING_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "reasons": reasons,
        "expected_units": len(expected),
        "measured_trainable_units": int(trainable.sum()),
        "missing_or_unevaluable_units": int((~trainable).sum()),
        "selected_feature_count": len(preprocessing["features"]),
        "selected_rule_id": selected.rule_id if selected is not None else None,
        "certification_profiles_accessed": False,
        "final_outcome_profiles_accessed": False,
        "hashes": {
            "config": sha256_file(args.config),
            "freeze": sha256_file(args.freeze),
            "extraction_manifest": sha256_file(
                args.extraction_dir / "extraction_manifest.json"
            ),
            "preprocessing": sha256_file(output / "preprocessing.json"),
            "tuning_ledger": sha256_file(output / "tuning_rule_ledger.csv"),
        },
    }
    if selected is not None:
        result["hashes"]["model"] = sha256_file(
            output / "frozen_tuning_model.joblib"
        )
        result["hashes"]["selected_rule"] = sha256_file(
            output / "selected_rule.json"
        )
    write_json(output / "tuning_freeze.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if selected is not None else 2


def certificate_pass(metrics: dict[str, Any], config: dict[str, Any]) -> bool:
    contract = config["joint_contract"]
    missing = config["missingness_contract"]
    return bool(
        metrics["n_active"] >= int(contract["minimum_activation_count"])
        and metrics["activation_coverage"]
        >= float(contract["minimum_activation_coverage"])
        and metrics["false_activation_ucb"]
        <= float(contract["false_activation_rate_target"])
        and metrics["false_discovery_ucb"]
        <= float(contract["false_discovery_proportion_target"])
        and metrics["positive_sensitivity_lcb"]
        >= float(contract["minimum_positive_sensitivity"])
        and metrics["executed_value_lcb"]
        >= float(contract["executed_value_margin"])
        and metrics["missing_fraction"]
        <= float(missing["maximum_final_outcome_missing_fraction"])
    )


def predict_complete(
    matrix: np.ndarray,
    feature_complete: np.ndarray,
    bundle: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = np.flatnonzero(feature_complete)
    pnull = np.ones(len(matrix))
    positive = np.zeros(len(matrix))
    enb = np.full(len(matrix), -1.02)
    ood = np.ones(len(matrix))
    if len(indices):
        values = predict_heads(bundle["models"], matrix[indices])
        pnull[indices], positive[indices], enb[indices] = values
        ood[indices] = apply_ood_bundle(matrix[indices], bundle["ood"])
    return pnull, positive, enb, ood


def run_certification(args: argparse.Namespace) -> int:
    config = read_json(args.config)
    verify_freeze(args.freeze, args.config, args.stage_a_dir)
    tuning_freeze = read_json(args.tuning_dir / "tuning_freeze.json")
    if tuning_freeze.get("status") != "TUNING_RULE_FROZEN":
        raise PipelineError("tuning did not freeze a rule")
    output = args.output.resolve()
    require_empty_output(output)
    bundle = joblib.load(args.tuning_dir / "frozen_tuning_model.joblib")
    rule = AuthorizationRule(**bundle["selected_rule"])
    cert_profiles = read_encrypted_shards(
        args.extraction_dir / "sealed/target_certification",
        args.extraction_dir / "keys/certification.key",
        "TARGET_CERTIFICATION",
    )
    expected = expected_units(args.stage_a_dir, "TARGET_CERTIFICATION")
    outcome, matrix = build_partition_data(
        cert_profiles, expected, bundle["preprocessing"], config
    )
    feature_complete = outcome["feature_complete"].to_numpy(dtype=bool)
    pnull, positive, enb, ood = predict_complete(
        matrix, feature_complete, bundle
    )
    indices = np.arange(len(expected))
    cert_frame = score_frame(
        expected, outcome, matrix, indices, pnull, enb, ood
    )
    metrics = summarize_rule(cert_frame, rule, config, certified=True)
    metrics["joint_certificate_met"] = certificate_pass(metrics, config)
    cert_frame.to_csv(output / "certification_scores_and_outcomes.csv", index=False)
    write_json(output / "certification_metrics.json", metrics)
    reasons = []
    if not metrics["joint_certificate_met"]:
        reasons.append("INDEPENDENT_TARGET_CERTIFICATE_FAILED")
    status = "STAGE_B_GO" if not reasons else "STAGE_B_NO_GO"
    preoutcome: dict[str, Any] | None = None
    if status == "STAGE_B_GO":
        final_base = read_exposed_shards(
            args.extraction_dir / "exposed/final_lock_base"
        )
        final_expected = expected_units(args.stage_a_dir, "FINAL_LOCK")
        final_outcome_stub = pd.DataFrame(
            {
                "unit_id": final_expected["unit_id"],
                "partition": final_expected["partition"],
                "feature_complete": False,
                "outcome_status": "TECHNICAL_FAILURE",
                "truth": "",
                "gain": np.nan,
            }
        )
        base_index = final_base.set_index("unit_id")
        base_rows = base_index.reindex(final_expected["unit_id"])
        base_present = base_rows["replicate_role"].notna().to_numpy()
        final_outcome_stub["feature_complete"] = base_present
        final_matrix = transform_profiles(base_rows, bundle["preprocessing"])
        fpnull, fpositive, fenb, food = predict_complete(
            final_matrix, base_present, bundle
        )
        final_scores = pd.DataFrame(
            {
                "unit_id": final_expected["unit_id"].astype(str),
                "partition": "FINAL_LOCK",
                "feature_complete": base_present,
                "predicted_null_probability": fpnull,
                "predicted_positive_probability": fpositive,
                "predicted_net_benefit": fenb,
                "ood_percentile": food,
            }
        )
        active = (
            final_scores["feature_complete"].to_numpy(dtype=bool)
            & (fpnull <= rule.predicted_null_probability_max)
            & (fenb >= rule.predicted_net_benefit_min)
            & (food <= rule.ood_percentile_max)
        )
        final_scores["opal_active"] = active
        threshold = config["comparator_thresholds"]
        final_scores["always_fallback_active"] = False
        final_scores["forced_activation_active"] = True
        final_scores["simple_uncertainty_active"] = (
            base_present
            & (food <= float(threshold["simple_uncertainty_ood_max"]))
            & (fenb >= float(threshold["expected_net_benefit_min"]))
        )
        final_scores["expected_net_benefit_active"] = (
            base_present
            & (fenb >= float(threshold["expected_net_benefit_min"]))
        )
        final_scores["risk_only_active"] = (
            base_present
            & (fpnull <= rule.predicted_null_probability_max)
            & (food <= rule.ood_percentile_max)
        )
        final_scores.to_csv(output / "final_preoutcome_scores.csv", index=False)
        coverage = float(active.mean())
        preoutcome = {
            "n_final_units": len(final_scores),
            "n_active": int(active.sum()),
            "activation_coverage": coverage,
            "minimum_activation_count": int(
                config["joint_contract"]["minimum_activation_count"]
            ),
            "minimum_activation_coverage": float(
                config["joint_contract"]["minimum_activation_coverage"]
            ),
        }
        preoutcome["nontriviality_met"] = bool(
            preoutcome["n_active"] >= preoutcome["minimum_activation_count"]
            and coverage >= preoutcome["minimum_activation_coverage"]
        )
        if not preoutcome["nontriviality_met"]:
            status = "STAGE_C_NO_GO"
            reasons.append("FINAL_PREOUTCOME_NONTRIVIALITY_FAILED")
    result = {
        "schema": "OPAL_CPG0012_STAGE_B_C_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "reasons": reasons,
        "selected_rule_id": rule.rule_id,
        "certificate_metrics": metrics,
        "final_preoutcome_nontriviality": preoutcome,
        "final_outcome_profiles_accessed": False,
        "hashes": {
            "config": sha256_file(args.config),
            "freeze": sha256_file(args.freeze),
            "tuning_freeze": sha256_file(args.tuning_dir / "tuning_freeze.json"),
            "model": sha256_file(args.tuning_dir / "frozen_tuning_model.joblib"),
            "certification_metrics": sha256_file(
                output / "certification_metrics.json"
            ),
        },
    }
    if (output / "final_preoutcome_scores.csv").is_file():
        result["hashes"]["final_preoutcome_scores"] = sha256_file(
            output / "final_preoutcome_scores.csv"
        )
    write_json(output / "stage_b_c_seal.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if status == "STAGE_B_GO" else 2


def summarize_active(
    outcome: pd.DataFrame,
    active: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    active = np.asarray(active, dtype=bool)
    truth = outcome["truth"].astype(str).to_numpy()
    measured = outcome["outcome_status"].astype(str).to_numpy() == "MEASURED"
    gains = pd.to_numeric(outcome["gain"], errors="coerce").to_numpy(dtype=float)
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    ambiguous = truth == "AMBIGUOUS"
    missing = ~measured
    false = active & (null | missing)
    false_count = int(false.sum())
    null_denominator = int(null.sum() + (active & missing).sum())
    positive_denominator = int(positive.sum() + ((~active) & missing).sum())
    positive_active = int((active & positive).sum())
    n_active = int(active.sum())
    lower, upper = map(float, config["joint_contract"]["executed_gain_bounds"])
    active_gain = np.where(measured[active], gains[active], lower)
    executed = np.zeros(len(outcome))
    executed[active] = active_gain
    contract = config["joint_contract"]
    result = {
        "n_primary": len(outcome),
        "n_active": n_active,
        "activation_coverage": float(active.mean()),
        "observed_null": int(null.sum()),
        "worst_case_null_denominator": null_denominator,
        "worst_case_false_activations": false_count,
        "false_activation_rate": (
            false_count / null_denominator if null_denominator else 1.0
        ),
        "false_activation_ucb": clopper_pearson_upper(
            false_count, null_denominator, float(contract["false_activation_alpha"])
        ),
        "false_discovery_proportion": (
            false_count / n_active if n_active else 1.0
        ),
        "false_discovery_ucb": clopper_pearson_upper(
            false_count, n_active, float(contract["false_discovery_alpha"])
        ),
        "observed_positive": int(positive.sum()),
        "observed_positive_activations": positive_active,
        "positive_sensitivity": (
            positive_active / positive_denominator if positive_denominator else 0.0
        ),
        "positive_sensitivity_lcb": clopper_pearson_lower(
            positive_active,
            positive_denominator,
            float(contract["positive_sensitivity_alpha"]),
        ),
        "observed_ambiguous": int(ambiguous.sum()),
        "observed_ambiguous_activations": int((active & ambiguous).sum()),
        "mean_executed_gain_worst_case": float(executed.mean()),
        "executed_value_lcb": empirical_bernstein_lower_bound(
            executed,
            lower,
            upper,
            float(contract["executed_value_alpha"]),
        ),
        "executed_value_hoeffding_lcb": hoeffding_lower_bound(
            executed,
            lower,
            upper,
            float(contract["executed_value_alpha"]),
        ),
        "conditional_active_mean_gain_worst_case": (
            float(active_gain.mean()) if n_active else None
        ),
        "missing_fraction": float(missing.mean()),
        "fallback_fraction": float((~active).mean()),
    }
    result["joint_contract_met"] = certificate_pass(result, config)
    return result


def run_final(args: argparse.Namespace) -> int:
    config = read_json(args.config)
    verify_freeze(args.freeze, args.config, args.stage_a_dir)
    stage_bc = read_json(args.certification_dir / "stage_b_c_seal.json")
    if stage_bc.get("status") != "STAGE_B_GO":
        raise PipelineError("final release is not authorized by Stage B/C")
    output = args.output.resolve()
    require_empty_output(output)
    bundle = joblib.load(args.tuning_dir / "frozen_tuning_model.joblib")
    final_base = read_exposed_shards(
        args.extraction_dir / "exposed/final_lock_base"
    )
    final_outcome_profiles = read_encrypted_shards(
        args.extraction_dir / "sealed/final_lock_outcome",
        args.extraction_dir / "keys/final_lock.key",
        "FINAL_LOCK_OUTCOME",
    )
    profiles = pd.concat([final_base, final_outcome_profiles], ignore_index=True)
    expected = expected_units(args.stage_a_dir, "FINAL_LOCK")
    outcome, _ = build_partition_data(
        profiles, expected, bundle["preprocessing"], config
    )
    scores = pd.read_csv(
        args.certification_dir / "final_preoutcome_scores.csv"
    )
    if list(scores["unit_id"].astype(str)) != list(expected["unit_id"].astype(str)):
        raise PipelineError("final score/unit order mismatch")
    methods = {
        "always_fallback": scores["always_fallback_active"].astype(bool).to_numpy(),
        "forced_activation": scores["forced_activation_active"].astype(bool).to_numpy(),
        "simple_uncertainty_gate": scores["simple_uncertainty_active"].astype(bool).to_numpy(),
        "expected_net_benefit": scores["expected_net_benefit_active"].astype(bool).to_numpy(),
        "ltt_crc_scalar_risk_gate": scores["risk_only_active"].astype(bool).to_numpy(),
        "opal_full_pipeline": scores["opal_active"].astype(bool).to_numpy(),
    }
    rows = []
    tuning_count = len(expected_units(args.stage_a_dir, "TARGET_TUNING"))
    for method, active in methods.items():
        metrics = summarize_active(outcome, active, config)
        rows.append(
            {
                "method": method,
                **metrics,
                "additional_wells_authorized": 2 * int(active.sum()),
                "additional_fields_authorized": 12 * int(active.sum()),
                "additional_channel_images_authorized": 60 * int(active.sum()),
                "target_labels_consumed": (
                    0
                    if method in {"always_fallback", "forced_activation"}
                    else tuning_count
                ),
            }
        )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output / "final_comparator_battery.csv", index=False)
    outcome.to_csv(output / "final_unit_outcomes.csv", index=False)
    primary = next(row for row in rows if row["method"] == "opal_full_pipeline")
    result = {
        "schema": "OPAL_CPG0012_ONE_SHOT_FINAL_RESULT_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": (
            "FINAL_JOINT_CONTRACT_MET"
            if primary["joint_contract_met"]
            else "FINAL_JOINT_CONTRACT_NOT_MET"
        ),
        "evidence_label": (
            "author-controlled procedurally self-blinded one-shot archive "
            "evaluation; not independent confirmation"
        ),
        "primary": primary,
        "final_outcome_profiles_accessed_once": True,
        "hashes": {
            "preprofile_freeze": sha256_file(args.freeze),
            "stage_b_c_seal": sha256_file(
                args.certification_dir / "stage_b_c_seal.json"
            ),
            "preoutcome_scores": sha256_file(
                args.certification_dir / "final_preoutcome_scores.csv"
            ),
            "comparator_battery": sha256_file(
                output / "final_comparator_battery.csv"
            ),
            "final_unit_outcomes": sha256_file(output / "final_unit_outcomes.csv"),
        },
    }
    write_json(output / "final_result.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if primary["joint_contract_met"] else 2


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser()
    sub = main.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, required=True)
    common.add_argument("--freeze", type=Path, required=True)
    common.add_argument("--stage-a-dir", type=Path, required=True)

    download = sub.add_parser("download", parents=[common])
    download.add_argument("--destination", type=Path, required=True)
    download.set_defaults(function=download_archive)

    extract = sub.add_parser("extract", parents=[common])
    extract.add_argument("--archive", type=Path, required=True)
    extract.add_argument("--output", type=Path, required=True)
    extract.set_defaults(function=extract_and_seal)

    tuning = sub.add_parser("tune", parents=[common])
    tuning.add_argument("--extraction-dir", type=Path, required=True)
    tuning.add_argument("--output", type=Path, required=True)
    tuning.set_defaults(function=run_tuning)

    certify = sub.add_parser("certify", parents=[common])
    certify.add_argument("--extraction-dir", type=Path, required=True)
    certify.add_argument("--tuning-dir", type=Path, required=True)
    certify.add_argument("--output", type=Path, required=True)
    certify.set_defaults(function=run_certification)

    final = sub.add_parser("final", parents=[common])
    final.add_argument("--extraction-dir", type=Path, required=True)
    final.add_argument("--tuning-dir", type=Path, required=True)
    final.add_argument("--certification-dir", type=Path, required=True)
    final.add_argument("--output", type=Path, required=True)
    final.set_defaults(function=run_final)
    return main


def main() -> int:
    args = parser().parse_args()
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
