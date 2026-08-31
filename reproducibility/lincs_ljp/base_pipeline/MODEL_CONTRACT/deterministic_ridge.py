#!/usr/bin/env python3
"""Reference deterministic weighted-ridge primitives for the frozen Gate 1 runner."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import struct
import sys
from typing import Any, Iterable, Mapping


for _thread_variable in (
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy import linalg  # noqa: E402


RIDGE_DOMAIN = b"LINCS_LJP_RIDGE_ARTIFACT_V1\x00"
PREDICTION_DOMAIN = b"LINCS_LJP_PREDICTIONS_V1\x00"
EPISODE_DOMAIN = b"LINCS_LJP_EPISODE_V1\x00"
COMPONENT_DOMAIN = b"LINCS_LJP_COMPONENT_V1\x00"
PROTOCOL = "LINCS_LJP_GATE1_NUMERICAL_IMPLEMENTATION_V1_20260818"
MODEL_ID_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")
REFERENCE_ENVIRONMENT = {
    "blas": "accelerate",
    "byteorder": "little",
    "h5py": "3.16.0",
    "lapack": "accelerate",
    "machine": "arm64",
    "numpy": "2.1.3",
    "python": "3.12.0",
    "python_implementation": "CPython",
    "scipy": "1.17.1",
    "single_thread_environment": {
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    },
    "system": "Darwin",
}
REFERENCE_ENVIRONMENT_SHA256 = "0ffd09128be65520495075bba7827a22f949b6fe31649e1fc50f1683b0e8060f"


class NumericalContractError(ValueError):
    """Raised when the deterministic numerical contract cannot be honored."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalContractError(message)


def _u32(value: int) -> bytes:
    _require(type(value) is int and 0 <= value <= 0xFFFFFFFF, "uint32 overflow")
    return struct.pack(">I", value)


def _u64(value: int) -> bytes:
    _require(type(value) is int and 0 <= value <= 0xFFFFFFFFFFFFFFFF, "uint64 overflow")
    return struct.pack(">Q", value)


def verify_reference_environment() -> dict[str, Any]:
    build_dependencies = np.__config__.CONFIG.get("Build Dependencies", {})
    observed = {
        "blas": build_dependencies.get("blas", {}).get("name"),
        "byteorder": sys.byteorder,
        "h5py": h5py.__version__,
        "lapack": build_dependencies.get("lapack", {}).get("name"),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "scipy": scipy.__version__,
        "single_thread_environment": {
            name: os.environ.get(name)
            for name in REFERENCE_ENVIRONMENT["single_thread_environment"]
        },
        "system": platform.system(),
    }
    _require(observed == REFERENCE_ENVIRONMENT, "reference numerical environment differs")
    canonical = json.dumps(
        observed,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    fingerprint = hashlib.sha256(canonical).hexdigest()
    _require(fingerprint == REFERENCE_ENVIRONMENT_SHA256, "reference environment fingerprint differs")
    return {"profile": observed, "profile_sha256": fingerprint}


def _strict_utf8_bytes(value: bytes, label: str) -> bytes:
    _require(isinstance(value, bytes) and len(value) > 0, f"{label} must be nonempty bytes")
    try:
        decoded = value.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise NumericalContractError(f"{label} is not UTF-8") from exc
    _require(decoded.encode("utf-8") == value, f"{label} UTF-8 round trip differs")
    return value


def _canonical_columns(column_names: Iterable[bytes]) -> list[bytes]:
    columns = [_strict_utf8_bytes(value, f"column {index}") for index, value in enumerate(column_names)]
    _require(len(columns) > 0 and len(set(columns)) == len(columns), "column names must be nonempty and unique")
    return columns


def _canonical_category_blocks(
    categorical_blocks: Mapping[str, Iterable[bytes]],
    columns: list[bytes],
) -> list[tuple[str, list[int]]]:
    _require(isinstance(categorical_blocks, Mapping), "categorical blocks must be a mapping")
    column_index = {name: index for index, name in enumerate(columns)}
    rows: list[tuple[str, list[int]]] = []
    used: set[int] = set()
    for block_name in sorted(categorical_blocks, key=lambda value: value.encode("utf-8")):
        _require(type(block_name) is str and block_name != "", "category block name is invalid")
        block_bytes = block_name.encode("utf-8", errors="strict")
        _require(block_bytes.decode("utf-8", errors="strict") == block_name, "category block name round trip differs")
        names = list(categorical_blocks[block_name])
        _require(len(names) >= 2, "a full one-hot block must contain at least two categories")
        indices: list[int] = []
        for name in names:
            name = _strict_utf8_bytes(name, f"category column in {block_name}")
            _require(name in column_index, "category column is absent from frozen column order")
            indices.append(column_index[name])
        _require(len(set(indices)) == len(indices), "category block repeats a column")
        _require(not used.intersection(indices), "category blocks overlap")
        used.update(indices)
        rows.append((block_name, indices))
    return rows


def _category_header(blocks: list[tuple[str, list[int]]], columns: list[bytes]) -> list[dict[str, Any]]:
    return [
        {
            "column_names_hex": [columns[index].hex() for index in indices],
            "name_hex": name.encode("utf-8").hex(),
        }
        for name, indices in blocks
    ]


def _validate_full_one_hot(design: np.ndarray, blocks: list[tuple[str, list[int]]]) -> None:
    for block_name, indices in blocks:
        values = design[:, indices]
        _require(np.logical_or(values == 0.0, values == 1.0).all(), f"{block_name} has a non-binary category token")
        _require((values.sum(axis=1) == 1.0).all(), f"{block_name} contains an unknown or multiple category")


def _fsum_weighted(values: np.ndarray, weights: np.ndarray) -> float:
    return math.fsum(float(weights[index]) * float(values[index]) for index in range(values.shape[0]))


def _prepare_weighted_ridge(
    row_episode_bytes: Iterable[bytes],
    row_component_bytes: Iterable[bytes],
    design: Any,
    target: Any,
    numeric_scale_mask: Iterable[bool],
    *,
    column_names: Iterable[bytes],
    categorical_blocks: Mapping[str, Iterable[bytes]],
) -> dict[str, Any]:
    """Canonicalize a training fold and execute its single frozen GESVD."""
    verify_reference_environment()
    rows = list(row_episode_bytes)
    groups = list(row_component_bytes)
    columns = _canonical_columns(column_names)
    x = np.asarray(design, dtype=np.float64, order="C")
    y = np.asarray(target, dtype=np.float64, order="C")
    mask_values = list(numeric_scale_mask)
    _require(all(type(value) is bool for value in mask_values), "numeric-scale mask must contain bool values")
    mask = np.asarray(mask_values, dtype=np.bool_)
    _require(x.ndim == 2 and y.ndim == 1 and x.shape[0] == y.shape[0], "design/target shape mismatch")
    _require(len(rows) == x.shape[0] == len(groups), "row-key shape mismatch")
    _require(len(columns) == x.shape[1] and mask.ndim == 1 and mask.shape[0] == x.shape[1], "column contract shape mismatch")
    _require(len(set(rows)) == len(rows), "episode rows are not unique")
    _require(all(isinstance(row, bytes) and row.startswith(EPISODE_DOMAIN) for row in rows), "noncanonical episode bytes")
    _require(all(isinstance(group, bytes) and group.startswith(COMPONENT_DOMAIN) for group in groups), "noncanonical component bytes")
    _require(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite training value")
    blocks = _canonical_category_blocks(categorical_blocks, columns)
    category_indices = {index for _, indices in blocks for index in indices}
    _require(all(not bool(mask[index]) for index in category_indices), "one-hot columns cannot be numerically scaled")
    _require(category_indices == {index for index, value in enumerate(mask) if not bool(value)}, "every unscaled column must belong to exactly one full one-hot block")
    _validate_full_one_hot(x, blocks)

    order = sorted(range(len(rows)), key=lambda index: rows[index])
    rows = [rows[index] for index in order]
    groups = [groups[index] for index in order]
    x = np.ascontiguousarray(x[order, :], dtype=np.float64)
    y = np.ascontiguousarray(y[order], dtype=np.float64)
    unique_groups = sorted(set(groups))
    _require(len(unique_groups) > 0, "no training component")
    group_counts = {group: groups.count(group) for group in unique_groups}
    total_groups = len(unique_groups)
    weights = np.asarray([1.0 / (total_groups * group_counts[group]) for group in groups], dtype=np.float64)
    _require(abs(math.fsum(float(value) for value in weights) - 1.0) <= 1e-15, "component weights do not sum to one")

    transformed = np.empty_like(x)
    transform_means = np.zeros(x.shape[1], dtype=np.float64)
    transform_scales = np.ones(x.shape[1], dtype=np.float64)
    constant_numeric_mask = np.zeros(x.shape[1], dtype=np.float64)
    for column_index in range(x.shape[1]):
        column = x[:, column_index]
        if not bool(mask[column_index]):
            transformed[:, column_index] = column
            continue
        if all(float(value) == float(column[0]) for value in column):
            mean = float(column[0])
            transform_means[column_index] = mean
            transformed[:, column_index] = 0.0
            transform_scales[column_index] = 1.0
            constant_numeric_mask[column_index] = 1.0
            continue
        mean = _fsum_weighted(column, weights)
        transform_means[column_index] = mean
        variance = math.fsum(float(weights[index]) * (float(column[index]) - mean) ** 2 for index in range(column.shape[0]))
        _require(math.isfinite(variance) and variance > 0.0, "nonconstant numeric column has nonpositive variance")
        scale = math.sqrt(variance)
        _require(math.isfinite(scale) and scale > 0.0, "numeric column scale is invalid")
        transform_scales[column_index] = scale
        transformed[:, column_index] = (column - mean) / scale

    column_means = np.asarray([_fsum_weighted(transformed[:, column], weights) for column in range(transformed.shape[1])], dtype=np.float64)
    y_mean = _fsum_weighted(y, weights)
    centered_x = np.ascontiguousarray(transformed - column_means, dtype=np.float64)
    centered_y = np.ascontiguousarray(y - y_mean, dtype=np.float64)
    sqrt_weights = np.sqrt(weights)
    weighted_x = np.ascontiguousarray(centered_x * sqrt_weights[:, None], dtype=np.float64)
    weighted_y = np.ascontiguousarray(centered_y * sqrt_weights, dtype=np.float64)
    try:
        u, singular_values, vh = linalg.svd(
            weighted_x,
            full_matrices=False,
            compute_uv=True,
            overwrite_a=False,
            check_finite=True,
            lapack_driver="gesvd",
        )
    except Exception as exc:  # pragma: no cover
        raise NumericalContractError("GESVD failed") from exc
    return {
        "category_blocks": blocks,
        "column_means": column_means,
        "column_names": columns,
        "constant_numeric_mask": constant_numeric_mask,
        "numeric_scale_mask": mask,
        "projected": np.ascontiguousarray(u.T @ weighted_y, dtype=np.float64),
        "row_episode_bytes_sorted": rows,
        "singular_values": np.ascontiguousarray(singular_values, dtype=np.float64),
        "transform_means": transform_means,
        "transform_scales": transform_scales,
        "transformed": transformed,
        "vh": np.ascontiguousarray(vh, dtype=np.float64),
        "weights": weights,
        "y_mean": y_mean,
    }


def _clip_contract(prediction_clip: tuple[float, float]) -> tuple[float, float, str, str]:
    _require(isinstance(prediction_clip, tuple) and len(prediction_clip) == 2, "prediction clip must be a pair")
    lower, upper = (float(value) for value in prediction_clip)
    _require(math.isfinite(lower) and math.isfinite(upper) and lower < upper, "prediction clip is invalid")
    return lower, upper, format(lower, ".17g"), format(upper, ".17g")


def _fit_prepared_ridge(
    prepared: Mapping[str, Any],
    ridge_lambda: float,
    *,
    model_id: str,
    prediction_clip: tuple[float, float],
) -> dict[str, Any]:
    ridge_lambda = float(ridge_lambda)
    _require(math.isfinite(ridge_lambda) and ridge_lambda > 0.0, "ridge lambda must be finite and positive")
    _require(type(model_id) is str and MODEL_ID_PATTERN.fullmatch(model_id) is not None, "model ID is invalid")
    lower, upper, lower_decimal, upper_decimal = _clip_contract(prediction_clip)
    singular_values = prepared["singular_values"]
    factors = singular_values / (singular_values * singular_values + ridge_lambda)
    beta = np.ascontiguousarray(prepared["vh"].T @ (factors * prepared["projected"]), dtype=np.float64)
    beta[prepared["constant_numeric_mask"] == 1.0] = 0.0
    intercept = prepared["y_mean"] - math.fsum(float(prepared["column_means"][index]) * float(beta[index]) for index in range(beta.shape[0]))
    arrays = {
        "beta": beta,
        "column_means": prepared["column_means"],
        "constant_numeric_mask": prepared["constant_numeric_mask"],
        "intercept": np.asarray([intercept], dtype=np.float64),
        "transform_means": prepared["transform_means"],
        "transform_scales": prepared["transform_scales"],
    }
    _require(all(np.isfinite(value).all() for value in arrays.values()), "nonfinite fitted artifact")
    header = {
        "categorical_blocks": _category_header(prepared["category_blocks"], prepared["column_names"]),
        "column_names_hex": [value.hex() for value in prepared["column_names"]],
        "lambda_decimal": format(ridge_lambda, ".17g"),
        "model_id": model_id,
        "numeric_scale_mask_bits": "".join("1" if value else "0" for value in prepared["numeric_scale_mask"]),
        "prediction_clip_lower_decimal": lower_decimal,
        "prediction_clip_upper_decimal": upper_decimal,
        "protocol": PROTOCOL,
        "schema": "HASH_BOUND_HELDOUT_TRANSFORM_V1",
    }
    artifact_bytes = serialize_artifact(header, arrays)
    predictions = np.asarray(
        [
            min(upper, max(lower, intercept + math.fsum(float(prepared["transformed"][row, column]) * float(beta[column]) for column in range(beta.shape[0]))))
            for row in range(prepared["transformed"].shape[0])
        ],
        dtype=np.float64,
    )
    return {
        "arrays": arrays,
        "artifact_bytes": artifact_bytes,
        "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        "header": header,
        "row_episode_bytes_sorted": prepared["row_episode_bytes_sorted"],
        "training_predictions_sorted": predictions,
    }


def fit_weighted_ridge_grid(
    row_episode_bytes: Iterable[bytes],
    row_component_bytes: Iterable[bytes],
    design: Any,
    target: Any,
    numeric_scale_mask: Iterable[bool],
    ridge_lambdas: Iterable[float],
    *,
    column_names: Iterable[bytes],
    categorical_blocks: Mapping[str, Iterable[bytes]],
    model_id: str,
    prediction_clip: tuple[float, float],
) -> dict[float, dict[str, Any]]:
    """Fit every lambda from one canonical preprocessing pass and one GESVD."""
    lambdas = [float(value) for value in ridge_lambdas]
    _require(len(lambdas) > 0 and len(set(lambdas)) == len(lambdas), "lambda grid must be nonempty and unique")
    _require(all(math.isfinite(value) and value > 0.0 for value in lambdas), "ridge lambda must be finite and positive")
    prepared = _prepare_weighted_ridge(
        row_episode_bytes,
        row_component_bytes,
        design,
        target,
        numeric_scale_mask,
        column_names=column_names,
        categorical_blocks=categorical_blocks,
    )
    return {
        value: _fit_prepared_ridge(prepared, value, model_id=model_id, prediction_clip=prediction_clip)
        for value in sorted(lambdas)
    }


def fit_weighted_ridge(
    row_episode_bytes: Iterable[bytes],
    row_component_bytes: Iterable[bytes],
    design: Any,
    target: Any,
    numeric_scale_mask: Iterable[bool],
    ridge_lambda: float,
    *,
    column_names: Iterable[bytes],
    categorical_blocks: Mapping[str, Iterable[bytes]],
    model_id: str,
    prediction_clip: tuple[float, float],
) -> dict[str, Any]:
    value = float(ridge_lambda)
    return fit_weighted_ridge_grid(
        row_episode_bytes,
        row_component_bytes,
        design,
        target,
        numeric_scale_mask,
        [value],
        column_names=column_names,
        categorical_blocks=categorical_blocks,
        model_id=model_id,
        prediction_clip=prediction_clip,
    )[value]


def transform_and_predict(
    fitted: Mapping[str, Any],
    *,
    expected_artifact_sha256: str,
    row_episode_bytes: Iterable[bytes],
    design: Any,
    column_names: Iterable[bytes],
    categorical_blocks: Mapping[str, Iterable[bytes]],
) -> dict[str, Any]:
    """Apply only a hash-bound training transform to held-out rows and clip predictions."""
    _require(set(fitted) >= {"arrays", "artifact_sha256", "header"}, "fitted artifact is incomplete")
    header = fitted["header"]
    arrays = fitted["arrays"]
    _require(type(expected_artifact_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", expected_artifact_sha256) is not None, "expected artifact digest is invalid")
    actual_artifact = serialize_artifact(header, arrays)
    actual_sha256 = hashlib.sha256(actual_artifact).hexdigest()
    _require(actual_sha256 == expected_artifact_sha256 == fitted["artifact_sha256"], "fitted artifact hash differs")
    columns = _canonical_columns(column_names)
    _require([value.hex() for value in columns] == header["column_names_hex"], "held-out column order differs from training")
    blocks = _canonical_category_blocks(categorical_blocks, columns)
    _require(_category_header(blocks, columns) == header["categorical_blocks"], "held-out category contract differs from training")
    mask_text = header["numeric_scale_mask_bits"]
    _require(type(mask_text) is str and len(mask_text) == len(columns) and set(mask_text) <= {"0", "1"}, "frozen numeric mask is invalid")
    numeric_mask = np.asarray([value == "1" for value in mask_text], dtype=np.bool_)
    rows = list(row_episode_bytes)
    _require(len(rows) > 0 and len(set(rows)) == len(rows), "held-out episode rows must be nonempty and unique")
    _require(all(isinstance(row, bytes) and row.startswith(EPISODE_DOMAIN) for row in rows), "held-out episode bytes are noncanonical")
    x = np.asarray(design, dtype=np.float64, order="C")
    _require(x.ndim == 2 and x.shape == (len(rows), len(columns)) and np.isfinite(x).all(), "held-out design differs")
    _validate_full_one_hot(x, blocks)
    order = sorted(range(len(rows)), key=lambda index: rows[index])
    rows = [rows[index] for index in order]
    x = np.ascontiguousarray(x[order, :], dtype=np.float64)
    means = np.asarray(arrays["transform_means"], dtype=np.float64)
    scales = np.asarray(arrays["transform_scales"], dtype=np.float64)
    constant_mask = np.asarray(arrays["constant_numeric_mask"], dtype=np.float64)
    beta = np.asarray(arrays["beta"], dtype=np.float64)
    intercept = float(np.asarray(arrays["intercept"], dtype=np.float64)[0])
    for value in (means, scales, constant_mask, beta):
        _require(value.shape == (len(columns),) and np.isfinite(value).all(), "fitted transform array differs")
    _require(set(float(value) for value in constant_mask) <= {0.0, 1.0}, "constant-column mask differs")
    transformed = np.empty_like(x)
    for column_index in range(len(columns)):
        if not bool(numeric_mask[column_index]):
            transformed[:, column_index] = x[:, column_index]
        elif constant_mask[column_index] == 1.0:
            _require((x[:, column_index] == means[column_index]).all(), "held-out value differs in a training-constant column")
            transformed[:, column_index] = 0.0
        else:
            _require(scales[column_index] > 0.0, "frozen numeric scale is invalid")
            transformed[:, column_index] = (x[:, column_index] - means[column_index]) / scales[column_index]
    lower = float(header["prediction_clip_lower_decimal"])
    upper = float(header["prediction_clip_upper_decimal"])
    _require(math.isfinite(lower) and math.isfinite(upper) and lower < upper, "frozen prediction clip is invalid")
    predictions = np.asarray(
        [
            min(upper, max(lower, intercept + math.fsum(float(transformed[row, column]) * float(beta[column]) for column in range(len(columns)))))
            for row in range(len(rows))
        ],
        dtype=np.float64,
    )
    prediction_bytes = serialize_predictions(zip(rows, predictions))
    return {
        "prediction_bytes": prediction_bytes,
        "prediction_sha256": hashlib.sha256(prediction_bytes).hexdigest(),
        "predictions_sorted": predictions,
        "row_episode_bytes_sorted": rows,
    }


def choose_lambda(metric_by_lambda: Mapping[float, float], tolerance: float = 1e-12) -> float:
    _require(len(metric_by_lambda) > 0, "no lambda metric")
    ordered = sorted((float(key), float(value)) for key, value in metric_by_lambda.items())
    _require(all(math.isfinite(key) and key > 0.0 and math.isfinite(value) for key, value in ordered), "invalid lambda metric")
    minimum_metric = min(metric for _, metric in ordered)
    return max(ridge_lambda for ridge_lambda, metric in ordered if abs(metric - minimum_metric) <= tolerance)


def _header_has_float(value: Any) -> bool:
    if isinstance(value, float):
        return True
    if isinstance(value, dict):
        return any(_header_has_float(key) or _header_has_float(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_header_has_float(item) for item in value)
    return False


def serialize_artifact(header: dict[str, Any], arrays: Mapping[str, Any]) -> bytes:
    _require(isinstance(header, dict) and not _header_has_float(header), "artifact header must contain no float")
    header_bytes = json.dumps(header, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    names = sorted(arrays, key=lambda name: name.encode("utf-8"))
    output = bytearray(RIDGE_DOMAIN)
    output.extend(_u32(len(header_bytes)))
    output.extend(header_bytes)
    output.extend(_u32(len(names)))
    for name in names:
        name_bytes = name.encode("utf-8", errors="strict")
        array = np.asarray(arrays[name], dtype=np.float64, order="C")
        _require(np.isfinite(array).all(), f"artifact array {name} is nonfinite")
        output.extend(_u32(len(name_bytes)))
        output.extend(name_bytes)
        output.extend(_u32(array.ndim))
        for dimension in array.shape:
            output.extend(_u64(int(dimension)))
        output.extend(np.ascontiguousarray(array.astype(">f8", copy=False)).tobytes(order="C"))
    return bytes(output)


def serialize_predictions(records: Iterable[tuple[bytes, float]]) -> bytes:
    rows = list(records)
    _require(len(rows) <= 0xFFFFFFFF, "prediction count exceeds uint32")
    _require(len({row[0] for row in rows}) == len(rows), "duplicate prediction episode")
    output = bytearray(PREDICTION_DOMAIN)
    output.extend(_u32(len(rows)))
    for episode, prediction in sorted(rows, key=lambda row: row[0]):
        _require(isinstance(episode, bytes) and episode.startswith(EPISODE_DOMAIN), "noncanonical prediction episode")
        prediction = float(prediction)
        _require(math.isfinite(prediction), "nonfinite prediction")
        output.extend(_u32(len(episode)))
        output.extend(episode)
        output.extend(struct.pack(">d", prediction))
    return bytes(output)


def artifact_sha256(header: dict[str, Any], arrays: Mapping[str, Any]) -> str:
    return hashlib.sha256(serialize_artifact(header, arrays)).hexdigest()
