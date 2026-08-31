"""Canonical identities, manifests and full-one-hot design construction."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Iterable, Sequence

from .errors import ModelFailureCode, closed_entry, require
from .private_types import (
    _FEATURE_MANIFEST_SEAL,
    FeatureManifest,
    PreActionEpisode,
    PrivateEpisode,
)


COMPONENT_DOMAIN = b"LINCS_LJP_COMPONENT_V1\x00"
EPISODE_DOMAIN = b"LINCS_LJP_EPISODE_V1\x00"


def _u32(value: int) -> bytes:
    require(type(value) is int and 0 <= value <= 0xFFFFFFFF, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return struct.pack(">I", value)


def _utf8(value: bytes) -> bytes:
    require(isinstance(value, bytes) and len(value) > 0, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    try:
        decoded = value.decode("utf-8", errors="strict")
    except UnicodeError:
        require(False, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(decoded.encode("utf-8") == value, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return value


def _canonical_decimal(value: Decimal) -> bytes:
    require(value.is_finite() and value > 0, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    rendered = format(value.normalize(), "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    require(rendered not in {"", "-0", "0"}, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return rendered.encode("ascii")


@closed_entry(ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
def parse_canonical_dose_um(canonical_dose_um: bytes) -> float:
    """Parse the one canonical dose representation used by identity and model."""
    require(isinstance(canonical_dose_um, bytes) and canonical_dose_um, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    try:
        text = canonical_dose_um.decode("ascii", errors="strict")
        decimal = Decimal(text)
    except (UnicodeError, InvalidOperation):
        require(False, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(_canonical_decimal(decimal) == canonical_dose_um, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    try:
        value = float(decimal)
    except (ValueError, OverflowError):
        require(False, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(math.isfinite(value) and value > 0.0, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    # The in-memory float must map back to the same exact canonical identity.
    require(_canonical_decimal(Decimal(str(value))) == canonical_dose_um, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return value


@closed_entry(ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
def decode_episode_fields(episode_bytes: bytes) -> tuple[bytes, bytes, bytes, bytes]:
    require(isinstance(episode_bytes, bytes) and episode_bytes.startswith(EPISODE_DOMAIN), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    offset = len(EPISODE_DOMAIN)
    fields: list[bytes] = []
    for _ in range(4):
        require(offset + 4 <= len(episode_bytes), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
        length = struct.unpack(">I", episode_bytes[offset : offset + 4])[0]
        offset += 4
        require(length > 0 and offset + length <= len(episode_bytes), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
        fields.append(_utf8(episode_bytes[offset : offset + length]))
        offset += length
    require(offset == len(episode_bytes), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    parse_canonical_dose_um(fields[3])
    return fields[0], fields[1], fields[2], fields[3]


@closed_entry(ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
def decode_component_members(component_bytes: bytes) -> tuple[bytes, ...]:
    require(isinstance(component_bytes, bytes) and component_bytes.startswith(COMPONENT_DOMAIN), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    offset = len(COMPONENT_DOMAIN)
    require(offset + 4 <= len(component_bytes), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    count = struct.unpack(">I", component_bytes[offset : offset + 4])[0]
    offset += 4
    require(count > 0, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    members: list[bytes] = []
    for _ in range(count):
        require(offset + 4 <= len(component_bytes), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
        length = struct.unpack(">I", component_bytes[offset : offset + 4])[0]
        offset += 4
        require(length > 0 and offset + length <= len(component_bytes), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
        members.append(_utf8(component_bytes[offset : offset + length]))
        offset += length
    require(
        offset == len(component_bytes)
        and tuple(members) == tuple(sorted(members))
        and len(members) == len(set(members)),
        ModelFailureCode.STOP_STRUCTURAL_CONTRACT,
    )
    return tuple(members)


@closed_entry(ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
def validate_episode_row_identity(row: PrivateEpisode | PreActionEpisode) -> float:
    batch, cell, direct_id, dose = decode_episode_fields(row.episode_bytes)
    parsed = parse_canonical_dose_um(dose)
    require(batch == row.batch and cell == row.cell, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(direct_id in decode_component_members(row.component_bytes), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(type(row.dose_um) is float and math.isfinite(row.dose_um) and row.dose_um == parsed, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return parsed


@closed_entry(ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
def encode_component(members: Iterable[bytes], official_members: frozenset[bytes]) -> bytes:
    values = sorted((_utf8(value) for value in members))
    require(len(values) > 0 and len(values) == len(set(values)), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(all(value in official_members for value in values), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return COMPONENT_DOMAIN + _u32(len(values)) + b"".join(_u32(len(value)) + value for value in values)


@closed_entry(ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
def encode_episode(
    *,
    batch: bytes,
    cell: bytes,
    direct_id: bytes,
    canonical_dose_um: bytes,
    component_members: frozenset[bytes],
    official_cells: frozenset[bytes],
) -> bytes:
    values = tuple(_utf8(value) for value in (batch, cell, direct_id, canonical_dose_um))
    require(batch in {b"LJP005", b"LJP006"}, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(cell in official_cells and direct_id in component_members, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    try:
        values[3].decode("ascii", errors="strict")
    except UnicodeError:
        require(False, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    parse_canonical_dose_um(values[3])
    return EPISODE_DOMAIN + b"".join(_u32(len(value)) + value for value in values)


def _column(prefix: bytes, value: bytes) -> bytes:
    return prefix + struct.pack(">I", len(value)) + value


def _build_manifest(
    feature_ids: Iterable[bytes],
    cells: Iterable[bytes],
    batches: Iterable[bytes],
    *,
    expected_features: int,
    expected_cells: int,
) -> FeatureManifest:
    features = tuple(_utf8(value) for value in feature_ids)
    cell_values = tuple(sorted(_utf8(value) for value in cells))
    batch_values = tuple(sorted(_utf8(value) for value in batches))
    require(len(features) == expected_features and len(set(features)) == len(features), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    try:
        numeric_ids = tuple(int(value.decode("ascii")) for value in features)
    except (UnicodeError, ValueError):
        require(False, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(all(str(value).encode("ascii") == raw and value > 0 for value, raw in zip(numeric_ids, features, strict=True)), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(numeric_ids == tuple(sorted(numeric_ids)), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(len(cell_values) == expected_cells and len(set(cell_values)) == len(cell_values), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    require(batch_values == (b"LJP005", b"LJP006"), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)

    x_profile = tuple(_column(b"X", value) for value in features)
    z_profile = tuple(_column(b"Z", value) for value in features)
    dose = (b"LOG10_DOSE_UM",)
    px = (b"CLIPPED_PX",)
    cell_columns = tuple(_column(b"CELL", value) for value in cell_values)
    batch_columns = tuple(_column(b"BATCH", value) for value in batch_values)
    x_columns = x_profile + dose + cell_columns + batch_columns
    xz_columns = x_profile + z_profile + dose + cell_columns + batch_columns
    acquisition_columns = x_profile + px + dose + cell_columns + batch_columns
    x_numeric = (True,) * (len(features) + 1) + (False,) * (len(cell_values) + len(batch_values))
    xz_numeric = (True,) * (2 * len(features) + 1) + (False,) * (len(cell_values) + len(batch_values))
    acquisition_numeric = (True,) * (len(features) + 2) + (False,) * (len(cell_values) + len(batch_values))
    category = MappingProxyType({
        "cell": cell_columns,
        "batch": batch_columns,
    })
    header: dict[str, object] = {
        "batches_hex": [value.hex() for value in batch_values],
        "cells_hex": [value.hex() for value in cell_values],
        "feature_ids_hex": [value.hex() for value in features],
        "x_columns_hex": [value.hex() for value in x_columns],
        "xz_columns_hex": [value.hex() for value in xz_columns],
        "acquisition_columns_hex": [value.hex() for value in acquisition_columns],
        "x_numeric_mask": list(x_numeric),
        "xz_numeric_mask": list(xz_numeric),
        "acquisition_numeric_mask": list(acquisition_numeric),
        "category_blocks_x": {key: [value.hex() for value in category[key]] for key in sorted(category)},
        "category_blocks_xz": {key: [value.hex() for value in category[key]] for key in sorted(category)},
        "category_blocks_acquisition": {key: [value.hex() for value in category[key]] for key in sorted(category)},
        "protocol": "LINCS_LJP_GATE1_FEATURE_MANIFEST_V1_20260818",
    }
    canonical = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    digest = hashlib.sha256(canonical).hexdigest()
    return FeatureManifest(
        features,
        cell_values,
        batch_values,
        x_columns,
        xz_columns,
        acquisition_columns,
        x_numeric,
        xz_numeric,
        acquisition_numeric,
        category,
        category,
        category,
        canonical,
        digest,
        _FEATURE_MANIFEST_SEAL,
    )


@closed_entry(ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
def build_official_feature_manifest(
    feature_ids: Iterable[bytes],
    cells: Iterable[bytes],
    batches: Iterable[bytes],
) -> FeatureManifest:
    return _build_manifest(feature_ids, cells, batches, expected_features=978, expected_cells=6)


def _finite_vector(np: object, values: object, expected: int) -> object:
    array = np.asarray(values, dtype=np.float64, order="C")
    require(array.shape == (expected,) and np.isfinite(array).all(), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return array


def _one_hot(value: bytes, categories: Sequence[bytes]) -> list[float]:
    require(value in categories, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return [1.0 if value == category else 0.0 for category in categories]


def _dose(row: PrivateEpisode | PreActionEpisode) -> float:
    value = validate_episode_row_identity(row)
    transformed = math.log10(value)
    require(math.isfinite(transformed), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return transformed


@closed_entry(ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
def design_x(np: object, rows: Sequence[PrivateEpisode | PreActionEpisode], manifest: FeatureManifest) -> object:
    require(len(rows) > 0, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    design = []
    for row in rows:
        x = _finite_vector(np, row.x, len(manifest.feature_ids))
        design.append([*x.tolist(), _dose(row), *_one_hot(row.cell, manifest.cells), *_one_hot(row.batch, manifest.batches)])
    result = np.asarray(design, dtype=np.float64, order="C")
    require(result.shape == (len(rows), len(manifest.x_columns)), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return result


@closed_entry(ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
def design_xz(np: object, rows: Sequence[PrivateEpisode], manifest: FeatureManifest) -> object:
    require(len(rows) > 0, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    design = []
    for row in rows:
        x = _finite_vector(np, row.x, len(manifest.feature_ids))
        require(row.z is not None, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
        z = _finite_vector(np, row.z, len(manifest.feature_ids))
        design.append([*x.tolist(), *z.tolist(), _dose(row), *_one_hot(row.cell, manifest.cells), *_one_hot(row.batch, manifest.batches)])
    result = np.asarray(design, dtype=np.float64, order="C")
    require(result.shape == (len(rows), len(manifest.xz_columns)), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return result


@closed_entry(ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
def design_acquisition(np: object, rows: Sequence[PreActionEpisode], manifest: FeatureManifest) -> object:
    require(len(rows) > 0, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    design = []
    for row in rows:
        x = _finite_vector(np, row.x, len(manifest.feature_ids))
        px = float(row.px)
        require(math.isfinite(px) and -1.0 <= px <= 1.0, ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
        design.append([*x.tolist(), px, _dose(row), *_one_hot(row.cell, manifest.cells), *_one_hot(row.batch, manifest.batches)])
    result = np.asarray(design, dtype=np.float64, order="C")
    require(result.shape == (len(rows), len(manifest.acquisition_columns)), ModelFailureCode.STOP_STRUCTURAL_CONTRACT)
    return result
