"""Shared, fail-closed utilities for the OPAL v3 lock chain."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable


class V3ContractError(RuntimeError):
    """Raised when a v3 governance or data-separation contract is violated."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise V3ContractError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            default=json_default,
            allow_nan=False,
        )
        + "\n"
    )


def json_default(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
    except ImportError:
        pass
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value)!r}")


def canonical_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def parse_bool(value: Any, *, label: str) -> bool:
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in {"true", "1", "yes"}:
        return True
    if token in {"false", "0", "no"}:
        return False
    raise V3ContractError(f"{label}: expected boolean, observed {value!r}")


def resolve_record_path(manifest_path: Path, record: dict[str, Any]) -> Path:
    raw = Path(str(record.get("path", "")))
    if not str(raw):
        raise V3ContractError("manifest file record has no path")
    path = raw if raw.is_absolute() else manifest_path.parent / raw
    path = path.resolve()
    if not path.is_file():
        raise V3ContractError(f"manifest input is missing: {path}")
    expected = str(record.get("sha256", ""))
    if not expected or sha256_file(path) != expected:
        raise V3ContractError(f"manifest input hash mismatch: {path}")
    return path


def csv_header(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration as exc:
            raise V3ContractError(f"empty CSV: {path}") from exc


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise V3ContractError(f"CSV has no header: {path}")
        return [dict(row) for row in reader]


def write_csv_rows(
    path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def require_columns(
    path: Path, observed: Iterable[str], required: Iterable[str]
) -> None:
    observed_set = set(observed)
    missing = sorted(set(required) - observed_set)
    if missing:
        raise V3ContractError(f"{path}: missing required columns {missing}")


def reject_forbidden_columns(
    path: Path, columns: Iterable[str], forbidden_tokens: Iterable[str]
) -> None:
    forbidden = {canonical_token(item) for item in forbidden_tokens}
    violations: list[str] = []
    for column in columns:
        token = canonical_token(column)
        if any(
            token == item
            or token.startswith(f"{item}_")
            or token.endswith(f"_{item}")
            or f"_{item}_" in f"_{token}_"
            for item in forbidden
        ):
            violations.append(str(column))
    if violations:
        raise V3ContractError(
            f"{path}: outcome-derived or forbidden columns present: {violations}"
        )


def require_unique(
    rows: Iterable[dict[str, Any]], columns: list[str], *, label: str
) -> None:
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        key = tuple(str(row.get(column, "")) for column in columns)
        if any(not item for item in key):
            raise V3ContractError(f"{label}: blank key in columns {columns}")
        if key in seen:
            raise V3ContractError(f"{label}: duplicate key {key}")
        seen.add(key)


def stable_fraction(value: str, salt: str) -> float:
    payload = f"{salt}\x1f{value}".encode("utf-8")
    integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return integer / float(1 << 64)


def finite_number(value: Any, *, label: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise V3ContractError(f"{label}: not numeric: {value!r}") from exc
    if not math.isfinite(parsed):
        raise V3ContractError(f"{label}: not finite: {value!r}")
    return parsed
