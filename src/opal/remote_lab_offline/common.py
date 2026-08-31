"""Shared contracts, I/O and statistics for the offline Remote Lab layer."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.stats import beta


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config" / "opal_remote_lab_offline_v1.json"
PROTOCOL = ROOT / "protocol" / "OPAL_REMOTE_LAB_PROSPECTIVE_PHYSICAL_VALIDATION_V1.md"
PACKAGE = ROOT / "external_data" / "ds03" / "causal-chamber-package"
REPORT_ROOT = ROOT / "reports" / "opal_remote_lab_offline_v1"
SMOKE_ROOT = ROOT / "reports" / "opal_remote_lab_offline_smoke_v1"
BASELINE = ROOT / "governance" / "OPAL_REMOTE_LAB_OFFLINE_PROTECTED_BASELINE_V1.json"
READINESS = ROOT / "governance" / "OPAL_REMOTE_LAB_OFFLINE_READINESS_V1.json"
TEST_EVIDENCE = ROOT / "governance" / "OPAL_REMOTE_LAB_OFFLINE_TEST_EVIDENCE_V1.json"

OFFLINE_ROLE = "NON_EVIDENTIARY_SYNTHETIC_REMOTE_LAB_SMOKE"
EXIT_MARKER = "READY_FOR_REMOTE_LAB_ACCESS_COMPATIBILITY_CHECK"
PARTITIONS = {"DEVELOPMENT", "CALIBRATION", "LOCKED_VALIDATION"}
FORBIDDEN_SECRET_KEYS = {
    "credential", "credentials", "credentials_file", "password", "api_key",
    "apikey", "secret", "token", "user", "username",
}


class RemoteLabContractError(RuntimeError):
    pass


def load_config(path: str | Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n")


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def write_csv(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in columns} for row in rows)


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_obj(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=_json_default
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def tree_hash(path: str | Path, exclude_names: set[str] | None = None) -> dict:
    path = Path(path)
    exclude_names = exclude_names or {".DS_Store", "__pycache__"}
    if path.is_file():
        files = {path.name: sha256_file(path)}
    elif path.is_dir():
        files = {
            str(item.relative_to(path)): sha256_file(item)
            for item in sorted(path.rglob("*"))
            if item.is_file()
            and not any(part in exclude_names for part in item.parts)
            and ".git" not in item.parts
            and item.suffix != ".pyc"
        }
    else:
        files = {}
    return {"n_files": len(files), "tree_sha256": sha256_obj(files)}


def cp_upper(k: int, n: int, alpha: float) -> float:
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def cp_interval(k: int, n: int, alpha: float) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if str(value).lower() in {"true", "1", "yes"}:
        return True
    if str(value).lower() in {"false", "0", "no", ""}:
        return False
    raise RemoteLabContractError(f"invalid boolean {value!r}")


def finite_float(value, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RemoteLabContractError(f"{name} is not numeric") from exc
    if not math.isfinite(result):
        raise RemoteLabContractError(f"{name} is not finite")
    return result


def assert_no_secret_keys(value: object, path: str = "root") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower().strip()
            if normalized in FORBIDDEN_SECRET_KEYS:
                raise RemoteLabContractError(f"secret-bearing key prohibited: {path}.{key}")
            assert_no_secret_keys(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_no_secret_keys(child, f"{path}[{index}]")


def action_order(cfg: dict) -> list[str]:
    return list(cfg["registered_capacity_actions"])


def action_sizes(cfg: dict) -> dict[str, int]:
    return {
        action: int(row["n_settings"])
        for action, row in cfg["registered_capacity_actions"].items()
    }


def action_costs(cfg: dict) -> dict[str, float]:
    return {
        action: float(row["candidate_normalized_cost"])
        for action, row in cfg["registered_capacity_actions"].items()
    }


def ensure_disjoint(groups: Iterable[set[str]]) -> bool:
    seen: set[str] = set()
    for group in groups:
        if seen & group:
            return False
        seen |= group
    return True

