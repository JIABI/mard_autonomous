"""OPAL-G3 governance core: fail-closed phase gates, hashing, registry parsing.

Every external/confirmatory action must pass through require_phase(). The default
posture is CLOSED: a phase runs only when the governance contract explicitly
authorizes it, and a blocked phase writes a machine-readable status report instead
of emitting result CSVs that could be mistaken for evidence.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PhaseGateError(RuntimeError):
    """Raised when a phase is attempted without governance authorization."""


class GovernanceError(RuntimeError):
    """Raised on a hard governance/license/hash failure (fail-closed)."""


VALID_RUN_ROLES = {"development", "non_evidentiary_smoke", "non_evidentiary_exploratory_full", "external_engineering",
                   "specification_locked_external", "confirmatory_simulation"}

CORE_STATUS_PASS = "PASS"
# Sources DS01-DS08 are "core"; DS09 is excluded from core by contract.
CORE_SOURCE_IDS = {f"DS0{i}" for i in range(1, 9)}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def stable_seed(master_seed: int, *parts: object) -> int:
    digest = hashlib.sha256(("|".join([str(master_seed), *map(str, parts)])).encode()).hexdigest()
    return int(digest[:16], 16)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge a small, explicit config overlay onto a complete base config."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path, _seen: set[Path] | None = None) -> dict:
    """Load a full JSON config or a non-formal overlay with an ``extends`` base.

    Formal phase configs remain standalone files.  The overlay mechanism is used for clearly
    labelled exploratory runs so scientific defaults can be evaluated without copying or mutating
    the author-freeze candidate.
    """
    config_path = Path(path).resolve()
    seen = set() if _seen is None else set(_seen)
    if config_path in seen:
        raise GovernanceError(f"cyclic config extends chain at {config_path}")
    seen.add(config_path)
    data = json.loads(config_path.read_text())
    base_ref = data.pop("extends", None)
    if base_ref is None:
        return data
    base_path = Path(base_ref)
    if not base_path.is_absolute():
        base_path = config_path.parent / base_path
    return _deep_merge(load_config(base_path, seen), data)


def project_root_of(config_path: str | Path) -> Path:
    return Path(config_path).resolve().parents[1]


def read_registry(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@dataclass
class GateDecision:
    phase: str
    authorized: bool
    reasons: list[str] = field(default_factory=list)
    passing_sources: list[str] = field(default_factory=list)
    blocked_sources: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "phase": self.phase, "authorized": self.authorized, "reasons": self.reasons,
            "passing_sources": self.passing_sources, "blocked_sources": self.blocked_sources,
            "timestamp_utc": utc_now(),
        }


def source_passes(row: dict) -> bool:
    """Role-specific pass rule. Cite-only facility roles pass as PASS_CITE_ONLY;
    all other roles require ordinary PASS. Excluded sources never 'pass'."""
    status = row.get("core_status", "")
    scope = row.get("license_scope", "")
    if "EXCLUDED" in status:
        return False
    if scope == "cite_only":
        return status == "PASS_CITE_ONLY"
    return status == CORE_STATUS_PASS


def evaluate_public_data_gate(cfg: dict, root: Path) -> GateDecision:
    """Which registry sources pass their role-specific rule, and is the gate open?"""
    reg_path = root / cfg["governance"]["data_source_registry"]
    rows = read_registry(reg_path)
    passing, blocked = [], []
    for r in rows:
        sid = r["source_id"]
        if source_passes(r):
            passing.append(sid)
        elif sid in CORE_SOURCE_IDS:
            blocked.append(sid)
    reasons = []
    core_all_pass = CORE_SOURCE_IDS <= set(passing)
    if not core_all_pass:
        reasons.append(f"core sources not all role-PASS: blocked={sorted(set(CORE_SOURCE_IDS) & set(blocked))}")
    return GateDecision("public_data_ingestion", authorized=len(passing) > 0,
                        reasons=reasons, passing_sources=passing, blocked_sources=blocked)


def evaluate_external_evaluation_gate(cfg: dict, root: Path) -> GateDecision:
    """Specification-locked external evaluation: fail-closed unless everything is frozen."""
    reasons = []
    if not cfg["governance"].get("external_evaluation_authorized", False):
        reasons.append("config.governance.external_evaluation_authorized is false")
    # protocol must be FROZEN (not DRAFT) in its status header
    protocol = (root / cfg["governance"]["data_selection_protocol"]).read_text()
    header = "\n".join(protocol.splitlines()[:6]).upper()
    if "FROZEN" not in header or "DRAFT" in header or "BLOCKED" in header:
        reasons.append("data selection protocol status header is not FROZEN")
    pdg = evaluate_public_data_gate(cfg, root)
    if not (CORE_SOURCE_IDS <= set(pdg.passing_sources)):
        reasons.append("not every core registry record is PASS")
    # eligible pool + selection manifest must exist and be hashed
    sel = root / cfg["external"]["selection_manifest"]
    if not sel.is_file():
        reasons.append("external selection manifest is missing (pool not frozen)")
    elif not (sel.parent / (sel.name + ".sha256")).is_file() and not Path(str(sel) + ".sha256").is_file():
        reasons.append("external selection manifest is not hashed")
    return GateDecision("specification_locked_external", authorized=not reasons,
                        reasons=reasons, passing_sources=pdg.passing_sources, blocked_sources=pdg.blocked_sources)


def evaluate_confirmatory_gate(cfg: dict, root: Path) -> GateDecision:
    reasons = []
    if not cfg["governance"].get("confirmatory_authorized", False):
        reasons.append("config.governance.confirmatory_authorized is false")
    if cfg.get("protocol_status") != "FROZEN":
        reasons.append(f"protocol_status is {cfg.get('protocol_status')} (must be FROZEN)")
    pr = root / cfg["governance"]["power_report"]
    if not pr.is_file():
        reasons.append("power/compute report missing")
    else:
        pr_header = "\n".join(pr.read_text().splitlines()[:6]).upper()
        if "FROZEN" not in pr_header or "DRAFT" in pr_header:
            reasons.append("power/compute report is not FROZEN")
    return GateDecision("confirmatory_simulation", authorized=not reasons, reasons=reasons)


def require_phase(cfg: dict, root: Path, phase: str) -> GateDecision:
    """Fail-closed gate. development/smoke always allowed; others must be authorized."""
    if phase in ("development", "non_evidentiary_smoke", "non_evidentiary_exploratory_full"):
        return GateDecision(phase, authorized=True, reasons=["development/smoke always permitted"])
    if phase in ("public_data_ingestion", "external_engineering"):
        d = evaluate_public_data_gate(cfg, root)
    elif phase == "specification_locked_external":
        d = evaluate_external_evaluation_gate(cfg, root)
    elif phase == "confirmatory_simulation":
        d = evaluate_confirmatory_gate(cfg, root)
    else:
        raise PhaseGateError(f"unknown phase: {phase}")
    if not d.authorized:
        raise PhaseGateError(f"phase '{phase}' is BLOCKED: {'; '.join(d.reasons)}")
    return d


def write_status_report(root: Path, name: str, payload: dict) -> Path:
    """Machine-readable blocker/status report (never an empty result CSV)."""
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / name
    payload = {**payload, "generated_utc": utc_now()}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return path


def governance_hashes(cfg: dict, root: Path) -> dict[str, str]:
    out = {}
    for key in ("data_selection_protocol", "data_source_registry", "license_audit", "third_party_notices"):
        p = root / cfg["governance"][key]
        out[key] = sha256_file(p) if p.is_file() else "MISSING"
    return out
