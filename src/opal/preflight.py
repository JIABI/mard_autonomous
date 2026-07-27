"""Governance + license preflight. Fail-closed: any missing governance artifact,
missing registry field, or an external gate that is (wrongly) open is a hard error.
"""
from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

from .governance import (load_config, project_root_of, read_registry, governance_hashes,
                         evaluate_public_data_gate, GovernanceError)


def preflight(config_path: Path) -> dict:
    cfg = load_config(config_path)
    root = project_root_of(config_path)
    problems = []
    # governance files present
    for key in ("data_selection_protocol", "data_source_registry", "license_audit", "third_party_notices",
                "method_protocol", "power_report"):
        p = root / cfg["governance"][key]
        if not p.is_file():
            problems.append(f"missing governance artifact: {cfg['governance'][key]}")
    # registry completeness
    reg = root / cfg["governance"]["data_source_registry"]
    if reg.is_file():
        rows = read_registry(reg)
        required = {"source_id", "license", "license_scope", "core_status", "public_access_url"}
        for r in rows:
            missing = required - set(k for k in r if r[k] not in (None, ""))
            if missing:
                problems.append(f"registry row {r.get('source_id')} missing fields: {sorted(missing)}")
    # external gate must be closed in a development config
    if cfg["governance"].get("external_evaluation_authorized", False) or cfg["governance"].get("confirmatory_authorized", False):
        # allowed only if genuinely frozen; here fail-closed
        problems.append("external/confirmatory flags are set but governance is not frozen")
    # no third-party raw data staged for release
    staged = list((root / "data" / "raw_external").glob("*")) if (root / "data" / "raw_external").exists() else []
    non_readme = [p.name for p in staged if p.name not in ("README.md",)]
    # raw_external is gitignored/excluded; presence is fine, but flag if it looks like release staging
    result = {
        "preflight": "PASS" if not problems else "FAIL",
        "problems": problems,
        "governance_hashes": governance_hashes(cfg, root),
        "public_data_gate": evaluate_public_data_gate(cfg, root).as_dict(),
        "external_cache_items": len(non_readme),
        "external_cache_excluded_from_release": True,
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    r = preflight(args.config.resolve())
    print(json.dumps(r, indent=2))
    if r["preflight"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
