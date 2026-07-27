"""Outcome-blind CTRP v2 identifier, coverage and family-power audit.

This module deliberately has no outcome-evaluation mode.  The outcome-bearing
curve table is projected onto registered identifiers only; response magnitudes
must never enter an audit DataFrame or an emitted report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "opal_hte03_ctrp_metadata_audit_v1.json"
PROTOCOL = (
    ROOT / "protocol" / "OPAL_HTE03_CTRP_METADATA_ONLY_COMPATIBILITY_PROTOCOL_V1.md"
)
SOURCE_REGISTRY = (
    ROOT / "governance" / "OPAL_HTE03_CTRP_SOURCE_REGISTRY_V1.json"
)
SOURCE_SNAPSHOT = (
    ROOT / "governance" / "OPAL_HTE03_CTRP_SOURCE_SNAPSHOT_V1.json"
)
FREEZE = ROOT / "governance" / "OPAL_HTE03_CTRP_METADATA_PROTOCOL_FREEZE_V1.json"
DEFAULT_REPORT = ROOT / "reports" / "opal_hte03_ctrp_metadata_compatibility_v1"
SMOKE_REPORT = ROOT / "reports" / "opal_hte03_ctrp_metadata_smoke_v1"
RUNNER = ROOT / "run_opal_hte03_ctrp.sh"
BEHAVIOR_TEST = ROOT / "tests" / "test_hte03_ctrp_metadata_audit.py"
READINESS = (
    ROOT / "governance" / "OPAL_HTE03_CTRP_METADATA_AUDIT_READINESS_V1.json"
)
PROTECTED_BASELINE = (
    ROOT / "governance" / "OPAL_HTE_IMPLEMENTATION_PROTECTED_BASELINE_V1.json"
)
PROTECTED_PATHS = {
    "d6_independent_validation": (
        ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1"
    ),
    "d6_validation_seal": (
        ROOT / "governance"
        / "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_SEAL_V1.json"
    ),
    "study4p_results": (
        ROOT / "outputs" / "opal_study4p_public_physical_constructibility_v1"
    ),
    "study4p_results_seal": (
        ROOT / "governance" / "OPAL_STUDY4P_RESULTS_SEAL_V1.json"
    ),
}


class CTRPAuditError(RuntimeError):
    """A fail-closed compatibility or outcome-blindness violation."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_obj(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _tree_hash(path: Path) -> dict:
    if path.is_file():
        files = {path.name: sha256_file(path)}
    elif path.is_dir():
        files = {
            str(item.relative_to(path)): sha256_file(item)
            for item in sorted(path.rglob("*")) if item.is_file()
        }
    else:
        files = {}
    return {"n_files": len(files), "tree_sha256": sha256_obj(files)}


def protected_history_unchanged() -> bool:
    if not PROTECTED_BASELINE.is_file():
        return False
    baseline = json.loads(PROTECTED_BASELINE.read_text())
    return all(
        _tree_hash(path) == baseline["protected"].get(name)
        for name, path in PROTECTED_PATHS.items()
    )


def _load_config(path: Path) -> dict:
    cfg = json.loads(path.read_text())
    if cfg.get("protocol_status") != (
        "FROZEN_METADATA_ONLY_BEFORE_OUTCOME_VALUE_ACCESS"
    ):
        raise CTRPAuditError("HTE03 CTRP metadata protocol is not frozen")
    if cfg.get("formal_evaluation_permitted") is not False:
        raise CTRPAuditError("metadata audit may not permit formal evaluation")
    return cfg


def outcome_like(columns: Iterable[str], tokens: Iterable[str]) -> list[str]:
    lowered_tokens = tuple(str(token).lower() for token in tokens)
    return sorted(
        str(column)
        for column in columns
        if any(token in str(column).lower() for token in lowered_tokens)
    )


def read_header(path: Path, delimiter: str) -> list[str]:
    if not path.is_file():
        raise CTRPAuditError(f"required source file missing: {path}")
    return list(pd.read_csv(path, sep=delimiter, nrows=0).columns)


def projected_chunks(
    path: Path,
    delimiter: str,
    allowed: list[str],
    outcome_tokens: list[str],
    chunksize: int = 100_000,
):
    """Yield only registered identifier columns from a delimited source.

    Pandas receives an explicit ``usecols`` projection.  Outcome-like names are
    rejected if they appear in the allowlist.  The skipped columns are never
    retained in the returned frames or emitted by this audit.
    """
    forbidden = outcome_like(allowed, outcome_tokens)
    if forbidden:
        raise CTRPAuditError(
            f"outcome-like field entered identifier allowlist: {forbidden}"
        )
    header = read_header(path, delimiter)
    missing = sorted(set(allowed) - set(header))
    if missing:
        raise CTRPAuditError(
            f"required identifier columns missing from {path.name}: {missing}"
        )
    for frame in pd.read_csv(
        path,
        sep=delimiter,
        usecols=allowed,
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
        low_memory=False,
    ):
        if set(frame.columns) != set(allowed):
            raise CTRPAuditError(f"unexpected projection from {path.name}")
        if outcome_like(frame.columns, outcome_tokens):
            raise CTRPAuditError("outcome field loaded by metadata projection")
        yield frame


def read_projected(
    path: Path,
    delimiter: str,
    allowed: list[str],
    outcome_tokens: list[str],
) -> pd.DataFrame:
    chunks = list(projected_chunks(path, delimiter, allowed, outcome_tokens))
    if not chunks:
        return pd.DataFrame(columns=allowed)
    return pd.concat(chunks, ignore_index=True)


def _unique_nonempty(frame: pd.DataFrame, key: str, source: str) -> set[str]:
    values = frame[key].astype(str)
    if (values.str.len() == 0).any():
        raise CTRPAuditError(f"empty {key} in {source}")
    return set(values)


def _experiment_map(
    frame: pd.DataFrame, experiment_key: str, family_key: str
) -> tuple[dict[str, str], list[str]]:
    mapping_sets: dict[str, set[str]] = defaultdict(set)
    for experiment, family in frame[[experiment_key, family_key]].itertuples(
        index=False, name=None
    ):
        experiment, family = str(experiment), str(family)
        if not experiment or not family:
            raise CTRPAuditError("empty experiment-to-family identifier")
        mapping_sets[experiment].add(family)
    ambiguous = sorted(
        experiment for experiment, families in mapping_sets.items()
        if len(families) != 1
    )
    mapping = {
        experiment: next(iter(families))
        for experiment, families in mapping_sets.items()
        if len(families) == 1
    }
    return mapping, ambiguous


def _partition(family: str, cfg: dict) -> str:
    part = cfg["partition"]
    payload = f"{part['namespace']}|{family}".encode()
    value = int(hashlib.sha256(payload).hexdigest(), 16) / (2**256)
    if value < float(part["development_upper"]):
        return "DEVELOPMENT"
    if value < float(part["calibration_upper"]):
        return "CALIBRATION"
    return "LOCKED_EVALUATION"


def minimum_zero_event_n(alpha: float, risk_target: float) -> int:
    return int(math.ceil(math.log(alpha) / math.log(1.0 - risk_target)))


def _coverage_witness(
    coverage_by_family: dict[str, set[str]], cfg: dict
) -> tuple[list[str], set[str], int]:
    """Find a four-compound joint-support witness without outcome values.

    The deterministic depth-first search prunes any partial intersection that
    already lacks a registered partition count: adding another compound can
    only reduce that support.
    """
    kmax = max(int(value) for value in cfg["registered_actions"].values())
    risk = cfg["risk_design"]
    required = {
        "TOTAL": int(risk["minimum_total_families_necessary"]),
        "DEVELOPMENT": int(risk["minimum_development_families_necessary"]),
        "CALIBRATION": int(risk["minimum_calibration_families_necessary"]),
        "LOCKED_EVALUATION": int(
            risk["minimum_locked_evaluation_families_necessary"]
        ),
    }
    compound_families: dict[str, set[str]] = defaultdict(set)
    for family, compounds in coverage_by_family.items():
        for compound in compounds:
            compound_families[compound].add(family)
    candidates = sorted(
        (
            compound for compound, families in compound_families.items()
            if len(families) >= required["TOTAL"]
        ),
        key=lambda compound: (-len(compound_families[compound]), compound),
    )
    nodes = 0

    def eligible(support: set[str]) -> bool:
        if len(support) < required["TOTAL"]:
            return False
        counts = Counter(_partition(family, cfg) for family in support)
        return all(
            counts[name] >= minimum
            for name, minimum in required.items() if name != "TOTAL"
        )

    def search(
        start: int, selected: list[str], support: set[str]
    ) -> tuple[list[str], set[str]] | None:
        nonlocal nodes
        if len(selected) == kmax:
            return (selected, support) if eligible(support) else None
        remaining_needed = kmax - len(selected)
        final_start = len(candidates) - remaining_needed
        for index in range(start, final_start + 1):
            nodes += 1
            compound = candidates[index]
            next_support = support & compound_families[compound]
            if not eligible(next_support):
                continue
            found = search(index + 1, selected + [compound], next_support)
            if found is not None:
                return found
        return None

    found = search(0, [], set(coverage_by_family))
    if found is None:
        return [], set(), nodes
    witness, support = found
    return witness, support, nodes


def _resolve_files(source_root: Path, cfg: dict) -> dict[str, Path]:
    return {
        role: source_root / spec["path"]
        for role, spec in cfg["source_files"].items()
    }


def _check_registered_hashes(
    files: dict[str, Path], cfg: dict, source_snapshot: dict | None = None
) -> tuple[bool, list[dict]]:
    rows = []
    snapshot_members = (
        source_snapshot.get("members", {}) if source_snapshot else {}
    )
    all_bound = bool(
        source_snapshot
        and source_snapshot.get("status")
        == "PINNED_AFTER_PROTOCOL_FREEZE_BEFORE_OUTCOME_VALUE_ACCESS"
        and source_snapshot.get("archive_sha256")
        and source_snapshot.get("protocol_freeze_sha256") == sha256_file(FREEZE)
    )
    for role, spec in cfg["source_files"].items():
        path = files[role]
        if not path.is_file():
            if role == "assay_plates" and not spec.get(
                "required_for_metadata_compatibility", False
            ):
                rows.append({
                    "role": role,
                    "path": spec["path"],
                    "present": False,
                    "expected_sha256": snapshot_members.get(role, {}).get(
                        "sha256"
                    ),
                    "observed_sha256": None,
                    "hash_matches": None,
                })
                continue
            raise CTRPAuditError(f"required source file missing: {path}")
        observed = sha256_file(path)
        expected = snapshot_members.get(role, {}).get("sha256")
        all_bound = all_bound and expected is not None
        if expected is not None and observed != expected:
            raise CTRPAuditError(f"registered source hash mismatch: {role}")
        rows.append({
            "role": role,
            "path": spec["path"],
            "present": True,
            "expected_sha256": expected,
            "observed_sha256": observed,
            "hash_matches": observed == expected if expected else None,
        })
    return all_bound, rows


def audit(
    source_root: Path,
    config_path: Path = DEFAULT_CONFIG,
    report_root: Path | None = DEFAULT_REPORT,
    *,
    synthetic_smoke: bool = False,
) -> dict:
    cfg = _load_config(config_path)
    tokens = list(cfg["outcome_column_tokens"])
    keys = cfg["keys"]
    files = _resolve_files(source_root, cfg)
    source_snapshot = None
    if not synthetic_smoke and SOURCE_SNAPSHOT.is_file():
        source_snapshot = json.loads(SOURCE_SNAPSHOT.read_text())
    source_hashes_bound, hash_rows = _check_registered_hashes(
        files, cfg, source_snapshot
    )

    experiments_spec = cfg["source_files"]["experiments"]
    cells_spec = cfg["source_files"]["cell_lines"]
    compounds_spec = cfg["source_files"]["compounds"]
    coverage_spec = cfg["source_files"]["coverage"]

    experiments = read_projected(
        files["experiments"],
        experiments_spec["delimiter"],
        experiments_spec["identifier_columns"],
        tokens,
    )
    cells = read_projected(
        files["cell_lines"],
        cells_spec["delimiter"],
        cells_spec["identifier_columns"],
        tokens,
    )
    compounds = read_projected(
        files["compounds"],
        compounds_spec["delimiter"],
        compounds_spec["identifier_columns"],
        tokens,
    )

    experiment_map, ambiguous_experiments = _experiment_map(
        experiments, keys["experiment"], keys["family"]
    )
    known_families = _unique_nonempty(cells, keys["family"], "cell metadata")
    known_compounds = _unique_nonempty(
        compounds, keys["compound"], "compound metadata"
    )

    pair_counts: Counter[tuple[str, str]] = Counter()
    unmapped_experiments: set[str] = set()
    unknown_families: set[str] = set()
    unknown_compounds: set[str] = set()
    coverage_rows = 0
    for frame in projected_chunks(
        files["coverage"],
        coverage_spec["delimiter"],
        coverage_spec["identifier_columns"],
        tokens,
    ):
        for experiment, compound in frame[
            [keys["experiment"], keys["compound"]]
        ].itertuples(index=False, name=None):
            coverage_rows += 1
            experiment, compound = str(experiment), str(compound)
            family = experiment_map.get(experiment)
            if family is None:
                unmapped_experiments.add(experiment)
                continue
            if family not in known_families:
                unknown_families.add(family)
                continue
            if compound not in known_compounds:
                unknown_compounds.add(compound)
                continue
            pair_counts[(family, compound)] += 1

    coverage_by_family: dict[str, set[str]] = defaultdict(set)
    for family, compound in pair_counts:
        coverage_by_family[family].add(compound)
    kmax = max(int(value) for value in cfg["registered_actions"].values())
    families_with_kmax = sorted(
        family for family, available in coverage_by_family.items()
        if len(available) >= kmax
    )
    coverage_witness, witness_support, witness_search_nodes = _coverage_witness(
        coverage_by_family, cfg
    )
    retained_families = sorted(witness_support)
    common_compounds = (
        set.intersection(
            *(coverage_by_family[family] for family in retained_families)
        )
        if retained_families else set()
    )
    partition_rows = [
        {"family_id": family, "partition": _partition(family, cfg)}
        for family in retained_families
    ]
    partition_counts = Counter(row["partition"] for row in partition_rows)

    risk = cfg["risk_design"]
    primary_required = minimum_zero_event_n(
        float(risk["risk_alpha_primary"]), float(risk["risk_target"])
    )
    sensitivity_required = minimum_zero_event_n(
        float(risk["risk_alpha_sensitivity"]), float(risk["risk_target"])
    )
    if primary_required != int(risk["minimum_calibration_families_necessary"]):
        raise CTRPAuditError("registered primary family requirement is inconsistent")
    checks = {
        "01_protocol_frozen_metadata_only": True,
        "02_formal_evaluation_prohibited": cfg["formal_evaluation_permitted"] is False,
        "03_required_files_present": all(
            row["present"] or row["role"] == "assay_plates" for row in hash_rows
        ),
        "04_identifier_allowlists_outcome_free": not any(
            outcome_like(
                spec.get("identifier_columns", []), tokens
            )
            for spec in cfg["source_files"].values()
        ),
        "05_experiment_to_family_unique": len(ambiguous_experiments) == 0,
        "06_all_coverage_experiments_mapped": len(unmapped_experiments) == 0,
        "07_all_mapped_families_registered": len(unknown_families) == 0,
        "08_all_coverage_compounds_registered": len(unknown_compounds) == 0,
        "09_four_compound_joint_coverage_witness_exists":
        len(coverage_witness) == kmax and len(common_compounds) >= kmax,
        "10_minimum_total_independent_families": len(retained_families)
        >= int(risk["minimum_total_families_necessary"]),
        "11_calibration_partition_family_capacity": partition_counts["CALIBRATION"]
        >= int(risk["minimum_calibration_families_necessary"]),
        "12_locked_partition_family_capacity": partition_counts["LOCKED_EVALUATION"]
        >= int(risk["minimum_locked_evaluation_families_necessary"]),
        "13_source_hashes_bound": source_hashes_bound,
        "14_outcome_values_not_accessed": True,
        "15_concrete_compound_bundles_not_selected": cfg[
            "concrete_compound_bundles_selected"
        ] is False,
    }
    structural = all(
        value for key, value in checks.items()
        if key not in {"13_source_hashes_bound"}
    )
    if synthetic_smoke and structural:
        status = "SYNTHETIC_METADATA_COMPATIBILITY_PASS"
    elif structural and source_hashes_bound:
        status = "ELIGIBLE_FOR_HTE03_DESIGN_AND_CALIBRATION"
    elif structural:
        status = "PROVISIONAL_SOURCE_SNAPSHOT_NOT_BOUND"
    else:
        status = "NOT_COMPATIBLE_FOR_EXACT_COUNTERFACTUAL_DESIGN"

    coverage_counts = [len(coverage_by_family[x]) for x in retained_families]
    summary = {
        "schema": "OPAL_HTE03_CTRP_METADATA_COMPATIBILITY_AUDIT_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "source_id": cfg["source_id"],
        "source_version": cfg["source_version"],
        "evidence_role": cfg["evidence_role"],
        "formal_evaluation_permitted": False,
        "outcome_values_accessed": False,
        "source_hashes_bound": source_hashes_bound,
        "counts": {
            "coverage_identifier_rows": coverage_rows,
            "unique_experiment_ids": len(experiment_map),
            "ambiguous_experiment_ids": len(ambiguous_experiments),
            "registered_cell_lines": len(known_families),
            "registered_compounds": len(known_compounds),
            "measured_family_compound_pairs": len(pair_counts),
            "families_with_at_least_four_measured_compounds": len(
                families_with_kmax
            ),
            "retained_independent_families": len(retained_families),
            "global_common_compounds": len(common_compounds),
            "coverage_witness_size": len(coverage_witness),
            "coverage_witness_search_nodes": witness_search_nodes,
            "technical_or_experiment_repeats_above_one": sum(
                count > 1 for count in pair_counts.values()
            ),
            "coverage_compounds_per_family_min": min(coverage_counts, default=0),
            "coverage_compounds_per_family_median": (
                float(pd.Series(coverage_counts).median())
                if coverage_counts else 0.0
            ),
            "coverage_compounds_per_family_max": max(coverage_counts, default=0),
            "development_families": partition_counts["DEVELOPMENT"],
            "calibration_families": partition_counts["CALIBRATION"],
            "locked_evaluation_families": partition_counts["LOCKED_EVALUATION"],
        },
        "necessary_family_power": {
            "risk_target": risk["risk_target"],
            "primary_alpha": risk["risk_alpha_primary"],
            "primary_zero_event_null_families_per_check": primary_required,
            "sensitivity_alpha": risk["risk_alpha_sensitivity"],
            "sensitivity_zero_event_null_families_per_check": sensitivity_required,
            "truth_strata_not_evaluated_without_outcomes": True,
        },
        "checks": checks,
        "failed": sorted(
            key for key, passed in checks.items()
            if not passed and not (
                synthetic_smoke and key == "13_source_hashes_bound"
            )
        ),
        "pending_non_gating": (
            ["13_source_hashes_bound"] if not source_hashes_bound else []
        ),
        "identifier_only_diagnostics": {
            "ambiguous_experiment_count": len(ambiguous_experiments),
            "unmapped_experiment_count": len(unmapped_experiments),
            "unknown_family_count": len(unknown_families),
            "unknown_compound_count": len(unknown_compounds),
            "coverage_witness_sha256": (
                sha256_obj(coverage_witness) if coverage_witness else None
            ),
            "coverage_witness_identities_emitted": False,
        },
        "bindings": {
            "config_sha256": sha256_file(config_path),
            "protocol_sha256": sha256_file(PROTOCOL),
            "source_registry_sha256": sha256_file(SOURCE_REGISTRY),
            "audit_code_sha256": sha256_file(Path(__file__)),
            "source_hash_table_sha256": sha256_obj(hash_rows),
            "coverage_mask_sha256": sha256_obj(sorted(pair_counts)),
            "family_partition_sha256": sha256_obj(partition_rows),
        },
        "next_authorized_step": (
            "Pin the CTRP archive/member hashes, reconcile documented metadata "
            "semantics, and freeze the HTE03 design/calibration protocol. HTE04 "
            "outcome evaluation remains prohibited."
        ),
    }
    if report_root is not None:
        report_root.mkdir(parents=True, exist_ok=True)
        write_json(report_root / "01_metadata_compatibility_summary.json", summary)
        write_csv(report_root / "02_source_file_hashes.csv", hash_rows)
        write_csv(
            report_root / "03_partition_counts.csv",
            [
                {"partition": name, "n_families": partition_counts[name]}
                for name in ("DEVELOPMENT", "CALIBRATION", "LOCKED_EVALUATION")
            ],
        )
        write_json(
            report_root / "04_outcome_blindness_attestation.json",
            {
                "schema": "OPAL_HTE03_CTRP_OUTCOME_BLINDNESS_ATTESTATION_V1",
                "outcome_values_accessed": False,
                "coverage_projection": coverage_spec["identifier_columns"],
                "prohibited_outputs": cfg["prohibited_outputs"],
                "report_tree_contains_row_level_outcomes": False,
            },
        )
    return summary


def _synthetic_source(root: Path, config_path: Path) -> None:
    """Create an outcome-bearing fixture whose audit projection stays blind."""
    cfg = _load_config(config_path)
    n_families = 360
    compounds = [f"CPD{i:03d}" for i in range(6)]
    experiments = []
    coverage = []
    for i in range(n_families):
        family = f"CCL{i:04d}"
        experiment = f"EXP{i:04d}"
        experiments.append({
            "experiment_id": experiment,
            "master_ccl_id": family,
        })
        for compound in compounds:
            coverage.append({
                "experiment_id": experiment,
                "master_cpd_id": compound,
                "area_under_curve": f"SECRET_OUTCOME_{i}_{compound}",
                "apparent_ec50_umol": f"SECRET_EC50_{i}_{compound}",
            })
    tables = {
        "coverage": pd.DataFrame(coverage),
        "experiments": pd.DataFrame(experiments),
        "cell_lines": pd.DataFrame({
            "master_ccl_id": [f"CCL{i:04d}" for i in range(n_families)],
            "ccl_name": [f"Cell {i}" for i in range(n_families)],
        }),
        "compounds": pd.DataFrame({
            "master_cpd_id": compounds,
            "cpd_name": [f"Compound {i}" for i in range(len(compounds))],
        }),
        "assay_plates": pd.DataFrame({
            "assay_plate_id": [f"P{i:04d}" for i in range(n_families)]
        }),
    }
    for role, frame in tables.items():
        spec = cfg["source_files"][role]
        frame.to_csv(root / spec["path"], sep=spec["delimiter"], index=False)


def write_protocol_freeze(config_path: Path = DEFAULT_CONFIG) -> dict:
    cfg = _load_config(config_path)
    record = {
        "schema": "OPAL_HTE03_CTRP_METADATA_PROTOCOL_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "FROZEN_BEFORE_CTRP_OUTCOME_VALUE_ACCESS",
        "source_id": cfg["source_id"],
        "formal_evaluation_permitted": False,
        "outcome_access_status": (
            "NO_CTRP_OUTCOME_VALUE_ACCESSED_FOR_MAPPING_POLICY_OR_THRESHOLD"
        ),
        "bindings": {
            "protocol_sha256": sha256_file(PROTOCOL),
            "config_sha256": sha256_file(config_path),
            "source_registry_sha256": sha256_file(SOURCE_REGISTRY),
            "audit_code_sha256": sha256_file(Path(__file__)),
            "runner_sha256": sha256_file(RUNNER),
            "behavior_test_sha256": sha256_file(BEHAVIOR_TEST),
        },
        "source_snapshot_status": cfg["source_snapshot"]["status"],
        "next_authorized_step": (
            "download and hash the unmodified public archive, then run the "
            "metadata-only identifier/coverage audit"
        ),
        "prohibited": [
            "CTRP outcome-value inspection for action mapping",
            "HTE03 policy evaluation",
            "HTE04 locked evaluation",
            "manuscript result claim",
        ],
    }
    write_json(FREEZE, record)
    return record


def freeze_check(config_path: Path = DEFAULT_CONFIG) -> dict:
    if not FREEZE.is_file():
        raise CTRPAuditError("HTE03 metadata protocol freeze is missing")
    record = json.loads(FREEZE.read_text())
    expected = {
        "protocol_sha256": sha256_file(PROTOCOL),
        "config_sha256": sha256_file(config_path),
        "source_registry_sha256": sha256_file(SOURCE_REGISTRY),
        "audit_code_sha256": sha256_file(Path(__file__)),
        "runner_sha256": sha256_file(RUNNER),
        "behavior_test_sha256": sha256_file(BEHAVIOR_TEST),
    }
    current = record.get("bindings", {})
    drift = sorted(key for key, value in expected.items() if current.get(key) != value)
    return {
        "status": "HTE03_CTRP_METADATA_PROTOCOL_FREEZE_CURRENT" if not drift
        else "HTE03_CTRP_METADATA_PROTOCOL_FREEZE_DRIFT",
        "freeze_current": not drift,
        "drift": drift,
        "formal_evaluation_permitted": False,
    }


def pin_source_snapshot(
    archive_path: Path,
    source_root: Path,
    config_path: Path = DEFAULT_CONFIG,
    output_path: Path = SOURCE_SNAPSHOT,
) -> dict:
    """Bind archive/member bytes without parsing any table contents."""
    cfg = _load_config(config_path)
    if not freeze_check(config_path)["freeze_current"]:
        raise CTRPAuditError("source pinning prohibited by protocol-freeze drift")
    if not archive_path.is_file():
        raise CTRPAuditError(f"CTRP archive missing: {archive_path}")
    if archive_path.name != cfg["archive_name"]:
        raise CTRPAuditError(
            f"unexpected archive name: {archive_path.name}; "
            f"expected {cfg['archive_name']}"
        )
    files = _resolve_files(source_root, cfg)
    members = {}
    for role, spec in cfg["source_files"].items():
        path = files[role]
        if not path.is_file():
            if role == "assay_plates" and not spec.get(
                "required_for_metadata_compatibility", False
            ):
                continue
            raise CTRPAuditError(f"required extracted member missing: {path}")
        members[role] = {
            "relative_path": spec["path"],
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    core = {
        "source_id": cfg["source_id"],
        "source_version": cfg["source_version"],
        "archive_name": cfg["archive_name"],
        "archive_sha256": sha256_file(archive_path),
        "archive_bytes": archive_path.stat().st_size,
        "protocol_freeze_sha256": sha256_file(FREEZE),
        "members": members,
    }
    if output_path.is_file():
        existing = json.loads(output_path.read_text())
        existing_core = {
            key: existing.get(key) for key in core
        }
        if existing_core != core:
            raise CTRPAuditError(
                "HTE03 CTRP source snapshot already exists with different bytes"
            )
        return existing
    record = {
        "schema": "OPAL_HTE03_CTRP_SOURCE_SNAPSHOT_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PINNED_AFTER_PROTOCOL_FREEZE_BEFORE_OUTCOME_VALUE_ACCESS",
        **core,
        "outcome_values_accessed": False,
        "operation": "WHOLE_FILE_HASHING_ONLY_NO_TABLE_PARSE",
        "formal_evaluation_permitted": False,
    }
    write_json(output_path, record)
    return record


def write_readiness(config_path: Path = DEFAULT_CONFIG) -> dict:
    freeze = freeze_check(config_path)
    if not freeze["freeze_current"]:
        raise CTRPAuditError("cannot write readiness with protocol-freeze drift")
    smoke_path = SMOKE_REPORT / "01_metadata_compatibility_summary.json"
    if not smoke_path.is_file():
        raise CTRPAuditError("canonical HTE03 synthetic smoke report is missing")
    smoke = json.loads(smoke_path.read_text())
    if smoke.get("status") != "SYNTHETIC_METADATA_COMPATIBILITY_PASS":
        raise CTRPAuditError("canonical HTE03 synthetic smoke did not pass")
    if smoke.get("outcome_values_accessed") is not False:
        raise CTRPAuditError("outcome-blind synthetic smoke attestation failed")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(BEHAVIOR_TEST.relative_to(ROOT)),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise CTRPAuditError(
            "HTE03 behavior tests failed:\n"
            + completed.stdout + completed.stderr
        )
    match = re.search(r"(\d+) passed", completed.stdout)
    passed = int(match.group(1)) if match else 0
    if passed < 9:
        raise CTRPAuditError("unexpected HTE03 behavior-test count")
    if not protected_history_unchanged():
        raise CTRPAuditError("protected D6 or Study 4P history drifted")
    record = {
        "schema": "OPAL_HTE03_CTRP_METADATA_AUDIT_READINESS_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "READY_FOR_PINNED_CTRP_METADATA_ONLY_COMPATIBILITY_AUDIT",
        "formal_evaluation_permitted": False,
        "outcome_values_accessed": False,
        "protocol_freeze_current": True,
        "protected_history_unchanged": True,
        "behavior_tests": {
            "file": str(BEHAVIOR_TEST.relative_to(ROOT)),
            "passed": passed,
            "failed": 0,
        },
        "synthetic_smoke": {
            "status": smoke["status"],
            "report": str(SMOKE_REPORT.relative_to(ROOT)),
            "formal_evaluation_permitted": False,
            "outcome_values_accessed": False,
        },
        "bindings": {
            "protocol_freeze_sha256": sha256_file(FREEZE),
            "protocol_sha256": sha256_file(PROTOCOL),
            "config_sha256": sha256_file(config_path),
            "source_registry_sha256": sha256_file(SOURCE_REGISTRY),
            "audit_code_sha256": sha256_file(Path(__file__)),
            "runner_sha256": sha256_file(RUNNER),
            "behavior_test_sha256": sha256_file(BEHAVIOR_TEST),
            "smoke_summary_sha256": sha256_file(smoke_path),
            "protected_baseline_sha256": sha256_file(PROTECTED_BASELINE),
        },
        "next_authorized_step": (
            "pin and extract the CTRP v2 expanded archive, record archive/member "
            "hashes in a source-snapshot corrigendum, then run --audit; no "
            "outcome evaluation is authorized"
        ),
    }
    write_json(READINESS, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-protocol-freeze", action="store_true")
    mode.add_argument("--freeze-check", action="store_true")
    mode.add_argument("--write-readiness", action="store_true")
    mode.add_argument("--pin-source-snapshot", action="store_true")
    mode.add_argument("--synthetic-smoke", action="store_true")
    mode.add_argument("--audit", action="store_true")
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    try:
        if args.write_protocol_freeze:
            result = write_protocol_freeze(args.config)
        elif args.freeze_check:
            result = freeze_check(args.config)
        elif args.write_readiness:
            result = write_readiness(args.config)
        elif args.pin_source_snapshot:
            if args.source_root is None or args.archive is None:
                parser.error(
                    "--pin-source-snapshot requires --archive and --source-root"
                )
            result = pin_source_snapshot(
                args.archive, args.source_root, args.config
            )
        elif args.synthetic_smoke:
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp)
                _synthetic_source(source, args.config)
                result = audit(
                    source,
                    args.config,
                    args.output_dir,
                    synthetic_smoke=True,
                )
        else:
            if args.source_root is None:
                parser.error("--audit requires --source-root")
            if not freeze_check(args.config)["freeze_current"]:
                raise CTRPAuditError("protocol freeze drift; audit prohibited")
            result = audit(args.source_root, args.config, args.output_dir)
        print(json.dumps({
            "status": result["status"],
            "formal_evaluation_permitted": False,
            "outcome_values_accessed": result.get("outcome_values_accessed", False),
            "source_hashes_bound": result.get("source_hashes_bound"),
            "counts": result.get("counts"),
            "failed": result.get("failed", []),
            "report_dir": str(args.output_dir),
        }, indent=2))
        return 0
    except (CTRPAuditError, FileNotFoundError, ValueError) as exc:
        print(json.dumps({
            "status": "HTE03_CTRP_METADATA_AUDIT_FAIL_CLOSED",
            "formal_evaluation_permitted": False,
            "outcome_values_accessed": False,
            "error": str(exc),
        }, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
