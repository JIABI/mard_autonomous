"""Train/calibrate/assign/evaluate orchestration for measured HTE archives."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from opal.hte_exact import audit as A
from opal.hte_exact import common as C


PROTECTED = {
    "d6_independent_validation": C.ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1",
    "d6_validation_seal": C.ROOT / "governance" / "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_SEAL_V1.json",
    "study4p_results": C.ROOT / "outputs" / "opal_study4p_public_physical_constructibility_v1",
    "study4p_results_seal": C.ROOT / "governance" / "OPAL_STUDY4P_RESULTS_SEAL_V1.json",
}
BASELINE = C.ROOT / "governance" / "OPAL_HTE_IMPLEMENTATION_PROTECTED_BASELINE_V1.json"
READINESS = C.ROOT / "governance" / "OPAL_HTE_IMPLEMENTATION_READINESS_V1.json"


def tree_hash(path: str | Path) -> dict:
    path = Path(path)
    if path.is_file():
        files = {path.name: C.sha256_file(path)}
    elif path.is_dir():
        files = {
            str(p.relative_to(path)): C.sha256_file(p)
            for p in sorted(path.rglob("*")) if p.is_file()
        }
    else:
        files = {}
    return {"n_files": len(files), "tree_sha256": C.sha256_obj(files)}


def write_protected_baseline() -> dict:
    result = {
        "schema": "OPAL_HTE_IMPLEMENTATION_PROTECTED_BASELINE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protected": {name: tree_hash(path) for name, path in PROTECTED.items()},
    }
    C.write_json(BASELINE, result)
    return result


def protected_unchanged() -> bool:
    if not BASELINE.is_file():
        return False
    baseline = C.read_json(BASELINE)
    return all(
        tree_hash(path) == baseline["protected"].get(name)
        for name, path in PROTECTED.items()
    )


def implementation_tree_hash() -> tuple[str, int]:
    """Hash the code/design/test surface bound by the readiness record."""
    paths = list((C.ROOT / "src" / "opal" / "hte_exact").glob("*.py")) + [
        C.ROOT / "run_opal_hte_exact.sh",
        C.ROOT / "run_opal_hte_public_source_audit.sh",
        C.ROOT / "tests" / "test_hte_exact.py",
        C.ROOT / "tests" / "test_hte_public_source_audit.py",
        C.ROOT / "config" / "opal_hte_exact_smoke_v1.json",
        C.ROOT / "config" / "opal_hte_exact_v1.template.json",
        C.ROOT / "config" / "opal_hte_full_factorial_mapping_v1.template.json",
        C.ROOT / "config" / "opal_hte_public_source_audit_v1.json",
        C.ROOT / "protocol" / "OPAL_HTE_EXACT_COUNTERFACTUAL_STRUCTURAL_PROTOCOL_V1.md",
        C.ROOT / "protocol" / "OPAL_HTE_PUBLIC_ARCHIVE_COMPATIBILITY_PROTOCOL_V1.md",
        C.ROOT / "governance" / "OPAL_HTE_CANDIDATE_SOURCE_REGISTRY_V1.csv",
        C.ROOT / "design" / "hte_exact" / "README.md",
        C.ROOT / "design" / "hte_exact" / "audit_public_sources.py",
    ]
    files = {
        str(path.relative_to(C.ROOT)): C.sha256_file(path)
        for path in sorted(paths)
    }
    return C.sha256_obj(files), len(files)


def create_design_freeze(config_path: str | Path, canonical_dir: str | Path, output_path: str | Path) -> dict:
    """Bind a dataset-specific design before a formal locked evaluation."""
    config_path, canonical_dir = Path(config_path), Path(canonical_dir)
    cfg = C.read_json(config_path)
    manifest = C.read_json(canonical_dir / C.SOURCE_MANIFEST)
    if cfg.get("protocol_status") != "FROZEN_DATASET_SPECIFIC":
        raise C.HTEContractError("dataset-specific protocol is not frozen")
    if cfg.get("external_evaluation_authorized") is not True:
        raise C.HTEContractError("external evaluation is not authorized")
    governance_hashes = _verify_formal_governance_documents(cfg)
    audit = A.audit(config_path, canonical_dir)
    if audit["status"] != "HTE_COMPATIBILITY_AUDIT_PASS":
        raise C.HTEContractError(f"compatibility audit failed: {audit['failed']}")
    outcomes = C.read_csv(canonical_dir / C.OUTCOME_FILE)
    family_partition = sorted({
        (r["dataset_id"], r["family_id"], r["partition"]) for r in outcomes
    })
    freeze = {
        "schema": "OPAL_HTE_DATASET_SPECIFIC_DESIGN_FREEZE_V1",
        "status": "FROZEN_BEFORE_LOCKED_EVALUATION",
        "config_sha256": C.sha256_file(config_path),
        "source_manifest_sha256": C.sha256_file(canonical_dir / C.SOURCE_MANIFEST),
        "canonical_outcome_sha256": C.sha256_file(canonical_dir / C.OUTCOME_FILE),
        "canonical_observable_sha256": C.sha256_file(canonical_dir / C.OBSERVABLE_FILE),
        "family_partition_sha256": C.sha256_obj(family_partition),
        "registered_actions": cfg["registered_actions"],
        "outcome_orientation": cfg["outcome_orientation"],
        "g0": cfg["truth_strata"]["g0"], "g1": cfg["truth_strata"]["g1"],
        "tau_grid": cfg["policy"]["tau_grid"],
        "source_id": manifest["source_id"],
        "dataset_specific_protocol_sha256": governance_hashes[
            "dataset_specific_protocol_sha256"
        ],
        "power_report_sha256": governance_hashes["power_report_sha256"],
        "locked_outcomes_accessed_for_policy_design": False,
    }
    C.write_json(output_path, freeze)
    return freeze


def _resolve_governance_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else C.ROOT / path


def _verify_formal_governance_documents(cfg: dict) -> dict[str, str]:
    result = {}
    for path_key, hash_key in (
        ("dataset_specific_protocol_path", "dataset_specific_protocol_sha256"),
        ("power_report_path", "power_report_sha256"),
    ):
        value = cfg.get(path_key)
        if not value:
            raise C.HTEContractError(f"formal governance path missing: {path_key}")
        path = _resolve_governance_path(value)
        if not path.is_file():
            raise C.HTEContractError(f"formal governance document missing: {path}")
        actual = C.sha256_file(path)
        if cfg.get(hash_key) != actual:
            raise C.HTEContractError(f"formal governance hash drift: {hash_key}")
        result[hash_key] = actual
    protocol_path = _resolve_governance_path(cfg["dataset_specific_protocol_path"])
    header = "\n".join(protocol_path.read_text().splitlines()[:8]).upper()
    if "FROZEN" not in header or "DRAFT" in header:
        raise C.HTEContractError("dataset-specific protocol header is not FROZEN")
    power_path = _resolve_governance_path(cfg["power_report_path"])
    power = C.read_json(power_path)
    if power.get("status") not in {"POWER_AND_ASSURANCE_PASS", "DESIGN_FEASIBLE"}:
        raise C.HTEContractError("power/assurance report does not pass")
    return result


def _assert_formal_freeze(config_path: Path, canonical_dir: Path, freeze_path: Path) -> None:
    cfg = C.read_json(config_path)
    if cfg.get("run_role") != C.EVIDENCE_ROLE:
        return
    if not freeze_path.is_file():
        raise C.HTEContractError("formal design freeze is missing")
    freeze = C.read_json(freeze_path)
    expected = {
        "config_sha256": C.sha256_file(config_path),
        "source_manifest_sha256": C.sha256_file(canonical_dir / C.SOURCE_MANIFEST),
        "canonical_outcome_sha256": C.sha256_file(canonical_dir / C.OUTCOME_FILE),
        "canonical_observable_sha256": C.sha256_file(canonical_dir / C.OBSERVABLE_FILE),
    }
    if freeze.get("status") != "FROZEN_BEFORE_LOCKED_EVALUATION":
        raise C.HTEContractError("formal design freeze has wrong status")
    for key, value in expected.items():
        if freeze.get(key) != value:
            raise C.HTEContractError(f"formal design freeze drift: {key}")
    governance_hashes = _verify_formal_governance_documents(cfg)
    for key, value in governance_hashes.items():
        if freeze.get(key) != value:
            raise C.HTEContractError(f"formal design freeze governance drift: {key}")


def run(
    config_path: str | Path,
    canonical_dir: str | Path,
    output_dir: str | Path,
    freeze_path: str | Path | None = None,
) -> dict:
    config_path, canonical_dir, output_dir = map(Path, (config_path, canonical_dir, output_dir))
    cfg = C.read_json(config_path)
    audit = A.audit(config_path, canonical_dir, output_dir / "reports")
    if audit["status"] != "HTE_COMPATIBILITY_AUDIT_PASS":
        raise C.HTEContractError(f"compatibility audit failed: {audit['failed']}")
    formal = cfg.get("run_role") == C.EVIDENCE_ROLE
    if formal:
        if not audit["formal_evidence_eligible"]:
            raise C.HTEContractError("audit does not authorize formal evidence")
        if freeze_path is None:
            raise C.HTEContractError("formal run requires --freeze")
        _assert_formal_freeze(config_path, canonical_dir, Path(freeze_path))

    outcomes, observables, source_manifest = C.load_canonical(canonical_dir)
    by_partition_outcomes = {
        p: [r for r in outcomes if r["partition"] == p] for p in C.PARTITIONS
    }
    by_partition_observables = {
        p: [r for r in observables if r["partition"] == p] for p in C.PARTITIONS
    }
    actions = list(cfg["registered_actions"])
    p_cfg = cfg["policy"]
    policy = C.fit_ridge_value_policy(
        by_partition_outcomes["DEVELOPMENT"],
        by_partition_observables["DEVELOPMENT"],
        actions, cfg["outcome_orientation"],
        float(p_cfg["ridge_alpha"]), tau=0.0,
    )
    policy, tau_rows, tau_status = C.calibrate_tau(
        policy,
        by_partition_observables["CALIBRATION"],
        by_partition_outcomes["CALIBRATION"],
        list(p_cfg["tau_grid"]), cfg["outcome_orientation"],
        float(cfg["truth_strata"]["g0"]), float(cfg["truth_strata"]["g1"]),
        float(cfg["costs"]["information_cost_per_unit"]),
        float(p_cfg["null_false_activation_target"]),
        float(p_cfg["risk_alpha"]),
    )

    # Crucial ordering: write and hash locked assignments before the locked
    # outcome table is handed to the evaluator.
    assignments = C.assign_policy(
        policy, by_partition_observables["LOCKED_EVALUATION"],
        policy_id=cfg["policy"]["policy_id"],
    )
    for row in assignments:
        row["evidence_role"] = cfg["run_role"]
        row["formal_evidence_eligible"] = bool(formal)
    raw = output_dir / "raw"
    summary_dir = output_dir / "summary"
    reports = output_dir / "reports"
    C.write_csv(raw / C.ASSIGNMENT_FILE, assignments)
    assignment_seal = {
        "schema": "OPAL_HTE_POLICY_ASSIGNMENT_SEAL_V1",
        "produced_before_locked_outcome_join": True,
        "assignment_sha256": C.sha256_file(raw / C.ASSIGNMENT_FILE),
        "locked_observable_sha256": C.sha256_obj(
            by_partition_observables["LOCKED_EVALUATION"]
        ),
        "policy_bundle_sha256": C.sha256_obj(policy.as_dict()),
    }
    C.write_json(reports / "policy_assignment_seal.json", assignment_seal)

    unit_rows, summaries = C.evaluate_assignments(
        by_partition_outcomes["LOCKED_EVALUATION"], assignments, actions,
        policy.fixed_action, cfg["outcome_orientation"],
        float(cfg["truth_strata"]["g0"]), float(cfg["truth_strata"]["g1"]),
        float(cfg["costs"]["information_cost_per_unit"]),
        interval_alpha=float(p_cfg["risk_alpha"]),
    )
    for row in unit_rows + summaries + tau_rows:
        row["evidence_role"] = cfg["run_role"]
        row["formal_evidence_eligible"] = bool(formal)
    C.write_csv(raw / "tau_calibration_ledger.csv", tau_rows)
    C.write_csv(raw / "exact_measured_unit_evaluation.csv", unit_rows)
    C.write_csv(summary_dir / "exact_measured_policy_summary.csv", summaries)
    C.write_json(raw / "frozen_policy_bundle.json", policy.as_dict())
    C.write_json(reports / "tau_selection.json", tau_status)
    manifest = {
        "schema": "OPAL_HTE_EXACT_EVALUATION_MANIFEST_V1",
        "run_role": cfg["run_role"], "formal_evidence_eligible": bool(formal),
        "claim_boundary": (
            "OFFLINE_EXACT_COUNTERFACTUAL_POLICY_EVALUATION_ON_MEASURED_HTE"
            if formal else "NON_EVIDENTIARY_SYNTHETIC_MECHANICS_ONLY"
        ),
        "not_claimed": [
            "prospective_online_deployment", "facility_economic_validation",
            "causal identification under carryover or interference",
            "external validation beyond the frozen HTE population",
        ],
        "config_sha256": C.sha256_file(config_path),
        "source_manifest_sha256": C.sha256_file(canonical_dir / C.SOURCE_MANIFEST),
        "canonical_outcome_sha256": C.sha256_file(canonical_dir / C.OUTCOME_FILE),
        "canonical_observable_sha256": C.sha256_file(canonical_dir / C.OBSERVABLE_FILE),
        "assignment_sha256": assignment_seal["assignment_sha256"],
        "policy_bundle_sha256": C.sha256_file(raw / "frozen_policy_bundle.json"),
        "source_id": source_manifest["source_id"],
        "fixed_action_selected_on_development_only": policy.fixed_action,
        "locked_outcomes_used_in_policy_fit_or_tau_selection": False,
        "n_locked_units": len(unit_rows),
    }
    C.write_json(reports / "hte_analysis_manifest.json", manifest)
    return {
        "status": "HTE_EXACT_EVALUATION_COMPLETE",
        "run_role": cfg["run_role"], "formal_evidence_eligible": bool(formal),
        "fixed_action": policy.fixed_action,
        "tau_status": tau_status["selection_status"],
        "selected_tau": tau_status["selected_tau"],
        "n_locked_units": len(unit_rows),
    }
