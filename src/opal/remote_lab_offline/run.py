"""Command-line entry point for the Remote Lab offline implementation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from opal.remote_lab_offline import common as C
from opal.remote_lab_offline.api_contract import (
    validate_capability_snapshot,
)
from opal.remote_lab_offline.pipeline import (
    freeze_protected_baseline,
    implementation_tree_hash,
    protected_history_check,
    run_synthetic_smoke,
    write_power_scenarios,
    write_protocol_audit,
)
from opal.remote_lab_offline.validate import validate_smoke


def readiness() -> dict:
    current_tree = implementation_tree_hash()
    audit_path = C.REPORT_ROOT / "public_client_contract.json"
    power_path = C.REPORT_ROOT / "pre_access_power_scenarios.json"
    validation_path = C.SMOKE_ROOT / "reports" / "validation.json"
    evidence = C.read_json(C.TEST_EVIDENCE) if C.TEST_EVIDENCE.exists() else {}
    stored = C.read_json(C.READINESS) if C.READINESS.exists() else {}
    history = protected_history_check()
    fields = {
        "official_client_contract_pass": audit_path.exists()
        and C.read_json(audit_path)["status"]
        == "REMOTE_LAB_PUBLIC_CLIENT_CONTRACT_PASS",
        "power_scenarios_complete": power_path.exists()
        and C.read_json(power_path)["status"]
        == "SCENARIOS_COMPLETE_FINAL_POWER_PENDING_ACCESS",
        "synthetic_smoke_validated": validation_path.exists()
        and C.read_json(validation_path)["status"]
        == "REMOTE_LAB_OFFLINE_VALIDATION_PASS",
        "tests_pass": evidence.get("status") ==
        "OPAL_REMOTE_LAB_OFFLINE_TESTS_PASS",
        "protected_history_unchanged": history["unchanged"],
        "readiness_hash_current": stored.get(
            "implementation_tree_sha256"
        ) == current_tree["tree_sha256"],
        "access_still_pending": C.load_config()["access_dependent_fields"][
            "access_granted"
        ] is False,
    }
    ready = all(fields.values())
    return {
        "status": C.EXIT_MARKER if ready else
        "REMOTE_LAB_OFFLINE_IMPLEMENTATION_NOT_YET_READY",
        "offline_implementation_ready": ready,
        "access_granted": False,
        "formal_physical_evaluation_permitted": False,
        "live_api_calls_permitted": False,
        "fields": fields,
        "current_implementation_tree_sha256": current_tree["tree_sha256"],
        "reason": (
            "Offline implementation is ready for a credential-free access "
            "compatibility check; physical calibration and validation remain "
            "prohibited until access-dependent design fields are prospectively "
            "frozen."
        ) if ready else "One or more offline implementation gates are incomplete.",
    }


def write_readiness() -> dict:
    evidence = C.read_json(C.TEST_EVIDENCE) if C.TEST_EVIDENCE.exists() else {}
    history = protected_history_check()
    audit = C.read_json(C.REPORT_ROOT / "public_client_contract.json")
    power = C.read_json(C.REPORT_ROOT / "pre_access_power_scenarios.json")
    validation = C.read_json(C.SMOKE_ROOT / "reports" / "validation.json")
    tree = implementation_tree_hash()
    gates = {
        "tests_pass": evidence.get("status") ==
            "OPAL_REMOTE_LAB_OFFLINE_TESTS_PASS",
        "client_contract_pass": audit["status"] ==
            "REMOTE_LAB_PUBLIC_CLIENT_CONTRACT_PASS",
        "power_scenarios_complete": power["status"] ==
            "SCENARIOS_COMPLETE_FINAL_POWER_PENDING_ACCESS",
        "smoke_validation_pass": validation["status"] ==
            "REMOTE_LAB_OFFLINE_VALIDATION_PASS",
        "protected_history_unchanged": history["unchanged"],
    }
    if not all(gates.values()):
        raise C.RemoteLabContractError(
            "cannot write readiness: " +
            ", ".join(name for name, passed in gates.items() if not passed)
        )
    payload = {
        "schema": "OPAL_REMOTE_LAB_OFFLINE_READINESS_V1",
        "status": C.EXIT_MARKER,
        "offline_implementation_ready": True,
        "access_granted": False,
        "formal_physical_evaluation_permitted": False,
        "live_api_calls_permitted": False,
        "implementation_tree_sha256": tree["tree_sha256"],
        "test_evidence_sha256": C.sha256_file(C.TEST_EVIDENCE),
        "client_contract_sha256": C.sha256_file(
            C.REPORT_ROOT / "public_client_contract.json"
        ),
        "power_scenarios_sha256": C.sha256_file(
            C.REPORT_ROOT / "pre_access_power_scenarios.json"
        ),
        "smoke_validation_sha256": C.sha256_file(
            C.SMOKE_ROOT / "reports" / "validation.json"
        ),
        "protected_baseline_sha256": C.sha256_file(C.BASELINE),
        "gates": gates,
        "next_authorized_step":
            "credential-free access compatibility audit after approval",
        "prohibited_steps": [
            "live submission",
            "physical calibration",
            "independent validation",
            "scientific interpretation of synthetic smoke",
        ],
    }
    C.write_json(C.READINESS, payload)
    return readiness()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--baseline", action="store_true")
    modes.add_argument("--protocol-audit", action="store_true")
    modes.add_argument("--power-scenarios", action="store_true")
    modes.add_argument("--smoke-only", action="store_true")
    modes.add_argument("--access-check", action="store_true")
    modes.add_argument("--readiness", action="store_true")
    modes.add_argument("--write-readiness", action="store_true")
    modes.add_argument("--live-calibration", action="store_true")
    modes.add_argument("--independent-validation", action="store_true")
    parser.add_argument("--capabilities", type=Path)
    args = parser.parse_args(argv)

    if args.baseline:
        result = freeze_protected_baseline()
    elif args.protocol_audit:
        freeze_protected_baseline()
        result = write_protocol_audit()
    elif args.power_scenarios:
        freeze_protected_baseline()
        result = write_power_scenarios()
    elif args.smoke_only:
        summary = run_synthetic_smoke()
        validation = validate_smoke()
        result = {
            "mode": "smoke-only",
            "summary_status": summary["status"],
            "validator_status": validation["status"],
            "validator_checks": validation["n_checks"],
            "validator_failed": validation["failed"],
            "formal_physical_evaluation_permitted": False,
            "output_dir": str(C.SMOKE_ROOT.relative_to(C.ROOT)),
        }
    elif args.access_check:
        if args.capabilities is None:
            raise C.RemoteLabContractError(
                "--access-check requires --capabilities PATH"
            )
        result = validate_capability_snapshot(args.capabilities)
        C.REPORT_ROOT.mkdir(parents=True, exist_ok=True)
        C.write_json(C.REPORT_ROOT / "access_compatibility.json", result)
    elif args.readiness:
        result = readiness()
    elif args.write_readiness:
        result = write_readiness()
    else:
        raise C.RemoteLabContractError(
            "live Remote Lab execution is absent from the offline runner; "
            "access approval, a credential-free capability audit, prospective "
            "power/design freeze, and a separate authorized runner are required"
        )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

