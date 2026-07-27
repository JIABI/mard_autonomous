"""Final readiness gate for OPAL-FRONTIER G3-D5 Stage-2 v3 implementation.

Rebinds every governing hash live (protocol, frozen config, Stage-2 v3 readiness, fixture assignment,
seed registry, implementation code, test evidence, smoke manifest, smoke validation, runner) and only
emits READY_TO_RUN_OPAL_FRONTIER_G3_D5_DEVELOPMENT_V3 / development_permitted=true when the contract
audit, fixture/seed freeze, smoke generation+reduction+validation, CRN replay, ALL tests, protected-
history immutability and the development gate-check all really pass. --gate-check-only never creates any
development output and never runs the generator.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from opal import frontier_d5_common as FC  # noqa: E402

CONTRACT_AUDIT = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_CONTRACT_AUDIT.json"
IMPL_READINESS = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_V3_READINESS.json"
TEST_EVIDENCE = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_TEST_EVIDENCE.json"
IMPL_MANIFEST = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_V3_MANIFEST.json"
SMOKE_DIR = FC.ROOT / "outputs" / "opal_frontier_g3_d5_smoke_v3"
DEV_DIR = FC.ROOT / "outputs" / "opal_frontier_g3_d5_development_v3"
RUNNER = FC.ROOT / "run_opal_frontier_g3_d5.sh"
CODE_FILES = ["frontier_d5_common.py", "audit_frontier_d5_contract.py", "freeze_frontier_d5_fixtures.py",
              "generate_frontier_d5.py", "reduce_frontier_d5.py", "validate_frontier_d5.py", "frontier_d5_gate.py"]


def _sf(p):
    return FC.sha_file(p) if Path(p).is_file() else None


def code_tree_hash():
    return FC.sha_bytes("".join(FC.sha_file(FC.HERE / f) for f in CODE_FILES if (FC.HERE / f).is_file()).encode())


def rebind_hashes():
    return {
        "protocol_sha256": _sf(FC.PROTOCOL), "frozen_config_sha256": _sf(FC.CONFIG_FROZEN),
        "stage2_v3_readiness_sha256": _sf(FC.V3_READINESS),
        "fixture_assignment_sha256": _sf(FC.FIXTURE_ASSIGNMENT), "seed_registry_sha256": _sf(FC.SEED_REGISTRY),
        "implementation_code_hash": code_tree_hash(), "test_evidence_sha256": _sf(TEST_EVIDENCE),
        "smoke_manifest_sha256": _sf(SMOKE_DIR / "generation_manifest.json"),
        "smoke_validation_sha256": _sf(SMOKE_DIR / "validation_frontier_d5.json"),
        "runner_sha256": _sf(RUNNER), "contract_audit_sha256": _sf(CONTRACT_AUDIT),
    }


def gate_status():
    audit = FC.load_json(CONTRACT_AUDIT) if CONTRACT_AUDIT.is_file() else {}
    smoke_man = FC.load_json(SMOKE_DIR / "generation_manifest.json") if (SMOKE_DIR / "generation_manifest.json").is_file() else {}
    smoke_red = FC.load_json(SMOKE_DIR / "reduction_result.json") if (SMOKE_DIR / "reduction_result.json").is_file() else {}
    smoke_val = FC.load_json(SMOKE_DIR / "validation_frontier_d5.json") if (SMOKE_DIR / "validation_frontier_d5.json").is_file() else {}
    te = FC.load_json(TEST_EVIDENCE) if TEST_EVIDENCE.is_file() else {}
    base_ok, drift = FC.verify_baseline()
    conds = {
        "contract_audit_pass": audit.get("status") == "IMPLEMENTATION_CONTRACT_AUDIT_PASS",
        "frozen_design_hash_match": (_sf(FC.CONFIG_FROZEN) == FC.load_json(FC.V3_FREEZE).get("frozen_config_sha256")),
        "fixture_assignment_frozen": FC.FIXTURE_ASSIGNMENT.is_file(),
        "seed_registry_pass": (FC.SEED_REGISTRY.is_file()
                               and FC.load_json(FC.SEED_REGISTRY)["overlap_audit"]["calibration_validation_overlap"] == 0
                               and FC.load_json(FC.SEED_REGISTRY)["overlap_audit"]["smoke_formal_overlap"] == 0),
        "smoke_generation_pass": bool(smoke_man) and smoke_man.get("phase") == "smoke",
        "smoke_reduction_pass": smoke_red.get("claim_status") == "NOT_EVALUATED_SMOKE",
        "smoke_validation_pass": smoke_val.get("status") == "PASS",
        "crn_replay_pass": smoke_val.get("checks", {}).get("16_crn_replay", False),
        "all_tests_pass": (te.get("all_pass") is True and te.get("code_tree_hash") == code_tree_hash()),
        "protected_history_unchanged": base_ok,
        "formal_development_output_absent": not DEV_DIR.exists(),
    }
    conds["development_gate_check_pass"] = all(conds.values())
    conds["development_permitted"] = all(conds.values())
    return conds, drift


def write_readiness():
    conds, drift = gate_status()
    ready = all(conds.values())
    status = "READY_TO_RUN_OPAL_FRONTIER_G3_D5_DEVELOPMENT_V3" if ready else "NOT_READY_OPAL_FRONTIER_G3_D5_IMPLEMENTATION_INCOMPLETE"
    out = {"schema": "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_V3_READINESS", "status": status,
           "development_permitted": bool(ready), "conditions": conds, "binding_hashes": rebind_hashes(),
           "protected_history_drift": drift[:10],
           "formal_experiment_command": "./run_opal_frontier_g3_d5.sh --development",
           "note": "smoke is NON_EVIDENTIARY; formal development is not started by the implementation task"}
    FC.write_json(IMPL_READINESS, out)
    return out


def write_manifest():
    man = {"schema": "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_V3_MANIFEST",
           "code_files": {f: _sf(FC.HERE / f) for f in CODE_FILES if (FC.HERE / f).is_file()},
           "configs": {c: _sf(FC.ROOT / "config" / c) for c in
                       ("opal_frontier_g3_d5_smoke_v3.json", "opal_frontier_g3_d5_development_v3.json",
                        "opal_frontier_g3_d5_lock_validation_v3.json")},
           "governance": {g: _sf(FC.ROOT / "governance" / g) for g in
                          ("OPAL_FRONTIER_G3_D5_FIXTURE_ASSIGNMENT_V3.json", "OPAL_FRONTIER_G3_D5_SEED_REGISTRY_V3.json",
                           "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_CONTRACT_AUDIT.json")},
           "code_tree_hash": code_tree_hash(), "binding_hashes": rebind_hashes()}
    FC.write_json(IMPL_MANIFEST, man)
    return man


def dev_gate_check():
    """--development --gate-check-only: verify readiness live; NEVER create dev output; NEVER run generator."""
    conds, drift = gate_status()
    rd = FC.load_json(IMPL_READINESS) if IMPL_READINESS.is_file() else {}
    readiness_valid = (rd.get("status") == "READY_TO_RUN_OPAL_FRONTIER_G3_D5_DEVELOPMENT_V3"
                       and rd.get("binding_hashes", {}).get("frozen_config_sha256") == _sf(FC.CONFIG_FROZEN)
                       and rd.get("binding_hashes", {}).get("implementation_code_hash") == code_tree_hash()
                       and rd.get("binding_hashes", {}).get("fixture_assignment_sha256") == _sf(FC.FIXTURE_ASSIGNMENT))
    ok = all(conds.values()) and readiness_valid and not DEV_DIR.exists()
    return {"gate_check": "PASS" if ok else "FAIL", "development_permitted": bool(ok),
            "readiness_valid_and_current": bool(readiness_valid), "conditions": conds,
            "development_output_created": False, "formal_experiment_command": "./run_opal_frontier_g3_d5.sh --development"}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--status"
    if mode == "--write-readiness":
        write_manifest(); out = write_readiness()
        print(json.dumps({"status": out["status"], "development_permitted": out["development_permitted"],
                          "conditions": out["conditions"]}, indent=2))
        return 0 if out["development_permitted"] else 1
    if mode == "--dev-gate-check":
        out = dev_gate_check()
        print(json.dumps(out, indent=2))
        return 0 if out["gate_check"] == "PASS" else 1
    conds, _ = gate_status()
    print(json.dumps(conds, indent=2))
    return 0 if all(conds.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
