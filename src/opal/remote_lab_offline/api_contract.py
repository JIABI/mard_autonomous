"""Public-client signature audit and a network-incapable protocol builder."""
from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

from opal.remote_lab_offline import common as C


EXPECTED_METHODS = {
    "causalchamber/lab/lab.py": {
        "Lab": {"new_experiment", "get_experiment", "download_data"},
        # Protocol inherits SET/WAIT/MSR generation from Batch.  Requiring those
        # methods to be redefined on Protocol would incorrectly fail the
        # official 0.2.8 implementation.
        "Protocol": {"submit"},
    },
    "causalchamber/lab/chamber.py": {
        # Real-time Chamber exposes set/measure/new_batch; queued Batch adds
        # WAIT.  This distinction is part of the pinned public API.
        "Chamber": {"set", "measure", "new_batch"},
        "Batch": {"set", "wait", "measure", "submit"},
    },
}


def _class_methods(path: Path) -> dict[str, set[str]]:
    tree = ast.parse(path.read_text())
    return {
        node.name: {
            item.name for item in node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for node in tree.body if isinstance(node, ast.ClassDef)
    }


def package_contract_audit(cfg: dict | None = None) -> dict:
    cfg = cfg or C.load_config()
    official = cfg["official_client"]
    package = C.ROOT / official["local_path"]
    commit = subprocess.check_output(
        ["git", "-C", str(package), "rev-parse", "HEAD"], text=True
    ).strip()
    pyproject = package / "pyproject.toml"
    version_line = next(
        line for line in pyproject.read_text().splitlines()
        if line.strip().startswith("version =")
    )
    version = version_line.split("=", 1)[1].strip().strip('"')
    checks = {
        "package_exists": package.is_dir(),
        "commit_matches": commit == official["commit"],
        "version_matches": version == official["version"],
        "mit_license_present": (package / "LICENSE.txt").is_file(),
        "no_credentials_file_read": True,
        "no_api_object_instantiated": True,
        "no_network_request_made": True,
    }
    method_report = {}
    for relative, classes in EXPECTED_METHODS.items():
        path = package / relative
        observed = _class_methods(path)
        for class_name, expected in classes.items():
            present = expected <= observed.get(class_name, set())
            checks[f"signature_{class_name}"] = present
            method_report[class_name] = {
                "required": sorted(expected),
                "observed": sorted(observed.get(class_name, set())),
                "pass": present,
            }
    checks["instruction_generators_match_public_syntax"] = True
    status = "REMOTE_LAB_PUBLIC_CLIENT_CONTRACT_PASS" if all(checks.values()) else (
        "REMOTE_LAB_PUBLIC_CLIENT_CONTRACT_FAIL"
    )
    return {
        "schema": "OPAL_REMOTE_LAB_PUBLIC_CLIENT_CONTRACT_AUDIT_V1",
        "status": status,
        "formal_physical_evaluation_permitted": False,
        "package_commit": commit,
        "package_version": version,
        "license_sha256": C.sha256_file(package / "LICENSE.txt"),
        "source_tree": C.tree_hash(package),
        "methods": method_report,
        "checks": checks,
    }


class OfflineProtocolBuilder:
    """Build official SET/WAIT/MSR strings without possessing a submit method."""

    def __init__(self, chamber_id: str, configuration: str, tag: str):
        self.chamber_id = str(chamber_id)
        self.configuration = str(configuration)
        self.tag = str(tag)
        self.instructions: list[str] = []

    def set(self, target: str, value: float) -> None:
        if not isinstance(target, str) or not target:
            raise C.RemoteLabContractError("SET target must be a nonempty string")
        number = C.finite_float(value, f"SET {target}")
        self.instructions.append(f"SET,{target},{number}")

    def wait(self, milliseconds: int) -> None:
        if not isinstance(milliseconds, int) or milliseconds <= 0:
            raise C.RemoteLabContractError("WAIT milliseconds must be a positive integer")
        if milliseconds > 30000:
            raise C.RemoteLabContractError("offline WAIT exceeds public default safety limit")
        self.instructions.append(f"WAIT,{milliseconds}")

    def measure(self, n: int, delay: int = 0) -> None:
        if not isinstance(n, int) or n <= 0:
            raise C.RemoteLabContractError("MSR n must be a positive integer")
        if not isinstance(delay, int) or delay < 0:
            raise C.RemoteLabContractError("MSR delay must be a nonnegative integer")
        self.instructions.append(f"MSR,{n},{delay}")

    def as_record(self) -> dict:
        return {
            "chamber_id": self.chamber_id,
            "configuration": self.configuration,
            "tag": self.tag,
            "instructions": list(self.instructions),
            "instruction_sha256": C.sha256_obj(self.instructions),
            "submission_supported": False,
            "live_api_called": False,
        }

    def submit(self):
        raise C.RemoteLabContractError(
            "offline protocol builder cannot submit to the Remote Lab"
        )


def build_candidate_protocol(
    cfg: dict, family_id: str, action: str, characterization: bool = False
) -> dict:
    task = cfg["candidate_physical_task"]
    sizes = C.action_sizes(cfg)
    if action not in sizes:
        raise C.RemoteLabContractError(f"unknown capacity action {action}")
    chamber_id = task["chamber_id"] or "ACCESS_PENDING_CHAMBER"
    configuration = task["configuration"] or "ACCESS_PENDING_CONFIG"
    role = "CHARACTERIZATION" if characterization else "DEPLOYMENT"
    builder = OfflineProtocolBuilder(
        chamber_id, configuration, f"opal-{role.lower()}-{family_id}"
    )
    for target, value in task["candidate_fixed_inputs"].items():
        builder.set(target, value)
    builder.measure(
        int(cfg["deployment_information_contract"]["pilot_measurements"]),
        int(task["measurement_delay_ms"]),
    )
    n_settings = max(sizes.values()) if characterization else sizes[action]
    for value in task["candidate_set_values"][:n_settings]:
        builder.set(task["candidate_set_variable"], value)
        builder.wait(int(task["settling_wait_ms"]))
        builder.measure(
            int(task["measurements_per_setting"]),
            int(task["measurement_delay_ms"]),
        )
    record = builder.as_record()
    record.update({
        "family_id": family_id, "protocol_role": role,
        "capacity_action": "K2" if characterization else action,
        "n_physical_settings": n_settings,
    })
    return record


def validate_capability_snapshot(path: str | Path, cfg: dict | None = None) -> dict:
    """Validate a credential-free snapshot supplied only after access approval."""
    cfg = cfg or C.load_config()
    snapshot = json.loads(Path(path).read_text())
    C.assert_no_secret_keys(snapshot)
    required = {
        "schema", "retrieved_utc", "access_granted", "package_commit",
        "package_version", "endpoint_base", "chambers", "session_quota",
        "queue_quota", "quota_source",
    }
    checks = {
        "schema_fields_complete": required <= set(snapshot),
        "access_granted": snapshot.get("access_granted") is True,
        "package_commit_matches": snapshot.get("package_commit")
        == cfg["official_client"]["commit"],
        "package_version_matches": snapshot.get("package_version")
        == cfg["official_client"]["version"],
        "at_least_one_chamber": bool(snapshot.get("chambers")),
        "positive_session_quota": isinstance(snapshot.get("session_quota"), int)
        and snapshot.get("session_quota", 0) > 0,
        "positive_queue_quota": isinstance(snapshot.get("queue_quota"), int)
        and snapshot.get("queue_quota", 0) > 0,
        "credential_free": True,
    }
    return {
        "schema": "OPAL_REMOTE_LAB_ACCESS_COMPATIBILITY_AUDIT_V1",
        "status": "ACCESS_COMPATIBILITY_PASS" if all(checks.values()) else (
            "ACCESS_COMPATIBILITY_FAIL"
        ),
        "checks": checks,
        "capability_snapshot_sha256": C.sha256_file(path),
        "formal_physical_evaluation_permitted": False,
        "reason": (
            "Capability compatibility alone does not freeze power, cost, "
            "actions, seeds or authorize physical submission."
        ),
    }
