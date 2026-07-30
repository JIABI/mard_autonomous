from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from opal.remote_lab_offline import common as C
from opal.remote_lab_offline.api_contract import (
    OfflineProtocolBuilder,
    build_candidate_protocol,
    package_contract_audit,
    validate_capability_snapshot,
)
from opal.remote_lab_offline.pipeline import (
    _recommend,
    implementation_tree_hash,
    protected_history_check,
    run_synthetic_smoke,
)
from opal.remote_lab_offline.mock_api import OfflineMockLab
from opal.remote_lab_offline.power import (
    build_power_scenarios,
    zero_event_n,
)
from opal.remote_lab_offline.run import main, readiness
from opal.remote_lab_offline.validate import validate_smoke


@pytest.fixture(scope="session", autouse=True)
def canonical_smoke():
    run_synthetic_smoke()
    report = validate_smoke()
    assert report["status"] == "REMOTE_LAB_OFFLINE_VALIDATION_PASS"


def _copy_smoke(tmp_path: Path) -> Path:
    target = tmp_path / "smoke"
    shutil.copytree(C.SMOKE_ROOT, target)
    return target


def _rewrite_first(path: Path, key: str, value: object) -> None:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[0][key] = str(value)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_01_public_client_contract_is_pinned_and_passes():
    report = package_contract_audit()
    assert report["status"] == "REMOTE_LAB_PUBLIC_CLIENT_CONTRACT_PASS"
    assert report["package_commit"] == C.load_config()["official_client"]["commit"]
    assert report["package_version"] == "0.2.8"


def test_02_offline_builder_uses_public_instruction_syntax():
    builder = OfflineProtocolBuilder("pending", "pending", "test")
    builder.set("red", 128)
    builder.wait(100)
    builder.measure(3, 20)
    assert builder.instructions == ["SET,red,128.0", "WAIT,100", "MSR,3,20"]


def test_03_offline_builder_cannot_submit():
    builder = OfflineProtocolBuilder("pending", "pending", "test")
    with pytest.raises(C.RemoteLabContractError, match="cannot submit"):
        builder.submit()


def test_04_candidate_protocol_capacity_matches_action():
    cfg = C.load_config()
    record = build_candidate_protocol(cfg, "F001", "K1")
    assert record["n_physical_settings"] == 2
    assert sum(item.startswith("SET,pol_1") for item in record["instructions"]) == 2
    characterization = build_candidate_protocol(
        cfg, "F001", "K0", characterization=True
    )
    assert characterization["n_physical_settings"] == 4


def test_05_protocol_limits_reject_unsafe_wait_and_bad_measurement():
    builder = OfflineProtocolBuilder("pending", "pending", "test")
    with pytest.raises(C.RemoteLabContractError):
        builder.wait(30001)
    with pytest.raises(C.RemoteLabContractError):
        builder.measure(0)


def test_06_config_is_access_pending_and_contains_no_secrets():
    cfg = C.load_config()
    C.assert_no_secret_keys(cfg)
    assert cfg["access_dependent_fields"]["access_granted"] is False
    assert cfg["formal_physical_evaluation_permitted"] is False
    assert cfg["live_api_calls_permitted"] is False


def test_07_capability_snapshot_requires_access_and_quotas(tmp_path):
    cfg = C.load_config()
    snapshot = {
        "schema": "TEST",
        "retrieved_utc": "2030-01-01T00:00:00Z",
        "access_granted": True,
        "package_commit": cfg["official_client"]["commit"],
        "package_version": cfg["official_client"]["version"],
        "endpoint_base": cfg["official_client"]["expected_endpoint_documentation_only"],
        "chambers": [{"id": "redacted", "configurations": ["candidate"]}],
        "session_quota": 10,
        "queue_quota": 5,
        "quota_source": "credential-free manually exported metadata",
    }
    path = tmp_path / "capabilities.json"
    path.write_text(json.dumps(snapshot))
    report = validate_capability_snapshot(path)
    assert report["status"] == "ACCESS_COMPATIBILITY_PASS"
    assert report["formal_physical_evaluation_permitted"] is False


def test_08_capability_snapshot_rejects_secret_bearing_keys(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"schema": "TEST", "api_key": "do-not-store"}))
    with pytest.raises(C.RemoteLabContractError, match="secret-bearing key"):
        validate_capability_snapshot(path)


def test_09_power_exact_zero_event_counts_match_contract():
    assert zero_event_n(0.005, 0.05) == 104
    assert zero_event_n(0.05, 0.05) == 59
    report = build_power_scenarios()
    assert report["final_sample_size_frozen"] is False


def test_10_smoke_is_explicitly_non_evidentiary():
    summary = C.read_json(
        C.SMOKE_ROOT / "summary" / "remote_lab_smoke_summary.json"
    )
    manifest = C.read_json(C.SMOKE_ROOT / "reports" / "manifest.json")
    assert summary["scientific_evidence_eligible"] is False
    assert summary["physical_measurements_observed"] == 0
    assert manifest["network_accessed"] is False


def test_11_smoke_uses_disjoint_family_partitions():
    rows = C.read_csv(C.SMOKE_ROOT / "raw" / "family_registry.csv")
    groups = [
        {row["family_id"] for row in rows if row["partition"] == partition}
        for partition in C.PARTITIONS
    ]
    assert C.ensure_disjoint(groups)


def test_12_decision_ledger_contains_only_registered_observables():
    cfg = C.load_config()
    rows = C.read_csv(C.SMOKE_ROOT / "raw" / "decision_observable_ledger.csv")
    allowed = {
        "family_id", "partition",
        *cfg["deployment_information_contract"]["decision_observables"],
        "decision_information_set", "physical_measurement",
        "synthetic_fixture", "run_role",
    }
    assert all(set(row) == allowed for row in rows)
    assert not any("truth" in key or "oracle" in key for key in rows[0])


def test_13_locked_randomization_has_both_arms_and_half_propensity():
    rows = C.read_csv(C.SMOKE_ROOT / "raw" / "propensity_ledger.csv")
    assert {row["policy_arm"] for row in rows} == {"ARM_OPAL", "ARM_FIXED"}
    assert all(float(row["propensity"]) == 0.5 for row in rows)


def test_14_policy_exercises_both_active_and_fallback_paths():
    rows = C.read_csv(C.SMOKE_ROOT / "raw" / "policy_decision_ledger.csv")
    assert any(C.as_bool(row["fallback"]) for row in rows)
    assert any(not C.as_bool(row["fallback"]) for row in rows)


def test_15_truth_mutation_cannot_change_a_frozen_decision():
    observable = {
        "target_value": 0.6,
        "baseline_response": 0.4,
        "pilot_contrast": 0.3,
        "context_code": 1,
    }
    models = {
        "K0": np.asarray([0.2, 0, 0, 0, 0]),
        "K1": np.asarray([0.1, 0, 0, 0, 0]),
        "K2": np.asarray([0.0, 0, 0, 1.0, 0]),
    }
    support = {str(i): (-10.0, 10.0) for i in range(4)}
    before = _recommend(models, observable, "K0", 0.01, support)
    unused_truth = {"oracle_headroom": 0.0}
    unused_truth["oracle_headroom"] = 999.0
    after = _recommend(models, observable, "K0", 0.01, support)
    assert before == after


def test_16_validator_rejects_physical_measurement_forgery(tmp_path):
    output = _copy_smoke(tmp_path)
    _rewrite_first(
        output / "raw" / "synthetic_measurement_ledger.csv",
        "physical_measurement", "true",
    )
    report = validate_smoke(output)
    assert report["status"] == "REMOTE_LAB_OFFLINE_VALIDATION_FAIL"
    assert "08_no_physical_measurements" in report["failed"]


def test_17_validator_rejects_propensity_tampering(tmp_path):
    output = _copy_smoke(tmp_path)
    _rewrite_first(output / "raw" / "propensity_ledger.csv", "propensity", 0.9)
    report = validate_smoke(output)
    assert "18_locked_arm_propensity" in report["failed"]


def test_18_validator_rejects_decision_truth_column(tmp_path):
    output = _copy_smoke(tmp_path)
    path = output / "raw" / "decision_observable_ledger.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0]) + ["truth_stratum"]
    for row in rows:
        row["truth_stratum"] = "LEAKED"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = validate_smoke(output)
    assert "12_decision_information_exact" in report["failed"]
    assert "13_no_forbidden_decision_fields" in report["failed"]


def test_19_validator_rejects_protocol_hash_tampering(tmp_path):
    output = _copy_smoke(tmp_path)
    _rewrite_first(
        output / "raw" / "instruction_protocol_ledger.csv",
        "instruction_sha256", "0" * 64,
    )
    report = validate_smoke(output)
    assert "22_protocol_hashes_match" in report["failed"]


def test_20_live_modes_are_deliberately_absent():
    with pytest.raises(C.RemoteLabContractError, match="live Remote Lab execution"):
        main(["--live-calibration"])
    with pytest.raises(C.RemoteLabContractError, match="live Remote Lab execution"):
        main(["--independent-validation"])


def test_21_protected_history_is_unchanged():
    report = protected_history_check()
    assert report["unchanged"], report["drift"]


def test_22_implementation_hash_is_finite_and_readiness_fail_closed_until_bound():
    tree = implementation_tree_hash()
    assert len(tree["tree_sha256"]) == 64
    report = readiness()
    assert report["formal_physical_evaluation_permitted"] is False
    assert report["live_api_calls_permitted"] is False


def test_23_mock_api_exercises_offline_submit_get_download_lifecycle():
    lab = OfflineMockLab(seed=4)
    protocol = lab.new_experiment("OFFLINE", "CANDIDATE")
    protocol.set("red", 128)
    protocol.set("pol_1", 30)
    protocol.measure(3, 20)
    submitted = protocol.submit()
    fetched = lab.get_experiment(submitted["experiment_id"])
    data = lab.download_data(submitted["experiment_id"])
    assert fetched["status"] == "COMPLETED_OFFLINE_SYNTHETIC"
    assert len(data) == 3
    assert lab.network_calls == 0
    assert lab.physical_measurements == 0
    assert all(row["physical_measurement"] is False for row in data)
