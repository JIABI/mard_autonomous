#!/usr/bin/env python3
"""Reconstitute pre-outcome state and evaluate only unopened FINAL_LOCK."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import warnings


# The original remote-host workspace prefix was replaced for public release.
# This archived runner documents the executed continuation but is not a
# standalone reproduction entry point without the omitted host-side inputs.
WORKSPACE = Path("<REMOTE_HOST_WORKSPACE>")
ROOT = WORKSPACE / "V1615_AUTHORIZED_FINAL_VALUE_MEAN_CONTINUATION_20260829"
STAGE_WORK = ROOT / "stage_work"
PACKAGE_ROOT = (
    WORKSPACE
    / "V1615_TOLERANT_GATE1_CONTINUATION_20260829"
    / "attempt5_custody"
    / "LINCS_LJP_GATE1_YUFEI_V1_5_20260821"
)
EXECUTION_ROOT = PACKAGE_ROOT / "EXECUTION"
PRESERVED_RUNTIME = PACKAGE_ROOT / ".gate1_runtime"
PRESERVED_STRUCTURAL = PRESERVED_RUNTIME / "artifacts/R000001_STRUCTURAL"
PRESERVED_GCTX = (
    PRESERVED_RUNTIME / "artifacts/R000002_DEVELOPMENT/LEVEL5_PRIVATE.gctx"
)
PRIOR_ROOT = WORKSPACE / "V1615_AUTHORIZED_POINT_FDP_CONTINUATION_20260829"
PRIOR_AGGREGATE = PRIOR_ROOT / "AUTHORIZED_AGGREGATE_RETURN.json"
PRIOR_RECEIPTS = PRIOR_ROOT / "ACCESS_RECEIPTS.json"
PRIOR_RUNNER = PRIOR_ROOT / "run_authorized_point_fdp_continuation.py"

PACKAGE_SHA256 = "c925ba7a4ac180ecd2792d46661c54a000c8dcebbb1b45cb997a8968efddc7a4"
SOURCE_MANIFEST_SHA256 = "7a75808b9dc27625e444e659690139a2a97a1d0b6d883f7450273073a0012acf"
PRE_STAGE_HEAD_SHA256 = "0fcff741ddbfe28787a3e1314a4bb82d79f0dd26607f5509f5c17cb086b48b6d"
PRESERVED_GCTX_SHA256 = "1f31891cc7138205688f9d1f2282004517c9e61a14c1c3d64a241b7582976a2e"
PRESERVED_GCTX_SIZE = 5_824_120_558
PRIOR_AGGREGATE_SHA256 = "f06b00b3cbe1b5b712d2afca0233f995dc8184ef5a7f5ca2b0de8a25f61713f7"
PRIOR_RECEIPTS_SHA256 = "22358d1cbdd7d19ba5883fea370aaae1804849cf52c04ab91f92267e48093a28"


def require(condition: bool, code: str) -> None:
    if not condition:
        raise RuntimeError(code)


def canonical_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")


def write_json(name: str, value: object) -> None:
    (ROOT / name).write_bytes(canonical_bytes(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="ascii"))
    require(type(value) is dict, "JSON_ROOT_INVALID")
    return value


def plain(value: object) -> object:
    from collections.abc import Mapping

    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if type(value) is tuple:
        return [plain(item) for item in value]
    return value


def load_module(path: Path, name: str) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"{name}_SPEC_INVALID")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stage_head(stage: str, prior: object) -> str:
    return hashlib.sha256(
        b"V1615_AUTHORIZED_FINAL_VALUE_MEAN_CONTINUATION\x00"
        + stage.encode("ascii")
        + b"\x00"
        + canonical_bytes(prior)
    ).hexdigest()


def context_for(state_machine: object, stage: str, prior: tuple[Path, ...]) -> object:
    return state_machine.StageContext(
        inputs_root=PACKAGE_ROOT / "INPUTS",
        active_artifact_dir=STAGE_WORK / stage,
        prior_artifact_dirs=prior,
        stage=stage,
        phase_at_call=f"{stage}_STARTED",
    )


def capability_for(
    state_machine: object, stage: str, invocation: int, head_sha256: str
) -> object:
    return state_machine.StageAccessCapability(
        stage,
        invocation,
        PACKAGE_SHA256,
        head_sha256,
        expected_source_sha256=SOURCE_MANIFEST_SHA256,
        _enrollment=state_machine._PRODUCTION_ENROLLMENT,
        _seal=state_machine._STAGE_CAPABILITY_SEAL,
    )


def aggregate_evaluation(evaluation: object, rule: object) -> dict[str, object]:
    gate = rule.outcome_gate(evaluation)
    selected = tuple(row for row in evaluation.contributions if row.action)
    leave_one = tuple(float(value) for value in evaluation.leave_one_group_out.values())
    return {
        "activated_components": int(evaluation.activated_components),
        "all_accepted_metrics_finite": bool(gate["all_accepted_metrics_finite"]),
        "all_gates_pass": bool(gate["all_gates_pass"]),
        "component_equal_activation_fraction": float(
            evaluation.component_equal_activation_fraction
        ),
        "evaluated_components": len(evaluation.component_episode_counts),
        "evaluation_artifact_sha256": evaluation.evaluation_artifact_sha256,
        "fdp_acceptance_measure": "component_equal_fdp_point_estimate",
        "fdp_point_estimate": float(evaluation.fdp_mean),
        "fdp_point_limit": rule.FDP_POINT_LIMIT,
        "fdp_point_pass": bool(gate["fdp_point_pass"]),
        "fdp_ucb_95_uncertainty_only": float(evaluation.fdp_ucb),
        "partition": evaluation.frame_stamp.partition,
        "selected_primary_episodes": len(selected),
        "selected_unevaluable_primary_episodes": sum(
            not row.evaluable for row in selected
        ),
        "technical": {
            "absolute_contribution_share_max": evaluation.max_abs_contribution_fraction,
            "absolute_contribution_share_min": evaluation.min_abs_contribution_fraction,
            "groups_evaluated": len(leave_one),
            "leave_one_group_out_value_max": max(leave_one),
            "leave_one_group_out_value_min": min(leave_one),
            "technical_pass": bool(gate["technical_pass"]),
            "zero_absolute_contribution_denominator": (
                evaluation.zero_absolute_contribution_denominator
            ),
            "zero_remaining_episode_component": (
                evaluation.zero_remaining_episode_component
            ),
        },
        "value_acceptance_measure": "component_equal_aggregate_value_mean",
        "value_lcb_95_uncertainty_only": float(evaluation.value_lcb),
        "value_mean": float(evaluation.value_mean),
        "value_mean_pass": bool(gate["value_mean_pass"]),
    }


def validate_preserved_certification(
    aggregate: dict[str, object], receipts: dict[str, object]
) -> dict[str, object]:
    certification = aggregate["certification"]
    support_pass = aggregate["support_pass"]
    require(type(certification) is dict, "PRESERVED_CERTIFICATION_INVALID")
    require(type(support_pass) is dict, "PRESERVED_SUPPORT_GATE_INVALID")
    expected = {
        "fdp_point_estimate": 0.3554799697656841,
        "fdp_ucb_95_uncertainty_only": 0.6198820346824694,
        "value_mean": 0.04358055513178289,
        "value_lcb": -1.0247037433142263,
    }
    for key, value in expected.items():
        require(float(certification[key]) == value, f"PRESERVED_CERTIFICATION_{key}_DRIFT")
    technical = certification["technical"]
    require(type(technical) is dict, "PRESERVED_CERTIFICATION_TECHNICAL_INVALID")
    technical_pass = bool(
        technical["technical_pass"] is True
        and technical["zero_absolute_contribution_denominator"] is False
        and technical["zero_remaining_episode_component"] is False
        and int(technical["groups_evaluated"]) == 12
        and float(technical["absolute_contribution_share_max"]) <= 0.50
        and float(technical["leave_one_group_out_value_min"]) > 0.0
    )
    require(technical_pass, "PRESERVED_CERTIFICATION_TECHNICAL_GATE_FAILED")
    require(
        support_pass == {"CERTIFICATION": True, "FINAL_LOCK": True},
        "PRESERVED_SUPPORT_GATE_FAILED",
    )
    cert_receipt = receipts["CERTIFICATION"]
    require(type(cert_receipt) is dict, "PRESERVED_CERTIFICATION_RECEIPT_INVALID")
    require(
        cert_receipt["accessed"]
        == [
            {"partition": "CERTIFICATION", "timepoint": "M_72H_OUTCOME"},
            {"partition": "CERTIFICATION", "timepoint": "Z_24H_OUTCOME"},
        ],
        "PRESERVED_CERTIFICATION_RECEIPT_ACCESS_INVALID",
    )
    fdp_pass = float(certification["fdp_point_estimate"]) <= 0.45
    value_pass = float(certification["value_mean"]) > 0.0
    require(fdp_pass and value_pass and technical_pass, "PRESERVED_CERTIFICATION_NEW_RULE_FAILED")
    return {
        **certification,
        "all_gates_pass_under_final_rules": True,
        "fdp_point_pass": True,
        "fdp_ucb_role": "reported_uncertainty_measure_only",
        "value_acceptance_measure": "component_equal_aggregate_value_mean",
        "value_lcb_95_uncertainty_only": certification["value_lcb"],
        "value_mean_pass": True,
    }


def main() -> int:
    require(ROOT.is_dir() and STAGE_WORK.is_dir(), "CONTINUATION_ROOT_INVALID")
    for stage in ("DEVELOPMENT", "SUPPORT", "FINAL"):
        directory = STAGE_WORK / stage
        require(directory.is_dir() and not any(directory.iterdir()), f"{stage}_ROOT_NOT_FRESH")
    require(sha256_file(PRIOR_AGGREGATE) == PRIOR_AGGREGATE_SHA256, "PRIOR_AGGREGATE_HASH_MISMATCH")
    require(sha256_file(PRIOR_RECEIPTS) == PRIOR_RECEIPTS_SHA256, "PRIOR_RECEIPTS_HASH_MISMATCH")
    require(PRESERVED_GCTX.stat().st_size == PRESERVED_GCTX_SIZE, "PRESERVED_GCTX_SIZE_MISMATCH")
    require(sha256_file(PRESERVED_GCTX) == PRESERVED_GCTX_SHA256, "PRESERVED_GCTX_HASH_MISMATCH")

    prior = load_json(PRIOR_AGGREGATE)
    prior_receipts = load_json(PRIOR_RECEIPTS)
    preserved_certification = validate_preserved_certification(prior, prior_receipts)
    rule = load_module(ROOT / "final_decision_rule.py", "final_decision_rule")
    prior_runner = load_module(PRIOR_RUNNER, "prior_point_fdp_runner")
    bootstrap = load_module(EXECUTION_ROOT / "numerical_bootstrap.py", "numerical_bootstrap")
    configured_root, _ = bootstrap._configure(str(PACKAGE_ROOT))
    require(configured_root == PACKAGE_ROOT, "CONFIGURED_PACKAGE_ROOT_MISMATCH")
    bootstrap._runtime_static_verify(PACKAGE_ROOT, preflight_only=False)

    from EXECUTION import state_machine
    import production_backend

    captured: dict[str, object] = {"evaluations": {}}
    original_initialize = production_backend._initialize_runtime

    def initialize_authorized_runtime(root: Path) -> object:
        runtime = original_initialize(root)
        import gate1lib
        import gate1model
        from gate1lib.gctx_reader import DecompressedGctx, _GCTX_RECEIPT_SEAL
        from gate1lib.source_verifier import _descriptor_fingerprint
        from gate1model import calibration as calibration_module

        with PRESERVED_GCTX.open("rb") as handle:
            identity = _descriptor_fingerprint(handle)

        def reuse_preserved_gctx(verified: object, destination: Path) -> object:
            del destination
            require(
                verified.private_manifest_sha256 == SOURCE_MANIFEST_SHA256,
                "SOURCE_MANIFEST_MISMATCH",
            )
            return DecompressedGctx(
                path=PRESERVED_GCTX,
                byte_size=PRESERVED_GCTX_SIZE,
                sha256=PRESERVED_GCTX_SHA256,
                file_identity=identity,
                source_manifest_sha256=verified.private_manifest_sha256,
                _seal=_GCTX_RECEIPT_SEAL,
            )

        gate1lib.decompress_verified_gctx = reuse_preserved_gctx
        rule.install_calibration_override(calibration_module)
        original_calibrate = gate1model.calibrate_acquisition

        def capture_calibration(*args: object, **kwargs: object) -> object:
            result = original_calibrate(*args, **kwargs)
            captured["calibration"] = result
            return result

        gate1model.calibrate_acquisition = capture_calibration
        original_evaluate = gate1model.evaluate_partition

        def capture_evaluation(*args: object, **kwargs: object) -> object:
            result = original_evaluate(*args, **kwargs)
            captured["evaluations"][result.frame_stamp.partition] = result
            return result

        gate1model.evaluate_partition = capture_evaluation
        return runtime

    production_backend._initialize_runtime = initialize_authorized_runtime
    backend = production_backend.ProductionBackend()
    stage_payloads: dict[str, object] = {}
    access_receipts: dict[str, object] = {
        "PRESERVED_CERTIFICATION": prior_receipts["CERTIFICATION"]
    }

    with warnings.catch_warnings(record=True) as warning_records:
        warnings.simplefilter("default", RuntimeWarning)
        development_cap = capability_for(
            state_machine, "DEVELOPMENT", 2, PRE_STAGE_HEAD_SHA256
        )
        development_result = backend.development(
            context_for(state_machine, "DEVELOPMENT", (PRESERVED_STRUCTURAL,)),
            development_cap,
        )
        stage_payloads["DEVELOPMENT"] = plain(development_result.safe_payload)
        access_receipts["DEVELOPMENT_RECONSTITUTION"] = plain(
            development_result.access_receipt
        )
        calibration = captured.get("calibration")
        require(calibration is not None, "CALIBRATION_NOT_CAPTURED")
        calibration_summary = prior_runner.validate_calibration_replay(calibration, rule)

        support_head = stage_head("SUPPORT", stage_payloads["DEVELOPMENT"])
        support_cap = capability_for(state_machine, "SUPPORT", 3, support_head)
        support_result = backend.support(
            context_for(
                state_machine,
                "SUPPORT",
                (PRESERVED_STRUCTURAL, STAGE_WORK / "DEVELOPMENT"),
            ),
            support_cap,
        )
        stage_payloads["SUPPORT"] = plain(support_result.safe_payload)
        access_receipts["SUPPORT_RECONSTITUTION"] = plain(support_result.access_receipt)
        support_block = stage_payloads["SUPPORT"]["support"]
        require(support_block == prior["support"], "RECONSTITUTED_SUPPORT_DRIFT")
        support_pass = {
            partition: bool(state_machine._support_pass(support_block[partition]))
            for partition in ("CERTIFICATION", "FINAL_LOCK")
        }
        require(support_pass == prior["support_pass"], "RECONSTITUTED_SUPPORT_GATE_DRIFT")
        require(not captured["evaluations"], "OUTCOME_ACCESSED_BEFORE_FINAL")

        final_head = stage_head(
            "FINAL",
            {
                "preserved_certification_aggregate_sha256": PRIOR_AGGREGATE_SHA256,
                "preserved_certification_evaluation_artifact_sha256": preserved_certification[
                    "evaluation_artifact_sha256"
                ],
                "rule_id": rule.RULE_ID,
            },
        )
        final_cap = capability_for(state_machine, "FINAL", 5, final_head)
        session = backend._require_session()
        final_projection = backend._evaluate_partition(
            session, final_cap, partition="FINAL_LOCK"
        )
        from gate1model.projections import validate_outcome_return_projection

        final_projection_sha256 = validate_outcome_return_projection(
            final_projection, expected_partition="FINAL_LOCK"
        )
        final_receipt = plain(final_cap._receipt())
        require(
            final_receipt["accessed"] == final_receipt["allowed_access"],
            "FINAL_ACCESS_RECEIPT_INCOMPLETE",
        )
        access_receipts["FINAL"] = final_receipt
        final_eval = captured["evaluations"].get("FINAL_LOCK")
        require(final_eval is not None, "FINAL_EVALUATION_NOT_CAPTURED")
        require(set(captured["evaluations"]) == {"FINAL_LOCK"}, "UNEXPECTED_OUTCOME_PARTITION_ACCESSED")
        final_aggregate = aggregate_evaluation(final_eval, rule)

    terminal = {
        "code": (
            "V1615_AUTHORIZED_FINAL_VALUE_MEAN_CONTINUATION_PASS"
            if final_aggregate["all_gates_pass"]
            else "STOP_AUTHORIZED_FINAL_VALUE_MEAN_OR_UNCHANGED_GATE"
        ),
        "result": "PASS" if final_aggregate["all_gates_pass"] else "STOP",
        "stage": "FINAL_LOCK",
        "original_gate1_result_unchanged": "STOP_CALIBRATION_NO_RULE",
        "prior_continuation_result_unchanged": (
            "STOP_AUTHORIZED_CERTIFICATION_POINT_FDP_OR_UNCHANGED_GATE"
        ),
        "certification_outcome_reaccessed": False,
        "final_lock_accessed": True,
    }
    warning_summary: dict[str, int] = {}
    for message in warning_records:
        key = (
            f"{message.category.__name__}|{Path(message.filename).name}:"
            f"{message.lineno}|{message.message}"
        )
        warning_summary[key] = warning_summary.get(key, 0) + 1
    aggregate_return = {
        "authorization_rule_id": rule.RULE_ID,
        "calibration_reconstitution": calibration_summary,
        "certification": preserved_certification,
        "certification_source": "preserved_aggregate_no_outcome_reaccess",
        "decision_rules": {
            "fdp": "component_equal_fdp_point_estimate <= 0.45",
            "value": "component_equal_aggregate_value_mean > 0",
            "fdp_ucb": "reported_uncertainty_measure_only",
            "value_lcb": "reported_uncertainty_measure_only",
            "technical_and_support": "unchanged",
        },
        "final": final_aggregate,
        "final_outcome_projection_sha256": final_projection_sha256,
        "original_gate1_result": "STOP_CALIBRATION_NO_RULE",
        "original_gate1_result_superseded": False,
        "prior_continuation_result": (
            "STOP_AUTHORIZED_CERTIFICATION_POINT_FDP_OR_UNCHANGED_GATE"
        ),
        "prior_continuation_result_superseded": False,
        "support": support_block,
        "support_pass": support_pass,
        "terminal": terminal,
    }
    bindings = {
        "authorized_final_rule_diff_sha256": sha256_file(
            ROOT / "AUTHORIZED_FINAL_RULE_CHANGE.diff"
        ),
        "authorized_final_rule_module_sha256": sha256_file(
            ROOT / "final_decision_rule.py"
        ),
        "final_evaluation_artifact_sha256": final_aggregate[
            "evaluation_artifact_sha256"
        ],
        "final_outcome_projection_sha256": final_projection_sha256,
        "original_package_sha256": PACKAGE_SHA256,
        "preserved_certification_aggregate_sha256": PRIOR_AGGREGATE_SHA256,
        "preserved_certification_receipts_sha256": PRIOR_RECEIPTS_SHA256,
        "preserved_gctx_sha256": PRESERVED_GCTX_SHA256,
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
    }
    write_json("AUTHORIZED_FINAL_AGGREGATE_RETURN.json", aggregate_return)
    write_json("ACCESS_RECEIPTS.json", access_receipts)
    write_json("ARTIFACT_BINDINGS.json", bindings)
    write_json("RUNTIME_WARNING_SUMMARY.json", warning_summary)
    write_json("CONTINUATION_STATUS.json", terminal)
    os.write(1, canonical_bytes(terminal))
    return 0 if terminal["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
