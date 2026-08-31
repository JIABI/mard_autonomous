"""Fixed production backend for the sealed LINCS--LJP Gate 1 runner.

The module import path is deliberately standard-library-only.  In the second
runner process, the frozen numerical runtime must initialize before any import
of gate1lib (and therefore before NumPy, SciPy or h5py enters ``sys.modules``).
No scientific value or fitted object is serialized by this backend.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Mapping


BACKEND_PROTOCOL_ID = "LINCS_LJP_GATE1_PRODUCTION_BACKEND_V4_20260821"
BACKEND_MODE = "PRODUCTION"
STRUCTURAL_COMMITMENT_PROTOCOL = (
    "LINCS_LJP_GATE1_STRUCTURAL_RECONSTITUTION_COMMITMENT_V3_20260821"
)
STRUCTURAL_COMMITMENT_NAME = "STRUCTURAL_RECONSTITUTION.json"
PRIVATE_GCTX_NAME = "LEVEL5_PRIVATE.gctx"

PARTITIONS = ("LEARN", "CALIBRATION", "CERTIFICATION", "FINAL_LOCK")
DEVELOPMENT_PARTITIONS = ("LEARN", "CALIBRATION")
EVALUATION_PARTITIONS = ("CERTIFICATION", "FINAL_LOCK")
FRAME_KIND = "PRIMARY"
ESTIMAND_SCOPE = "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY"
MISSING_ONLY_GENERALIZATION = "NOT_CLAIMED"
# Exact scopes the issued backend can mint.  The model authority retains
# CALIBRATION_PRIMARY_OUTCOME_PREDICTION only as
# RESERVED_INERT_NOT_MINTED_BY_ISSUED_BACKEND_NO_AUTHORIZATION_EFFECT.
_ISSUED_MODEL_BINDING_SCOPES = frozenset(
    {
        "LEARN_PRIMARY_FIT",
        "CALIBRATION_PRIMARY_FIT",
        "COMPARATOR_LEARN_PRIMARY_FIT",
        "COMPARATOR_CALIBRATION_PRIMARY_FIT",
        "CERTIFICATION_PRIMARY_X_PREDICTION",
        "FINAL_LOCK_PRIMARY_X_PREDICTION",
        "CERTIFICATION_PRIMARY_PREOUTCOME_SUPPORT",
        "FINAL_LOCK_PRIMARY_PREOUTCOME_SUPPORT",
        "CERTIFICATION_PRIMARY_OUTCOME_PREDICTION",
        "CERTIFICATION_PRIMARY_EVALUATION",
        "FINAL_LOCK_PRIMARY_OUTCOME_PREDICTION",
        "FINAL_LOCK_PRIMARY_EVALUATION",
    }
)
SOURCE_KEYS = (
    "level5_matrix",
    "gene_info",
    "sig_info",
    "pert_info",
    "cell_info",
    "gr_data2",
)
EXPECTED_COMPONENTS = {
    "LEARN": 42,
    "CALIBRATION": 21,
    "CERTIFICATION": 21,
    "FINAL_LOCK": 21,
}
METHOD_KEYS = (
    "PRIMARY",
    "UNGATED_ENB",
    "RISK_ONLY_LTT",
    "VALUE_ONLY_SIMULTANEOUS_SAFE_IMPROVEMENT",
    "SHARED_SCORE_NO_JOINT_AUTHORIZATION",
    "HASH_RANDOM_MATCHED_100",
    "X_ERROR_RISK_MATCHED",
    "METADATA_GAIN_MATCHED",
    "X_NORM_NOVELTY_MATCHED",
    "NEVER_Z",
    "ALWAYS_Z",
    "ORACLE_NET_GAIN_MATCHED",
    "EDDI_FULL_AFA",
    "FULL_EVSI",
    "SPIBB",
    "CSPI_MT",
)
SCREEN_KEYS = (
    "candidate_set_evaluated",
    "any_candidate_passed_activated_component_screen",
    "any_candidate_passed_activation_fraction_screen",
    "any_candidate_passed_fdp_screen",
    "any_candidate_passed_value_screen",
    "any_candidate_passed_action_distribution_screen",
    "any_candidate_passed_all_screens",
)
DEVELOPMENT_HASH_KEYS = (
    "numerical_profile_sha256",
    "development_artifact_manifest_sha256",
    "rule_manifest_sha256",
    "baseline_registry_manifest_sha256",
)

_STRUCTURAL_CUSTODY = {
    "allowed_metadata_fields": (
        "cellline",
        "drugname",
        "ljpplate",
        "hmslid",
        "brdid",
        "conc",
        "biological_replicate",
    ),
    "endpoint_byte_ranges_captured_for_stage_gating": False,
    "endpoint_field_located_structurally": False,
    "endpoint_reduction_executed": False,
    "endpoint_tokens_decoded": False,
    "episode_membership_reduction": True,
    "forbidden_fields_indexed_or_decoded": False,
    "metadata_fields_indexed": True,
    "relcellcnt_tokens_decoded": False,
    "whole_row_byte_ranges_captured_for_stage_gating": True,
}
_RECONSTITUTION_LABELS = (
    ("GLOBAL", "SOURCE_WHOLE_FILE_HASH"),
    ("GLOBAL", "GR_IDENTITY_METADATA"),
    ("GLOBAL", "GCTX_REPRESENTATION_METADATA"),
)
_SOURCE_ROLE_TO_KEY = {
    "LEVEL5_MATRIX": "level5_matrix",
    "GENE_ANNOTATION": "gene_info",
    "SIGNATURE_METADATA": "sig_info",
    "PERTURBAGEN_METADATA": "pert_info",
    "CELL_METADATA": "cell_info",
    "GR_DATA2": "gr_data2",
}
_INCOMPLETE_SOURCE_CODES = frozenset(
    {"SOURCE_DIRECTORY_UNREADABLE", "SOURCE_SET_INCOMPLETE"}
)
_SOURCE_SET_STOP_CODES = frozenset({"SOURCE_SET_CONTRADICTION"})
_MAPPING_STOP_CODES = frozenset(
    {
        "BATCH_NOT_CANONICALIZABLE",
        "CANONICAL_EPISODE_DUPLICATE",
        "CELL_ID_DUPLICATE",
        "CELL_METADATA_HEADER_INVALID",
        "COMPONENT_MEMBERSHIP_INVALID",
        "DOSE_NOT_CANONICALIZABLE",
        "EPISODE_COMPONENT_MEMBERSHIP_INVALID",
        "EPISODE_FIELD_EMPTY",
        "EXCLUDED_COMPONENT_REENTRY",
        "FRAME_EXPECTATION_COUNTS_INVALID",
        "FRAME_EXPECTATION_PARTITIONS_INVALID",
        "GR_CELL_NOT_OFFICIAL",
        "GR_DIRECT_ID_NOT_OFFICIAL",
        "GR_DUPLICATE_REPLICATE_MEMBERSHIP",
        "GR_HEADER_INVALID",
        "GR_HMSL_TOKEN_INVALID",
        "GR_METADATA_UTF8_INVALID",
        "GR_ROW_LOCATOR_INVALID",
        "GR_ROW_LOCATOR_OUT_OF_RANGE",
        "GR_ROW_WIDTH_INVALID",
        "GR_TARGET_MEMBERSHIP_EMPTY",
        "L1000_EPISODE_TIME_NOT_UNIQUE",
        "L1000_REPLICATE_MEMBERSHIP_INVALID",
        "L1000_TARGET_TIME_EMPTY",
        "NONPOSITIVE_DOSE",
        "PERT_METADATA_HEADER_INVALID",
        "PERT_OFFICIAL_SET_EMPTY",
        "PRIMARY_DIRECT_ID_FRAME_MISMATCH",
        "PRIMARY_GR_REPLICATE_MEMBERSHIP_INVALID",
        "PRIOR_EXPOSURE_COMPONENT_EMPTY",
        "PRIOR_EXPOSURE_IDENTITY_AMBIGUOUS",
        "PRIOR_EXPOSURE_SET_NOT_FULLY_RESOLVED",
        "REQUIRED_SIGNATURE_EPISODE_FRAME_MISMATCH",
        "REQUIRED_XZ_SIGNATURE_OVERLAP",
        "REQUIRED_X_SIGNATURE_DUPLICATE",
        "REQUIRED_X_SIGNATURE_FRAME_MISMATCH",
        "REQUIRED_Z_SIGNATURE_DUPLICATE",
        "REQUIRED_Z_SIGNATURE_FRAME_MISMATCH",
        "RETAINED_CANONICAL_SMILES_INVALID",
        "RETAINED_COMPONENT_COUNT_MISMATCH",
        "RETAINED_COMPONENT_FRAME_INVALID",
        "RETAINED_COMPONENT_NOT_SINGLETON",
        "RETAINED_COMPONENT_PARTITION_INVALID",
        "RETAINED_DIRECT_ID_FRAME_MISMATCH",
        "RETAINED_EPISODE_COUNT_MISMATCH",
        "RETAINED_EPISODE_FRAME_INVALID",
        "RETAINED_TECHNICAL_GROUP_COUNT_MISMATCH",
        "SIG_BATCH_NOT_CANONICALIZABLE",
        "SIG_CELL_NOT_OFFICIAL",
        "SIG_DIRECT_ID_NOT_OFFICIAL",
        "SIG_ID_DUPLICATE",
        "SIG_METADATA_HEADER_INVALID",
        "TARGET_CELL_NOT_OFFICIAL",
        "TIME_NOT_CANONICALIZABLE",
    }
)
_REPRESENTATION_STOP_CODES = frozenset(
    {
        "GCTX_AXIS_COUNTS_MISMATCH",
        "GCTX_DECOMPRESSED_EMPTY",
        "GCTX_EXTERNAL_OR_VIRTUAL_STORAGE_FORBIDDEN",
        "GCTX_LANDMARK_MISSING",
        "GCTX_MATRIX_METADATA_SHAPE_MISMATCH",
        "GCTX_MATRIX_TYPE_INVALID",
        "GCTX_ORIENTATION_INVALID",
        "GCTX_ORIENTATION_NOT_UNIQUE",
        "GCTX_REQUIRED_PATH_MISSING",
        "GCTX_REQUIRED_PATH_NOT_DATASET",
        "GCTX_REQUIRED_PATH_NOT_HARDLINK",
        "GENE_ID_NOT_INTEGER",
        "GENE_ID_NOT_POSITIVE",
        "GENE_METADATA_COUNT_MISMATCH",
        "GENE_METADATA_DUPLICATE_ID",
        "GENE_METADATA_EMPTY",
        "GENE_METADATA_HEADER_INVALID",
        "GENE_METADATA_LANDMARK_FLAG_INVALID",
        "GENE_METADATA_ROW_WIDTH_INVALID",
        "LANDMARK_COUNT_MISMATCH",
        "SIGNATURE_METADATA_COUNT_MISMATCH",
        "SIGNATURE_METADATA_DUPLICATE_ID",
        "SIGNATURE_METADATA_EMPTY",
        "SIGNATURE_METADATA_HEADER_INVALID",
        "SIGNATURE_METADATA_ID_INVALID",
        "SIGNATURE_METADATA_ROW_WIDTH_INVALID",
    }
)
_STRUCTURAL_SCAN_STOP_CODES = frozenset(
    {
        "GCTX_SELECTED_VALUE_NONFINITE",
        "GCTX_SIGNATURE_REQUEST_MISSING",
        "GCTX_VECTOR_SHAPE_INVALID",
    }
)


class ProductionBackendError(RuntimeError):
    """Closed backend failure with no scientific text."""

    def __init__(self, code: str):
        if (
            type(code) is not str
            or not code
            or any(
                character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
                for character in code
            )
        ):
            code = "PRODUCTION_BACKEND_FAILURE"
        self.code = code
        super().__init__(code)


def _fail(code: str) -> None:
    raise ProductionBackendError(code)


def _canonical_json_bytes(value: Mapping[str, object]) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        _fail("PRODUCTION_PRIVATE_COMMITMENT_INVALID")


def _is_sha256(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and value != "0" * 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _package_root() -> Path:
    try:
        execution = Path(__file__).resolve(strict=True).parent
    except OSError:
        _fail("PRODUCTION_BACKEND_CODE_ROOT_INVALID")
    return execution.parent


def _require_stage(context: object, capability: object, stage: str) -> None:
    if (
        getattr(context, "stage", None) != stage
        or getattr(capability, "stage", None) != stage
        or not isinstance(getattr(context, "inputs_root", None), Path)
        or not isinstance(getattr(context, "active_artifact_dir", None), Path)
        or type(getattr(context, "prior_artifact_dirs", None)) is not tuple
    ):
        _fail("PRODUCTION_BACKEND_STAGE_CONTEXT_INVALID")


def _load_gate1lib() -> object:
    import gate1lib

    return gate1lib


def _initialize_runtime(package_root: Path) -> object:
    from gate1model import initialize_official_runtime

    return initialize_official_runtime(package_root)


def _load_model() -> object:
    import gate1model

    return gate1model


def _load_projector() -> object:
    from EXECUTION import safe_payload_projector

    return safe_payload_projector


def _write_once(path: Path, value: Mapping[str, object]) -> None:
    raw = _canonical_json_bytes(value)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    descriptor = -1
    try:
        descriptor = os.open(path, flags, 0o600)
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                _fail("PRODUCTION_PRIVATE_COMMITMENT_WRITE_FAILED")
            view = view[written:]
        os.fsync(descriptor)
    except ProductionBackendError:
        raise
    except OSError:
        _fail("PRODUCTION_PRIVATE_COMMITMENT_WRITE_FAILED")
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _strict_json(raw: bytes) -> dict[str, object]:
    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if type(key) is not str or key in result:
                _fail("PRODUCTION_PRIVATE_COMMITMENT_INVALID")
            result[key] = value
        return result

    try:
        value = json.loads(raw.decode("ascii"), object_pairs_hook=reject_duplicates)
    except ProductionBackendError:
        raise
    except (UnicodeError, json.JSONDecodeError):
        _fail("PRODUCTION_PRIVATE_COMMITMENT_INVALID")
    if type(value) is not dict or _canonical_json_bytes(value) != raw:
        _fail("PRODUCTION_PRIVATE_COMMITMENT_INVALID")
    return value


def _read_structural_commitment(prior: tuple[Path, ...]) -> dict[str, object]:
    candidates: list[Path] = []
    for directory in prior:
        candidate = directory / STRUCTURAL_COMMITMENT_NAME
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            _fail("PRODUCTION_STRUCTURAL_COMMITMENT_ACCESS_FAILED")
        if (
            candidate.is_symlink()
            or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o400
            or info.st_size <= 0
            or info.st_size > 64 * 1024
        ):
            _fail("PRODUCTION_STRUCTURAL_COMMITMENT_INVALID")
        candidates.append(candidate)
    if len(candidates) != 1:
        _fail("PRODUCTION_STRUCTURAL_COMMITMENT_SET_INVALID")
    try:
        raw = candidates[0].read_bytes()
    except OSError:
        _fail("PRODUCTION_STRUCTURAL_COMMITMENT_ACCESS_FAILED")
    return _strict_json(raw)


def _remove_generated_gctx(path: Path) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    except OSError:
        _fail("PRODUCTION_STRUCTURAL_GCTX_CLEANUP_FAILED")
    if path.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        _fail("PRODUCTION_STRUCTURAL_GCTX_CLEANUP_FAILED")
    try:
        path.unlink()
    except OSError:
        _fail("PRODUCTION_STRUCTURAL_GCTX_CLEANUP_FAILED")


def _structural_commitment(
    verified: object,
    frame: object,
    structure: object,
) -> dict[str, object]:
    try:
        summary = frame.private_internal_summary()
        partition_rows = summary["partition_episode_counts"]
        partitions = {
            partition: {
                "components": summary["partition_component_counts"][partition],
                "primary_episodes": partition_rows[partition]["primary_episode_count"],
            }
            for partition in PARTITIONS
        }
        result: dict[str, object] = {
            "matrix_shape": list(structure.matrix_shape),
            "ordered_feature_ids_sha256": structure.ordered_feature_ids_sha256,
            "orientation": structure.orientation,
            "partitions": partitions,
            "protocol": STRUCTURAL_COMMITMENT_PROTOCOL,
            "retained_frame_sha256": frame.retained_frame_sha256,
            "signature_plan_sha256": frame.required_signatures.plan_sha256,
            "source_manifest_sha256": verified.private_manifest_sha256,
        }
    except (AttributeError, KeyError, TypeError):
        _fail("PRODUCTION_STRUCTURAL_COMMITMENT_INVALID")
    if (
        set(result)
        != {
            "matrix_shape",
            "ordered_feature_ids_sha256",
            "orientation",
            "partitions",
            "protocol",
            "retained_frame_sha256",
            "signature_plan_sha256",
            "source_manifest_sha256",
        }
        or result["protocol"] != STRUCTURAL_COMMITMENT_PROTOCOL
        or not all(
            _is_sha256(result[key])
            for key in (
                "ordered_feature_ids_sha256",
                "retained_frame_sha256",
                "signature_plan_sha256",
                "source_manifest_sha256",
            )
        )
        or type(result["orientation"]) is not str
        or type(result["matrix_shape"]) is not list
        or len(result["matrix_shape"]) != 2
        or not all(type(value) is int and value > 0 for value in result["matrix_shape"])
        or type(result["partitions"]) is not dict
        or set(result["partitions"]) != set(PARTITIONS)
    ):
        _fail("PRODUCTION_STRUCTURAL_COMMITMENT_INVALID")
    return result


def _null_structural_partitions() -> dict[str, dict[str, None]]:
    return {
        partition: {
            "components": None,
            "primary_episodes": None,
            "nonpositive_dose_count": None,
        }
        for partition in PARTITIONS
    }


def _frame_structural_partitions(frame: object) -> dict[str, dict[str, int]]:
    try:
        summary = frame.private_internal_summary()
        partition_rows = summary["partition_episode_counts"]
        partitions = {
            partition: {
                "components": summary["partition_component_counts"][partition],
                "primary_episodes": partition_rows[partition]["primary_episode_count"],
                "nonpositive_dose_count": 0,
            }
            for partition in PARTITIONS
        }
    except (AttributeError, KeyError, TypeError):
        _fail("PRODUCTION_STRUCTURAL_PROJECTION_INVALID")
    if set(partitions) != set(PARTITIONS) or any(
        set(row)
        != {
            "components",
            "primary_episodes",
            "nonpositive_dose_count",
        }
        or any(type(value) is not int or value < 0 for value in row.values())
        for row in partitions.values()
    ):
        _fail("PRODUCTION_STRUCTURAL_PROJECTION_INVALID")
    return partitions


def _scope_projection(frame: object | None) -> dict[str, object]:
    numeric_keys = {
        "components",
        "cross_source_candidate_inventory_direct_ids",
        "direct_ids",
        "episodes",
        "overlap_with_primary_components",
        "overlap_with_primary_direct_ids",
        "signature_only_direct_ids",
    }
    if frame is None:
        excluded: dict[str, object] = {
            key: None for key in sorted(numeric_keys)
        }
        excluded.update(
            {
                "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
                "identifiers_returned": False,
                "partitioned": False,
                "action_authorized": False,
                "registry_authorized": False,
                "sensitivity_authorized": False,
            }
        )
        primary: dict[str, object] = {
            "components": None,
            "direct_ids": None,
            "episodes": None,
        }
    else:
        try:
            summary = frame.private_internal_summary()
            excluded = dict(summary["excluded_xz_without_m"])
            primary = {
                "components": summary["singleton_component_count"],
                "direct_ids": summary["singleton_component_count"],
                "episodes": summary["primary_episode_count"],
            }
        except (AttributeError, KeyError, TypeError, ValueError):
            _fail("PRODUCTION_STRUCTURAL_PROJECTION_INVALID")
        expected_excluded = numeric_keys | {
            "role",
            "identifiers_returned",
            "partitioned",
            "action_authorized",
            "registry_authorized",
            "sensitivity_authorized",
        }
        if set(excluded) != expected_excluded:
            _fail("PRODUCTION_STRUCTURAL_PROJECTION_INVALID")
    return {
        "estimand_scope": ESTIMAND_SCOPE,
        "primary_totals": primary,
        "excluded_xz_without_m": excluded,
        "missing_only_generalization": MISSING_ONLY_GENERALIZATION,
    }


def _structural_base(frame: object | None) -> dict[str, object]:
    return {
        **_scope_projection(frame),
        "partitions": (
            _null_structural_partitions()
            if frame is None
            else _frame_structural_partitions(frame)
        ),
    }


def _incomplete_source_payload() -> dict[str, object]:
    return {
        **_structural_base(None),
        "source_checks": {key: None for key in SOURCE_KEYS},
        "representation_check": None,
        "mapping_check": None,
        "custody_check": None,
    }


def _failed_source_payload(role: str) -> dict[str, object]:
    key = _SOURCE_ROLE_TO_KEY.get(role)
    if key is None:
        _fail("PRODUCTION_SOURCE_FAILURE_ROLE_INVALID")
    failed_index = SOURCE_KEYS.index(key)
    source_checks = {
        source_key: (
            "PASS"
            if index < failed_index
            else "FAIL"
            if index == failed_index
            else None
        )
        for index, source_key in enumerate(SOURCE_KEYS)
    }
    return {
        **_structural_base(None),
        "source_checks": source_checks,
        "representation_check": None,
        "mapping_check": None,
        "custody_check": None,
    }


def _unavailable_source_payload(role: str) -> dict[str, object]:
    key = _SOURCE_ROLE_TO_KEY.get(role)
    if key is None:
        _fail("PRODUCTION_SOURCE_UNAVAILABLE_ROLE_INVALID")
    unavailable_index = SOURCE_KEYS.index(key)
    return {
        **_structural_base(None),
        "source_checks": {
            source_key: "PASS" if index < unavailable_index else None
            for index, source_key in enumerate(SOURCE_KEYS)
        },
        "representation_check": None,
        "mapping_check": None,
        "custody_check": None,
    }


def _source_set_failure_payload() -> dict[str, object]:
    # An unexpected member contradicts the closed six-source set before any
    # individual file can be certified.  All six outward source-contract
    # fields therefore carry the collective set failure; no private name or
    # arbitrary role is selected as a surrogate for the unexpected member.
    return {
        **_structural_base(None),
        "source_checks": {key: "FAIL" for key in SOURCE_KEYS},
        "representation_check": None,
        "mapping_check": None,
        "custody_check": None,
    }


def _mapping_failure_payload() -> dict[str, object]:
    return {
        **_structural_base(None),
        "source_checks": {key: "PASS" for key in SOURCE_KEYS},
        "representation_check": None,
        "mapping_check": "FAIL",
        "custody_check": None,
    }


def _representation_failure_payload(frame: object) -> dict[str, object]:
    try:
        custody = dict(frame.structural_custody) == _STRUCTURAL_CUSTODY
    except (AttributeError, TypeError, ValueError):
        _fail("PRODUCTION_STRUCTURAL_PROJECTION_INVALID")
    return {
        **_structural_base(frame),
        "source_checks": {key: "PASS" for key in SOURCE_KEYS},
        "representation_check": "FAIL",
        "mapping_check": "PASS",
        "custody_check": "PASS" if custody else "FAIL",
    }


def _structural_payload(frame: object, scans: list[object]) -> dict[str, object]:
    try:
        partitions = _frame_structural_partitions(frame)
        mapping_pass = (
            {key: row["components"] for key, row in partitions.items()}
            == EXPECTED_COMPONENTS
            and sum(row["primary_episodes"] for row in partitions.values()) == 4_049
            and _scope_projection(frame)["primary_totals"]
            == {"components": 105, "direct_ids": 105, "episodes": 4_049}
            and _scope_projection(frame)["excluded_xz_without_m"]
            == {
                "components": 2,
                "direct_ids": 2,
                "episodes": 70,
                "overlap_with_primary_components": 0,
                "overlap_with_primary_direct_ids": 0,
                "cross_source_candidate_inventory_direct_ids": 1,
                "signature_only_direct_ids": 1,
                "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
                "identifiers_returned": False,
                "partitioned": False,
                "action_authorized": False,
                "registry_authorized": False,
                "sensitivity_authorized": False,
            }
        )
        custody_pass = dict(frame.structural_custody) == _STRUCTURAL_CUSTODY
        representation_pass = len(scans) == 8 and all(
            scan.status == "PASS"
            and scan.signature_count == scan.finite_signature_count
            and scan.nonfinite_value_count == 0
            for scan in scans
        )
    except (AttributeError, KeyError, TypeError):
        _fail("PRODUCTION_STRUCTURAL_PROJECTION_INVALID")
    if not mapping_pass:
        return _mapping_failure_payload()
    return {
        **_structural_base(frame),
        "source_checks": {key: "PASS" for key in SOURCE_KEYS},
        "representation_check": "PASS" if representation_pass else "FAIL",
        "mapping_check": "PASS" if mapping_pass else "FAIL",
        "custody_check": "PASS" if custody_pass else "FAIL",
    }


def _baseline_not_reached() -> dict[str, str]:
    return {method: "NOT_REACHED" for method in METHOD_KEYS}


def _development_failure(code: str) -> dict[str, object]:
    development: dict[str, object] = {
        "split_and_crossfit_check": "PASS",
        "numerical_environment_check": None,
        "numerical_contract_check": None,
        "development_m_frame_check": None,
        "rule_freeze_status": "NOT_REACHED",
        "screen_summary": {key: None for key in SCREEN_KEYS},
        "artifact_hashes": {key: None for key in DEVELOPMENT_HASH_KEYS},
    }
    if code == "STOP_NUMERICAL_ENVIRONMENT":
        development["numerical_environment_check"] = "FAIL"
    elif code == "STOP_NUMERICAL_CONTRACT":
        development["numerical_environment_check"] = "PASS"
        development["numerical_contract_check"] = "FAIL"
    elif code == "STOP_DEVELOPMENT_M_FRAME_DRIFT":
        development["numerical_environment_check"] = "PASS"
        development["numerical_contract_check"] = "PASS"
        development["development_m_frame_check"] = "FAIL"
    elif code == "STOP_SPLIT_OR_CROSSFIT_LEAKAGE":
        development["split_and_crossfit_check"] = "FAIL"
    else:
        _fail("PRODUCTION_DEVELOPMENT_FAILURE_CODE_INVALID")
    return {
        "development": development,
        "baseline_registry": _baseline_not_reached(),
    }


def _model_failure_code(exc: BaseException) -> str | None:
    try:
        from gate1model.errors import ModelContractError
    except Exception:
        return None
    if type(exc) is not ModelContractError:
        return None
    code = getattr(getattr(exc, "code", None), "value", None)
    return code if type(code) is str else None


def _issue_binding_pair(
    gate1lib: object,
    frame: object,
    capability: object,
    *,
    partition: str,
    frame_kind: str,
    use_scope: str,
    registry_sha256: str | None = None,
) -> object:
    if use_scope not in _ISSUED_MODEL_BINDING_SCOPES:
        _fail("PRODUCTION_MODEL_BINDING_SCOPE_INVALID")
    pair = gate1lib.issue_model_binding_pair(
        frame,
        capability,
        partition=partition,
        frame_kind=frame_kind,
        use_scope=use_scope,
        preoutcome_registry_sha256=registry_sha256,
    )
    if not hasattr(pair, "partition_binding") or not hasattr(pair, "frame_binding"):
        _fail("PRODUCTION_MODEL_BINDING_PAIR_INVALID")
    return pair


class _Session:
    __slots__ = (
        "calibration",
        "certification_payload",
        "comparator",
        "frame",
        "gate1lib",
        "manifest",
        "model",
        "models",
        "predictions",
        "projector",
        "registries",
        "runtime",
        "structure",
        "support_payload",
        "verified",
        "x_batches",
        "x_rows",
    )

    def __init__(
        self,
        gate1lib: object,
        model: object,
        projector: object,
        runtime: object,
        verified: object,
        frame: object,
        structure: object,
        manifest: object,
        models: object,
        calibration: object,
        comparator: object,
    ) -> None:
        self.gate1lib = gate1lib
        self.model = model
        self.projector = projector
        self.runtime = runtime
        self.verified = verified
        self.frame = frame
        self.structure = structure
        self.manifest = manifest
        self.models = models
        self.calibration = calibration
        self.comparator = comparator
        self.x_batches: dict[str, object] = {}
        self.x_rows: dict[str, tuple[object, ...]] = {}
        self.predictions: dict[str, object] = {}
        self.registries: dict[str, object] = {}
        self.support_payload: object | None = None
        self.certification_payload: object | None = None


class ProductionBackend:
    """Fixed, non-configurable backend consumed by ``run_gate1.py``."""

    backend_protocol_id = BACKEND_PROTOCOL_ID
    backend_mode = BACKEND_MODE

    def __init__(self) -> None:
        self._root = _package_root()
        self._session: _Session | None = None

    def structural(self, context: object, capability: object) -> object:
        _require_stage(context, capability, "STRUCTURAL")
        gate1lib = _load_gate1lib()
        destination = context.active_artifact_dir / PRIVATE_GCTX_NAME
        scans: list[object] = []
        try:
            contract = gate1lib.load_official_source_contract(
                self._root / "DATA_CONTRACT" / "OFFICIAL_PAYLOAD_LOCK.json"
            )
            try:
                verified = gate1lib.verify_exact_source_directory(
                    context.inputs_root, contract
                )
            except Exception as exc:
                safe_type = getattr(gate1lib, "Gate1SafeError", None)
                source_type = getattr(gate1lib, "Gate1SourceCheckError", None)
                unavailable_type = getattr(
                    gate1lib, "Gate1SourceUnavailableError", None
                )
                if not isinstance(safe_type, type) or not isinstance(exc, safe_type):
                    raise
                if exc.code in _INCOMPLETE_SOURCE_CODES:
                    return capability.seal({"structural": _incomplete_source_payload()})
                if (
                    isinstance(unavailable_type, type)
                    and type(exc) is unavailable_type
                    and exc.code == "SOURCE_FILE_UNREADABLE"
                ):
                    return capability.seal(
                        {"structural": _unavailable_source_payload(exc.role)}
                    )
                if type(exc) is safe_type and exc.code in _SOURCE_SET_STOP_CODES:
                    return capability.seal(
                        {"structural": _source_set_failure_payload()}
                    )
                if isinstance(source_type, type) and type(exc) is source_type:
                    return capability.seal(
                        {"structural": _failed_source_payload(exc.role)}
                    )
                raise
            capability.mark_nonvalue_access(*_RECONSTITUTION_LABELS[0])
            try:
                frame = gate1lib.build_official_retained_frame(verified)
            except Exception as exc:
                safe_type = getattr(gate1lib, "Gate1SafeError", None)
                if (
                    not isinstance(safe_type, type)
                    or type(exc) is not safe_type
                    or exc.code not in _MAPPING_STOP_CODES
                ):
                    raise
                return capability.seal({"structural": _mapping_failure_payload()})
            capability.mark_nonvalue_access(*_RECONSTITUTION_LABELS[1])
            try:
                decompressed = gate1lib.decompress_verified_gctx(verified, destination)
                structure = gate1lib.inspect_official_gctx(decompressed, verified)
            except Exception as exc:
                safe_type = getattr(gate1lib, "Gate1SafeError", None)
                if (
                    not isinstance(safe_type, type)
                    or type(exc) is not safe_type
                    or exc.code not in _REPRESENTATION_STOP_CODES
                ):
                    raise
                return capability.seal(
                    {"structural": _representation_failure_payload(frame)}
                )
            capability.mark_nonvalue_access(*_RECONSTITUTION_LABELS[2])
            for partition in PARTITIONS:
                for timepoint in ("X_3H_STRUCTURE", "Z_24H_STRUCTURE"):
                    grant = gate1lib.issue_partition_value_grant(
                        frame,
                        capability,
                        partition=partition,
                        timepoint=timepoint,
                    )
                    try:
                        scan = gate1lib.scan_partition_gctx_finiteness(
                            structure,
                            frame,
                            grant,
                            verified=verified,
                        )
                    except Exception as exc:
                        safe_type = getattr(gate1lib, "Gate1SafeError", None)
                        if (
                            not isinstance(safe_type, type)
                            or type(exc) is not safe_type
                            or exc.code not in _STRUCTURAL_SCAN_STOP_CODES
                        ):
                            raise
                        return capability.seal(
                            {"structural": _representation_failure_payload(frame)}
                        )
                    scans.append(scan)
            payload = _structural_payload(frame, scans)
            commitment = _structural_commitment(verified, frame, structure)
        finally:
            _remove_generated_gctx(destination)
        if all(
            payload[key] == "PASS"
            for key in (
                "representation_check",
                "mapping_check",
                "custody_check",
            )
        ):
            _write_once(
                context.active_artifact_dir / STRUCTURAL_COMMITMENT_NAME,
                commitment,
            )
        return capability.seal({"structural": payload})

    def development(self, context: object, capability: object) -> object:
        _require_stage(context, capability, "DEVELOPMENT")
        if self._session is not None:
            _fail("PRODUCTION_BACKEND_SESSION_REUSED")
        try:
            runtime = _initialize_runtime(self._root)
        except Exception as exc:
            code = _model_failure_code(exc)
            if code in {"STOP_NUMERICAL_ENVIRONMENT", "STOP_NUMERICAL_CONTRACT"}:
                return capability.seal(_development_failure(code))
            raise

        gate1lib = _load_gate1lib()
        model = _load_model()
        projector = _load_projector()
        contract = gate1lib.load_official_source_contract(
            self._root / "DATA_CONTRACT" / "OFFICIAL_PAYLOAD_LOCK.json"
        )
        verified = gate1lib.verify_exact_source_directory(context.inputs_root, contract)
        capability.mark_nonvalue_access(*_RECONSTITUTION_LABELS[0])
        frame = gate1lib.build_official_retained_frame(verified)
        capability.mark_nonvalue_access(*_RECONSTITUTION_LABELS[1])
        decompressed = gate1lib.decompress_verified_gctx(
            verified,
            context.active_artifact_dir / PRIVATE_GCTX_NAME,
        )
        structure = gate1lib.inspect_official_gctx(decompressed, verified)
        capability.mark_nonvalue_access(*_RECONSTITUTION_LABELS[2])
        manifest = gate1lib.build_official_feature_manifest_from_frame(
            structure,
            frame,
            verified=verified,
        )
        expected = _read_structural_commitment(context.prior_artifact_dirs)
        observed = _structural_commitment(verified, frame, structure)
        if expected != observed:
            # Reconstitution is still pre-numeric.  Project the frozen public
            # split/cross-fit stop only after all three global checks have
            # completed, so the state layer can enforce its exact 3-of-9
            # DEVELOPMENT receipt.  Once any numerical grant is issued, this
            # route is no longer available and every unexpected error closes
            # the runner instead.
            return capability.seal(
                _development_failure("STOP_SPLIT_OR_CROSSFIT_LEAKAGE")
            )

        x_batches: dict[str, object] = {}
        z_batches: dict[str, object] = {}
        endpoint_batches: dict[str, object] = {}
        m_drift = False
        for partition in DEVELOPMENT_PARTITIONS:
            x_grant = gate1lib.issue_partition_value_grant(
                frame,
                capability,
                partition=partition,
                timepoint="X_3H_OUTCOME",
            )
            x_batches[partition] = gate1lib.read_partition_gctx_values(
                structure,
                frame,
                x_grant,
                verified=verified,
            )
            z_grant = gate1lib.issue_partition_value_grant(
                frame,
                capability,
                partition=partition,
                timepoint="Z_24H_OUTCOME",
            )
            z_batches[partition] = gate1lib.read_partition_gctx_values(
                structure,
                frame,
                z_grant,
                verified=verified,
            )
            m_grant = gate1lib.issue_partition_value_grant(
                frame,
                capability,
                partition=partition,
                timepoint="M_72H_OUTCOME",
            )
            try:
                endpoint_batches[partition] = gate1lib.read_partition_gr_values(
                    frame, m_grant
                )
            except Exception as exc:
                if (
                    type(exc) is gate1lib.Gate1SafeError
                    and exc.code == "STOP_DEVELOPMENT_M_FRAME_DRIFT"
                ):
                    m_drift = True
                else:
                    raise
        if m_drift:
            return capability.seal(
                _development_failure("STOP_DEVELOPMENT_M_FRAME_DRIFT")
            )

        rows = {
            partition: gate1lib.assemble_partition_outcome_rows(
                frame,
                x_batches[partition],
                z_batches[partition],
                endpoint_batches[partition],
                partition=partition,
            )
            for partition in DEVELOPMENT_PARTITIONS
        }
        learn_pair = _issue_binding_pair(
            gate1lib,
            frame,
            capability,
            partition="LEARN",
            frame_kind="PRIMARY",
            use_scope="LEARN_PRIMARY_FIT",
        )
        models = model.fit_outcome_models(
            runtime,
            rows["LEARN"],
            manifest,
            learn_pair.partition_binding,
            learn_pair.frame_binding,
        )
        calibration_pair = _issue_binding_pair(
            gate1lib,
            frame,
            capability,
            partition="CALIBRATION",
            frame_kind="PRIMARY",
            use_scope="CALIBRATION_PRIMARY_FIT",
        )
        calibration = model.calibrate_acquisition(
            runtime,
            rows["CALIBRATION"],
            models,
            manifest,
            calibration_pair.partition_binding,
            calibration_pair.frame_binding,
        )
        comparator = None
        if _is_sha256(getattr(calibration, "rule_sha256", None)):
            comparator_learn = _issue_binding_pair(
                gate1lib,
                frame,
                capability,
                partition="LEARN",
                frame_kind="PRIMARY",
                use_scope="COMPARATOR_LEARN_PRIMARY_FIT",
            )
            comparator_calibration = _issue_binding_pair(
                gate1lib,
                frame,
                capability,
                partition="CALIBRATION",
                frame_kind="PRIMARY",
                use_scope="COMPARATOR_CALIBRATION_PRIMARY_FIT",
            )
            comparator = model.fit_comparator_models(
                runtime,
                rows["LEARN"],
                rows["CALIBRATION"],
                models,
                manifest,
                comparator_learn.partition_binding,
                comparator_calibration.partition_binding,
                comparator_learn.frame_binding,
                comparator_calibration.frame_binding,
            )
        development = model.development_return_projection(
            runtime,
            models,
            calibration,
            comparator,
        )
        baseline = model.baseline_registry_projection(calibration, comparator)
        if development["rule_freeze_status"] == "FROZEN":
            self._session = _Session(
                gate1lib,
                model,
                projector,
                runtime,
                verified,
                frame,
                structure,
                manifest,
                models,
                calibration,
                comparator,
            )
        return capability.seal(
            {"development": development, "baseline_registry": baseline}
        )

    def support(self, context: object, capability: object) -> object:
        _require_stage(context, capability, "SUPPORT")
        session = self._require_session()
        if session.support_payload is not None:
            _fail("PRODUCTION_BACKEND_SESSION_REUSED")
        for partition in EVALUATION_PARTITIONS:
            x_grant = session.gate1lib.issue_partition_value_grant(
                session.frame,
                capability,
                partition=partition,
                timepoint="X_3H_DECISION",
            )
            x_batch = session.gate1lib.read_partition_gctx_values(
                session.structure,
                session.frame,
                x_grant,
                verified=session.verified,
            )
            session.x_batches[partition] = x_batch
            metadata_grant = session.gate1lib.issue_partition_value_grant(
                session.frame,
                capability,
                partition=partition,
                timepoint="DECISION_METADATA",
            )
            session.gate1lib.consume_partition_decision_metadata_access(
                session.frame, metadata_grant
            )
            rows = session.gate1lib.assemble_partition_x_only_rows(
                session.frame,
                x_batch,
                partition=partition,
            )
            session.x_rows[partition] = rows
            pair = _issue_binding_pair(
                session.gate1lib,
                session.frame,
                capability,
                partition=partition,
                frame_kind=FRAME_KIND,
                use_scope=f"{partition}_PRIMARY_X_PREDICTION",
            )
            prediction = session.model.predict_x_only(
                session.runtime,
                session.models,
                rows,
                session.manifest,
                pair.partition_binding,
                pair.frame_binding,
                session.frame.partition_components[partition],
                partition=partition,
                frame_kind=FRAME_KIND,
            )
            action = session.model.generate_x_only_action_map(
                session.runtime,
                session.calibration,
                prediction,
                session.manifest,
            )
            registry = session.model.build_preoutcome_action_registry(
                session.runtime,
                session.comparator,
                session.calibration,
                prediction,
                session.manifest,
                action,
            )
            session.predictions[partition] = prediction
            session.registries[f"{partition}/PRIMARY"] = registry
        session.model.primary_registry_aggregate_commitment(session.registries)
        for partition in EVALUATION_PARTITIONS:
            registry = session.registries[f"{partition}/PRIMARY"]
            pair = _issue_binding_pair(
                session.gate1lib,
                session.frame,
                capability,
                partition=partition,
                frame_kind=FRAME_KIND,
                use_scope=f"{partition}_PRIMARY_PREOUTCOME_SUPPORT",
                registry_sha256=registry.registry_sha256,
            )
            session.model.preoutcome_support(
                session.predictions[partition].rows,
                registry,
                "PRIMARY",
                registry.registry_sha256,
                registry.records["PRIMARY"].action.action_result_sha256,
                pair.partition_binding,
                pair.frame_binding,
                session.frame.partition_components[partition],
                partition=partition,
                frame_kind=FRAME_KIND,
            )
        certification = session.model.support_return_projection(
            session.predictions["CERTIFICATION"].rows,
            session.registries["CERTIFICATION/PRIMARY"],
            method_id="PRIMARY",
        )
        final = session.model.support_return_projection(
            session.predictions["FINAL_LOCK"].rows,
            session.registries["FINAL_LOCK/PRIMARY"],
            method_id="PRIMARY",
        )
        session.support_payload = session.projector.project_support_payload(
            certification, final
        )
        return capability.seal_projected_payload(session.support_payload)

    def certification(self, context: object, capability: object) -> object:
        _require_stage(context, capability, "CERTIFICATION")
        session = self._require_session()
        if session.support_payload is None or session.certification_payload is not None:
            _fail("PRODUCTION_BACKEND_STAGE_ORDER_INVALID")
        outcome = self._evaluate_partition(
            session,
            capability,
            partition="CERTIFICATION",
        )
        session.certification_payload = session.projector.project_certification_payload(
            session.support_payload, outcome
        )
        return capability.seal_projected_payload(session.certification_payload)

    def final(self, context: object, capability: object) -> object:
        _require_stage(context, capability, "FINAL")
        session = self._require_session()
        if session.support_payload is None or session.certification_payload is None:
            _fail("PRODUCTION_BACKEND_STAGE_ORDER_INVALID")
        outcome = self._evaluate_partition(
            session,
            capability,
            partition="FINAL_LOCK",
        )
        projected = session.projector.project_final_payload(
            session.support_payload,
            session.certification_payload,
            outcome,
        )
        return capability.seal_projected_payload(projected)

    def _evaluate_partition(
        self,
        session: _Session,
        capability: object,
        *,
        partition: str,
    ) -> object:
        stage = "CERTIFICATION" if partition == "CERTIFICATION" else "FINAL"
        z_grant = session.gate1lib.issue_partition_value_grant(
            session.frame,
            capability,
            partition=partition,
            timepoint="Z_24H_OUTCOME",
        )
        z_batch = session.gate1lib.read_partition_gctx_values(
            session.structure,
            session.frame,
            z_grant,
            verified=session.verified,
        )
        m_grant = session.gate1lib.issue_partition_value_grant(
            session.frame,
            capability,
            partition=partition,
            timepoint="M_72H_OUTCOME",
        )
        endpoints = session.gate1lib.read_partition_gr_values(session.frame, m_grant)
        primary_rows = session.gate1lib.assemble_partition_outcome_rows(
            session.frame,
            session.x_batches[partition],
            z_batch,
            endpoints,
            partition=partition,
        )
        primary_registry = session.registries[f"{partition}/PRIMARY"]
        prediction_pair = _issue_binding_pair(
            session.gate1lib,
            session.frame,
            capability,
            partition=partition,
            frame_kind="PRIMARY",
            use_scope=f"{partition}_PRIMARY_OUTCOME_PREDICTION",
            registry_sha256=primary_registry.registry_sha256,
        )
        outcome_predictions = session.model.predict_outcomes(
            session.runtime,
            session.models,
            primary_rows,
            session.manifest,
            prediction_pair.partition_binding,
            prediction_pair.frame_binding,
            partition=partition,
        )
        evaluation_pair = _issue_binding_pair(
            session.gate1lib,
            session.frame,
            capability,
            partition=partition,
            frame_kind="PRIMARY",
            use_scope=f"{partition}_PRIMARY_EVALUATION",
            registry_sha256=primary_registry.registry_sha256,
        )
        primary_evaluation = session.model.evaluate_partition(
            primary_rows,
            primary_registry,
            "PRIMARY",
            primary_registry.registry_sha256,
            primary_registry.records["PRIMARY"].action.action_result_sha256,
            outcome_predictions,
            evaluation_pair.partition_binding,
            evaluation_pair.frame_binding,
            partition=partition,
        )
        if getattr(capability, "stage", None) != stage:
            _fail("PRODUCTION_BACKEND_STAGE_CONTEXT_INVALID")
        return session.model.outcome_return_projection(primary_evaluation)

    def _require_session(self) -> _Session:
        if type(self._session) is not _Session:
            _fail("PRODUCTION_BACKEND_STAGE_ORDER_INVALID")
        return self._session


def create_backend() -> ProductionBackend:
    """Create the sole fixed production backend; no configuration is accepted."""

    return ProductionBackend()


__all__ = ["create_backend"]
