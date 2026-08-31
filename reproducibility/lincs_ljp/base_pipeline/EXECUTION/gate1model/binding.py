"""Hash-bound loading of the frozen numerical reference implementation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from types import MappingProxyType
from typing import Mapping

from .errors import ModelContractError, ModelFailureCode, closed_entry, require
from .private_types import BoundRuntime
from .runtime_environment import (
    expected_parity_sha256,
    load_runtime_lock,
    verify_loaded_profile,
    verify_preimport_profile,
)


EXPECTED_BINDINGS = {
    "DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json": "c345a8f2866b2121be3187df05d160838b80b111039d90cfb6482a6dc63d1c0f",
    "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_V2.json": "fa24f4a65b732c0c7d0ffb51ee08572b517154c925644a1df15aa22b7aaf80ca",
    "MODEL_CONTRACT/GATE1_MODEL_CONTRACT_V1.json": "09087a7cd9fc5084f0b8bd71a90781d923ed288138de61053d7c0091a08897c2",
    "MODEL_CONTRACT/NUMERICAL_IMPLEMENTATION_CONTRACT.json": "5a9bfac342224a91808724970d0829de9420e2305a65c9490d42c87597ecdc91",
    "MODEL_CONTRACT/deterministic_ridge.py": "0d6e86a1c161ce779d85588f4f3186f22e4d3f24fe288ac4dbe825d69ae72c23",
    "EXECUTION/gate1model/NUMERICAL_RUNTIME_LOCK_V1.json": "87d88c1dcce167de33780d0d1103da3e059aee2d86c1a4e4f5bb37a88923cfc0",
}
NUMERICAL_PREFLIGHT_PROTOCOL = "LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821"
RUNTIME_LOCK_RELATIVE = "EXECUTION/gate1model/NUMERICAL_RUNTIME_LOCK_V1.json"
EXPECTED_EXECUTION_CLARIFICATION = {
    "bindings": {
        "complete_case_exclusion_contract_sha256": "c6787cd5dbfc1ecfa1aab0cd361c4685ec1e9d6fc112b576a856ccfe6783c359",
        "design_human_addendum_sha256": "92aac010091462403da5b3aa44628a6f6fc88ba19e7c5b25b2f7a9b077349731",
        "governance_execution_amendment_sha256": "926cf96afbe5e97f21eb9308d004387dd68e48ec2454eec06d3c84b02322232b",
        "model_contract_sha256": "09087a7cd9fc5084f0b8bd71a90781d923ed288138de61053d7c0091a08897c2",
        "statistics_numeric_freeze_sha256": "a97afc43c405aa3fffe8a9e9062688e92d28a2281ae4c31d46056778a4930b9f",
        "terminal_v12_safe_return_sha256": "261fc45dc882e0146a3ad99f8cf0920e7d380c560fecc45cd01dc7d77e204d18",
    },
    "claim_scope": {
        "conditional_on_m_observability": True,
        "estimand_scope": "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY",
        "missing_at_random_claim": False,
        "missing_only_generalization": "NOT_CLAIMED",
        "missingness_robustness_claim": False,
        "transport_to_excluded_ids": False,
    },
    "excluded_xz_without_m": {
        "action_authorized": False,
        "components": 2,
        "cross_source_candidate_inventory_direct_ids": 1,
        "direct_ids": 2,
        "episodes": 70,
        "identifiers_returned": False,
        "overlap_with_primary_components": 0,
        "overlap_with_primary_direct_ids": 0,
        "partitioned": False,
        "registry_authorized": False,
        "role": "DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION",
        "sensitivity_authorized": False,
        "signature_only_direct_ids": 1,
    },
    "frozen_before_gate1_outcome_access": True,
    "primary_frame": {
        "components": 105,
        "direct_ids": 105,
        "episodes": 4049,
        "partition_counts": {
            "CALIBRATION": 21,
            "CERTIFICATION": 21,
            "FINAL_LOCK": 21,
            "LEARN": 42,
        },
        "stage_time_e0_rule_unchanged": True,
    },
    "protocol_id": "LINCS_LJP_GATE1_COMPLETE_CASE_EXECUTION_AMENDMENT_V2_20260820",
    "schema_version": "2.0",
    "terminal_success": {
        "detail": "FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS",
        "route": "FINAL_PASS_COMPLETE_CASE_ONLY",
    },
    "supersedes_conflicting_human_text": [
        "XZ_WITHOUT_M_PARTITION_INHERITANCE",
        "KNOWN_MISSING_ACTION_OR_REGISTRY",
        "KNOWN_MISSING_FDP_OR_VALUE_SENSITIVITY",
        "GLOBAL_4119_EPISODE_ANALYSIS_FRAME",
        "PASS_CONDITIONAL_OBSERVED_M_ROBUSTNESS_HOLD",
    ],
}
THREAD_VARIABLES = (
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
PREIMPORT_MODULES = ("numpy", "scipy", "h5py", "sitecustomize", "usercustomize")


class _QualificationFailure(RuntimeError):
    def __init__(
        self,
        code: ModelFailureCode,
        *,
        implementation_check: str,
        environment_check: str,
        parity_check: str,
    ):
        self.code = code
        self.implementation_check = implementation_check
        self.environment_check = environment_check
        self.parity_check = parity_check
        super().__init__(code.value)


def _qualification_failure(
    code: ModelFailureCode,
    *,
    implementation_check: str,
    environment_check: str,
    parity_check: str,
) -> _QualificationFailure:
    require(
        code
        in {
            ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT,
            ModelFailureCode.STOP_NUMERICAL_CONTRACT,
        }
        and implementation_check in {"PASS", "FAIL", "NOT_REACHED"}
        and environment_check in {"PASS", "FAIL", "NOT_REACHED"}
        and parity_check in {"PASS", "FAIL", "NOT_REACHED"},
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )
    return _QualificationFailure(
        code,
        implementation_check=implementation_check,
        environment_check=environment_check,
        parity_check=parity_check,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        raise ModelContractError(ModelFailureCode.STOP_CONTRACT_BINDING) from None
    return digest.hexdigest()


def _strict_json(path: Path) -> Mapping[str, object]:
    def reject(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            require(key not in result, ModelFailureCode.STOP_CONTRACT_BINDING)
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ModelContractError(ModelFailureCode.STOP_CONTRACT_BINDING) from None
    require(isinstance(value, dict), ModelFailureCode.STOP_CONTRACT_BINDING)
    return value


def _validate_execution_clarification(value: Mapping[str, object]) -> None:
    require(
        type(value) is dict and value == EXPECTED_EXECUTION_CLARIFICATION,
        ModelFailureCode.STOP_CONTRACT_BINDING,
    )


@closed_entry(ModelFailureCode.STOP_CONTRACT_BINDING)
def verify_contract_bundle(package_root: Path) -> dict[str, str]:
    try:
        root = package_root.resolve(strict=True)
    except OSError:
        raise ModelContractError(ModelFailureCode.STOP_CONTRACT_BINDING) from None
    observed: dict[str, str] = {}
    for relative, expected in EXPECTED_BINDINGS.items():
        path = (
            Path(__file__).resolve(strict=True).with_name(
                "NUMERICAL_RUNTIME_LOCK_V1.json"
            )
            if relative == RUNTIME_LOCK_RELATIVE
            else root / relative
        )
        require(path.is_file() and not path.is_symlink(), ModelFailureCode.STOP_CONTRACT_BINDING)
        observed[relative] = _sha256_file(path)
        require(observed[relative] == expected, ModelFailureCode.STOP_CONTRACT_BINDING)
    model = _strict_json(root / "MODEL_CONTRACT/GATE1_MODEL_CONTRACT_V1.json")
    clarification = _strict_json(
        root / "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_V2.json"
    )
    _validate_execution_clarification(clarification)
    numerical = _strict_json(root / "MODEL_CONTRACT/NUMERICAL_IMPLEMENTATION_CONTRACT.json")
    source = model.get("source_binding")
    implementation = model.get("numerical_implementation")
    require(isinstance(source, dict) and isinstance(implementation, dict), ModelFailureCode.STOP_CONTRACT_BINDING)
    require(source.get("companion_data_contract_sha256") == EXPECTED_BINDINGS["DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json"], ModelFailureCode.STOP_CONTRACT_BINDING)
    require(implementation.get("sha256") == EXPECTED_BINDINGS["MODEL_CONTRACT/NUMERICAL_IMPLEMENTATION_CONTRACT.json"], ModelFailureCode.STOP_CONTRACT_BINDING)
    require(implementation.get("reference_implementation_sha256") == EXPECTED_BINDINGS["MODEL_CONTRACT/deterministic_ridge.py"], ModelFailureCode.STOP_CONTRACT_BINDING)
    reference = numerical.get("reference_implementation")
    require(isinstance(reference, dict) and reference.get("sha256") == EXPECTED_BINDINGS["MODEL_CONTRACT/deterministic_ridge.py"], ModelFailureCode.STOP_CONTRACT_BINDING)
    return observed


@closed_entry(ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT)
def assert_clean_preimport() -> None:
    require(
        not any(name == blocked or name.startswith(f"{blocked}.") for name in sys.modules for blocked in PREIMPORT_MODULES),
        ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT,
    )
    require(
        all(os.environ.get(name) in (None, "1") for name in THREAD_VARIABLES),
        ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT,
    )


def _load_reference(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    require(
        spec is not None and spec.loader is not None,
        ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT,
    )
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        raise ModelContractError(ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT) from None
    return module


def _u32(value: int) -> bytes:
    return int(value).to_bytes(4, "big", signed=False)


def _component(member: bytes) -> bytes:
    return b"LINCS_LJP_COMPONENT_V1\x00" + _u32(1) + _u32(len(member)) + member


def _episode(batch: bytes, cell: bytes, member: bytes, dose: bytes) -> bytes:
    fields = (batch, cell, member, dose)
    return b"LINCS_LJP_EPISODE_V1\x00" + b"".join(_u32(len(value)) + value for value in fields)


@closed_entry(ModelFailureCode.STOP_NUMERICAL_CONTRACT)
def run_synthetic_parity(reference: ModuleType) -> str:
    """Run the signed ill-conditioned fixture without official data."""
    np = reference.np
    members = (b"BRD-A", b"BRD-A", b"BRD-B", b"BRD-B", b"BRD-C", b"BRD-C")
    cells = (b"A375", b"A375", "Caf\u00e9".encode(), "Caf\u00e9".encode(), b"A375", b"A375")
    doses = (b"0.1", b"1", b"0.1", b"1", b"0.1", b"1")
    batches = tuple(b"LJP005" if index % 2 == 0 else b"LJP006" for index in range(6))
    episodes = [_episode(batches[i], cells[i], members[i], doses[i]) for i in range(6)]
    components = [_component(value) for value in members]
    design = np.asarray(
        [
            [1.0, 1.0 + 1e-12, 7.0, 1.0, 0.0, 1.0, 0.0],
            [2.0, 2.0 + 2e-12, 7.0, 1.0, 0.0, 0.0, 1.0],
            [3.0, 3.0 + 3.1e-12, 7.0, 0.0, 1.0, 1.0, 0.0],
            [4.0, 4.0 + 3.9e-12, 7.0, 0.0, 1.0, 0.0, 1.0],
            [5.0, 5.0 + 5.2e-12, 7.0, 1.0, 0.0, 1.0, 0.0],
            [6.0, 6.0 + 5.8e-12, 7.0, 1.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    fit = reference.fit_weighted_ridge(
        episodes,
        components,
        design,
        np.asarray([0.2, 0.4, 0.1, 0.8, -0.2, 0.9], dtype=np.float64),
        [True, True, True, False, False, False, False],
        1e-4,
        column_names=[b"x1", b"x2", b"constant", b"cell=A375", "cell=Caf\u00e9".encode(), b"batch=LJP005", b"batch=LJP006"],
        categorical_blocks={"cell": [b"cell=A375", "cell=Caf\u00e9".encode()], "batch": [b"batch=LJP005", b"batch=LJP006"]},
        model_id="ILL_CONDITIONED_FIXTURE",
        prediction_clip=(-1.0, 1.0),
    )
    require(fit["artifact_sha256"] == "9758c5588b0211e1d748b2555dfba82bf1a859a5564e01dbb3f53871cbc7d681", ModelFailureCode.STOP_NUMERICAL_CONTRACT)
    prediction = reference.transform_and_predict(
        fit,
        expected_artifact_sha256=fit["artifact_sha256"],
        row_episode_bytes=episodes,
        design=design,
        column_names=[b"x1", b"x2", b"constant", b"cell=A375", "cell=Caf\u00e9".encode(), b"batch=LJP005", b"batch=LJP006"],
        categorical_blocks={"cell": [b"cell=A375", "cell=Caf\u00e9".encode()], "batch": [b"batch=LJP005", b"batch=LJP006"]},
    )
    require(prediction["prediction_sha256"] == "ebf43c8024d1af43bc210bb8c6617b3f7e1f030ea83fceeeaf08bf414e2280c8", ModelFailureCode.STOP_NUMERICAL_CONTRACT)
    return hashlib.sha256((fit["artifact_sha256"] + prediction["prediction_sha256"]).encode("ascii")).hexdigest()


@closed_entry(ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT)
def _verify_reference_environment(reference: ModuleType) -> Mapping[str, object]:
    result = reference.verify_reference_environment()
    require(
        type(result) is dict
        and type(result.get("profile_sha256")) is str
        and len(result["profile_sha256"]) == 64,
        ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT,
    )
    return result


def _install_reference_environment_guard(reference: ModuleType) -> None:
    original = reference.verify_reference_environment

    @closed_entry(ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT)
    def guarded() -> object:
        return original()

    reference.verify_reference_environment = guarded


def _qualify_official_runtime(package_root: Path) -> BoundRuntime:
    try:
        bindings = verify_contract_bundle(package_root)
        lock = load_runtime_lock(Path(__file__).with_name("NUMERICAL_RUNTIME_LOCK_V1.json"))
        expected_parity = expected_parity_sha256(lock)
    except Exception:
        raise _qualification_failure(
            ModelFailureCode.STOP_NUMERICAL_CONTRACT,
            implementation_check="FAIL",
            environment_check="NOT_REACHED",
            parity_check="NOT_REACHED",
        ) from None

    try:
        assert_clean_preimport()
        for name in THREAD_VARIABLES:
            os.environ[name] = "1"
        verify_preimport_profile(lock)
        reference = _load_reference(
            package_root / "MODEL_CONTRACT/deterministic_ridge.py",
            "_gate1_frozen_deterministic_ridge",
        )
        environment = _verify_reference_environment(reference)
        verify_loaded_profile(lock, reference)
        _install_reference_environment_guard(reference)
    except Exception:
        raise _qualification_failure(
            ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT,
            implementation_check="PASS",
            environment_check="FAIL",
            parity_check="NOT_REACHED",
        ) from None

    try:
        parity = run_synthetic_parity(reference)
        require(
            parity == expected_parity,
            ModelFailureCode.STOP_NUMERICAL_CONTRACT,
        )
    except ModelContractError as exc:
        if exc.code == ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT:
            raise _qualification_failure(
                ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT,
                implementation_check="PASS",
                environment_check="FAIL",
                parity_check="NOT_REACHED",
            ) from None
        raise _qualification_failure(
            ModelFailureCode.STOP_NUMERICAL_CONTRACT,
            implementation_check="PASS",
            environment_check="PASS",
            parity_check="FAIL",
        ) from None
    except Exception:
        raise _qualification_failure(
            ModelFailureCode.STOP_NUMERICAL_CONTRACT,
            implementation_check="PASS",
            environment_check="PASS",
            parity_check="FAIL",
        ) from None

    try:
        _verify_reference_environment(reference)
        verify_loaded_profile(lock, reference)
        verify_preimport_profile(lock)
    except Exception:
        raise _qualification_failure(
            ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT,
            implementation_check="PASS",
            environment_check="FAIL",
            parity_check="PASS",
        ) from None

    return BoundRuntime(
        reference,
        reference.np,
        reference.scipy,
        MappingProxyType(dict(bindings)),
        str(environment["profile_sha256"]),
        parity,
    )


def run_numerical_preflight(package_root: Path) -> dict[str, object]:
    """Qualify the signed runtime without reading any official data."""

    try:
        _qualify_official_runtime(package_root)
    except _QualificationFailure as exc:
        return {
            "code": exc.code.value,
            "environment_check": exc.environment_check,
            "implementation_check": exc.implementation_check,
            "official_data_accessed": False,
            "parity_check": exc.parity_check,
            "preflight_protocol_id": NUMERICAL_PREFLIGHT_PROTOCOL,
            "result": "STOP",
        }
    except Exception:
        return {
            "code": ModelFailureCode.STOP_NUMERICAL_CONTRACT.value,
            "environment_check": "NOT_REACHED",
            "implementation_check": "FAIL",
            "official_data_accessed": False,
            "parity_check": "NOT_REACHED",
            "preflight_protocol_id": NUMERICAL_PREFLIGHT_PROTOCOL,
            "result": "STOP",
        }
    return {
        "code": "NUMERICAL_PREFLIGHT_PASS",
        "environment_check": "PASS",
        "implementation_check": "PASS",
        "official_data_accessed": False,
        "parity_check": "PASS",
        "preflight_protocol_id": NUMERICAL_PREFLIGHT_PROTOCOL,
        "result": "PASS",
    }


def initialize_official_runtime(package_root: Path) -> BoundRuntime:
    try:
        return _qualify_official_runtime(package_root)
    except _QualificationFailure as exc:
        raise ModelContractError(exc.code) from None
    except Exception:
        raise ModelContractError(ModelFailureCode.STOP_NUMERICAL_CONTRACT) from None


def _private_test_runtime(reference_path: Path) -> BoundRuntime:
    """Private synthetic seam; never used by the packaged runner."""
    reference = _load_reference(reference_path, f"_gate1_test_reference_{id(reference_path)}")
    try:
        environment = reference.verify_reference_environment()
        parity = run_synthetic_parity(reference)
    except Exception:
        raise ModelContractError(ModelFailureCode.STOP_NUMERICAL_CONTRACT) from None
    return BoundRuntime(
        reference,
        reference.np,
        reference.scipy,
        MappingProxyType(dict(EXPECTED_BINDINGS)),
        environment["profile_sha256"],
        parity,
    )
