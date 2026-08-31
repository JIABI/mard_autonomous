"""Closed extraction of RETURN-safe blocks from sealed model projections.

This module does not decide a stage or route and does not accept structural or
development claims.  The existing state machine remains the sole owner of
those decisions.  It only transports already-sealed SUPPORT/outcome rows,
reruns both model and frozen RETURN validators, and retains the source model
objects privately so a consumer can authenticate the envelope twice.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from types import MappingProxyType
from typing import ParamSpec, TypeVar

from RETURN_CONTRACT import safe_return_contract as return_contract
from gate1model.errors import ModelContractError, ModelFailureCode
from gate1model.projections import (
    OutcomeReturnProjection,
    SupportReturnProjection,
    validate_dual_partition_outcome_projections,
    validate_outcome_return_projection,
    validate_support_outcome_projection_pair,
    validate_support_return_projection,
)
from gate1model.validate_sign import validate_sign as validate_model_sign


MODEL_MODULE_MANIFEST_SHA256 = (
    "74635290827d47660eb3ef0b4900b1f178a14d207ef3125c6d4c2af78d22844c"
)
RETURN_CONTRACT_SHA256 = (
    "73a9cd5909807d978dc3fd2a1f2957ff80dd24fc09c84543a0548e04eebac1f0"
)
PROJECTOR_PROTOCOL_ID = "LINCS_LJP_GATE1_SAFE_PAYLOAD_PROJECTOR_V2_20260820"
SAFE_PAYLOAD_PROJECTOR_STATUS = (
    "NO_SIGN_PENDING_INDEPENDENT_FULL_RUNNER_AUDIT_AND_PACKAGE_PIN"
)

_SUPPORT_DOMAIN = b"LINCS_LJP_GATE1_SAFE_SUPPORT_PAYLOAD_V2\x00"
_CERTIFICATION_DOMAIN = b"LINCS_LJP_GATE1_SAFE_CERTIFICATION_PAYLOAD_V2\x00"
_FINAL_DOMAIN = b"LINCS_LJP_GATE1_SAFE_FINAL_PAYLOAD_V2\x00"
_CAPABILITY_SEAL = object()
_SUPPORT_SEAL = object()
_CERTIFICATION_SEAL = object()
_FINAL_SEAL = object()

_CLOSED_MODEL_CODES = frozenset(
    {
        ModelFailureCode.STOP_CALIBRATION_NO_RULE,
        ModelFailureCode.STOP_CONTRACT_BINDING,
        ModelFailureCode.STOP_DEVELOPMENT_M_FRAME_DRIFT,
        ModelFailureCode.STOP_NUMERICAL_CONTRACT,
        ModelFailureCode.STOP_NUMERICAL_ENVIRONMENT,
        ModelFailureCode.STOP_PREOUTCOME_SUPPORT,
        ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE,
        ModelFailureCode.STOP_STRUCTURAL_CONTRACT,
    }
)


class SafePayloadProjectorError(RuntimeError):
    """A closed projector failure carrying no caller or scientific value."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class ClosedFailure:
    """Allowlisted model failure code safe for a stage-independent handoff."""

    code: str

    def __post_init__(self) -> None:
        if self.code not in {value.value for value in _CLOSED_MODEL_CODES}:
            raise SafePayloadProjectorError("STOP_SAFE_PAYLOAD_UNKNOWN_FAILURE")


class _PayloadCapability:
    __slots__ = ("_domain", "_sha256")

    def __init__(
        self,
        domain: bytes,
        sha256: str,
        *,
        _seal: object | None = None,
    ) -> None:
        if _seal is not _CAPABILITY_SEAL:
            raise SafePayloadProjectorError("STOP_SAFE_PAYLOAD_BINDING")
        object.__setattr__(self, "_domain", domain)
        object.__setattr__(self, "_sha256", sha256)

    @property
    def domain(self) -> bytes:
        return self._domain

    @property
    def sha256(self) -> str:
        return self._sha256

    def __setattr__(self, name: str, value: object) -> None:
        del name, value
        raise SafePayloadProjectorError("STOP_SAFE_PAYLOAD_BINDING")


@dataclass(frozen=True, slots=True, repr=False)
class SafeSupportPayload:
    support: Mapping[str, object]
    payload_sha256: str
    _certification_projection: SupportReturnProjection = field(
        repr=False, compare=False
    )
    _final_lock_projection: SupportReturnProjection = field(
        repr=False, compare=False
    )
    _capability: _PayloadCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_support_payload_bound(self)


@dataclass(frozen=True, slots=True, repr=False)
class SafeCertificationPayload:
    certification: Mapping[str, object]
    payload_sha256: str
    _support_payload: SafeSupportPayload = field(repr=False, compare=False)
    _outcome_projection: OutcomeReturnProjection = field(
        repr=False, compare=False
    )
    _pair_sha256: str = field(repr=False, compare=False)
    _capability: _PayloadCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_certification_payload_bound(self)


@dataclass(frozen=True, slots=True, repr=False)
class SafeFinalPayload:
    final: Mapping[str, object]
    payload_sha256: str
    _support_payload: SafeSupportPayload = field(repr=False, compare=False)
    _certification_payload: SafeCertificationPayload = field(
        repr=False, compare=False
    )
    _outcome_projection: OutcomeReturnProjection = field(
        repr=False, compare=False
    )
    _pair_sha256: str = field(repr=False, compare=False)
    _dual_sha256: str = field(repr=False, compare=False)
    _capability: _PayloadCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_final_payload_bound(self)


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _closed(function: Callable[_P, _R]) -> Callable[_P, _R]:
    @wraps(function)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            return function(*args, **kwargs)
        except SafePayloadProjectorError:
            raise
        except ModelContractError as exc:
            failure = sanitize_closed_failure(exc)
            raise SafePayloadProjectorError(failure.code) from None
        except return_contract.ContractError:
            raise SafePayloadProjectorError(
                "STOP_SAFE_PAYLOAD_RETURN_CONTRACT"
            ) from None
        except Exception:
            raise SafePayloadProjectorError("STOP_SAFE_PAYLOAD_BINDING") from None

    return wrapped


def _valid_sha256(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and value != "0" * 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require(condition: bool, code: str = "STOP_SAFE_PAYLOAD_BINDING") -> None:
    if not condition:
        raise SafePayloadProjectorError(code)


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        _require(all(type(key) is str for key in value))
        return MappingProxyType(
            {key: _freeze(value[key]) for key in sorted(value)}
        )
    if type(value) in {list, tuple}:
        return tuple(_freeze(item) for item in value)
    _require(
        value is None
        or type(value) in {bool, int, float, str},
    )
    return value


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain(value[key]) for key in value}
    if type(value) is tuple:
        return [_plain(item) for item in value]
    return value


def _canonical_bytes(value: Mapping[str, object]) -> bytes:
    try:
        return json.dumps(
            _plain(value),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        raise SafePayloadProjectorError("STOP_SAFE_PAYLOAD_BINDING") from None


def _artifact_sha256(domain: bytes, value: Mapping[str, object]) -> str:
    return hashlib.sha256(domain + _canonical_bytes(value)).hexdigest()


def _verify_frozen_dependencies() -> None:
    model_root = Path(__file__).resolve().parent / "gate1model"
    result = validate_model_sign(model_root)
    _require(
        result["module_manifest_sha256"] == MODEL_MODULE_MANIFEST_SHA256
        and result["outcome_access_authorized"] is False,
        "STOP_SAFE_PAYLOAD_DEPENDENCY",
    )
    contract_path = Path(return_contract.__file__).resolve(strict=True)
    observed = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    _require(
        observed == RETURN_CONTRACT_SHA256,
        "STOP_SAFE_PAYLOAD_DEPENDENCY",
    )


@_closed
def sanitize_closed_failure(exc: BaseException) -> ClosedFailure:
    """Return only a frozen allowlisted code; never inspect exception text."""
    _require(
        type(exc) is ModelContractError
        and type(exc.code) is ModelFailureCode
        and exc.code in _CLOSED_MODEL_CODES,
        "STOP_SAFE_PAYLOAD_UNKNOWN_FAILURE",
    )
    return ClosedFailure(exc.code.value)


def _derive_support_block(
    certification: SupportReturnProjection,
    final_lock: SupportReturnProjection,
) -> tuple[dict[str, object], dict[str, str]]:
    _verify_frozen_dependencies()
    certification_sha = validate_support_return_projection(
        certification, expected_partition="CERTIFICATION"
    )
    final_sha = validate_support_return_projection(
        final_lock, expected_partition="FINAL_LOCK"
    )
    rule = certification.provenance["calibration_rule_sha256"]
    model = certification.provenance["model_pair_sha256"]
    _require(
        rule == final_lock.provenance["calibration_rule_sha256"]
        and model == final_lock.provenance["model_pair_sha256"]
    )
    leaves = {
        "CERTIFICATION/PRIMARY": certification.provenance[
            "primary_registry_sha256"
        ],
        "FINAL_LOCK/PRIMARY": final_lock.provenance[
            "primary_registry_sha256"
        ],
    }
    _require(
        all(_valid_sha256(value) for value in (*leaves.values(), rule, model))
        and len({rule, model, *leaves.values()}) == 4
    )
    roots = return_contract.build_primary_registry_commitment_hashes(
        leaves,
        calibration_rule_sha256=rule,
        model_pair_sha256=model,
    )
    support = {
        "CERTIFICATION": _plain(certification.return_row),
        "FINAL_LOCK": _plain(final_lock.return_row),
        "artifact_hashes": {
            **roots,
            "calibration_rule_sha256": rule,
            "model_pair_sha256": model,
        },
    }
    cert_row, final_row, hashes = return_contract._validate_support(support)
    return_contract._validate_support_commitments(
        cert_row,
        final_row,
        hashes,
        development_rule_sha256=rule,
    )
    return_contract._support_pass(cert_row)
    return_contract._support_pass(final_row)
    commitments = {
        **leaves,
        **roots,
        "calibration_rule_sha256": rule,
        "model_pair_sha256": model,
        "certification_support_projection_sha256": certification_sha,
        "final_lock_support_projection_sha256": final_sha,
    }
    return support, commitments


def _support_container(
    support: Mapping[str, object], commitments: Mapping[str, str]
) -> dict[str, object]:
    return {
        "commitments": dict(commitments),
        "protocol_id": PROJECTOR_PROTOCOL_ID,
        "safe_block": _plain(support),
        "type": "SUPPORT",
    }


def _validate_support_payload_bound(payload: SafeSupportPayload) -> None:
    _require(
        payload._seal is _SUPPORT_SEAL
        and type(payload.support) is MappingProxyType
        and type(payload._capability) is _PayloadCapability
    )
    support, commitments = _derive_support_block(
        payload._certification_projection,
        payload._final_lock_projection,
    )
    expected = _artifact_sha256(
        _SUPPORT_DOMAIN, _support_container(support, commitments)
    )
    _require(
        _plain(payload.support) == support
        and payload.payload_sha256 == expected
        and payload._capability.domain == _SUPPORT_DOMAIN
        and payload._capability.sha256 == expected
    )


@_closed
def project_support_payload(
    certification: SupportReturnProjection,
    final_lock: SupportReturnProjection,
) -> SafeSupportPayload:
    support, commitments = _derive_support_block(certification, final_lock)
    frozen = _freeze(support)
    _require(type(frozen) is MappingProxyType)
    digest = _artifact_sha256(
        _SUPPORT_DOMAIN, _support_container(support, commitments)
    )
    return SafeSupportPayload(
        frozen,
        digest,
        certification,
        final_lock,
        _PayloadCapability(_SUPPORT_DOMAIN, digest, _seal=_CAPABILITY_SEAL),
        _SUPPORT_SEAL,
    )


@_closed
def validate_safe_support_payload(payload: SafeSupportPayload) -> str:
    _require(type(payload) is SafeSupportPayload)
    _validate_support_payload_bound(payload)
    return payload.payload_sha256


def _derive_certification_block(
    support_payload: SafeSupportPayload,
    outcome: OutcomeReturnProjection,
) -> tuple[dict[str, object], dict[str, str]]:
    support_sha = validate_safe_support_payload(support_payload)
    outcome_sha = validate_outcome_return_projection(
        outcome, expected_partition="CERTIFICATION"
    )
    pair_sha = validate_support_outcome_projection_pair(
        support_payload._certification_projection,
        outcome,
        expected_partition="CERTIFICATION",
    )
    row = _plain(outcome.return_row)
    _require(type(row) is dict)
    checked = return_contract._outcome_row(row)
    return_contract._outcome_complete(
        checked,
        _plain(support_payload.support["CERTIFICATION"]),
        "CERTIFICATION",
    )
    commitments = {
        "certification_outcome_projection_sha256": outcome_sha,
        "certification_support_outcome_pair_sha256": pair_sha,
        "support_payload_sha256": support_sha,
    }
    return row, commitments


def _certification_container(
    row: Mapping[str, object], commitments: Mapping[str, str]
) -> dict[str, object]:
    return {
        "commitments": dict(commitments),
        "protocol_id": PROJECTOR_PROTOCOL_ID,
        "safe_block": _plain(row),
        "type": "CERTIFICATION",
    }


def _validate_certification_payload_bound(
    payload: SafeCertificationPayload,
) -> None:
    _require(
        payload._seal is _CERTIFICATION_SEAL
        and type(payload.certification) is MappingProxyType
        and type(payload._capability) is _PayloadCapability
    )
    row, commitments = _derive_certification_block(
        payload._support_payload,
        payload._outcome_projection,
    )
    expected = _artifact_sha256(
        _CERTIFICATION_DOMAIN,
        _certification_container(row, commitments),
    )
    _require(
        payload._pair_sha256
        == commitments["certification_support_outcome_pair_sha256"]
        and _plain(payload.certification) == row
        and payload.payload_sha256 == expected
        and payload._capability.domain == _CERTIFICATION_DOMAIN
        and payload._capability.sha256 == expected
    )


@_closed
def project_certification_payload(
    support_payload: SafeSupportPayload,
    outcome: OutcomeReturnProjection,
) -> SafeCertificationPayload:
    row, commitments = _derive_certification_block(support_payload, outcome)
    frozen = _freeze(row)
    _require(type(frozen) is MappingProxyType)
    digest = _artifact_sha256(
        _CERTIFICATION_DOMAIN,
        _certification_container(row, commitments),
    )
    pair_sha = commitments["certification_support_outcome_pair_sha256"]
    return SafeCertificationPayload(
        frozen,
        digest,
        support_payload,
        outcome,
        pair_sha,
        _PayloadCapability(
            _CERTIFICATION_DOMAIN, digest, _seal=_CAPABILITY_SEAL
        ),
        _CERTIFICATION_SEAL,
    )


@_closed
def validate_safe_certification_payload(
    payload: SafeCertificationPayload,
) -> str:
    _require(type(payload) is SafeCertificationPayload)
    _validate_certification_payload_bound(payload)
    return payload.payload_sha256


def _derive_final_block(
    support_payload: SafeSupportPayload,
    certification_payload: SafeCertificationPayload,
    outcome: OutcomeReturnProjection,
) -> tuple[dict[str, object], dict[str, str]]:
    support_sha = validate_safe_support_payload(support_payload)
    certification_sha = validate_safe_certification_payload(
        certification_payload
    )
    _require(certification_payload._support_payload is support_payload)
    outcome_sha = validate_outcome_return_projection(
        outcome, expected_partition="FINAL_LOCK"
    )
    pair_sha = validate_support_outcome_projection_pair(
        support_payload._final_lock_projection,
        outcome,
        expected_partition="FINAL_LOCK",
    )
    dual_sha = validate_dual_partition_outcome_projections(
        certification_payload._outcome_projection,
        outcome,
    )
    row = _plain(outcome.return_row)
    _require(type(row) is dict)
    checked = return_contract._outcome_row(row)
    return_contract._outcome_complete(
        checked,
        _plain(support_payload.support["FINAL_LOCK"]),
        "FINAL_LOCK",
    )
    commitments = {
        "certification_payload_sha256": certification_sha,
        "dual_outcome_projection_sha256": dual_sha,
        "final_lock_outcome_projection_sha256": outcome_sha,
        "final_lock_support_outcome_pair_sha256": pair_sha,
        "support_payload_sha256": support_sha,
    }
    return row, commitments


def _final_container(
    row: Mapping[str, object], commitments: Mapping[str, str]
) -> dict[str, object]:
    return {
        "commitments": dict(commitments),
        "protocol_id": PROJECTOR_PROTOCOL_ID,
        "safe_block": _plain(row),
        "type": "FINAL_LOCK",
    }


def _validate_final_payload_bound(payload: SafeFinalPayload) -> None:
    _require(
        payload._seal is _FINAL_SEAL
        and type(payload.final) is MappingProxyType
        and type(payload._capability) is _PayloadCapability
    )
    row, commitments = _derive_final_block(
        payload._support_payload,
        payload._certification_payload,
        payload._outcome_projection,
    )
    expected = _artifact_sha256(
        _FINAL_DOMAIN,
        _final_container(row, commitments),
    )
    _require(
        payload._pair_sha256
        == commitments["final_lock_support_outcome_pair_sha256"]
        and payload._dual_sha256
        == commitments["dual_outcome_projection_sha256"]
        and _plain(payload.final) == row
        and payload.payload_sha256 == expected
        and payload._capability.domain == _FINAL_DOMAIN
        and payload._capability.sha256 == expected
    )


@_closed
def project_final_payload(
    support_payload: SafeSupportPayload,
    certification_payload: SafeCertificationPayload,
    outcome: OutcomeReturnProjection,
) -> SafeFinalPayload:
    row, commitments = _derive_final_block(
        support_payload,
        certification_payload,
        outcome,
    )
    frozen = _freeze(row)
    _require(type(frozen) is MappingProxyType)
    digest = _artifact_sha256(
        _FINAL_DOMAIN,
        _final_container(row, commitments),
    )
    return SafeFinalPayload(
        frozen,
        digest,
        support_payload,
        certification_payload,
        outcome,
        commitments["final_lock_support_outcome_pair_sha256"],
        commitments["dual_outcome_projection_sha256"],
        _PayloadCapability(_FINAL_DOMAIN, digest, _seal=_CAPABILITY_SEAL),
        _FINAL_SEAL,
    )


@_closed
def validate_safe_final_payload(payload: SafeFinalPayload) -> str:
    _require(type(payload) is SafeFinalPayload)
    _validate_final_payload_bound(payload)
    return payload.payload_sha256
