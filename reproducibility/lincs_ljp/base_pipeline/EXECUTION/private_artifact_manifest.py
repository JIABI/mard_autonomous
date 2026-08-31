"""Canonical private diagnostic manifest for projected Gate 1 artifacts.

The manifest is deliberately not a RETURN field.  It contains digests only and
binds the frozen model/RETURN dependencies, development artifacts, the two
primary-only registry roots and sealed SUPPORT/outcome projection chain.

This object is not an authorization, reload, receipt, or RETURN authority.
Stage access remains controlled only by the durable state ledger, active lease,
and exact sealed payload consumers.  The outer package manifest, not this
self-description, pins these source files.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import wraps
from types import MappingProxyType
from typing import ParamSpec, TypeVar

from EXECUTION.safe_payload_projector import (
    MODEL_MODULE_MANIFEST_SHA256,
    RETURN_CONTRACT_SHA256,
    SafeCertificationPayload,
    SafeFinalPayload,
    SafeSupportPayload,
    validate_safe_certification_payload,
    validate_safe_final_payload,
    validate_safe_support_payload,
)


PRIVATE_MANIFEST_PROTOCOL_ID = (
    "LINCS_LJP_GATE1_PRIVATE_ARTIFACT_MANIFEST_V2_20260820"
)
_MANIFEST_DOMAIN = b"LINCS_LJP_GATE1_PRIVATE_ARTIFACT_MANIFEST_V2\x00"
_CAPABILITY_SEAL = object()
_MANIFEST_SEAL = object()


class PrivateArtifactManifestError(RuntimeError):
    """Closed private-manifest failure with no caller-authored detail."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class _ManifestCapability:
    __slots__ = ("_sha256",)

    def __init__(self, sha256: str, *, _seal: object | None = None) -> None:
        if _seal is not _CAPABILITY_SEAL:
            raise PrivateArtifactManifestError(
                "STOP_PRIVATE_ARTIFACT_BINDING"
            )
        object.__setattr__(self, "_sha256", sha256)

    @property
    def sha256(self) -> str:
        return self._sha256

    def __setattr__(self, name: str, value: object) -> None:
        del name, value
        raise PrivateArtifactManifestError("STOP_PRIVATE_ARTIFACT_BINDING")


@dataclass(frozen=True, slots=True, repr=False)
class PrivateArtifactManifest:
    manifest: Mapping[str, object]
    canonical_bytes: bytes
    manifest_sha256: str
    _development_artifact_manifest_sha256: str = field(
        repr=False, compare=False
    )
    _baseline_registry_manifest_sha256: str = field(
        repr=False, compare=False
    )
    _support_payload: SafeSupportPayload = field(repr=False, compare=False)
    _certification_payload: SafeCertificationPayload | None = field(
        repr=False, compare=False
    )
    _final_payload: SafeFinalPayload | None = field(repr=False, compare=False)
    _capability: _ManifestCapability = field(repr=False, compare=False)
    _seal: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_manifest_bound(self)


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _closed(function: Callable[_P, _R]) -> Callable[_P, _R]:
    @wraps(function)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            return function(*args, **kwargs)
        except PrivateArtifactManifestError:
            raise
        except Exception:
            raise PrivateArtifactManifestError(
                "STOP_PRIVATE_ARTIFACT_BINDING"
            ) from None

    return wrapped


def _require(condition: bool) -> None:
    if not condition:
        raise PrivateArtifactManifestError("STOP_PRIVATE_ARTIFACT_BINDING")


def _valid_sha256(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and value != "0" * 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        _require(all(type(key) is str for key in value))
        return MappingProxyType(
            {key: _freeze(value[key]) for key in sorted(value)}
        )
    if type(value) in {list, tuple}:
        return tuple(_freeze(item) for item in value)
    _require(
        value is None or type(value) in {bool, int, float, str}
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
        raise PrivateArtifactManifestError(
            "STOP_PRIVATE_ARTIFACT_BINDING"
        ) from None


def _manifest_sha256(canonical_bytes: bytes) -> str:
    return hashlib.sha256(_MANIFEST_DOMAIN + canonical_bytes).hexdigest()


def _derive_manifest(
    development_artifact_manifest_sha256: str,
    baseline_registry_manifest_sha256: str,
    support_payload: SafeSupportPayload,
    certification_payload: SafeCertificationPayload | None,
    final_payload: SafeFinalPayload | None,
) -> dict[str, object]:
    _require(
        _valid_sha256(development_artifact_manifest_sha256)
        and _valid_sha256(baseline_registry_manifest_sha256)
        and type(support_payload) is SafeSupportPayload
        and (
            certification_payload is None
            or type(certification_payload) is SafeCertificationPayload
        )
        and (final_payload is None or type(final_payload) is SafeFinalPayload)
        and (final_payload is None or certification_payload is not None)
    )
    support_sha = validate_safe_support_payload(support_payload)
    certification_sha: str | None = None
    final_sha: str | None = None
    if certification_payload is not None:
        certification_sha = validate_safe_certification_payload(
            certification_payload
        )
        _require(certification_payload._support_payload is support_payload)
    if final_payload is not None:
        final_sha = validate_safe_final_payload(final_payload)
        _require(
            final_payload._support_payload is support_payload
            and final_payload._certification_payload is certification_payload
        )

    cert_support = support_payload._certification_projection
    final_support = support_payload._final_lock_projection
    rule = cert_support.provenance["calibration_rule_sha256"]
    model = cert_support.provenance["model_pair_sha256"]
    leaves = {
        "CERTIFICATION/PRIMARY": cert_support.provenance[
            "primary_registry_sha256"
        ],
        "FINAL_LOCK/PRIMARY": final_support.provenance[
            "primary_registry_sha256"
        ],
    }
    artifact_hashes = support_payload.support["artifact_hashes"]
    _require(isinstance(artifact_hashes, Mapping))
    roots = {
        "primary_action_registry_manifest_sha256": artifact_hashes[
            "primary_action_registry_manifest_sha256"
        ],
        "all_methods_action_registry_manifest_sha256": artifact_hashes[
            "all_methods_action_registry_manifest_sha256"
        ],
    }
    base_commitments = {
        MODEL_MODULE_MANIFEST_SHA256,
        RETURN_CONTRACT_SHA256,
        development_artifact_manifest_sha256,
        baseline_registry_manifest_sha256,
        rule,
        model,
        support_sha,
        *leaves.values(),
        *roots.values(),
    }
    _require(
        all(_valid_sha256(value) for value in base_commitments)
        and len(base_commitments) == 11
    )

    projection_commitments: dict[str, object] = {
        "support": {
            "certification_projection_sha256": cert_support.projection_sha256,
            "final_lock_projection_sha256": final_support.projection_sha256,
            "safe_payload_sha256": support_sha,
        },
        "certification": None,
        "final": None,
    }
    coverage = "SUPPORT"
    if certification_payload is not None:
        projection_commitments["certification"] = {
            "outcome_projection_sha256": (
                certification_payload._outcome_projection.projection_sha256
            ),
            "safe_payload_sha256": certification_sha,
            "support_outcome_pair_sha256": certification_payload._pair_sha256,
        }
        coverage = "CERTIFICATION"
    if final_payload is not None:
        projection_commitments["final"] = {
            "dual_outcome_projection_sha256": final_payload._dual_sha256,
            "outcome_projection_sha256": (
                final_payload._outcome_projection.projection_sha256
            ),
            "safe_payload_sha256": final_sha,
            "support_outcome_pair_sha256": final_payload._pair_sha256,
        }
        coverage = "FINAL_LOCK"

    return {
        "coverage": coverage,
        "development_commitments": {
            "baseline_registry_manifest_sha256": (
                baseline_registry_manifest_sha256
            ),
            "development_artifact_manifest_sha256": (
                development_artifact_manifest_sha256
            ),
        },
        "frozen_dependencies": {
            "model_module_manifest_sha256": MODEL_MODULE_MANIFEST_SHA256,
            "safe_return_contract_sha256": RETURN_CONTRACT_SHA256,
        },
        "model_commitments": {
            "calibration_rule_sha256": rule,
            "model_pair_sha256": model,
        },
        "projection_commitments": projection_commitments,
        "protocol_id": PRIVATE_MANIFEST_PROTOCOL_ID,
        "registry_commitments": {
            "leaves": leaves,
            "roots": roots,
        },
    }


def _validate_manifest_bound(artifact: PrivateArtifactManifest) -> None:
    _require(
        artifact._seal is _MANIFEST_SEAL
        and type(artifact.manifest) is MappingProxyType
        and type(artifact.canonical_bytes) is bytes
        and type(artifact._capability) is _ManifestCapability
    )
    expected = _derive_manifest(
        artifact._development_artifact_manifest_sha256,
        artifact._baseline_registry_manifest_sha256,
        artifact._support_payload,
        artifact._certification_payload,
        artifact._final_payload,
    )
    canonical = _canonical_bytes(expected)
    digest = _manifest_sha256(canonical)
    _require(
        _plain(artifact.manifest) == expected
        and artifact.canonical_bytes == canonical
        and artifact.manifest_sha256 == digest
        and artifact._capability.sha256 == digest
    )


@_closed
def build_private_artifact_manifest(
    *,
    development_artifact_manifest_sha256: str,
    baseline_registry_manifest_sha256: str,
    support_payload: SafeSupportPayload,
    certification_payload: SafeCertificationPayload | None = None,
    final_payload: SafeFinalPayload | None = None,
) -> PrivateArtifactManifest:
    manifest = _derive_manifest(
        development_artifact_manifest_sha256,
        baseline_registry_manifest_sha256,
        support_payload,
        certification_payload,
        final_payload,
    )
    frozen = _freeze(manifest)
    _require(type(frozen) is MappingProxyType)
    canonical = _canonical_bytes(manifest)
    digest = _manifest_sha256(canonical)
    return PrivateArtifactManifest(
        frozen,
        canonical,
        digest,
        development_artifact_manifest_sha256,
        baseline_registry_manifest_sha256,
        support_payload,
        certification_payload,
        final_payload,
        _ManifestCapability(digest, _seal=_CAPABILITY_SEAL),
        _MANIFEST_SEAL,
    )


@_closed
def validate_private_artifact_manifest(
    artifact: PrivateArtifactManifest,
) -> str:
    _require(type(artifact) is PrivateArtifactManifest)
    _validate_manifest_bound(artifact)
    return artifact.manifest_sha256
