"""Closed issuance specification for the LINCS--LJP Gate 1 custodian package.

This module is copied into ``EXECUTION/package_spec.py``.  It deliberately
contains the complete destination allowlist: package construction is a
projection from named source files, never a recursive copy of a working tree.
"""

from __future__ import annotations

import hashlib
import json
import re
from types import MappingProxyType
from typing import Mapping


PACKAGE_ROOT_DIRNAME = "LINCS_LJP_GATE1_YUFEI_V1_5_20260821"
PACKAGE_ARCHIVE_NAME = f"{PACKAGE_ROOT_DIRNAME}.zip"
PACKAGE_SIDECAR_NAME = f"{PACKAGE_ARCHIVE_NAME}.sha256"
PACKAGE_ISSUANCE_RELATIVE = "PACKAGE_ISSUANCE.json"
REVISION_CHAIN_RELATIVE = "REVISION_CHAIN.json"
PACKAGE_MANIFEST_RELATIVE = "EXECUTION/PACKAGE_SHA256SUMS"

ISSUANCE_PROTOCOL_ID = "LINCS_LJP_GATE1_OUTER_PACKAGE_ISSUANCE_V1_5_20260821"
ISSUANCE_SCHEMA_VERSION = "1.5"
ISSUANCE_DATE = "2026-08-21"
MANIFEST_PROTOCOL_ID = "LINCS_LJP_GATE1_PACKAGE_MANIFEST_V1_5_20260821"
MANIFEST_ALGORITHM = "SHA256_CANONICAL_JSON_SORTED_FILES_V1"
REVISION_CHAIN_PROTOCOL_ID = "LINCS_LJP_GATE1_REVISION_CHAIN_V1_5_20260821"
REVISION_CHAIN_SCHEMA_VERSION = "1.0"
RUNNER_PROTOCOL_ID = "LINCS_LJP_GATE1_SEALED_RUNNER_V5_20260821"
PREFLIGHT_PROTOCOL_ID = "LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821"
RUNTIME_LOCK_PROTOCOL_ID = "LINCS_LJP_GATE1_NUMERICAL_RUNTIME_LOCK_V1_20260821"
NUMERICAL_REQUIREMENTS_PROTOCOL_ID = (
    "LINCS_LJP_GATE1_NUMERICAL_REQUIREMENTS_V1_20260821"
)
AUTHORIZED_PYTHON_FLAGS = "-I -S -B -X pycache_prefix=/dev/null"
MAX_ADVANCE_INVOCATIONS = 2

V1_2_ARCHIVE_SHA256 = (
    "5c6aa89959203258afbc91bff5a5c12b72e31fd6bb0fc384bb6dbdc0866edefa"
)
V1_3_ARCHIVE_SHA256 = (
    "cdd03df494d53f9d435e0287db7b57119436a1dbd789bb2d739169f74e82f744"
)
V1_4_ARCHIVE_SHA256 = (
    "d5e6d994e14746c88f586f9d5246e896b63f8c2c4b49dd92c4a848fe017ae332"
)
PRIOR_ARCHIVE_SHA256 = V1_4_ARCHIVE_SHA256
V1_ARCHIVE_SHA256 = "27d56355332c888b45a3238472f013b3a00ebba3814e391dc1514db724e89fa5"
V1_1_ARCHIVE_SHA256 = "2d71b9b6496193f4710625905b8e3d33c8ef4b92dbb7212d0fb9ded563f28970"
V1_2_SAFE_RETURN_SHA256 = (
    "261fc45dc882e0146a3ad99f8cf0920e7d380c560fecc45cd01dc7d77e204d18"
)
V1_3_SAFE_RETURN_SHA256 = (
    "2ced2539954b27cf95429dd49f168294a33bafad4f8f853b34bcd0b34c74f579"
)
V1_4_SAFE_RETURN_SHA256 = (
    "92157334e5feb499212b672b8a37adc112e5e4598af7029c3404d06c4dc5ba04"
)
TECHNICAL_REVISION_PUBLIC_ROUTE = "STOP_NUMERICAL_CONTRACT"
TECHNICAL_REVISION_IMMEDIATE_CAUSE_STATUS = (
    "NOT_DISTINGUISHABLE_DUE_TO_V1_4_CLASSIFIER_DEFECT"
)
TECHNICAL_REVISION_SCOPE = (
    "SIGNED_NO_DATA_NUMERICAL_PREFLIGHT_RUNTIME_LOCK_AND_"
    "FAILURE_CLASSIFIER_CORRECTION_ONLY"
)
SOURCE_ACQUISITION_HELPER_SHA256 = (
    "1ad72272bb50f19780f66f34617118af7f7317edc1053aede76485be4540903f"
)
SOURCE_ACQUISITION_WRAPPER_SHA256 = (
    "dbaefff3d3973244147a59388f52c618a4ef370416ad3e37ac6ff9a1f7ba490d"
)
SOURCE_ACQUISITION_SPEC_SHA256 = (
    "cda123be8b2c311022c53b284d622cccb28a00ea9e82e4c20a80a8d612766eff"
)
SOURCE_RESTORATION_SPEC_SHA256 = (
    "e2b8af11cb545e04c4c2aa52a794a4371b40857d91c4d3abfe10e9daa77467df"
)
SOURCE_RESTORATION_HELPER_SHA256 = (
    "831f10d1933076421fac865ea6c205ec8cddea786b40f2ae9f94016ada8c1c58"
)
SOURCE_RESTORATION_WRAPPER_SHA256 = (
    "eb993ccfd3282d7a48ef6f971c645de14e270b75be153286e4cfca257c0e83ab"
)
SOURCE_RESTORATION_INIT_SHA256 = (
    "e8bf868e2091dc19a0dfc5b8aebadf0c1189ec45ded93ac43ad7c0d1f25799fa"
)

MODEL_MODULE_MANIFEST_SHA256 = (
    "74635290827d47660eb3ef0b4900b1f178a14d207ef3125c6d4c2af78d22844c"
)
MODEL_SIGN_SHA256 = (
    "c2bec4e798a5081aafaddee96fd0455d85bcbbd1179b63b5f9e053f629f1da76"
)
NUMERICAL_REQUIREMENTS_SHA256 = (
    "c978ecf7dadfa524999c91b46643f2c56a2aa5a8c487d6d8de333bbc6d65b871"
)
NUMERICAL_BOOTSTRAP_SHA256 = (
    "b69a6de7a025ef43260bfebe4773d8a18cfe56726af73694379e7923291b344a"
)
NUMERICAL_PREFLIGHT_SHA256 = (
    "e367db174d5eebc873d159e11f59f4990f1d96fb744a8c94a7e8354bb5a0f8e9"
)
NUMERICAL_RUNTIME_LOCK_SHA256 = (
    "87d88c1dcce167de33780d0d1103da3e059aee2d86c1a4e4f5bb37a88923cfc0"
)
RUNNER_PYTHON_SHA256 = (
    "a17bc872b157ec5e399151adeab89f42a5965419d3e7f2cda4fc50fc413af625"
)
RUNNER_WRAPPER_SHA256 = (
    "05594c3bc319ae9d14f74ea1c57e200307a0aaa44a379cfd094bc080f14405bd"
)
EXECUTION_CLARIFICATION_V2_SHA256 = (
    "fa24f4a65b732c0c7d0ffb51ee08572b517154c925644a1df15aa22b7aaf80ca"
)
GOVERNANCE_EXECUTION_CLARIFICATION_SHA256 = (
    "926cf96afbe5e97f21eb9308d004387dd68e48ec2454eec06d3c84b02322232b"
)
SAFE_RETURN_CONTRACT_SHA256 = (
    "73a9cd5909807d978dc3fd2a1f2957ff80dd24fc09c84543a0548e04eebac1f0"
)
DATA_CONTRACT_SHA256 = (
    "c345a8f2866b2121be3187df05d160838b80b111039d90cfb6482a6dc63d1c0f"
)
MODEL_CONTRACT_SHA256 = (
    "09087a7cd9fc5084f0b8bd71a90781d923ed288138de61053d7c0091a08897c2"
)
NUMERICAL_CONTRACT_SHA256 = (
    "5a9bfac342224a91808724970d0829de9420e2305a65c9490d42c87597ecdc91"
)
REFERENCE_IMPLEMENTATION_SHA256 = (
    "0d6e86a1c161ce779d85588f4f3186f22e4d3f24fe288ac4dbe825d69ae72c23"
)
DESIGN_HUMAN_ADDENDUM_SHA256 = (
    "92aac010091462403da5b3aa44628a6f6fc88ba19e7c5b25b2f7a9b077349731"
)
COMPLETE_CASE_EXCLUSION_CONTRACT_SHA256 = (
    "c6787cd5dbfc1ecfa1aab0cd361c4685ec1e9d6fc112b576a856ccfe6783c359"
)
STATISTICS_NUMERIC_FREEZE_SHA256 = (
    "a97afc43c405aa3fffe8a9e9062688e92d28a2281ae4c31d46056778a4930b9f"
)
XZ_REPRESENTATION_FREEZE_SHA256 = (
    "e636694185efece86e34c23bef539c242526514c02b9358107c0727b4ee3140d"
)
DESIGN_VALIDATOR_SHA256 = (
    "2767f18be7af35f39252ed4e45909bdc8fba5ed4a4282ebd436b5468f9257651"
)
DESIGN_ISSUANCE_STATUS_SHA256 = (
    "7aed38d10dbc17fdd6fb33e6b96babe25c21c06b08ac22de3a7dc57199fdc94a"
)
SCIENCE_FREEZE_SHA256 = (
    "d0453d9df2675dad4aa0424887f21d1b1f616552b34e0ee371a1e44b9df1567d"
)
INTEGRATION_AUDIT_CHECKLIST_SHA256 = (
    "cdb40d839cd8f5dc6be85b4e6d781aa0229b64d8b18622a4f65a112b000282a9"
)
RUNNER_INTEGRATION_PLAN_SHA256 = (
    "bf4e2a26027d9d999cd4aee17895dfd6415b9fb58184ced6e0a1f865150e5f26"
)
RETURN_CHECKLIST_SHA256 = (
    "ca0e922a4ffa38ffc1d3c21068a566cad0364ca0e7a584fa754e7b585e03e66e"
)

# (source authority, source-relative path, issued destination-relative path)
# ``runner`` and ``design`` are supplied by the external packager;
# ``packaging`` is the directory containing this file.
SOURCE_PROJECTION = (
    # Custodian-facing files.  Draft directory names never enter the package.
    (
        "runner",
        "PACKAGE_DOCS_DRAFT/README_YUFEI_START_HERE.md",
        "README_YUFEI_START_HERE.md",
    ),
    ("runner", "PACKAGE_DOCS_DRAFT/SOURCE_DOWNLOADS.md", "SOURCE_DOWNLOADS.md"),
    (
        "runner",
        "PACKAGE_DOCS_DRAFT/CUSTODY_DECLARATION_TEMPLATE.md",
        "CUSTODY_DECLARATION_TEMPLATE.md",
    ),
    ("runner", "PACKAGE_DOCS_DRAFT/ACCESS_LOG_TEMPLATE.csv", "ACCESS_LOG_TEMPLATE.csv"),
    ("runner", "PACKAGE_DOCS_DRAFT/RETURN_CHECKLIST.md", "RETURN_CHECKLIST.md"),
    (
        "runner",
        "PACKAGE_DOCS_DRAFT/PACKAGE_AUTHORIZATION_BOUNDARY.md",
        "PACKAGE_AUTHORIZATION_BOUNDARY.md",
    ),
    (
        "runner",
        "INTEGRATION_AUDIT_CHECKLIST.md",
        "INTEGRATION_AUDIT_CHECKLIST.md",
    ),
    (
        "runner",
        "RUNNER_INTEGRATION_PLAN.md",
        "RUNNER_INTEGRATION_PLAN.md",
    ),
    # Signed source acquisition surface.  Transfer state remains external to
    # the issued package root; only this helper and its closed specification
    # are part of the exact static projection.
    (
        "runner",
        "SOURCE_ACQUISITION/acquire_sources.py",
        "SOURCE_ACQUISITION/acquire_sources.py",
    ),
    (
        "runner",
        "SOURCE_ACQUISITION/acquire_sources.sh",
        "SOURCE_ACQUISITION/acquire_sources.sh",
    ),
    (
        "runner",
        "SOURCE_ACQUISITION/SOURCE_SPEC.json",
        "SOURCE_ACQUISITION/SOURCE_SPEC.json",
    ),
    # V1.5-signed, read-only restoration surface for the completed external
    # V1.2 source cache used by the V1.3 attempt. It never reads any prior
    # custody tree.
    (
        "runner",
        "SOURCE_RESTORATION/__init__.py",
        "SOURCE_RESTORATION/__init__.py",
    ),
    (
        "runner",
        "SOURCE_RESTORATION/restore_v12_cache.py",
        "SOURCE_RESTORATION/restore_v12_cache.py",
    ),
    (
        "runner",
        "SOURCE_RESTORATION/restore_v12_cache.sh",
        "SOURCE_RESTORATION/restore_v12_cache.sh",
    ),
    (
        "runner",
        "SOURCE_RESTORATION/RESTORATION_SPEC.json",
        "SOURCE_RESTORATION/RESTORATION_SPEC.json",
    ),
    # Issued execution surface.
    (
        "runner",
        "EXECUTION/NUMERICAL_REQUIREMENTS_V1.txt",
        "EXECUTION/NUMERICAL_REQUIREMENTS_V1.txt",
    ),
    (
        "runner",
        "EXECUTION/numerical_bootstrap.py",
        "EXECUTION/numerical_bootstrap.py",
    ),
    (
        "runner",
        "EXECUTION/numerical_preflight.py",
        "EXECUTION/numerical_preflight.py",
    ),
    ("runner", "EXECUTION/run_gate1.py", "EXECUTION/run_gate1.py"),
    ("runner", "EXECUTION/run_gate1.sh", "EXECUTION/run_gate1.sh"),
    ("runner", "EXECUTION/state_machine.py", "EXECUTION/state_machine.py"),
    ("runner", "EXECUTION/production_backend.py", "EXECUTION/production_backend.py"),
    (
        "runner",
        "EXECUTION/frame_state_authority.py",
        "EXECUTION/frame_state_authority.py",
    ),
    (
        "runner",
        "EXECUTION/safe_payload_projector.py",
        "EXECUTION/safe_payload_projector.py",
    ),
    (
        "runner",
        "EXECUTION/private_artifact_manifest.py",
        "EXECUTION/private_artifact_manifest.py",
    ),
    ("runner", "EXECUTION/gate1lib/__init__.py", "EXECUTION/gate1lib/__init__.py"),
    (
        "runner",
        "EXECUTION/gate1lib/source_verifier.py",
        "EXECUTION/gate1lib/source_verifier.py",
    ),
    (
        "runner",
        "EXECUTION/gate1lib/gctx_reader.py",
        "EXECUTION/gate1lib/gctx_reader.py",
    ),
    (
        "runner",
        "EXECUTION/gate1lib/frame_builder.py",
        "EXECUTION/gate1lib/frame_builder.py",
    ),
    # Complete module-local model manifest, including its synthetic tests.  The
    # outer issuance does not rewrite the deliberately fail-closed SIGN.json.
    (
        "runner",
        "EXECUTION/gate1model/AUTHORITY_INTEGRATION.md",
        "EXECUTION/gate1model/AUTHORITY_INTEGRATION.md",
    ),
    (
        "runner",
        "EXECUTION/gate1model/EXECUTION_CLARIFICATION_ADDENDUM.md",
        "EXECUTION/gate1model/EXECUTION_CLARIFICATION_ADDENDUM.md",
    ),
    ("runner", "EXECUTION/gate1model/README.md", "EXECUTION/gate1model/README.md"),
    ("runner", "EXECUTION/gate1model/SIGN.json", "EXECUTION/gate1model/SIGN.json"),
    ("runner", "EXECUTION/gate1model/__init__.py", "EXECUTION/gate1model/__init__.py"),
    (
        "runner",
        "EXECUTION/gate1model/authority.py",
        "EXECUTION/gate1model/authority.py",
    ),
    ("runner", "EXECUTION/gate1model/binding.py", "EXECUTION/gate1model/binding.py"),
    (
        "runner",
        "EXECUTION/gate1model/calibration.py",
        "EXECUTION/gate1model/calibration.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/comparators.py",
        "EXECUTION/gate1model/comparators.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/constants.py",
        "EXECUTION/gate1model/constants.py",
    ),
    ("runner", "EXECUTION/gate1model/errors.py", "EXECUTION/gate1model/errors.py"),
    ("runner", "EXECUTION/gate1model/features.py", "EXECUTION/gate1model/features.py"),
    ("runner", "EXECUTION/gate1model/modeling.py", "EXECUTION/gate1model/modeling.py"),
    ("runner", "EXECUTION/gate1model/policy.py", "EXECUTION/gate1model/policy.py"),
    (
        "runner",
        "EXECUTION/gate1model/private_types.py",
        "EXECUTION/gate1model/private_types.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/NUMERICAL_RUNTIME_LOCK_V1.json",
        "EXECUTION/gate1model/NUMERICAL_RUNTIME_LOCK_V1.json",
    ),
    (
        "runner",
        "EXECUTION/gate1model/projections.py",
        "EXECUTION/gate1model/projections.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/statistics.py",
        "EXECUTION/gate1model/statistics.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/runtime_environment.py",
        "EXECUTION/gate1model/runtime_environment.py",
    ),
    ("runner", "EXECUTION/gate1model/support.py", "EXECUTION/gate1model/support.py"),
    (
        "runner",
        "EXECUTION/gate1model/validate_sign.py",
        "EXECUTION/gate1model/validate_sign.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/__init__.py",
        "EXECUTION/gate1model/tests/__init__.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/helpers.py",
        "EXECUTION/gate1model/tests/helpers.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/test_adversarial_contract.py",
        "EXECUTION/gate1model/tests/test_adversarial_contract.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/test_binding_features.py",
        "EXECUTION/gate1model/tests/test_binding_features.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/test_comparators.py",
        "EXECUTION/gate1model/tests/test_comparators.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/test_model_calibration.py",
        "EXECUTION/gate1model/tests/test_model_calibration.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/test_numerical_preflight.py",
        "EXECUTION/gate1model/tests/test_numerical_preflight.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/test_policy_statistics.py",
        "EXECUTION/gate1model/tests/test_policy_statistics.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/test_reaudit_contract.py",
        "EXECUTION/gate1model/tests/test_reaudit_contract.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/test_safe_projections.py",
        "EXECUTION/gate1model/tests/test_safe_projections.py",
    ),
    (
        "runner",
        "EXECUTION/gate1model/tests/test_sign_manifest.py",
        "EXECUTION/gate1model/tests/test_sign_manifest.py",
    ),
    # Safe-return runtime and public validator.  Synthetic fixture/test code is
    # not an issued execution entrypoint.
    ("runner", "RETURN_CONTRACT/README.md", "RETURN_CONTRACT/README.md"),
    (
        "runner",
        "RETURN_CONTRACT/safe_return_contract.py",
        "RETURN_CONTRACT/safe_return_contract.py",
    ),
    (
        "runner",
        "RETURN_CONTRACT/validate_return_archive.py",
        "RETURN_CONTRACT/validate_return_archive.py",
    ),
    # Exact active contracts.  Historical STATUS.json and
    # MODEL_CONTRACT/ISSUANCE_STATUS.json are intentionally absent.
    (
        "design",
        "DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json",
        "DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json",
    ),
    (
        "design",
        "DATA_CONTRACT/XZ_REPRESENTATION_FREEZE.md",
        "DATA_CONTRACT/XZ_REPRESENTATION_FREEZE.md",
    ),
    (
        "design",
        "DATA_CONTRACT/COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json",
        "DATA_CONTRACT/COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json",
    ),
    (
        "design",
        "GOVERNANCE/EXECUTION_CLARIFICATION_V2_20260818.md",
        "GOVERNANCE/EXECUTION_CLARIFICATION_V2_20260818.md",
    ),
    (
        "design",
        "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_20260818.md",
        "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_20260818.md",
    ),
    (
        "design",
        "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_V2.json",
        "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_V2.json",
    ),
    (
        "design",
        "MODEL_CONTRACT/GATE1_MODEL_CONTRACT_V1.json",
        "MODEL_CONTRACT/GATE1_MODEL_CONTRACT_V1.json",
    ),
    (
        "design",
        "MODEL_CONTRACT/NUMERICAL_IMPLEMENTATION_CONTRACT.json",
        "MODEL_CONTRACT/NUMERICAL_IMPLEMENTATION_CONTRACT.json",
    ),
    (
        "design",
        "MODEL_CONTRACT/deterministic_ridge.py",
        "MODEL_CONTRACT/deterministic_ridge.py",
    ),
    (
        "design",
        "MODEL_CONTRACT/validate_contract.py",
        "MODEL_CONTRACT/validate_contract.py",
    ),
    (
        "design",
        "MODEL_CONTRACT/ISSUANCE_STATUS.json",
        "MODEL_CONTRACT/ISSUANCE_STATUS.json",
    ),
    ("design", "SCIENCE/GATE1_SCIENCE_FREEZE.md", "SCIENCE/GATE1_SCIENCE_FREEZE.md"),
    (
        "design",
        "STATISTICS/COUNT_ONLY_NUMERIC_FREEZE_V2.json",
        "STATISTICS/COUNT_ONLY_NUMERIC_FREEZE_V2.json",
    ),
    # Package-owned verifier/specification copied from the external packager.
    ("packaging", "verify_package_freeze.py", "EXECUTION/verify_package_freeze.py"),
    ("packaging", "package_spec.py", "EXECUTION/package_spec.py"),
)

PROJECTED_STATIC_FILES = frozenset(row[2] for row in SOURCE_PROJECTION) | frozenset(
    {PACKAGE_ISSUANCE_RELATIVE, REVISION_CHAIN_RELATIVE}
)

MODEL_SIGN_FILE_RELATIVES = frozenset(
    destination.removeprefix("EXECUTION/gate1model/")
    for _, _, destination in SOURCE_PROJECTION
    if destination.startswith("EXECUTION/gate1model/")
    and destination != "EXECUTION/gate1model/SIGN.json"
)

# The no-data numerical preflight deliberately validates only the exact
# package files that can affect that preflight. This set is consumed by the
# package verifier through direct, named-path reads; it must never be used as
# a recursive discovery root. ``PACKAGE_MANIFEST_RELATIVE`` is included even
# though the manifest, by construction, does not list itself.
NUMERICAL_PREFLIGHT_MODEL_SOURCE_RELATIVES = (
    "__init__.py",
    "authority.py",
    "binding.py",
    "calibration.py",
    "comparators.py",
    "constants.py",
    "errors.py",
    "features.py",
    "modeling.py",
    "policy.py",
    "private_types.py",
    "projections.py",
    "runtime_environment.py",
    "statistics.py",
    "support.py",
)
NUMERICAL_PREFLIGHT_MODEL_SIGN_RELATIVES = frozenset(
    {
        *NUMERICAL_PREFLIGHT_MODEL_SOURCE_RELATIVES,
        "NUMERICAL_RUNTIME_LOCK_V1.json",
    }
)
NUMERICAL_PREFLIGHT_STATIC_RELATIVES = frozenset(
    {
        PACKAGE_MANIFEST_RELATIVE,
        PACKAGE_ISSUANCE_RELATIVE,
        "EXECUTION/verify_package_freeze.py",
        "EXECUTION/package_spec.py",
        "EXECUTION/numerical_bootstrap.py",
        "EXECUTION/numerical_preflight.py",
        "EXECUTION/gate1model/SIGN.json",
        "EXECUTION/gate1model/NUMERICAL_RUNTIME_LOCK_V1.json",
        *(
            f"EXECUTION/gate1model/{relative}"
            for relative in NUMERICAL_PREFLIGHT_MODEL_SOURCE_RELATIVES
        ),
        "DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json",
        "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_V2.json",
        "MODEL_CONTRACT/GATE1_MODEL_CONTRACT_V1.json",
        "MODEL_CONTRACT/NUMERICAL_IMPLEMENTATION_CONTRACT.json",
        "MODEL_CONTRACT/deterministic_ridge.py",
    }
)

RUNTIME_COMPONENT_RELATIVES = (
    "SOURCE_ACQUISITION/acquire_sources.py",
    "SOURCE_ACQUISITION/acquire_sources.sh",
    "SOURCE_ACQUISITION/SOURCE_SPEC.json",
    "SOURCE_RESTORATION/__init__.py",
    "SOURCE_RESTORATION/restore_v12_cache.py",
    "SOURCE_RESTORATION/restore_v12_cache.sh",
    "SOURCE_RESTORATION/RESTORATION_SPEC.json",
    "EXECUTION/NUMERICAL_REQUIREMENTS_V1.txt",
    "EXECUTION/numerical_bootstrap.py",
    "EXECUTION/numerical_preflight.py",
    "EXECUTION/run_gate1.py",
    "EXECUTION/run_gate1.sh",
    "EXECUTION/state_machine.py",
    "EXECUTION/production_backend.py",
    "EXECUTION/frame_state_authority.py",
    "EXECUTION/safe_payload_projector.py",
    "EXECUTION/private_artifact_manifest.py",
    "EXECUTION/gate1lib/__init__.py",
    "EXECUTION/gate1lib/source_verifier.py",
    "EXECUTION/gate1lib/gctx_reader.py",
    "EXECUTION/gate1lib/frame_builder.py",
    "EXECUTION/gate1model/NUMERICAL_RUNTIME_LOCK_V1.json",
    "EXECUTION/gate1model/runtime_environment.py",
    "EXECUTION/verify_package_freeze.py",
    "EXECUTION/package_spec.py",
)

PINNED_ARTIFACTS = MappingProxyType(
    {
        "DATA_CONTRACT/OFFICIAL_PAYLOAD_LOCK.json": DATA_CONTRACT_SHA256,
        "DATA_CONTRACT/XZ_REPRESENTATION_FREEZE.md": XZ_REPRESENTATION_FREEZE_SHA256,
        "DATA_CONTRACT/COMPLETE_CASE_EXCLUSION_CONTRACT_V2.json": COMPLETE_CASE_EXCLUSION_CONTRACT_SHA256,
        "GOVERNANCE/EXECUTION_CLARIFICATION_V2_20260818.md": GOVERNANCE_EXECUTION_CLARIFICATION_SHA256,
        "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_20260818.md": DESIGN_HUMAN_ADDENDUM_SHA256,
        "MODEL_CONTRACT/EXECUTION_CLARIFICATION_ADDENDUM_V2.json": EXECUTION_CLARIFICATION_V2_SHA256,
        "MODEL_CONTRACT/GATE1_MODEL_CONTRACT_V1.json": MODEL_CONTRACT_SHA256,
        "MODEL_CONTRACT/NUMERICAL_IMPLEMENTATION_CONTRACT.json": NUMERICAL_CONTRACT_SHA256,
        "MODEL_CONTRACT/deterministic_ridge.py": REFERENCE_IMPLEMENTATION_SHA256,
        "MODEL_CONTRACT/validate_contract.py": DESIGN_VALIDATOR_SHA256,
        "MODEL_CONTRACT/ISSUANCE_STATUS.json": DESIGN_ISSUANCE_STATUS_SHA256,
        "EXECUTION/frame_state_authority.py": "6ba9fa98246d6a7d45cdf1e7fdb8b70c2637b771d9bb8d0b80ed6e1a72b86bd0",
        "EXECUTION/gate1lib/__init__.py": "045ca3144d38189e8dfbb50da3db19f3a03eeb5218be7ae4cf427b73f75c9b60",
        "EXECUTION/gate1lib/frame_builder.py": "5b215e3b3123e41b94078acd7d520c8d94a5e987491e2d4f2f007f0ae1495f7a",
        "EXECUTION/gate1lib/gctx_reader.py": "760732806c1b0dc2a72c31c5bfcaf6fab4e7a2fcbca42b77c10de48ec84823c5",
        "EXECUTION/gate1lib/source_verifier.py": "c06f33642ffc8d5062f58317fcfc0b89b9eb2c0a377a44163f8c67cb4f9c780e",
        "EXECUTION/gate1model/NUMERICAL_RUNTIME_LOCK_V1.json": NUMERICAL_RUNTIME_LOCK_SHA256,
        "EXECUTION/gate1model/SIGN.json": MODEL_SIGN_SHA256,
        "EXECUTION/NUMERICAL_REQUIREMENTS_V1.txt": NUMERICAL_REQUIREMENTS_SHA256,
        "EXECUTION/numerical_bootstrap.py": NUMERICAL_BOOTSTRAP_SHA256,
        "EXECUTION/numerical_preflight.py": NUMERICAL_PREFLIGHT_SHA256,
        "EXECUTION/private_artifact_manifest.py": "0a79a6d92556423c05b5e336b9593c534e9f86481e2d72b69db7b6b54be99a8b",
        "EXECUTION/production_backend.py": "040ea41a7e89ba463ed83f0e4a9f8fb69b23c8846d7287bbbaa136bbea8b3af5",
        "EXECUTION/run_gate1.py": RUNNER_PYTHON_SHA256,
        "EXECUTION/run_gate1.sh": RUNNER_WRAPPER_SHA256,
        "EXECUTION/safe_payload_projector.py": "f7f31cc9d9896f932738f3f438eb75dd8324b44a0ea32f2e86bb2d18f1ecc7db",
        "EXECUTION/state_machine.py": "7e4ed3684664db3fb425011f0969f5a861a4182ba211a5604f7f6357d66f9918",
        "INTEGRATION_AUDIT_CHECKLIST.md": INTEGRATION_AUDIT_CHECKLIST_SHA256,
        "RUNNER_INTEGRATION_PLAN.md": RUNNER_INTEGRATION_PLAN_SHA256,
        "RETURN_CHECKLIST.md": RETURN_CHECKLIST_SHA256,
        "RETURN_CONTRACT/README.md": "1ede196ab29e9304245fc1eecf0e896bf74ed71073ec419bcc2daa3854030dca",
        "RETURN_CONTRACT/safe_return_contract.py": SAFE_RETURN_CONTRACT_SHA256,
        "RETURN_CONTRACT/validate_return_archive.py": "3adb701faccace5e906d2e0d903e45fae67ac40c4ba2cb0ab1361cab54fd8850",
        "SCIENCE/GATE1_SCIENCE_FREEZE.md": SCIENCE_FREEZE_SHA256,
        "STATISTICS/COUNT_ONLY_NUMERIC_FREEZE_V2.json": STATISTICS_NUMERIC_FREEZE_SHA256,
        "SOURCE_ACQUISITION/SOURCE_SPEC.json": SOURCE_ACQUISITION_SPEC_SHA256,
        "SOURCE_ACQUISITION/acquire_sources.py": SOURCE_ACQUISITION_HELPER_SHA256,
        "SOURCE_ACQUISITION/acquire_sources.sh": SOURCE_ACQUISITION_WRAPPER_SHA256,
        "SOURCE_RESTORATION/RESTORATION_SPEC.json": SOURCE_RESTORATION_SPEC_SHA256,
        "SOURCE_RESTORATION/__init__.py": SOURCE_RESTORATION_INIT_SHA256,
        "SOURCE_RESTORATION/restore_v12_cache.py": SOURCE_RESTORATION_HELPER_SHA256,
        "SOURCE_RESTORATION/restore_v12_cache.sh": SOURCE_RESTORATION_WRAPPER_SHA256,
    }
)

_SHA256 = re.compile(r"[0-9a-f]{64}")


class IssuanceSpecError(RuntimeError):
    """Closed issuance-document validation failure."""


def canonical_json_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        raise IssuanceSpecError("ISSUANCE_CANONICALIZATION_FAILED") from None


def static_allowlist_sha256() -> str:
    payload = {
        "files": sorted(
            PROJECTED_STATIC_FILES, key=lambda value: value.encode("utf-8")
        ),
        "inputs_directory": "INPUTS/",
        "manifest_path": PACKAGE_MANIFEST_RELATIVE,
        "package_root_dirname": PACKAGE_ROOT_DIRNAME,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def revision_history() -> list[dict[str, object]]:
    """Return the public, machine-readable prospective-revision chain."""

    return [
        {
            "failure_code": "PRIVATE_STATE_PERMISSION_INVALID",
            "failure_occurred_before_backend_or_source_access": True,
            "failure_phase": "ADVANCE_ENTRY_INITIALIZATION",
            "from_package_version": "V1",
            "prior_archive_sha256": V1_ARCHIVE_SHA256,
            "scope": "ENTRYPOINT_UMASK_NORMALIZATION_ONLY",
            "to_package_version": "V1.1",
        },
        {
            "advance_invocations_in_failed_attempt": 0,
            "backend_or_scientific_execution": False,
            "failure_code": "STOP_OFFICIAL_SOURCE_DOWNLOAD_FAILED",
            "failure_phase": "OFFICIAL_SOURCE_ACQUISITION_BEFORE_ADVANCE",
            "from_package_version": "V1.1",
            "partial_source_bytes_may_have_been_transferred": True,
            "prior_archive_sha256": V1_1_ARCHIVE_SHA256,
            "safe_return_generated": False,
            "scope": "SOURCE_ACQUISITION_RESUMABILITY_AND_ISOLATION_ONLY",
            "to_package_version": "V1.2",
        },
        {
            "advance_invocations_in_prior_terminal_attempt": 1,
            "candidate_inventory_count_reported_by_v1_2": 106,
            "complete_case_primary_component_count": 105,
            "complete_case_primary_direct_id_count": 105,
            "complete_case_primary_episode_count": 4049,
            "failure_code": "MAPPING_CONTRACT_FAIL",
            "failure_phase": "FIRST_ADVANCE_STRUCTURAL_MAPPING_BEFORE_REPRESENTATION",
            "from_package_version": "V1.2",
            "known70_primary_component_inheritance_assumption_invalid": True,
            "missing_only_generalization": "NOT_CLAIMED",
            "perturbagen_exact_five_header_was_position_bound": True,
            "prior_archive_sha256": V1_2_ARCHIVE_SHA256,
            "prospective_complete_case_v2_revision": True,
            "public_route": "STOP_STRUCTURAL_CONTRACT",
            "representation_construction_reached": False,
            "rerun_or_repair_of_v1_2": False,
            "replacement_estimand_scope": "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY",
            "safe_return_archive_sha256": V1_2_SAFE_RETURN_SHA256,
            "safe_return_generated": True,
            "scientific_gate": "NOT_ASSESSED",
            "scientific_outcomes_accessed_or_assessed": False,
            "second_advance_invocation_forbidden": True,
            "scope": "STRUCTURAL_MAPPING_IMPLEMENTATION_CORRECTION_ONLY",
            "six_official_sources_verified": True,
            "to_package_version": "V1.3",
        },
        {
            "custodian_attestation": {
                "advance_invocations": 1,
                "fresh_custody_root": True,
                "fresh_isolated_venv": True,
                "no_second_or_third_advance": True,
                "source_preparation_route": "V1_2_CACHE_RESTORATION",
                "status": "REPORTED_CONSISTENT_NOT_SAFE_RETURN_PROVEN",
            },
            "failure_code": "REPRESENTATION_CONTRACT_FAIL",
            "failure_phase": "FIRST_ADVANCE_STRUCTURAL_REPRESENTATION",
            "fresh_custody_required": True,
            "from_package_version": "V1.3",
            "gctx_physical_matrix_orientation_interpretation_inverted": True,
            "official_source_identity_unchanged": True,
            "prior_archive_sha256": V1_3_ARCHIVE_SHA256,
            "prior_terminal_custody_copy_rename_repair_rerun_or_reuse_forbidden": True,
            "rerun_or_repair_of_v1_3": False,
            "safe_return_archive_sha256": V1_3_SAFE_RETURN_SHA256,
            "safe_return_evidence": {
                "custody_check": "PASS",
                "mapping_check": "PASS",
                "public_detail": "REPRESENTATION_CONTRACT_FAIL",
                "public_route": "STOP_STRUCTURAL_CONTRACT",
                "representation_check": "FAIL",
                "scientific_gate": "NOT_ASSESSED",
                "scientific_outcomes_assessed": False,
                "six_source_checks": "PASS",
                "stage": "STRUCTURAL",
                "terminal": True,
                "validation": "PASS",
            },
            "scope": "GCTX_PHYSICAL_MATRIX_ORIENTATION_CORRECTION_ONLY",
            "scientific_contract_unchanged": True,
            "to_package_version": "V1.4",
        },
        {
            "environment_vs_exact_parity_cause_resolvable_from_safe_return": False,
            "failure_classifier_defect_in_prior_runner": True,
            "failure_phase": "PRE_OUTCOME_NUMERICAL_CONTRACT",
            "fresh_custody_required": True,
            "from_package_version": "V1.4",
            "immediate_cause_status": TECHNICAL_REVISION_IMMEDIATE_CAUSE_STATUS,
            "mandatory_signed_no_data_preflight_before_source_preparation": True,
            "mandatory_signed_no_data_preflight_before_each_advance": True,
            "preflight_access_scope": {
                "backend": False,
                "cache": False,
                "inputs": False,
                "official_data": False,
                "outbox": False,
                "outcomes": False,
                "private_state": False,
                "writes": False,
            },
            "preflight_accepts_phase_argument": False,
            "official_source_identity_unchanged": True,
            "outcome_access": {
                "calibration": "UNOPENED",
                "certification": "UNOPENED",
                "development": "UNOPENED",
                "final": "UNOPENED",
            },
            "preflight_consumes_advance_invocation": False,
            "preflight_is_idempotent_no_write_no_official_data": True,
            "prior_archive_sha256": V1_4_ARCHIVE_SHA256,
            "prior_terminal_custody_copy_rename_repair_rerun_or_reuse_forbidden": True,
            "public_route": TECHNICAL_REVISION_PUBLIC_ROUTE,
            "rerun_or_repair_of_v1_4": False,
            "runtime_lock_is_fixed_golden_not_observed_receipt": True,
            "runtime_lock_protocol_id": RUNTIME_LOCK_PROTOCOL_ID,
            "preflight_protocol_id": PREFLIGHT_PROTOCOL_ID,
            "safe_return_archive_sha256": V1_4_SAFE_RETURN_SHA256,
            "safe_return_evidence": {
                "environment_vs_exact_parity": "NOT_DISTINGUISHABLE",
                "outcome_access": "ALL_UNOPENED",
                "public_route": TECHNICAL_REVISION_PUBLIC_ROUTE,
                "scientific_gate": "NOT_ASSESSED",
                "scientific_outcomes_assessed": False,
                "terminal": True,
                "validation": "PASS",
            },
            "scientific_contract_unchanged": True,
            "scope": TECHNICAL_REVISION_SCOPE,
            "to_package_version": "V1.5",
        },
    ]


def make_revision_chain_document() -> dict[str, object]:
    return {
        "current_package": {
            "archive_name": PACKAGE_ARCHIVE_NAME,
            "archive_sha256_source": "EXTERNAL_MATCHING_SIDECAR_ONLY",
            "issuance_protocol_id": ISSUANCE_PROTOCOL_ID,
            "root_dirname": PACKAGE_ROOT_DIRNAME,
            "version": "V1.5",
        },
        "evidence_policy": {
            "custodian_attestation_is_not_safe_return_cryptographic_proof": True,
            "public_status_and_hashes_only": True,
        },
        "protocol_id": REVISION_CHAIN_PROTOCOL_ID,
        "revisions": revision_history(),
        "schema_version": REVISION_CHAIN_SCHEMA_VERSION,
    }


def revision_chain_sha256() -> str:
    return hashlib.sha256(
        canonical_json_bytes(make_revision_chain_document()) + b"\n"
    ).hexdigest()


def make_issuance_document(runtime_hashes: Mapping[str, str]) -> dict[str, object]:
    if set(runtime_hashes) != set(RUNTIME_COMPONENT_RELATIVES) or any(
        type(value) is not str or _SHA256.fullmatch(value) is None
        for value in runtime_hashes.values()
    ):
        raise IssuanceSpecError("ISSUANCE_RUNTIME_HASH_MAP_INVALID")
    return {
        "authorization": {
            "allowed_source_acquisition_entrypoint": "/bin/sh -p SOURCE_ACQUISITION/acquire_sources.sh --cache-dir ABSOLUTE_PATH",
            "allowed_v1_2_cache_restoration_entrypoint": "/bin/sh -p SOURCE_RESTORATION/restore_v12_cache.sh --v12-cache ABSOLUTE_PATH",
            "allowed_no_data_numerical_preflight_entrypoint": "ABSOLUTE_FRESH_VENV_PYTHON -I -S -B -X pycache_prefix=/dev/null ABSOLUTE_PACKAGE_ROOT/EXECUTION/numerical_bootstrap.py preflight --package-root ABSOLUTE_PACKAGE_ROOT",
            "allowed_entrypoint": "/bin/sh -p EXECUTION/run_gate1.sh advance",
            "allowed_invocation_count": MAX_ADVANCE_INVOCATIONS,
            "authorized_python_flags": AUTHORIZED_PYTHON_FLAGS,
            "custodian_advance_entrypoint_is_wrapper_only": True,
            "custodian_direct_numerical_bootstrap_runner_forbidden": True,
            "custodian_direct_numerical_preflight_module_forbidden": True,
            "custodian_direct_run_gate1_python_forbidden": True,
            "custodian_no_data_preflight_authorized_only_in_exact_bootstrap_mode": True,
            "fixed_custody_venv_python_relative": "environment/venv/bin/python",
            "path_dirname_lookup_forbidden_in_wrappers": True,
            "path_python_lookup_forbidden_in_wrappers": True,
            "privileged_absolute_sh_required_for_all_wrappers": True,
            "shell_startup_environment_must_not_execute": [
                "BASH_ENV",
                "ENV",
                "PS4",
                "SHELLOPTS",
            ],
            "first_structural_hold_or_stop_forbids_second_advance": True,
            "invocation_rejection_preserves_private_state_ledger_and_outbox": True,
            "private_state_invocation_limit_enforced": True,
            "runner_protocol_id": RUNNER_PROTOCOL_ID,
            "second_advance_requires_first_structural_go": True,
            "third_advance_forbidden": True,
            "custody_root_and_venv_must_be_fresh": True,
            "estimand_scope": "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY",
            "final_success_detail": "FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS",
            "final_success_route": "FINAL_PASS_COMPLETE_CASE_ONLY",
            "frame_state_integration_complete": True,
            "gate1_outcome_access_authorized": True,
            "inputs_empty_until_atomic_source_install": True,
            "numerical_environment_provisioning": {
                "bundled_pip_sha256": "7ccf472345f20d35bdc9d1841ff5f313260c2c33fe417f48c30ac46cccabf5be",
                "bundled_pip_wheel": "pip-23.2.1-py3-none-any.whl",
                "exact_six_site_package_roots_only": True,
                "normal_post_install_import_forbidden": True,
                "numerical_requirements_path": "EXECUTION/NUMERICAL_REQUIREMENTS_V1.txt",
                "numerical_requirements_protocol_id": NUMERICAL_REQUIREMENTS_PROTOCOL_ID,
                "pip_installed_inside_venv": False,
                "pyc_pth_sitecustomize_usercustomize_forbidden": True,
                "remote_binary_wheels_hash_locked_no_compile_no_deps": True,
                "venv_created_without_pip": True,
            },
            "numerical_preflight_access_scope": {
                "backend": False,
                "cache": False,
                "inputs": False,
                "official_data": False,
                "outbox": False,
                "outcomes": False,
                "private_state": False,
                "writes": False,
            },
            "numerical_preflight_accepts_phase_argument": False,
            "numerical_preflight_entry_order": {
                "internal_run_gate1_python_defense": "STATIC_VERIFIER_THEN_SEPARATE_PREFLIGHT_CHILD_THEN_STATE_BACKEND_SOURCE_NOT_A_CUSTODIAN_ENTRYPOINT",
                "runner_wrapper": "STATIC_VERIFIER_THEN_SEPARATE_PREFLIGHT_CHILD_THEN_RUNNER",
                "source_acquisition_wrapper": "STATIC_VERIFIER_THEN_SEPARATE_PREFLIGHT_CHILD_THEN_INPUTS_EMPTY_CHECK_THEN_HELPER",
                "source_restoration_wrapper": "STATIC_VERIFIER_THEN_SEPARATE_PREFLIGHT_CHILD_THEN_INPUTS_EMPTY_CHECK_THEN_HELPER",
            },
            "numerical_preflight_has_persisted_receipt": False,
            "numerical_preflight_is_reexecuted_fixed_golden": True,
            "numerical_preflight_pass": {
                "code": "NUMERICAL_PREFLIGHT_PASS",
                "environment_check": "PASS",
                "implementation_check": "PASS",
                "official_data_accessed": False,
                "parity_check": "PASS",
                "preflight_protocol_id": PREFLIGHT_PROTOCOL_ID,
                "result": "PASS",
            },
            "numerical_preflight_protocol_id": PREFLIGHT_PROTOCOL_ID,
            "numerical_runtime_lock_protocol_id": RUNTIME_LOCK_PROTOCOL_ID,
            "official_payload_accessed_by_packager": False,
            "outer_package_issuance": "ISSUED",
            "package_issuable": True,
            "production_authority_adapter_installed": True,
            "reserved_inert_scope": "CALIBRATION_PRIMARY_OUTCOME_PREDICTION:RESERVED_INERT_NOT_MINTED_BY_ISSUED_BACKEND_NO_AUTHORIZATION_EFFECT",
            "source_acquisition_all_six_direct_official_https_only": True,
            "source_acquisition_invocations_count_toward_advance_limit": False,
            "source_acquisition_resumable_hold_codes": [
                "HOLD_SOURCE_TRANSFER_INCOMPLETE_LEVEL5_MATRIX",
                "HOLD_SOURCE_TRANSFER_INCOMPLETE_GENE_ANNOTATION",
                "HOLD_SOURCE_TRANSFER_INCOMPLETE_SIGNATURE_METADATA",
                "HOLD_SOURCE_TRANSFER_INCOMPLETE_PERTURBAGEN_METADATA",
                "HOLD_SOURCE_TRANSFER_INCOMPLETE_CELL_METADATA",
                "HOLD_SOURCE_TRANSFER_INCOMPLETE_GR_DATA2",
                "HOLD_SOURCE_CACHE_SPACE_INSUFFICIENT",
                "HOLD_SOURCE_DESTINATION_SPACE_INSUFFICIENT",
            ],
            "source_acquisition_retry_authorization": "SAME_EXACT_COMMAND_AND_CACHE_ONLY_ON_EXPLICIT_EXIT_75_HOLD",
            "source_cache_outside_custody_root_required": True,
            "source_cache_outside_package_root_required": True,
            "source_preparation_routes": "EXACTLY_ONE_OF_READ_ONLY_COMPLETED_V1_2_CACHE_RESTORATION_OR_FRESH_V1_5_DOWNLOAD",
            "v1_4_custody_copy_or_rename_as_v1_5_forbidden": True,
            "v1_4_inputs_venv_runtime_outbox_reuse_forbidden": True,
            "v1_4_terminal_custody_repair_rerun_or_reuse_forbidden": True,
            "v1_2_cache_restoration_hold_codes": [],
            "v1_2_cache_restoration_invocations_count_toward_advance_limit": False,
            "v1_2_cache_restoration_retry_authorization": "NO_RETRY_AFTER_ANY_STOP_FRESH_V1_5_CUSTODY_REQUIRED",
            "v1_2_cache_restoration_reads_terminal_custody": False,
            "v1_2_completed_external_cache_restoration_recommended": True,
        },
        "bindings": {
            "complete_case_exclusion_contract_sha256": COMPLETE_CASE_EXCLUSION_CONTRACT_SHA256,
            "data_contract_sha256": DATA_CONTRACT_SHA256,
            "design_issuance_status_sha256": DESIGN_ISSUANCE_STATUS_SHA256,
            "design_validator_sha256": DESIGN_VALIDATOR_SHA256,
            "design_human_addendum_sha256": DESIGN_HUMAN_ADDENDUM_SHA256,
            "execution_clarification_v2_sha256": EXECUTION_CLARIFICATION_V2_SHA256,
            "governance_execution_clarification_sha256": GOVERNANCE_EXECUTION_CLARIFICATION_SHA256,
            "integration_audit_checklist_sha256": INTEGRATION_AUDIT_CHECKLIST_SHA256,
            "model_contract_sha256": MODEL_CONTRACT_SHA256,
            "model_module_manifest_sha256": MODEL_MODULE_MANIFEST_SHA256,
            "model_sign_sha256": MODEL_SIGN_SHA256,
            "numerical_bootstrap_sha256": NUMERICAL_BOOTSTRAP_SHA256,
            "numerical_contract_sha256": NUMERICAL_CONTRACT_SHA256,
            "numerical_preflight_sha256": NUMERICAL_PREFLIGHT_SHA256,
            "numerical_requirements_sha256": NUMERICAL_REQUIREMENTS_SHA256,
            "numerical_runtime_lock_sha256": NUMERICAL_RUNTIME_LOCK_SHA256,
            "reference_implementation_sha256": REFERENCE_IMPLEMENTATION_SHA256,
            "revision_chain_sha256": revision_chain_sha256(),
            "return_checklist_sha256": RETURN_CHECKLIST_SHA256,
            "runner_integration_plan_sha256": RUNNER_INTEGRATION_PLAN_SHA256,
            "runner_python_sha256": RUNNER_PYTHON_SHA256,
            "runner_protocol_id": RUNNER_PROTOCOL_ID,
            "runner_wrapper_sha256": RUNNER_WRAPPER_SHA256,
            "safe_return_contract_sha256": SAFE_RETURN_CONTRACT_SHA256,
            "science_freeze_sha256": SCIENCE_FREEZE_SHA256,
            "source_acquisition_helper_sha256": SOURCE_ACQUISITION_HELPER_SHA256,
            "source_acquisition_spec_sha256": SOURCE_ACQUISITION_SPEC_SHA256,
            "source_acquisition_wrapper_sha256": SOURCE_ACQUISITION_WRAPPER_SHA256,
            "source_restoration_helper_sha256": SOURCE_RESTORATION_HELPER_SHA256,
            "source_restoration_init_sha256": SOURCE_RESTORATION_INIT_SHA256,
            "source_restoration_spec_sha256": SOURCE_RESTORATION_SPEC_SHA256,
            "source_restoration_wrapper_sha256": SOURCE_RESTORATION_WRAPPER_SHA256,
            "statistics_numeric_freeze_sha256": STATISTICS_NUMERIC_FREEZE_SHA256,
            "xz_representation_freeze_sha256": XZ_REPRESENTATION_FREEZE_SHA256,
        },
        "custodian": "Yufei Wang",
        "issued_date": ISSUANCE_DATE,
        "manifest": {
            "algorithm": MANIFEST_ALGORITHM,
            "path": PACKAGE_MANIFEST_RELATIVE,
            "protocol_id": MANIFEST_PROTOCOL_ID,
            "static_allowlist_sha256": static_allowlist_sha256(),
        },
        "module_local_boundary": {
            "model_sign_gate1_outcome_access_authorized": False,
            "model_sign_package_issuable": False,
            "model_sign_path": "EXECUTION/gate1model/SIGN.json",
            "outer_issuance_does_not_modify_module_sign": True,
            "outer_issuance_is_the_package_authority": True,
        },
        "package": {
            "archive_name": PACKAGE_ARCHIVE_NAME,
            "archive_sha256_source": "EXTERNAL_MATCHING_SIDECAR_ONLY",
            "root_dirname": PACKAGE_ROOT_DIRNAME,
            "sidecar_name": PACKAGE_SIDECAR_NAME,
            "single_top_level_root": True,
        },
        "protocol_id": ISSUANCE_PROTOCOL_ID,
        "revision_chain": {
            "path": REVISION_CHAIN_RELATIVE,
            "protocol_id": REVISION_CHAIN_PROTOCOL_ID,
            "sha256": revision_chain_sha256(),
        },
        "runtime_component_sha256": {
            path: runtime_hashes[path] for path in RUNTIME_COMPONENT_RELATIVES
        },
        "schema_version": ISSUANCE_SCHEMA_VERSION,
        "technical_revision": {
            "complete_case_primary_component_count": 105,
            "complete_case_primary_direct_id_count": 105,
            "complete_case_primary_episode_count": 4049,
            "environment_vs_exact_parity_cause_resolvable_from_safe_return": False,
            "failure_classifier_corrected": True,
            "failure_phase": "PRE_OUTCOME_NUMERICAL_CONTRACT",
            "fresh_custody_required": True,
            "from_package_version": "V1.4",
            "immediate_cause_status": TECHNICAL_REVISION_IMMEDIATE_CAUSE_STATUS,
            "mandatory_signed_no_data_preflight_before_source_preparation": True,
            "mandatory_signed_no_data_preflight_before_each_advance": True,
            "missing_only_generalization": "NOT_CLAIMED",
            "outcome_access": {
                "calibration": "UNOPENED",
                "certification": "UNOPENED",
                "development": "UNOPENED",
                "final": "UNOPENED",
            },
            "preflight_consumes_advance_invocation": False,
            "preflight_is_idempotent_no_write_no_official_data": True,
            "preflight_access_scope": {
                "backend": False,
                "cache": False,
                "inputs": False,
                "official_data": False,
                "outbox": False,
                "outcomes": False,
                "private_state": False,
                "writes": False,
            },
            "preflight_accepts_phase_argument": False,
            "preflight_protocol_id": PREFLIGHT_PROTOCOL_ID,
            "prior_archive_sha256": PRIOR_ARCHIVE_SHA256,
            "prior_terminal_custody_copy_rename_repair_rerun_or_reuse_forbidden": True,
            "public_route": TECHNICAL_REVISION_PUBLIC_ROUTE,
            "rerun_or_repair_of_v1_4": False,
            "replacement_estimand_scope": "FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY",
            "runtime_lock_is_fixed_golden_not_observed_receipt": True,
            "runtime_lock_protocol_id": RUNTIME_LOCK_PROTOCOL_ID,
            "safe_return_archive_sha256": V1_4_SAFE_RETURN_SHA256,
            "safe_return_evidence": {
                "environment_vs_exact_parity": "NOT_DISTINGUISHABLE",
                "outcome_access": "ALL_UNOPENED",
                "public_route": TECHNICAL_REVISION_PUBLIC_ROUTE,
                "scientific_gate": "NOT_ASSESSED",
                "scientific_outcomes_assessed": False,
                "terminal": True,
                "validation": "PASS",
            },
            "safe_return_generated": True,
            "scientific_gate": "NOT_ASSESSED",
            "scientific_outcomes_accessed_or_assessed": False,
            "scientific_scope_and_thresholds_unchanged": True,
            "scope": TECHNICAL_REVISION_SCOPE,
            "to_package_version": "V1.5",
            "v1_2_completed_external_source_cache_is_not_custody_state": True,
            "v1_2_completed_external_source_cache_read_only_restoration_allowed": True,
        },
        "revision_history": revision_history(),
    }


def validate_issuance_document(
    document: object,
    *,
    observed_runtime_hashes: Mapping[str, str],
) -> None:
    expected = make_issuance_document(observed_runtime_hashes)
    if type(document) is not dict or document != expected:
        raise IssuanceSpecError("ISSUANCE_DOCUMENT_MISMATCH")


__all__ = [
    "AUTHORIZED_PYTHON_FLAGS",
    "COMPLETE_CASE_EXCLUSION_CONTRACT_SHA256",
    "DESIGN_ISSUANCE_STATUS_SHA256",
    "DESIGN_VALIDATOR_SHA256",
    "EXECUTION_CLARIFICATION_V2_SHA256",
    "DESIGN_HUMAN_ADDENDUM_SHA256",
    "GOVERNANCE_EXECUTION_CLARIFICATION_SHA256",
    "INTEGRATION_AUDIT_CHECKLIST_SHA256",
    "ISSUANCE_PROTOCOL_ID",
    "ISSUANCE_SCHEMA_VERSION",
    "MANIFEST_ALGORITHM",
    "MANIFEST_PROTOCOL_ID",
    "MAX_ADVANCE_INVOCATIONS",
    "MODEL_MODULE_MANIFEST_SHA256",
    "MODEL_SIGN_SHA256",
    "MODEL_CONTRACT_SHA256",
    "MODEL_SIGN_FILE_RELATIVES",
    "NUMERICAL_PREFLIGHT_MODEL_SIGN_RELATIVES",
    "NUMERICAL_PREFLIGHT_MODEL_SOURCE_RELATIVES",
    "NUMERICAL_PREFLIGHT_SHA256",
    "NUMERICAL_PREFLIGHT_STATIC_RELATIVES",
    "NUMERICAL_BOOTSTRAP_SHA256",
    "NUMERICAL_REQUIREMENTS_SHA256",
    "NUMERICAL_REQUIREMENTS_PROTOCOL_ID",
    "NUMERICAL_RUNTIME_LOCK_SHA256",
    "PACKAGE_ARCHIVE_NAME",
    "PACKAGE_ISSUANCE_RELATIVE",
    "PACKAGE_MANIFEST_RELATIVE",
    "PACKAGE_ROOT_DIRNAME",
    "PACKAGE_SIDECAR_NAME",
    "PINNED_ARTIFACTS",
    "PRIOR_ARCHIVE_SHA256",
    "PREFLIGHT_PROTOCOL_ID",
    "PROJECTED_STATIC_FILES",
    "REVISION_CHAIN_PROTOCOL_ID",
    "REVISION_CHAIN_RELATIVE",
    "REVISION_CHAIN_SCHEMA_VERSION",
    "RUNTIME_COMPONENT_RELATIVES",
    "RETURN_CHECKLIST_SHA256",
    "RUNNER_PYTHON_SHA256",
    "RUNNER_INTEGRATION_PLAN_SHA256",
    "RUNNER_PROTOCOL_ID",
    "RUNNER_WRAPPER_SHA256",
    "RUNTIME_LOCK_PROTOCOL_ID",
    "SAFE_RETURN_CONTRACT_SHA256",
    "SCIENCE_FREEZE_SHA256",
    "SOURCE_ACQUISITION_HELPER_SHA256",
    "SOURCE_ACQUISITION_SPEC_SHA256",
    "SOURCE_ACQUISITION_WRAPPER_SHA256",
    "SOURCE_RESTORATION_HELPER_SHA256",
    "SOURCE_RESTORATION_INIT_SHA256",
    "SOURCE_RESTORATION_SPEC_SHA256",
    "SOURCE_RESTORATION_WRAPPER_SHA256",
    "SOURCE_PROJECTION",
    "TECHNICAL_REVISION_IMMEDIATE_CAUSE_STATUS",
    "TECHNICAL_REVISION_PUBLIC_ROUTE",
    "TECHNICAL_REVISION_SCOPE",
    "STATISTICS_NUMERIC_FREEZE_SHA256",
    "V1_ARCHIVE_SHA256",
    "V1_1_ARCHIVE_SHA256",
    "V1_2_ARCHIVE_SHA256",
    "V1_2_SAFE_RETURN_SHA256",
    "V1_3_ARCHIVE_SHA256",
    "V1_3_SAFE_RETURN_SHA256",
    "V1_4_ARCHIVE_SHA256",
    "V1_4_SAFE_RETURN_SHA256",
    "XZ_REPRESENTATION_FREEZE_SHA256",
    "IssuanceSpecError",
    "canonical_json_bytes",
    "make_issuance_document",
    "make_revision_chain_document",
    "revision_chain_sha256",
    "revision_history",
    "static_allowlist_sha256",
    "validate_issuance_document",
]
