"""Private Gate 1 execution primitives.

The modules in this package do not print source identifiers or scientific values.
"""

from .frame_builder import (
    EndpointObservation,
    GctxStructuralScan,
    PartitionEndpointBatch,
    PartitionGctxBatch,
    PrivateRetainedFrame,
    RequiredSignaturePlan,
    assemble_partition_outcome_rows,
    assemble_partition_x_only_rows,
    build_official_feature_manifest_from_frame,
    build_official_retained_frame,
    consume_partition_decision_metadata_access,
    issue_model_binding_pair,
    issue_partition_value_grant,
    read_partition_gr_values,
    read_partition_gctx_values,
    scan_partition_gctx_finiteness,
)

from .gctx_reader import (
    DecompressedGctx,
    GctxStructure,
    RetainedFramePlanBinding,
    decompress_verified_gctx,
    inspect_official_gctx,
)
from .source_verifier import (
    Gate1SafeError,
    Gate1SourceCheckError,
    Gate1SourceUnavailableError,
    VerifiedSourceSet,
    load_official_source_contract,
    verify_exact_source_directory,
)

__all__ = [
    "DecompressedGctx",
    "EndpointObservation",
    "Gate1SafeError",
    "Gate1SourceCheckError",
    "Gate1SourceUnavailableError",
    "GctxStructuralScan",
    "GctxStructure",
    "PartitionEndpointBatch",
    "PartitionGctxBatch",
    "PrivateRetainedFrame",
    "RequiredSignaturePlan",
    "RetainedFramePlanBinding",
    "VerifiedSourceSet",
    "assemble_partition_outcome_rows",
    "assemble_partition_x_only_rows",
    "build_official_feature_manifest_from_frame",
    "build_official_retained_frame",
    "consume_partition_decision_metadata_access",
    "decompress_verified_gctx",
    "inspect_official_gctx",
    "issue_model_binding_pair",
    "issue_partition_value_grant",
    "load_official_source_contract",
    "read_partition_gr_values",
    "read_partition_gctx_values",
    "scan_partition_gctx_finiteness",
    "verify_exact_source_directory",
]
