"""Private, hash-bound scientific computation layer for LINCS–LJP Gate 1."""

from .binding import initialize_official_runtime
from .calibration import calibrate_acquisition
from .comparators import (
    COMPARATOR_REGISTRY,
    RETURN_CONTRACT_METHOD_ID_MAP,
    build_preoutcome_action_registry,
    fit_comparator_models,
    primary_registry_aggregate_commitment,
    return_contract_registry_hashes,
)
from .features import build_official_feature_manifest
from .modeling import fit_outcome_models, predict_outcomes, predict_x_only
from .policy import generate_x_only_action_map
from .projections import (
    OutcomeReturnProjection,
    SupportReturnProjection,
    baseline_registry_projection,
    development_return_projection,
    outcome_return_projection,
    support_return_projection,
    validate_dual_partition_outcome_projections,
    validate_outcome_return_projection,
    validate_support_return_projection,
    validate_support_outcome_projection_pair,
)
from .statistics import evaluate_partition
from .support import preoutcome_support

__all__ = [
    "COMPARATOR_REGISTRY",
    "RETURN_CONTRACT_METHOD_ID_MAP",
    "OutcomeReturnProjection",
    "SupportReturnProjection",
    "build_official_feature_manifest",
    "build_preoutcome_action_registry",
    "baseline_registry_projection",
    "calibrate_acquisition",
    "evaluate_partition",
    "development_return_projection",
    "fit_outcome_models",
    "fit_comparator_models",
    "primary_registry_aggregate_commitment",
    "generate_x_only_action_map",
    "initialize_official_runtime",
    "outcome_return_projection",
    "predict_outcomes",
    "predict_x_only",
    "preoutcome_support",
    "return_contract_registry_hashes",
    "support_return_projection",
    "validate_dual_partition_outcome_projections",
    "validate_outcome_return_projection",
    "validate_support_return_projection",
    "validate_support_outcome_projection_pair",
]
