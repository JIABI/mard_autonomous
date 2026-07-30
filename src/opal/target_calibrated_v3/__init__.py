"""Outcome-separated target-calibrated authorization for OPAL v3.

This package is implementation infrastructure.  It does not create a
confirmatory result unless an independently brokered target passes every
sealed stage.
"""

from .common import V3ContractError
from .inference import (
    clopper_pearson_lower,
    clopper_pearson_upper,
    empirical_bernstein_lower_bound,
    hoeffding_lower_bound,
    minimum_null_count,
)

__all__ = [
    "V3ContractError",
    "clopper_pearson_lower",
    "clopper_pearson_upper",
    "empirical_bernstein_lower_bound",
    "hoeffding_lower_bound",
    "minimum_null_count",
]
