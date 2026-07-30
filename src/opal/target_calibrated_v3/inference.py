"""Finite-sample inference primitives used by OPAL v3."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.stats import beta as beta_distribution

from .common import V3ContractError


def truth_from_net_gain(
    gain: float,
    null_gain_upper_inclusive: float,
    positive_gain_lower_inclusive: float,
) -> str:
    """Apply the frozen outcome-stratum rule to a measured net gain."""
    gain = float(gain)
    null_upper = float(null_gain_upper_inclusive)
    positive_lower = float(positive_gain_lower_inclusive)
    if not all(math.isfinite(value) for value in (gain, null_upper, positive_lower)):
        raise V3ContractError("truth classification requires finite values")
    if null_upper >= positive_lower:
        raise V3ContractError(
            "NULL and POSITIVE gain boundaries must leave a valid ordering"
        )
    if gain <= null_upper:
        return "NULL"
    if gain >= positive_lower:
        return "POSITIVE"
    return "AMBIGUOUS"


def clopper_pearson_upper(events: int, trials: int, alpha: float) -> float:
    """One-sided exact binomial upper confidence bound."""
    if trials < 0 or events < 0 or events > trials:
        raise V3ContractError("invalid binomial counts")
    if not 0.0 < alpha < 1.0:
        raise V3ContractError("alpha must lie in (0, 1)")
    if trials == 0 or events == trials:
        return 1.0
    return float(beta_distribution.ppf(1.0 - alpha, events + 1, trials - events))


def clopper_pearson_lower(events: int, trials: int, alpha: float) -> float:
    """One-sided exact binomial lower confidence bound."""
    if trials < 0 or events < 0 or events > trials:
        raise V3ContractError("invalid binomial counts")
    if not 0.0 < alpha < 1.0:
        raise V3ContractError("alpha must lie in (0, 1)")
    if trials == 0 or events == 0:
        return 0.0
    return float(beta_distribution.ppf(alpha, events, trials - events + 1))


def hoeffding_lower_bound(
    values: Iterable[float],
    lower: float,
    upper: float,
    alpha: float,
) -> float:
    """Distribution-free one-sided LCB for an iid bounded mean.

    This deliberately replaces the selected Student-t lower bound used in
    HTE11.  It is conservative, but its finite-sample validity does not require
    normal gains.
    """
    array = np.asarray(list(values), dtype=float)
    if array.ndim != 1 or len(array) == 0 or not np.isfinite(array).all():
        raise V3ContractError("values must be a non-empty finite vector")
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise V3ContractError("invalid registered value bounds")
    if not 0.0 < alpha < 1.0:
        raise V3ContractError("alpha must lie in (0, 1)")
    tolerance = 1e-12
    if array.min() < lower - tolerance or array.max() > upper + tolerance:
        raise V3ContractError(
            f"observed value outside registered bounds [{lower}, {upper}]"
        )
    radius = (upper - lower) * math.sqrt(math.log(1.0 / alpha) / (2.0 * len(array)))
    return float(array.mean() - radius)


def empirical_bernstein_lower_bound(
    values: Iterable[float],
    lower: float,
    upper: float,
    alpha: float,
) -> float:
    """One-sided bounded empirical-Bernstein mean lower bound.

    The radius follows the Maurer--Pontil finite-sample form:

    sqrt(2 * sample_variance * log(2/alpha) / n)
    + 7 * range * log(2/alpha) / (3 * (n - 1)).

    It is defined only for at least two observations.  The registered
    Hoeffding bound remains available as a distribution-free cross-check.
    """
    array = np.asarray(list(values), dtype=float)
    if array.ndim != 1 or len(array) < 2 or not np.isfinite(array).all():
        raise V3ContractError(
            "empirical-Bernstein values must contain at least two finite items"
        )
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise V3ContractError("invalid registered value bounds")
    if not 0.0 < alpha < 1.0:
        raise V3ContractError("alpha must lie in (0, 1)")
    tolerance = 1e-12
    if array.min() < lower - tolerance or array.max() > upper + tolerance:
        raise V3ContractError(
            f"observed value outside registered bounds [{lower}, {upper}]"
        )
    log_term = math.log(2.0 / alpha)
    variance = float(array.var(ddof=1))
    radius = math.sqrt(2.0 * variance * log_term / len(array))
    radius += (
        7.0
        * (upper - lower)
        * log_term
        / (3.0 * (len(array) - 1))
    )
    return float(array.mean() - radius)


def minimum_null_count(
    false_activations: int,
    risk_target: float,
    alpha: float,
) -> int:
    """Smallest NULL denominator whose exact upper bound meets the target."""
    if false_activations < 0:
        raise V3ContractError("false_activations must be non-negative")
    if not 0.0 < risk_target < 1.0:
        raise V3ContractError("risk_target must lie in (0, 1)")
    trials = max(1, false_activations + 1)
    while clopper_pearson_upper(false_activations, trials, alpha) > risk_target:
        trials += 1
    return trials


def maximum_sensitivity(activation_budget: int, n_positive: int) -> float:
    """Structural upper bound induced by a fixed activation budget."""
    if activation_budget < 0 or n_positive < 0:
        raise V3ContractError("counts must be non-negative")
    if n_positive == 0:
        return 0.0
    return min(1.0, activation_budget / n_positive)
