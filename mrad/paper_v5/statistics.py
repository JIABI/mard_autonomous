"""Single-source statistical routines used by runners and reductions."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy import stats


def student_t_ci(values: Iterable[float], level: float = 0.95) -> tuple[float, float, float]:
    x = np.asarray(list(values), dtype=float)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Student-t input must be a finite, non-empty vector")
    mean = float(x.mean())
    if len(x) == 1:
        return mean, mean, mean
    half = float(stats.t.ppf(0.5 + level / 2.0, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return mean, mean - half, mean + half


def agresti_min_paired_ci(
    n: int, n10: int, n01: int, level: float = 0.95
) -> tuple[float, float, float]:
    """Conservative adjusted-Wald interval for a paired risk difference.

    ``Agresti_Min_v1`` is defined here, rather than used as an undocumented
    string label.  Let ``d=(n10-n01)/n``.  Add ``z^2/2`` pseudo-observations to
    each discordant cell and ``z^2`` to the denominator, then use the paired
    multinomial variance ``(p10+p01-d^2)/n``.  The reported point estimate is
    the unadjusted paired difference; adjusted limits are clipped to [-1, 1].

    The historical frozen ledger did not release executable code for its
    identically named interval, so this version is explicitly namespaced v1
    for the new v5.2 generator and is not asserted to reproduce old limits.
    """

    if n <= 0 or min(n10, n01) < 0 or n10 + n01 > n:
        raise ValueError("invalid paired counts")
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    adjusted_n = n + z * z
    p10 = (n10 + 0.5 * z * z) / adjusted_n
    p01 = (n01 + 0.5 * z * z) / adjusted_n
    d_adjusted = p10 - p01
    variance = max(p10 + p01 - d_adjusted * d_adjusted, 0.0) / adjusted_n
    half = z * math.sqrt(variance)
    estimate = (n10 - n01) / n
    return float(estimate), max(-1.0, d_adjusted - half), min(1.0, d_adjusted + half)


def roc_auc_rank(y_true: Iterable[int], score: Iterable[float]) -> float:
    y = np.asarray(list(y_true), dtype=int)
    x = np.asarray(list(score), dtype=float)
    if len(y) != len(x) or set(np.unique(y)) != {0, 1}:
        raise ValueError("ROC AUC requires aligned scores and both binary classes")
    ranks = stats.rankdata(x, method="average")
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("invalid binomial counts")
    return 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha, k + 1, n - k))
