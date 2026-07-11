"""C0 analyses A1-A4. Pure functions on the population dataframe."""
from __future__ import annotations

from typing import Dict, List, Tuple

import math

import numpy as np


def _rank(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
    return order.astype(float) + 1.0


def spearman(x, y) -> float:
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if x.size < 3:
        return 0.0
    rx = _rank(x); ry = _rank(y)
    rx -= rx.mean(); ry -= ry.mean()
    denom = np.sqrt((rx**2).sum() * (ry**2).sum())
    if denom < 1e-12:
        return 0.0
    return float((rx * ry).sum() / denom)


def partial_spearman(y, x, controls) -> float:
    """Spearman of the residuals of y and x after linearly regressing out the
    controls (in rank space). Small-n friendly; no p-value here — bootstrap
    externally for CIs."""
    y = np.asarray(y, dtype=float); x = np.asarray(x, dtype=float)
    if len(controls) == 0:
        return spearman(x, y)
    ry = _rank(y); rx = _rank(x)
    C = np.stack([_rank(c) for c in controls], axis=1)          # [N, K]
    C = np.concatenate([C, np.ones((C.shape[0], 1))], axis=1)   # add intercept

    def _resid(z):
        beta, *_ = np.linalg.lstsq(C, z, rcond=None)
        return z - C @ beta

    return spearman(_resid(rx), _resid(ry))


def bootstrap_ci(func, arrays: List[np.ndarray], n_boot: int = 500,
                 seed: int = 0, alpha: float = 0.05) -> Tuple[float, float, float]:
    """(point estimate, lo, hi) at (1-alpha) confidence via case bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    ests = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ests.append(func(*[a[idx] for a in arrays]))
    ests = np.asarray(ests)
    return (float(func(*arrays)), float(np.quantile(ests, alpha / 2)),
            float(np.quantile(ests, 1 - alpha / 2)))


def matched_band_quartile_ratio(l_obs, G, n_bands: int = 3) -> float:
    """Within L_obs quantile bands, compute (top-quartile-mean-G) /
    (bottom-quartile-mean-G) and average across bands. If G is a proxy for L_obs,
    this ratio is ~1; if G spreads at fixed L_obs, ratio is much larger."""
    l = np.asarray(l_obs, dtype=float); g = np.asarray(G, dtype=float)
    n = len(l)
    if n < 4 * n_bands:
        return 1.0
    band_edges = np.quantile(l, np.linspace(0, 1, n_bands + 1))
    ratios = []
    for i in range(n_bands):
        lo = band_edges[i]; hi = band_edges[i + 1]
        m = (l >= lo) & (l <= hi if i == n_bands - 1 else l < hi)
        if m.sum() < 4:
            continue
        g_band = g[m]
        q1 = np.quantile(g_band, 0.25)
        q3 = np.quantile(g_band, 0.75)
        bot = g_band[g_band <= q1].mean() if (g_band <= q1).any() else 0
        top = g_band[g_band >= q3].mean() if (g_band >= q3).any() else 0
        if bot > 1e-12:
            ratios.append(float(top / bot))
    return float(np.mean(ratios)) if ratios else 1.0


def paired_recalibration_effect(pairs: List[Dict]) -> Dict[str, float]:
    """`pairs` = [{"raw_G": ..., "recal_G": ..., "raw_regret": ..., "recal_regret": ...}, ...]

    Returns median absolute change in G and regret from recalibration."""
    dG = np.asarray([p["recal_G"] - p["raw_G"] for p in pairs])
    dR = np.asarray([p["recal_regret"] - p["raw_regret"] for p in pairs])
    return {
        "n_pairs": len(pairs),
        "median_delta_G": float(np.median(dG)),
        "median_delta_regret": float(np.median(dR)),
        "frac_G_reduced": float((dG < 0).mean()),
        "frac_regret_reduced": float((dR < 0).mean()),
    }
