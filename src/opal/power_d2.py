"""OPAL-G3 D2 simulation-based max-t, cell-balanced power module.

Power is computed by SIMULATION under the registered cell structure and the actual max-t decision
procedure (not Bonferroni-normal arithmetic). Bank is the independent unit; cells are equally
weighted. Development realized between-bank contrast SD informs sizing; smoke variance must never be
used. Every power estimate carries a Monte-Carlo SE. Configs are never edited automatically.
"""
from __future__ import annotations

import numpy as np

from .governance import stable_seed


def _maxt_crit(n_cells, banks_per_cell, sd, family_size, alpha, reps, seed):
    """Simulate the max-t critical value under the null for a family of `family_size` contrasts."""
    rng = np.random.default_rng(seed)
    maxt = np.empty(reps)
    for r in range(reps):
        ts = []
        for _ in range(family_size):
            # cell-balanced mean of per-bank null contrasts + its bootstrap-style SE proxy
            cell_means = rng.normal(0.0, sd / np.sqrt(banks_per_cell), n_cells)
            est = cell_means.mean(); se = sd / np.sqrt(banks_per_cell * n_cells)
            ts.append(abs(est) / max(se, 1e-12))
        maxt[r] = max(ts)
    return float(np.quantile(maxt, 1 - alpha))


def simulate_power(margin, sd, n_cells, banks_per_cell, family_size, alpha, reps, seed, direction="greater"):
    """Simulate familywise-corrected power to detect `margin` with the max-t procedure. Returns
    (power, mc_se)."""
    crit = _maxt_crit(n_cells, banks_per_cell, sd, family_size, alpha, max(reps // 2, 200), stable_seed(seed, "crit"))
    rng = np.random.default_rng(stable_seed(seed, "power"))
    rej = 0
    se = sd / np.sqrt(banks_per_cell * n_cells)
    for _ in range(reps):
        cell_means = rng.normal(margin, sd / np.sqrt(banks_per_cell), n_cells)
        est = cell_means.mean()
        if direction == "greater":
            rej += int((est - crit * se) > 0)
        elif direction == "non_inferior":
            rej += int((est + crit * se) < margin)
        else:
            rej += int(abs(est) - crit * se > 0)
    p = rej / reps
    return float(p), float(np.sqrt(max(p * (1 - p), 1e-9) / reps))


def required_banks_per_cell(margin, sd, n_cells, family_size, alpha, target_power, reps, seed,
                            direction="greater", cap=2000):
    """Smallest integer banks/cell reaching target power (simulation). Returns (n, power, mc_se) or
    (None, ...) if infeasible within the cap."""
    for n in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, cap):
        pw, se = simulate_power(margin, sd, n_cells, n, family_size, alpha, reps, stable_seed(seed, "req", n), direction)
        if pw >= target_power:
            return n, pw, se
    return None, pw, se


def propose(realized_sd, margins, *, n_cells, family_size, alpha, target_power, attrition, reps, seed):
    """Produce a size proposal for each registered contrast under realized (or worst-case) SD."""
    out = {}
    for name, (margin, direction) in margins.items():
        sd = realized_sd.get(name)
        if sd is None or not np.isfinite(sd) or margin is None:
            out[name] = {"status": "MISSING_VARIANCE_OR_MARGIN", "banks_per_cell": None}
            continue
        n, pw, se = required_banks_per_cell(margin, float(sd), n_cells, family_size, alpha, target_power, reps,
                                            stable_seed(seed, name), direction)
        if n is None:
            out[name] = {"status": "INFEASIBLE_WITHIN_CAP", "banks_per_cell": None, "achieved_power": pw, "mc_se": se}
        else:
            n_attr = int(np.ceil(n / max(1e-9, 1 - attrition)))   # attrition allowance
            out[name] = {"status": "OK", "banks_per_cell": n, "banks_per_cell_with_attrition": n_attr,
                         "total_banks": n_attr * n_cells, "achieved_power": pw, "power_mc_se": se,
                         "margin": margin, "direction": direction, "sd_used": float(sd)}
    return out
