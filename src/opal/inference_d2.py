"""OPAL-G3 D2 simultaneous inference (max-t), paired bank-level contrasts, cell-balanced.

Bank is the independent unit. Contrasts are formed PAIRED at the bank level (same bank, same
CRN) BEFORE aggregation, equal-weighted across the 45 registered cells. A single bootstrap draw
(banks resampled within each cell) is shared across every key in an inference family, and a
max-t critical value gives SIMULTANEOUS bands across the pooled friction grid and registered
contrasts. Scientific decisions use the CI of the paired contrast — never one arm's lower CI
against another arm's point estimate.
"""
from __future__ import annotations

import numpy as np

from .governance import stable_hash


def cell_balanced_mean(values_by_cell):
    """Equal-weight the cells: mean over cells of the within-cell mean."""
    cms = [np.mean(v) for v in values_by_cell.values() if len(v)]
    return float(np.mean(cms)) if cms else float("nan")


def maxt_family(contrasts, cell_of, reps, alpha, seed, min_cells=1, min_banks_per_cell=1, record_plan=False):
    """
    contrasts: {key: {bank_id: paired_contrast_value}} — one paired series per family key.
    cell_of:   {bank_id: cell_id}
    Returns {key: {point, se, pointwise_lo, pointwise_hi, simult_lo, simult_hi}}, crit_maxt, meta.

    A single bootstrap resample of banks (within each cell) is shared across ALL keys. When
    record_plan=True the exact per-replicate, per-cell sampled bank ids are recorded and hashed
    (meta['resample_plan_hash'] is derived from the SAMPLED BANK IDS, never from member names),
    so the plan is persistable and independently reconstructable from (seed, population).
    """
    keys = sorted(contrasts)
    # union of banks (paired: a bank contributes to a key only if present there)
    cells = sorted(set(cell_of[b] for k in keys for b in contrasts[k]))
    banks_in_cell = {c: sorted(set(b for k in keys for b in contrasts[k] if cell_of[b] == c)) for c in cells}
    rng = np.random.default_rng(seed)

    def cb_mean(key, resampled=None):
        by_cell = {}
        for c in cells:
            bs = resampled[c] if resampled is not None else banks_in_cell[c]
            vals = [contrasts[key][b] for b in bs if b in contrasts[key]]
            if vals:
                by_cell[c] = vals
        return cell_balanced_mean(by_cell)

    point = {k: cb_mean(k) for k in keys}
    boot = {k: np.empty(reps) for k in keys}
    plan_draws = [] if record_plan else None
    for r in range(reps):
        resampled = {c: list(rng.choice(banks_in_cell[c], size=len(banks_in_cell[c]), replace=True))
                     if banks_in_cell[c] else [] for c in cells}
        if record_plan:
            plan_draws.append(resampled)
        for k in keys:
            boot[k][r] = cb_mean(k, resampled)
    se = {k: float(np.std(boot[k], ddof=1)) if reps > 1 else float("nan") for k in keys}
    # studentized bootstrap t per key; max-t over the family per draw
    tmat = np.zeros((reps, len(keys)))
    for j, k in enumerate(keys):
        s = se[k] if se[k] > 1e-12 else 1e-12
        tmat[:, j] = np.abs(boot[k] - point[k]) / s
    maxt = tmat.max(axis=1)
    crit = float(np.quantile(maxt, 1 - alpha))
    out = {}
    for k in keys:
        lo_pt, hi_pt = np.quantile(boot[k], [alpha / 2, 1 - alpha / 2])
        # PER-KEY contributing cells/banks (not the family union), min banks/cell, missing cells
        key_cells = sorted(set(cell_of[b] for b in contrasts[k]))
        key_banks = sorted(contrasts[k])
        per_cell_n = {c: sum(1 for b in contrasts[k] if cell_of[b] == c) for c in key_cells}
        missing = [c for c in cells if c not in key_cells]
        sufficient = len(key_cells) >= min_cells and (min(per_cell_n.values()) if per_cell_n else 0) >= min_banks_per_cell
        out[k] = {"point": point[k], "se": se[k], "pointwise_lo": float(lo_pt), "pointwise_hi": float(hi_pt),
                  "simult_lo": point[k] - crit * se[k], "simult_hi": point[k] + crit * se[k],
                  "n_cells": len(key_cells), "n_banks": len(key_banks),
                  "min_banks_per_cell": (min(per_cell_n.values()) if per_cell_n else 0),
                  "missing_cells": len(missing), "sufficient_cells": bool(sufficient)}
    meta = {"crit_maxt": crit, "reps": reps, "alpha": alpha, "seed": int(seed), "min_cells": min_cells,
            "min_banks_per_cell": min_banks_per_cell,
            "family_cells": len(cells), "studentization": "bootstrap_sd_paired_contrast", "multiplicity_family_size": len(keys)}
    if record_plan:
        # canonical hash over the actually-SAMPLED bank ids (reps x cells x draw order) — NOT member names
        canon = {"seed": int(seed), "reps": int(reps), "cells": cells,
                 "draws": [[list(plan_draws[r][c]) for c in cells] for r in range(reps)]}
        meta["resample_plan_hash"] = stable_hash(canon)
        meta["population_banks_in_cell"] = {c: banks_in_cell[c] for c in cells}
        rows = []
        for r in range(reps):
            for c in cells:
                for pos, b in enumerate(plan_draws[r][c]):
                    rows.append({"replicate": r, "cell": c, "position": pos, "sampled_bank_id": b})
        meta["resample_plan_rows"] = rows
    return out, crit, meta


def rebuild_resample_plan_hash(population_banks_in_cell, reps, seed):
    """Deterministically REPLAY the maxt_family within-cell bootstrap draw from (population, reps,
    seed) and return (plan_hash, rows). Used by the validator to independently reconstruct the
    persisted primary resample plan and confirm the hash is derived from sampled bank ids."""
    cells = sorted(population_banks_in_cell)
    banks_in_cell = {c: list(population_banks_in_cell[c]) for c in cells}
    rng = np.random.default_rng(int(seed))
    draws = []
    for _r in range(int(reps)):
        draws.append({c: list(rng.choice(banks_in_cell[c], size=len(banks_in_cell[c]), replace=True))
                      if banks_in_cell[c] else [] for c in cells})
    canon = {"seed": int(seed), "reps": int(reps), "cells": cells,
             "draws": [[list(draws[r][c]) for c in cells] for r in range(int(reps))]}
    rows = [{"replicate": r, "cell": c, "position": pos, "sampled_bank_id": b}
            for r in range(int(reps)) for c in cells for pos, b in enumerate(draws[r][c])]
    return stable_hash(canon), rows


def claim_status(point, simult_lo, simult_hi, margin, direction, min_cells_ok=True):
    """Four-valued status from the SIMULTANEOUS CI of the paired contrast.
    direction: 'greater' (support if simult_lo > margin), 'non_inferior' (support if simult_hi < margin),
               'nonzero' (support if CI excludes 0)."""
    if point != point or simult_lo != simult_lo:      # NaN -> not evaluable
        return "INCONCLUSIVE"
    if not min_cells_ok:
        return "DESCRIPTIVE"
    if direction == "greater":
        if simult_lo > margin:
            return "SUPPORT"
        if simult_hi <= margin:
            return "FAIL"
        return "INCONCLUSIVE"
    if direction == "non_inferior":                    # regret non-inferior: upper bound below margin
        if simult_hi < margin:
            return "SUPPORT"
        if simult_lo >= margin:
            return "FAIL"
        return "INCONCLUSIVE"
    if direction == "nonzero":
        if simult_lo > 0 or simult_hi < 0:
            return "SUPPORT"
        return "INCONCLUSIVE"
    return "INCONCLUSIVE"


def _pointcurve_phistar(phis, points):
    """First sign change of a point curve with LINEAR interpolation between the two adjacent
    registered phi. Returns the interpolated crossing or None (no in-grid sign change). No
    extrapolation beyond the grid."""
    for i in range(len(phis) - 1):
        y0, y1 = points[i], points[i + 1]
        if y0 == 0:
            return float(phis[i])
        if (y0 < 0) != (y1 < 0) and y0 != y1:
            t = y0 / (y0 - y1)
            return float(phis[i] + t * (phis[i + 1] - phis[i]))
    return None


def c4_joint_boundary_shift(contrasts, cell_of, phi_grid, regimes, scales, reps, alpha, seed, margin):
    """Joint max-t over the FULL C4 family (regimes x scales x phi) with ONE shared within-cell
    bootstrap. Every replicate resamples banks once (shared indices across ALL keys). phi_star per
    (regime, scale) is a supported sign crossing (linear-interpolated); the boundary shift
    (static - active) CI comes from the SAME paired joint bootstrap (never two independent CIs).

    contrasts: {(regime, scale, phi_float): {bank: value}}. Returns a dict of per-key stats, per
    (regime,scale) boundary, and per-scale shift + CI + status.
    """
    keys = sorted(contrasts)
    cells = sorted(set(cell_of[b] for k in keys for b in contrasts[k]))
    banks_in_cell = {c: sorted(set(b for k in keys for b in contrasts[k] if cell_of[b] == c)) for c in cells}
    rng = np.random.default_rng(seed)

    def cb_mean(key, resampled=None):
        by_cell = {}
        for c in cells:
            bs = resampled[c] if resampled is not None else banks_in_cell[c]
            vals = [contrasts[key][b] for b in bs if b in contrasts[key]]
            if vals:
                by_cell[c] = vals
        return cell_balanced_mean(by_cell)

    point = {k: cb_mean(k) for k in keys}
    boot = {k: np.empty(reps) for k in keys}
    # per-replicate boundary phi_star per (regime, scale) for the joint shift CI
    phis = sorted(set(float(p) for p in phi_grid))
    rep_star = {(rg, sc): np.full(reps, np.nan) for rg in regimes for sc in scales}
    for r in range(reps):
        resampled = {c: list(rng.choice(banks_in_cell[c], size=len(banks_in_cell[c]), replace=True))
                     if banks_in_cell[c] else [] for c in cells}
        for k in keys:
            boot[k][r] = cb_mean(k, resampled)
        for rg in regimes:
            for sc in scales:
                pts = [boot[(rg, sc, p)][r] for p in phis]
                ps = _pointcurve_phistar(phis, pts)
                rep_star[(rg, sc)][r] = ps if ps is not None else np.nan
    se = {k: (float(np.std(boot[k], ddof=1)) if reps > 1 else float("nan")) for k in keys}
    tmat = np.zeros((reps, len(keys)))
    for j, k in enumerate(keys):
        s = se[k] if se[k] > 1e-12 else 1e-12
        tmat[:, j] = np.abs(boot[k] - point[k]) / s
    crit = float(np.quantile(tmat.max(axis=1), 1 - alpha))
    per_key = {}
    for k in keys:
        lo, hi = point[k] - crit * se[k], point[k] + crit * se[k]
        per_key[k] = {"point": point[k], "se": se[k], "simult_lo": lo, "simult_hi": hi,
                      "supported_nonzero": bool(lo > 0 or hi < 0),
                      "n_banks": len(contrasts[k]), "n_cells": len(set(cell_of[b] for b in contrasts[k]))}
    # reported boundary per (regime, scale) from the simultaneous-band curve
    boundary = {}
    for rg in regimes:
        for sc in scales:
            curve = [(p, per_key[(rg, sc, p)]["point"], per_key[(rg, sc, p)]["simult_lo"],
                      per_key[(rg, sc, p)]["simult_hi"]) for p in phis]
            ps, cens = phi_star(curve)
            boundary[(rg, sc)] = {"phi_star": ps, "censoring_code": cens,
                                  "status": ("FINITE_SUPPORTED_CROSSING" if ps is not None else
                                             ("CENSORED_NO_CROSSING_SAME_SIGN" if cens == "no_crossing_same_sign_supported"
                                              else "INCONCLUSIVE_BAND_CONTAINS_ZERO_WIDELY"))}
    # boundary shift per scale from the joint bootstrap (static - active)
    shift = {}
    for sc in scales:
        a_ps = boundary[("active_decision_focused", sc)]["phi_star"]
        s_ps = boundary[("static_moe_no_probe", sc)]["phi_star"]
        both_finite = (a_ps is not None) and (s_ps is not None)
        if not both_finite:
            shift[sc] = {"shift_point": "NA", "shift_ci_lo": "NA", "shift_ci_hi": "NA",
                         "status": "INCONCLUSIVE_CENSORED", "margin": margin, "n_boot_finite": 0}
            continue
        diffs = rep_star[("static_moe_no_probe", sc)] - rep_star[("active_decision_focused", sc)]
        finite = diffs[np.isfinite(diffs)]
        if len(finite) < max(2, int(0.5 * reps)):
            shift[sc] = {"shift_point": s_ps - a_ps, "shift_ci_lo": "NA", "shift_ci_hi": "NA",
                         "status": "INCONCLUSIVE_CENSORED", "margin": margin, "n_boot_finite": int(len(finite))}
            continue
        lo = float(np.quantile(finite, alpha / 2)); hi = float(np.quantile(finite, 1 - alpha / 2))
        status = "SUPPORT" if lo >= margin else "FAIL"
        shift[sc] = {"shift_point": s_ps - a_ps, "shift_ci_lo": lo, "shift_ci_hi": hi,
                     "status": status, "margin": margin, "n_boot_finite": int(len(finite))}
    return {"per_key": per_key, "boundary": boundary, "shift": shift, "crit_maxt": crit,
            "family_size": len(keys), "reps": reps, "alpha": alpha, "seed": int(seed)}


def phi_star(curve):
    """First supported zero-crossing of a friction-response contrast curve.
    curve: sorted list of (phi, point, simult_lo, simult_hi). Returns (phi_star, censoring)."""
    curve = sorted(curve)
    signs = [(p, (lo > 0) - (hi < 0)) for p, _, lo, hi in curve]   # +1 supported>0, -1 supported<0, 0 straddles
    prev = None
    for i, (phi, pt, lo, hi) in enumerate(curve):
        s = (lo > 0) - (hi < 0)
        if prev is not None and prev[1] != 0 and s != 0 and prev[1] != s:
            return float((prev[0] + phi) / 2.0), "interior_crossing"
        if s != 0:
            prev = (phi, s)
    # no supported crossing in the grid
    first = curve[0]; last = curve[-1]
    if (first[2] > 0 and last[2] > 0) or (first[3] < 0 and last[3] < 0):
        return None, "no_crossing_same_sign_supported"
    return None, "right_censored_no_supported_crossing"
