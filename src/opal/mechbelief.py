"""OPAL-G3 D2 three-dimensional mechanism belief + heterogeneous probes + decision-focused EVOI.

The mechanism coordinate is theta_b = (r_b, d_b, s_b):
  r = execution/process-noise ratio, d = normalized drift, s = substitutability.
Each registered probe measures ONE coordinate and updates ONLY that coordinate's posterior
(diagonal/factorized Gaussian; no cross-coordinate leakage unless a preregistered covariance
model says so). The feasible policy sees only noisy observations + registered metadata — never
the true coordinate, latent trajectory, outcome or oracle.

An observable-only, cross-fitted value model maps the coordinate posterior mean to per-K
success p_b(K). EVOI is the posterior-predictive expected gain in decision utility minus cost.
All parameters come from config; all randomness uses SHA-256-derived seeds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .governance import stable_seed

COORDS = ("r", "d", "s")
PROBE_TO_COORD = {"repeated_tracker_probe": "r", "temporal_probe": "d", "substitute_response_probe": "s"}
COORD_TO_GRID_KEY = {"r": "exec_process_ratio", "d": "normalized_drift", "s": "cell_substitutability"}


@dataclass
class MechBelief:
    """Factorized Gaussian posterior over (r,d,s). Each probe touches one coordinate. Partial-
    identification status and the registered support are DECLARED fields, preserved by copy() and
    serialization so a probe-updated belief never silently loses its partial-ID / support bounds."""
    mean: dict = field(default_factory=dict)
    var: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    partial_identified: dict = field(default_factory=lambda: {c: 0 for c in COORDS})
    support: dict = field(default_factory=dict)

    def copy(self):
        return MechBelief(dict(self.mean), dict(self.var), list(self.history),
                          dict(self.partial_identified), dict(self.support))

    def to_dict(self):
        return {"mean": dict(self.mean), "var": dict(self.var), "partial_identified": dict(self.partial_identified),
                "support": {k: list(v) for k, v in self.support.items()}}

    @classmethod
    def from_dict(cls, d):
        return cls(dict(d["mean"]), dict(d["var"]), [], dict(d.get("partial_identified", {})),
                   {k: list(v) for k, v in d.get("support", {}).items()})

    def update(self, coord: str, obs: float, obs_noise: float):
        """Conjugate Gaussian update of ONLY `coord`, clipped to the registered support if present.
        Both mean and variance move; more information never increases the variance."""
        if coord not in COORDS:
            raise ValueError(f"unknown coordinate {coord}")
        prec0 = 1.0 / max(self.var[coord], 1e-12)
        precn = 1.0 / max(obs_noise ** 2, 1e-12)
        pv = 1.0 / (prec0 + precn)
        pm = pv * (prec0 * self.mean[coord] + precn * obs)
        if coord in self.support:                       # keep the posterior mean inside registered support
            lo, hi = self.support[coord]; pm = min(max(pm, lo), hi)
        prior_m, prior_v = self.mean[coord], self.var[coord]
        self.mean[coord] = float(pm); self.var[coord] = float(pv)
        self.history.append({"coord": coord, "prior_mean": prior_m, "prior_var": prior_v,
                             "obs": obs, "obs_noise": obs_noise, "post_mean": float(pm), "post_var": float(pv)})
        return self

    def vector(self):
        return np.array([self.mean[c] for c in COORDS])


def _finite(x):
    return isinstance(x, (int, float)) and np.isfinite(x)


def prior_from_survey(features: dict, contract: dict) -> MechBelief:
    """Initialize the coordinate posterior from FEASIBLE survey features, BOUNDED to the registered
    coordinate support (never outcome-derived). r is partially identified by the tracker MA(1) ratio
    estimate; when the MA(1) is not identifiable (or the estimate is non-finite / out of registered
    support) we do NOT use the explosive point estimate — we fall back to the fleet prior with a
    wide-but-finite variance from the support, and flag partial identification. Missing information
    therefore raises uncertainty rather than appearing precise."""
    fp = contract["fleet_prior"]; fl = float(contract["prior_variance_floor"])
    sup = contract.get("coordinate_support", {"r": [0.1, 8.0], "d": [0.0, 3.0], "s": [0.0, 0.95]})
    r_lo, r_hi = sup["r"]; d_lo, d_hi = sup["d"]; s_lo, s_hi = sup["s"]
    wide_r = ((r_hi - r_lo) / 2.0) ** 2
    ratio = features.get("execution_noise_ratio_estimate", fp["r"])
    ci = features.get("execution_noise_ratio_ci_width", r_hi - r_lo)
    partial = float(features.get("noise_partially_identified", 0.0)) >= 0.5
    if partial or (not _finite(ratio)) or ratio < r_lo or ratio > r_hi:
        r_mean = float(fp["r"]); r_var = float(fp.get("r_var", wide_r)); r_partial = 1
    else:
        r_mean = float(min(max(ratio, r_lo), r_hi))
        r_var = float(min((0.5 * (ci if _finite(ci) else (r_hi - r_lo))) ** 2 + fl, wide_r)); r_partial = 0
    d_raw = fp["d"] + contract["trend_to_drift_gain"] * (features.get("trend_signal_norm", 0.0) - fp["trend_ref"])
    d_mean = float(min(max(d_raw if _finite(d_raw) else fp["d"], d_lo), d_hi)); d_var = float(fp["d_var"])
    s_mean = float(min(max(fp["s"], s_lo), s_hi)); s_var = float(fp["s_var"])
    return MechBelief(mean={"r": r_mean, "d": d_mean, "s": s_mean}, var={"r": r_var, "d": d_var, "s": s_var},
                      partial_identified={"r": r_partial, "d": 0, "s": 1},   # s unobserved at survey -> partially identified
                      support={"r": list(sup["r"]), "d": list(sup["d"]), "s": list(sup["s"])})


def probe_observe(coord_true: float, obs_noise: float, seed: int) -> float:
    """Noisy observation of ONE true coordinate component from the real system."""
    return float(coord_true + np.random.default_rng(seed).normal(0.0, obs_noise))


# ---- observable-only cross-fitted value model: coordinate posterior -> p(K) --------------
class CoordinateValueModel:
    """Ridge map (r,d,s) + intercept -> (p0, dS01, dS12). Trained ONLY on characterized
    development label banks; never sees evaluation outcomes. Prediction uncertainty is
    delta-method: residual + propagation of the coordinate POSTERIOR variance, so a probe
    that tightens a coordinate genuinely reduces downstream prediction uncertainty."""
    def __init__(self, beta, mu, sd, resid_sd, levels, expert_count=1, training_row_hash=""):
        self.beta = beta; self.mu = mu; self.sd = sd; self.resid_sd = resid_sd; self.levels = levels
        self.expert_count = int(expert_count); self.training_row_hash = training_row_hash

    @staticmethod
    def _design(V):
        return np.column_stack([np.ones(len(V)), V])

    @classmethod
    def fit(cls, coords, p0, dS01, dS12, penalty, levels, training_row_hash=""):
        V = np.asarray(coords, float); mu = V.mean(0); sd = V.std(0) + 1e-9
        Z = (V - mu) / sd; X = cls._design(Z)
        betas, rsd = {}, {}
        for name, y in (("p0", p0), ("dS01", dS01), ("dS12", dS12)):
            R = np.eye(X.shape[1]) * penalty; R[0, 0] = 0
            b = np.linalg.solve(X.T @ X + R, X.T @ np.asarray(y, float))
            betas[name] = b; rsd[name] = float(np.std(np.asarray(y, float) - X @ b))
        return cls(betas, mu, sd, rsd, levels, training_row_hash=training_row_hash)

    def _grad(self, name):
        """d(prediction)/d(raw coord_j) = beta_j / sd_j (standardized design)."""
        return np.array([self.beta[name][j + 1] / self.sd[j] for j in range(len(COORDS))])

    def predict_mean(self, vec):
        Z = (np.asarray(vec, float) - self.mu) / self.sd; X = self._design([Z])[0]
        p0 = float(X @ self.beta["p0"]); d01 = float(X @ self.beta["dS01"]); d12 = float(X @ self.beta["dS12"])
        return {0: float(np.clip(p0, 0, 1)), 1: float(np.clip(p0 + d01, 0, 1)), 2: float(np.clip(p0 + d01 + d12, 0, 1))}

    def predict_belief(self, belief):
        """Return (pk, unc) where unc propagates the coordinate posterior variance (delta method)."""
        pk = self.predict_mean(belief.vector())
        var_vec = np.array([belief.var[c] for c in COORDS])
        g_p0 = self._grad("p0"); g_d01 = self._grad("dS01")
        prop = float(np.sum((g_p0 + g_d01) ** 2 * var_vec))       # variance of (p0+dS01)-ish decision qty
        unc = float(np.sqrt(self.resid_sd["p0"] ** 2 + self.resid_sd["dS01"] ** 2 + prop))
        return pk, unc

    def predict_one(self, vec):
        """Mean-only prediction (fixed residual uncertainty); used where no belief is supplied."""
        pk = self.predict_mean(vec)
        return pk, float(np.sqrt(self.resid_sd["p0"] ** 2 + self.resid_sd["dS01"] ** 2))

    # ---- persistence + provenance -------------------------------------------
    def to_payload(self):
        return {"beta": {k: list(map(float, v)) for k, v in self.beta.items()},
                "mu": list(map(float, self.mu)), "sd": list(map(float, self.sd)),
                "resid_sd": {k: float(v) for k, v in self.resid_sd.items()}, "levels": list(self.levels),
                "expert_count": self.expert_count, "training_row_hash": self.training_row_hash}

    def save(self, path):
        import json
        from .governance import sha256_bytes
        payload = json.dumps(self.to_payload(), sort_keys=True).encode()
        from pathlib import Path
        Path(path).write_bytes(payload)
        return sha256_bytes(payload)

    @classmethod
    def load(cls, path):
        import json
        from pathlib import Path
        v = json.loads(Path(path).read_text())
        return cls({k: np.array(x) for k, x in v["beta"].items()}, np.array(v["mu"]), np.array(v["sd"]),
                   v["resid_sd"], v["levels"], v["expert_count"], v["training_row_hash"])


def crossfit_coordinate_value(rows, penalty, levels, seed, n_folds=5):
    """Grouped OOF per-K predictions from characterized coordinates (no bank predicts with a
    model trained on its own label). Returns (oof, frozen_model, fold_of)."""
    from .governance import stable_hash
    groups = [str(r["bank_id"]) for r in rows]
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    fold_of = {g: int(i % n_folds) for i, g in enumerate(rng.permutation(uniq))}
    coords = np.array([[r["r"], r["d"], r["s"]] for r in rows], float)
    p0 = np.array([r["p0"] for r in rows]); d01 = np.array([r["dS01"] for r in rows]); d12 = np.array([r["dS12"] for r in rows])
    oof = {0: np.full(len(rows), np.nan), 1: np.full(len(rows), np.nan), 2: np.full(len(rows), np.nan)}
    fold_models = {}
    for f in range(n_folds):
        tr = [i for i, r in enumerate(rows) if fold_of[str(r["bank_id"])] != f]
        te = [i for i, r in enumerate(rows) if fold_of[str(r["bank_id"])] == f]
        if not tr or not te:
            continue
        mdl = CoordinateValueModel.fit(coords[tr], p0[tr], d01[tr], d12[tr], penalty, levels)
        fold_models[f] = mdl
        for i in te:
            pk = mdl.predict_mean(coords[i])
            for k in levels:
                oof[k][i] = pk[k]
    frozen = CoordinateValueModel.fit(coords, p0, d01, d12, penalty, levels,
                                      training_row_hash=stable_hash([sorted(uniq), penalty]))
    return oof, frozen, fold_of, fold_models


def decision_utility(pk, unc, mode, phi, contract, levels, dec_map, v, z):
    """Best expected utility over K under the belief (shared with the reservation rule)."""
    from .commitment import commitment_ledger
    best = -1e18
    for k in levels:
        led = commitment_ledger(mode=mode, k_reserved=k, realized_decisions=int(dec_map.get(k, k)),
                                spot_units=0, phi=phi, contract=contract)
        eu = v * pk[k] - led["commitment_cost_scaled"] - float(contract["adaptive_decision_cost"]) * dec_map.get(k, k)
        best = max(best, eu - z * v * unc)
    return best


def probe_evoi_decision(belief, coord, obs_noise, value_model, mode, phi, contract, levels,
                        dec_map, v, z, mc, seed):
    """Posterior-predictive decision-focused EVOI of a probe on `coord`, in bounded utility currency:
      E_{Y}[ max_a E{U(a)|D,Y} ] - max_a E{U(a)|D}, with E{U} the PURE expected utility (no artificial
    LCB penalty inside the EU term — z is forced to 0 here; robustness is a separate reservation rule).
    EVOI is therefore bounded by the attainable downstream utility range (|v| + costs). Rejects
    non-finite posterior moments and negative MC estimates are reported (not converted to positive)."""
    if not (_finite(belief.mean[coord]) and _finite(belief.var[coord]) and belief.var[coord] >= 0):
        raise ValueError(f"non-finite/invalid posterior moment for {coord}: mean={belief.mean[coord]} var={belief.var[coord]}")
    pk0, _ = value_model.predict_belief(belief)
    base = decision_utility(pk0, 0.0, mode, phi, contract, levels, dec_map, v, 0.0)   # z=0 -> pure EU
    pred_sd = float(np.sqrt(belief.var[coord] + obs_noise ** 2))
    rng = np.random.default_rng(seed)
    ys = belief.mean[coord] + pred_sd * rng.standard_normal(mc)
    vals = np.empty(mc)
    for i, y in enumerate(ys):
        b2 = belief.copy(); b2.update(coord, float(y), obs_noise)
        pk, _u = value_model.predict_belief(b2)
        vals[i] = decision_utility(pk, 0.0, mode, phi, contract, levels, dec_map, v, 0.0)
    evoi = float(vals.mean() - base)
    if not np.isfinite(evoi):
        raise ValueError("non-finite EVOI")
    mc_se = float(vals.std(ddof=1) / np.sqrt(mc)) if mc > 1 else 0.0
    # THEORETICAL bound from the registered action set + complete cost contract: EVOI is bounded by
    # the attainable expected-utility RANGE. We VALIDATE (raise on material violation), never clip.
    u_range = _attainable_utility_range(mode, phi, contract, levels, dec_map, v)
    if abs(evoi) > u_range + 5.0 * (mc_se if np.isfinite(mc_se) else 0.0) + 1e-9:
        raise ValueError(f"EVOI {evoi:.4g} exceeds attainable utility bound {u_range:.4g} (beyond MC tolerance)")
    return evoi, mc_se


def _attainable_utility_range(mode, phi, contract, levels, dec_map, v):
    """Max attainable EU (success=1, cheapest action) minus min attainable EU (success=0, dearest)."""
    from .commitment import commitment_ledger
    eus_hi = []; eus_lo = []
    for k in levels:
        led = commitment_ledger(mode=mode, k_reserved=k, realized_decisions=int(dec_map.get(k, k)),
                                spot_units=0, phi=phi, contract=contract)
        cost = led["commitment_cost_scaled"] + float(contract["adaptive_decision_cost"]) * dec_map.get(k, k)
        eus_hi.append(v * 1.0 - cost); eus_lo.append(v * 0.0 - cost)
    return float(max(eus_hi) - min(eus_lo))
