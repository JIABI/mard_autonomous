"""OPAL Study 4P — descriptive public physical-system constructibility, shared layer.

Evidence role is ALWAYS ``DESCRIPTIVE_PUBLIC_PHYSICAL_SYSTEM_CONSTRUCTIBILITY``. This is NOT Study 4A, not a
causal policy-value or independent risk-control validation, and cannot claim OPAL beats fixed-K. The measurement
capacity K is an ARCHIVE-BACKED PREDICTIVE MEASUREMENT-CAPACITY PROXY (metadata-backed), never a physical
treatment. One named experiment CSV = one physical session; timestamp rows are repeated measurements and are
never independent units. Locked-evaluation suffixes are used ONLY for run-after descriptive evaluation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config" / "opal_study4p_public_physical_constructibility_v1.json"
AUDIT_DIR = ROOT / "external_data" / "ds03" / "derived" / "c4_c6_audit_v1"
EXTRACTED = ROOT / "external_data" / "ds03" / "raw" / "extracted"
REGISTRY = AUDIT_DIR / "OPAL_CAUSAL_CHAMBERS_TASK_REGISTRY_V2.csv"
MANIFEST = AUDIT_DIR / "OPAL_CAUSAL_CHAMBERS_SESSION_MANIFEST_V1.csv"
DECISION = ROOT / "governance" / "OPAL_DS03_C4_C6_AUDIT_AND_STUDY4A_DECISION_V1.json"
OUT = ROOT / "outputs" / "opal_study4p_public_physical_constructibility_v1"

EVIDENCE_ROLE = "DESCRIPTIVE_PUBLIC_PHYSICAL_SYSTEM_CONSTRUCTIBILITY"
ROLE_COLS = {"evidence_role": EVIDENCE_ROLE, "study4a": False, "causal_policy_value_eligible": False,
             "risk_control_claim_eligible": False, "confirmatory_eligible": False}
SENTINEL = -9999.0                       # Causal Chambers missing/flag sentinel


# ---------------------------------------------------------------- io + hashing
def load_config():
    return json.loads(CONFIG.read_text())


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def write_json(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=2, sort_keys=True, default=_default))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def write_csv(p, rows):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text(""); return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def tree_hash(root, patterns=("*",)):
    root = Path(root)
    files = {}
    if root.is_dir():
        for pat in patterns:
            for pth in sorted(root.rglob(pat)):
                if pth.is_file():
                    files[str(pth.relative_to(root))] = sha_file(pth)
    elif root.is_file():
        files[root.name] = sha_file(root)
    return {"n_files": len(files), "tree_sha256": sha_obj(files)}


# ---------------------------------------------------------------- registry / eligibility
def eligible_datasets(cfg):
    crit = cfg["eligibility_selection"]["criteria"]
    reg = read_csv(REGISTRY)
    out = []
    for r in reg:
        if (r["image_dataset"].lower() == str(crit["image_dataset"]).lower()
                and r["archive_md5_verified"] == crit["archive_md5_verified"]
                and r["c1_ordered"] == crit["c1_ordered"] and r["c2_two_probes"] == crit["c2_two_probes"]
                and r["c3_tracker_response"] == crit["c3_tracker_response"] and r["c5_reproducible"] == crit["c5_reproducible"]
                and r["study4a_scalar_score_constructible"].lower() == str(crit["study4a_scalar_score_constructible"]).lower()
                and r["final_status"].startswith(crit["final_status_prefix"])):
            out.append(r)
    return out


def image_datasets():
    return [r for r in read_csv(REGISTRY) if r["image_dataset"].lower() == "true"]


def sessions_by_dataset():
    man = read_csv(MANIFEST)
    by = {}
    for r in man:
        by.setdefault(r["dataset_id"], []).append(r)
    return by


# ---------------------------------------------------------------- data loading (read-only)
def load_session(dataset_id, relative_path):
    """Return (columns, ndarray[float]) for one session CSV. SENTINEL/-inf -> NaN."""
    p = EXTRACTED / dataset_id / relative_path
    with open(p, newline="") as f:
        rd = csv.reader(f)
        cols = next(rd)
        data = []
        for row in rd:
            vals = []
            for x in row:
                try:
                    v = float(x)
                    if v == SENTINEL or not math.isfinite(v):
                        v = np.nan
                except ValueError:
                    v = np.nan
                vals.append(v)
            data.append(vals)
    arr = np.array(data, dtype=float) if data else np.zeros((0, len(cols)))
    return cols, arr


def col_index(cols):
    return {c: i for i, c in enumerate(cols)}


# ---------------------------------------------------------------- mapping (metadata-only)
def chamber_mapping(cfg, chamber_type):
    return cfg["measurement_capacity_mapping"]["chambers"].get(chamber_type)


def resolve_mapping(cfg, dataset_id, chamber_type, cols):
    """Metadata-backed K mapping for a dataset, using only documented column roles (NOT outcomes). Returns a
    dict with per-K feature column lists + response, or mapping_status=MAPPING_NOT_DEFENSIBLE."""
    m = chamber_mapping(cfg, chamber_type)
    cset = set(cols)
    if not m:
        return {"mapping_status": "MAPPING_NOT_DEFENSIBLE", "reason": "no chamber documentation"}
    resp = m["response_column"]
    act = [c for c in m["actuator_state_columns"] if c in cset]
    p1 = [c for c in m["probe_family_1"]["columns"] if c in cset]
    p2 = [c for c in m["probe_family_2"]["columns"] if c in cset]
    if resp not in cset:
        return {"mapping_status": "MAPPING_NOT_DEFENSIBLE", "reason": "response column absent"}
    if not act:
        return {"mapping_status": "MAPPING_NOT_DEFENSIBLE", "reason": "no documented actuators present"}
    # two DISTINCT documented optional probe families are required for a defensible K mapping
    if len(p1) == 0 or len(p2) == 0:
        return {"mapping_status": "MAPPING_NOT_DEFENSIBLE", "reason": "fewer than two documented optional probe families present",
                "response_column": resp, "actuators": act, "probe_family_1": p1, "probe_family_2": p2}
    return {"mapping_status": "OK", "response_column": resp, "actuators": act,
            "probe_family_1_name": m["probe_family_1"]["name"], "probe_family_1": p1,
            "probe_family_2_name": m["probe_family_2"]["name"], "probe_family_2": p2}


def pilot_rows(n_rows):
    return int(min(500, max(100, math.floor(0.20 * n_rows))))


# ---------------------------------------------------------------- feature construction (row level, causal-in-time)
def _feature_matrix(cols, arr, mapping, k, lags):
    """Row-level design for predicting response[t+1] from info available at t. K0 = actuators + lagged response;
    K1 += probe_family_1; K2 += probe_family_1 & probe_family_2. Returns (X, y, feature_names, valid_mask)."""
    ci = col_index(cols)
    resp = arr[:, ci[mapping["response_column"]]]
    n = arr.shape[0]
    feat_cols = list(mapping["actuators"])
    if k >= 1:
        feat_cols = feat_cols + list(mapping["probe_family_1"])
    if k >= 2:
        feat_cols = feat_cols + list(mapping["probe_family_2"])
    base = np.column_stack([arr[:, ci[c]] for c in feat_cols]) if feat_cols else np.zeros((n, 0))
    lag_cols = []
    lag_names = []
    for L in lags:
        lg = np.full(n, np.nan)
        if L < n:
            lg[L:] = resp[:-L]
        lag_cols.append(lg); lag_names.append(f"resp_lag{L}")
    X_all = np.column_stack([base] + lag_cols) if lag_cols else base
    names = feat_cols + lag_names
    # target: next-step response
    y = np.full(n, np.nan)
    y[:-1] = resp[1:]
    valid = np.isfinite(y) & np.all(np.isfinite(X_all), axis=1)
    return X_all, y, names, valid


# ---------------------------------------------------------------- ridge (deterministic closed form)
def _fit_ridge(X, y, alpha):
    mu = X.mean(0); sd = X.std(0); sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    Xb = np.column_stack([np.ones(len(Xs)), Xs])
    p = Xb.shape[1]
    reg = alpha * np.eye(p); reg[0, 0] = 0.0
    beta = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
    return {"mu": mu, "sd": sd, "beta": beta}


def _predict(model, X):
    Xs = (X - model["mu"]) / model["sd"]
    return np.column_stack([np.ones(len(Xs)), Xs]) @ model["beta"]


class DatasetScorer:
    """Per-dataset frozen scorer family (same standardized ridge for all K). Fit on TRAIN rows; alpha selected on
    CALIBRATION (else a TRAIN time-holdout); robust response scale from TRAIN+CALIBRATION. LOCKED_EVALUATION is
    never touched here."""

    def __init__(self, cfg, dataset_id, chamber_type, mapping, train_sessions, calib_sessions):
        self.cfg = cfg; self.dataset_id = dataset_id; self.mapping = mapping
        self.lags = cfg["measurement_capacity_mapping"]["lags"]
        self.ks = [0, 1, 2]
        self.alphas = cfg["response_and_horizon"]["ridge_alpha_grid"]
        self.models = {}; self.alpha = {}
        self.fit_ok = True; self.reason = None
        resp_vals = []
        train_XY = {k: ([], []) for k in self.ks}
        calib_XY = {k: ([], []) for k in self.ks}
        feat_train = {}
        for (sess, bucket) in [(train_sessions, train_XY), (calib_sessions, calib_XY)]:
            for s in sess:
                cols, arr = load_session(dataset_id, s["relative_path"])
                ci = col_index(cols)
                if mapping["response_column"] in ci:
                    resp_vals.append(arr[:, ci[mapping["response_column"]]])
                for k in self.ks:
                    X, y, names, valid = _feature_matrix(cols, arr, mapping, k, self.lags)
                    if valid.sum() > 0:
                        bucket[k][0].append(X[valid]); bucket[k][1].append(y[valid])
                    feat_train[k] = names
        self.feature_names = feat_train
        rv = np.concatenate(resp_vals) if resp_vals else np.array([np.nan])
        rv = rv[np.isfinite(rv)]
        self.resp_scale = float(1.4826 * np.median(np.abs(rv - np.median(rv)))) if rv.size else 0.0
        if not np.isfinite(self.resp_scale) or self.resp_scale <= 0:
            self.resp_scale = float(np.std(rv)) if rv.size and np.std(rv) > 0 else 1.0
        # OOD ranges: per-response-summary-feature robust range on TRAIN pilots computed separately (see ood_ranges)
        for k in self.ks:
            Xl, yl = train_XY[k]
            if not Xl:
                self.fit_ok = False; self.reason = "no_finite_training_rows"; continue
            X = np.vstack(Xl); y = np.concatenate(yl)
            # alpha selection on calibration if available else last-20% time holdout of TRAIN
            Xc = np.vstack(calib_XY[k][0]) if calib_XY[k][0] else None
            yc = np.concatenate(calib_XY[k][1]) if calib_XY[k][1] else None
            best_a, best_l = self.alphas[0], np.inf
            for a in self.alphas:
                try:
                    if Xc is not None and len(Xc) >= 10:
                        m = _fit_ridge(X, y, a); loss = float(np.mean((_predict(m, Xc) - yc) ** 2))
                    else:
                        cut = max(1, int(0.8 * len(X)))
                        m = _fit_ridge(X[:cut], y[:cut], a); loss = float(np.mean((_predict(m, X[cut:]) - y[cut:]) ** 2)) if cut < len(X) else float(np.mean((_predict(m, X) - y) ** 2))
                except np.linalg.LinAlgError:
                    loss = np.inf
                if loss < best_l:
                    best_l, best_a = loss, a
            try:
                self.models[k] = _fit_ridge(X, y, best_a); self.alpha[k] = best_a
            except np.linalg.LinAlgError:
                self.fit_ok = False; self.reason = "prediction_fit_failure"
        # TRAIN pilot-feature ranges for OOD
        self.ood_ranges = self._train_pilot_feature_ranges(train_sessions + calib_sessions)

    def _train_pilot_feature_ranges(self, sessions):
        feats = []
        for s in sessions:
            cols, arr = load_session(self.dataset_id, s["relative_path"])
            pw = pilot_rows(arr.shape[0])
            if arr.shape[0] < pw:
                continue
            feats.append(pilot_summary(cols, arr[:pw], self.mapping))
        if not feats:
            return {}
        keys = feats[0].keys()
        rng = {}
        for kk in keys:
            v = np.array([f[kk] for f in feats if np.isfinite(f[kk])])
            if v.size:
                med = float(np.median(v)); mad = float(1.4826 * np.median(np.abs(v - med))) or float(np.std(v)) or 1.0
                rng[kk] = (med, mad if mad > 0 else 1.0)
        return rng

    def pilot_losses(self, cols, pilot_arr):
        """Frozen per-K normalized pilot rolling-origin next-step loss + per-row SE support."""
        out = {}
        for k in self.ks:
            if k not in self.models:
                out[k] = (np.nan, np.nan, 0); continue
            X, y, names, valid = _feature_matrix(cols, pilot_arr, self.mapping, k, self.lags)
            if valid.sum() < 5:
                out[k] = (np.nan, np.nan, int(valid.sum())); continue
            err2 = (_predict(self.models[k], X[valid]) - y[valid]) ** 2
            nl = float(np.mean(err2)) / (self.resp_scale ** 2)
            out[k] = (nl, err2 / (self.resp_scale ** 2), int(valid.sum()))
        return out


def pilot_summary(cols, pilot_arr, mapping):
    ci = col_index(cols)
    resp = pilot_arr[:, ci[mapping["response_column"]]]
    finite = resp[np.isfinite(resp)]
    n = len(resp)
    last = float(finite[-1]) if finite.size else np.nan
    med = float(np.median(finite)) if finite.size else np.nan
    mad = float(1.4826 * np.median(np.abs(finite - med))) if finite.size else np.nan
    if finite.size >= 2:
        t = np.arange(n)[np.isfinite(resp)]
        slope = float(np.polyfit(t, finite, 1)[0]) if t.size >= 2 and np.ptp(t) > 0 else 0.0
        ac = _lag1_autocorr(resp)
    else:
        slope, ac = np.nan, np.nan
    return {"last_finite_value": last, "median": med, "robust_scale_mad": mad, "linear_slope_over_time": slope,
            "lag1_autocorrelation": ac, "missingness_fraction": float(np.mean(~np.isfinite(resp))),
            "n_finite_pilot_observations": int(finite.size)}


def _lag1_autocorr(x):
    m = np.isfinite(x)
    if m.sum() < 3:
        return np.nan
    x2 = x[m]; x2 = x2 - x2.mean()
    denom = np.sum(x2 ** 2)
    return float(np.sum(x2[1:] * x2[:-1]) / denom) if denom > 0 else np.nan


# ---------------------------------------------------------------- action + fallback (pilot only)
def decide_action(scorer, cols, pilot_arr, suffix_ok, mapping_ok, ood_k):
    """Return dict: score, greedy_k, one_se_k, fallback (bool), fallback_reason, losses, se. Deterministic and
    strictly pilot-only. Any degeneracy -> fallback to K0."""
    res = {"selected_by_greedy": 0, "selected_by_one_se": 0, "fallback": True, "fallback_reason": None,
           "pilot_only_score": np.nan, "loss_K0": np.nan, "loss_K1": np.nan, "loss_K2": np.nan}
    if not mapping_ok:
        res["fallback_reason"] = "mapping_not_defensible"; return res
    if not scorer.fit_ok:
        res["fallback_reason"] = "prediction_fit_failure"; return res
    pw = pilot_arr.shape[0]
    if pw < 100:
        res["fallback_reason"] = "insufficient_pilot"; return res
    if any(c not in col_index(cols) for c in ([mapping_response(scorer)] + scorer.mapping["actuators"])):
        res["fallback_reason"] = "missing_mandatory_pilot_fields"; return res
    feats = pilot_summary(cols, pilot_arr, scorer.mapping)
    for kk, (med, mad) in scorer.ood_ranges.items():
        v = feats.get(kk)
        if v is None or not np.isfinite(v) or abs(v - med) > ood_k * mad:
            res["fallback_reason"] = "ood_pilot_features"; return res
    losses = scorer.pilot_losses(cols, pilot_arr)
    nl = {k: losses[k][0] for k in (0, 1, 2)}
    res["loss_K0"], res["loss_K1"], res["loss_K2"] = nl[0], nl[1], nl[2]
    if not np.isfinite(nl[0]) or not (np.isfinite(nl[1]) or np.isfinite(nl[2])):
        res["fallback_reason"] = "non_finite_score"; return res
    best_complex = min([k for k in (1, 2) if np.isfinite(nl[k])], key=lambda k: nl[k])
    res["pilot_only_score"] = float(nl[0] - nl[best_complex])
    # greedy over finite Ks, tie -> lower K
    finite_ks = [k for k in (0, 1, 2) if np.isfinite(nl[k])]
    res["selected_by_greedy"] = int(min(finite_ks, key=lambda k: (nl[k], k)))
    if not suffix_ok:
        res["fallback_reason"] = "insufficient_suffix"; res["selected_by_one_se"] = 0; return res
    # one-SE: session-level SE of the (K0 - bestK) loss difference from per-row squared errors
    e0 = losses[0][1]; ec = losses[best_complex][1]
    n = min(len(e0), len(ec))
    if n < 5:
        res["fallback_reason"] = "zero_or_degenerate_uncertainty"; return res
    diff = e0[:n] - ec[:n]
    se = float(np.std(diff, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    improvement = float(nl[0] - nl[best_complex])
    if not np.isfinite(se) or se <= 0:
        res["fallback_reason"] = "zero_or_degenerate_uncertainty"; return res
    if improvement <= 0:
        res["fallback_reason"] = "no_positive_pilot_only_improvement"; res["selected_by_one_se"] = 0; return res
    if improvement > se:
        res["selected_by_one_se"] = int(best_complex); res["fallback"] = False; res["fallback_reason"] = None
    else:
        res["selected_by_one_se"] = 0; res["fallback"] = True; res["fallback_reason"] = "no_positive_pilot_only_improvement"
    res["se"] = se
    return res


def mapping_response(scorer):
    return scorer.mapping["response_column"]


# ---------------------------------------------------------------- suffix descriptive evaluation
def suffix_predictive(scorer, cols, suffix_arr, k):
    """Descriptive run-after evaluation: predict the response over the locked suffix using the frozen K model.
    Returns MAE, RMSE, normalized_predictive_loss."""
    if k not in scorer.models:
        return {"suffix_predictive_MAE": np.nan, "suffix_predictive_RMSE": np.nan, "normalized_predictive_loss": np.nan, "n": 0}
    X, y, names, valid = _feature_matrix(cols, suffix_arr, scorer.mapping, k, scorer.lags)
    if valid.sum() < 5:
        return {"suffix_predictive_MAE": np.nan, "suffix_predictive_RMSE": np.nan, "normalized_predictive_loss": np.nan, "n": int(valid.sum())}
    pred = _predict(scorer.models[k], X[valid]); err = pred - y[valid]
    mae = float(np.mean(np.abs(err))); rmse = float(math.sqrt(np.mean(err ** 2)))
    nl = float(np.mean(err ** 2)) / (scorer.resp_scale ** 2)
    return {"suffix_predictive_MAE": mae, "suffix_predictive_RMSE": rmse, "normalized_predictive_loss": nl, "n": int(valid.sum())}


# ---------------------------------------------------------------- prefix-only deployment isomorphism
def perturb_suffix(cols, arr, pilot_n, rng, mapping):
    """Return a copy whose SUFFIX response + probe values are permuted/replaced. Pilot prefix is byte-identical."""
    a = arr.copy()
    ci = col_index(cols)
    touch = [mapping["response_column"]] + list(mapping.get("probe_family_1", [])) + list(mapping.get("probe_family_2", []))
    for c in touch:
        if c in ci and a.shape[0] > pilot_n:
            seg = a[pilot_n:, ci[c]].copy()
            perm = rng.permutation(len(seg))
            a[pilot_n:, ci[c]] = seg[perm] + rng.normal(0, 1.0, size=len(seg))
    return a


# ---------------------------------------------------------------- session-cluster bootstrap
def session_bootstrap_ci(values_by_session, resamples, seed, level=0.95):
    """Percentile CI of the mean of a session-level statistic; resampling unit is the session."""
    vals = np.array([v for v in values_by_session if np.isfinite(v)], float)
    if vals.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n_sessions": 0}
    rng = np.random.default_rng(seed)
    n = len(vals)
    means = np.array([vals[rng.integers(0, n, n)].mean() for _ in range(resamples)])
    a = (1 - level) / 2
    return {"mean": float(vals.mean()), "lo": float(np.quantile(means, a)), "hi": float(np.quantile(means, 1 - a)),
            "n_sessions": int(n)}
