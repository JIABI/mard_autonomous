"""N1 — offline auto-discovery of the decision-sufficient ridge coordinate.
GPU-BATCHED (torch) implementation. See module docstring history for the science.

Device/RNG invariants (non-negotiable, enforced by tests/test_discovery_gpu.py):
  * all random draws come from SEEDED CPU generators (numpy default_rng / torch
    CPU Generator), then move to `device`. No device-native RNG anywhere that
    affects which pairs are proposed/accepted.
  * fp64 for all forward/chi2/Delta computation on any device.
  * batched: one forward call per (round, action); no python loops over pairs or
    (inside the hot path) over actions beyond the small action grid.
  * the sparse forward-selection regression (Step 3 fit) stays on CPU/numpy so it
    is bit-identical across devices.

Delta(a; z+, z-) = ||F_a(z+) - F_a(z-)||^2_{Sigma_a^-1} / c(a).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import torch

import mrad.scenarios.saxs_forward as fc
import mrad.scenarios.saxs_transient as pp
from mrad import forward as FWD
from mrad import latent as LAT

EPS = 1e-12
PI = math.pi


# ---------------------------------------------------------------------------
# device helpers
# ---------------------------------------------------------------------------

def resolve_device(spec: str = "auto") -> torch.device:
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        return torch.device("cuda")
    # auto: cuda -> cpu. (MPS is intentionally excluded: it has no fp64, which
    # the scientific invariant requires.)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# torch physics (mirror of scripts.scenarios.saxs_forward, batched + fp64)
# ---------------------------------------------------------------------------

def _sphere_ff_t(q: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """q [Q], R [N] -> [N, Q] sphere form factor squared."""
    x = torch.clamp(R[:, None] * q[None, :], min=1e-6)
    return (3.0 * (torch.sin(x) - x * torch.cos(x)) / x ** 3) ** 2


def _resolution_smear_t(q: torch.Tensor, I: torch.Tensor, frac: float) -> torch.Tensor:
    """Gaussian q-resolution smear. I [N, Q] -> [N, Q]. W [Q,Q] row-normalized."""
    if frac <= 0:
        return I
    sig = frac * q
    dq = q[None, :] - q[:, None]
    W = torch.exp(-0.5 * (dq / sig[:, None]) ** 2)
    W = W / W.sum(dim=1, keepdim=True)
    return I @ W.t()


def _interacting_intensity_t(q, R, qstar, A, frac_s, scale, bkg):
    """Batched S(q) intensity. q [Q]; R scalar float; qstar [N]; A [N] or scalar.
    Mirrors fc.interacting_intensity exactly (per-element)."""
    sig = frac_s * qstar                                        # [N]
    if not torch.is_tensor(A):
        A = torch.full_like(qstar, float(A))
    S = 1.0 + A[:, None] * torch.exp(-(q[None, :] - qstar[:, None]) ** 2
                                     / (2.0 * sig[:, None] ** 2))   # [N,Q]
    P = _sphere_ff_t(q, torch.full_like(qstar, float(R)))       # [N,Q]
    V = (4.0 / 3.0) * PI * float(R) ** 3
    return scale * V ** 2 * P * S + bkg


# ---------------------------------------------------------------------------
# Action abstraction
# ---------------------------------------------------------------------------

@dataclass
class DAction:
    coord: float
    q_np: np.ndarray
    cost: float
    meta: dict = field(default_factory=dict)

    def q(self, device, dtype):
        return torch.as_tensor(self.q_np, device=device, dtype=dtype)


def _noise_var_t(I, count, rel_floor=0.02):
    return torch.clamp(I / count + (rel_floor * I) ** 2, min=1e-12)


# ---------------------------------------------------------------------------
# Assay registry (batched)
# ---------------------------------------------------------------------------

@dataclass
class Assay:
    name: str
    propose_batch: Callable[[np.random.Generator, int, torch.device, torch.dtype], dict]
    forward_batch: Callable[[dict, str, DAction, torch.device, torch.dtype], torch.Tensor]
    action_grid: List[DAction]
    survey_action: DAction
    landmark_batch: Callable[[dict], Optional[np.ndarray]]
    coord_name: str
    coord_resolution: float


def delta_batch(assay, zp, zm, a, device, dtype):
    """Delta over a batch of pairs at one action -> [N]."""
    Ip = assay.forward_batch(zp, "plus", a, device, dtype)
    Im = assay.forward_batch(zm, "minus", a, device, dtype)
    var = _noise_var_t(0.5 * (Ip + Im), a.meta.get("count", pp.RESOLVE_COUNT),
                       a.meta.get("rel_floor", 0.02))
    return (((Ip - Im) ** 2) / var).sum(dim=1) / max(a.cost, 1e-9)      # [N]


def chi2_survey_batch(assay, zp, zm, device, dtype):
    a = assay.survey_action
    Ip = assay.forward_batch(zp, "plus", a, device, dtype)
    Im = assay.forward_batch(zm, "minus", a, device, dtype)
    var = _noise_var_t(0.5 * (Ip + Im), a.meta.get("count", pp.SURVEY_COUNT),
                       a.meta.get("rel_floor", 0.02))
    return (((Ip - Im) ** 2) / var).sum(dim=1) / Ip.shape[1]            # [N] per-dof


# ---- S(q) assay -------------------------------------------------------------

def _sq_qcenter_grid(n=24):
    grid = []
    for qc in np.linspace(pp.QC_LO, pp.QC_HI, n):
        q = np.linspace(max(1e-3, qc * 0.85), qc * 1.15, fc.NQ)
        grid.append(DAction(coord=float(qc), q_np=q, cost=pp.RESOLVE_COUNT / 100.0,
                            meta=dict(res=pp.RESOLVE_RES, count=pp.RESOLVE_COUNT)))
    return grid


def _sq_survey():
    q = np.linspace(0.008, 0.085, fc.NQ)
    return DAction(coord=0.04, q_np=q, cost=pp.SURVEY_COUNT / 100.0,
                   meta=dict(res=pp.SURVEY_RES, count=pp.SURVEY_COUNT))


def _sq_propose(rng, n, device, dtype):
    # seeded CPU draws, then move to device
    qsp = rng.uniform(pp.QC_LO, pp.QC_HI, size=n)
    qsm = rng.uniform(pp.QC_LO, pp.QC_HI, size=n)
    return dict(qstar_plus=torch.as_tensor(qsp, device=device, dtype=dtype),
                qstar_minus=torch.as_tensor(qsm, device=device, dtype=dtype),
                landmark=qsp)


def _sq_forward(z, side, a, device, dtype):
    q = a.q(device, dtype)
    if side == "plus":
        return _resolution_smear_t(q, _interacting_intensity_t(
            q, fc.R_TRUE, z["qstar_plus"], fc.A_PEAK, fc.FRAC_S, fc.SCALE, fc.BKG), a.meta["res"])
    return _resolution_smear_t(q, _interacting_intensity_t(
        q, fc.R_TRUE, z["qstar_minus"], 0.0, fc.FRAC_S, fc.SCALE, fc.BKG), a.meta["res"])


def make_sq_assay(name):
    return Assay(name=name, propose_batch=_sq_propose, forward_batch=_sq_forward,
                 action_grid=_sq_qcenter_grid(), survey_action=_sq_survey(),
                 landmark_batch=lambda z: np.asarray(z["landmark"]),
                 coord_name="q_center", coord_resolution=(pp.QC_HI - pp.QC_LO) / 24.0)


# ---- distractor assay (peak removed; only R varies) -------------------------

def _ff_propose(rng, n, device, dtype):
    # R restricted to [25,55] so the first form-factor minimum q_min=4.49/R lands in
    # [0.082, 0.18] -- a wide, single-order band. (A broader R range lets the argmax
    # Delta jump between form-factor ORDERS, scrambling the a*<->1/R map; confining to
    # the first-minimum locus keeps the ridge a clean R-tracker, corr(a*,4.49/R)~0.99.)
    Rp = rng.uniform(25, 55, size=n); Rm = rng.uniform(25, 55, size=n)
    return dict(R_plus=torch.as_tensor(Rp, device=device, dtype=dtype),
                R_minus=torch.as_tensor(Rm, device=device, dtype=dtype))


def _ff_forward(z, side, a, device, dtype):
    q = a.q(device, dtype)
    R = z["R_plus"] if side == "plus" else z["R_minus"]
    # sphere (A=0), scale/bkg fixed -> only R differs
    P = _sphere_ff_t(q, R)
    V = (4.0 / 3.0) * PI * R ** 3
    return _resolution_smear_t(q, fc.SCALE * V[:, None] ** 2 * P + fc.BKG, a.meta["res"])


def _ffmin_survey():
    # WIDE survey q-range so the form-factor minimum (q_min=4.49/R in [0.082,0.18]) is
    # visible to the descriptors, but COARSE resolution keeps R+ ~= R- survey-
    # indistinguishable. Without the wide range the ridge sits off the survey window
    # and the discovered coordinate saturates.
    q = np.linspace(0.02, 0.28, fc.NQ)
    return DAction(coord=0.10, q_np=q, cost=pp.SURVEY_COUNT / 100.0,
                   meta=dict(res=pp.SURVEY_RES, count=pp.SURVEY_COUNT))


def _ffmin_qcenter_grid(n=24, qc_lo=0.075, qc_hi=0.20):
    """q grid confined to the FIRST form-factor-minimum band (q_min=4.49/R for
    R in [25,55]). Confining to a single order keeps a* a clean R-tracker while still
    giving a wide dynamic range (a*~0.082-0.18), so the ridge is genuinely mobile."""
    grid = []
    for qc in np.linspace(qc_lo, qc_hi, n):
        q = np.linspace(max(1e-3, qc * 0.85), qc * 1.15, fc.NQ)
        grid.append(DAction(coord=float(qc), q_np=q, cost=pp.RESOLVE_COUNT / 100.0,
                            meta=dict(res=pp.RESOLVE_RES, count=pp.RESOLVE_COUNT)))
    return grid


def make_distractor_assay():
    """Form-factor-minimum distractor. Adjudication (results/discovery/adjudication)
    showed this is NOT a null control: removing the S(q) peak leaves the sphere
    first minimum q_min=4.49/R as a genuine R-tracking MOBILE ridge. Landmark = R_bar
    (survey-indistinguishability forces R+~=R-). It passes Stage A (mobile+sufficient)
    but is expected to FAIL Stage B (R static within an episode -> survey-then-park)."""
    _g = _ffmin_qcenter_grid()
    return Assay(name="distractor_ffmin", propose_batch=_ff_propose, forward_batch=_ff_forward,
                 action_grid=_g, survey_action=_ffmin_survey(),
                 landmark_batch=lambda z: 0.5 * (z["R_plus"].cpu().numpy() + z["R_minus"].cpu().numpy()),
                 coord_name="q_center", coord_resolution=(_g[-1].coord - _g[0].coord) / 24.0)


# ---- fixed-peak distractor (STAGE-A-IMMOBILE null control) -------------------
# A peak at a FIXED q location with a hidden, varying AMPLITUDE. Same survey/resolve
# mechanism as the S(q) assays (coarse survey resolution smears the peak away ->
# survey-indistinguishable; sharp resolve -> distinguishable), but because the peak
# NEVER MOVES, the best action is pinned at q_fixed regardless of the hidden param:
# the ridge is IMMOBILE -> Stage-A reject. This is the clean mobility negative
# control (a pure global-scale difference cannot be survey-hidden under our smearing/
# floor-limited noise, so amplitude-at-fixed-location is used instead).
Q_FIXED_PEAK = 0.033


def _fixedpeak_propose(rng, n, device, dtype):
    Ap = rng.uniform(0.35, 0.9, size=n)         # hidden peak amplitude (varies)
    return dict(amp=torch.as_tensor(Ap, device=device, dtype=dtype))


def _fixedpeak_forward(z, side, a, device, dtype):
    q = a.q(device, dtype)
    n = z["amp"].shape[0]
    qstar = torch.full((n,), Q_FIXED_PEAK, device=device, dtype=dtype)
    A = z["amp"] if side == "plus" else torch.zeros_like(z["amp"])
    return _resolution_smear_t(q, _interacting_intensity_t(
        q, fc.R_TRUE, qstar, A, fc.FRAC_S, fc.SCALE, fc.BKG), a.meta["res"])


def make_scale_distractor_assay():
    return Assay(name="fixed_peak_distractor", propose_batch=_fixedpeak_propose,
                 forward_batch=_fixedpeak_forward, action_grid=_sq_qcenter_grid(),
                 survey_action=_sq_survey(), landmark_batch=lambda z: None,
                 coord_name="q_center", coord_resolution=(pp.QC_HI - pp.QC_LO) / 24.0)


# ---- contrast-matching assay ------------------------------------------------

# NOTE: contrast actions delegate to FWD.intensity, which samples q on a LOGSPACE
# grid (actions.Action.q_grid). q_np MUST mirror that grid exactly so descriptors
# (which read q_np) align with the forward's actual sample positions.
def _cm_logq(q_lo, q_hi, n=fc.NQ):
    return np.logspace(np.log10(q_lo), np.log10(q_hi), n)


def _cm_contrast_grid(n=16):
    q = _cm_logq(1e-2, 1.2e-1)
    return [DAction(coord=float(c), q_np=q, cost=1.0, meta=dict(res=0.05, count=300.0))
            for c in np.linspace(0.0, 6.5, n)]


def _cm_survey():
    q = _cm_logq(3e-3, 2e-1)
    return DAction(coord=3.0, q_np=q, cost=0.3, meta=dict(res=0.4, count=20.0))


def _cm_propose(rng, n, device, dtype):
    g = torch.Generator().manual_seed(int(rng.integers(0, 2 ** 31)))  # seeded CPU gen
    thp = LAT.sample("core_shell_sphere", n, g, torch.device("cpu"), dtype)
    thm = LAT.sample("polydisperse_sphere", n, g, torch.device("cpu"), dtype)
    return dict(theta_plus=thp.to(device=device),
                theta_minus=thm.to(device=device),
                landmark=thp[:, 3].cpu().numpy())    # shell SLD = matching contrast


def _cm_forward(z, side, a, device, dtype):
    model = "core_shell_sphere" if side == "plus" else "polydisperse_sphere"
    theta = z["theta_plus"] if side == "plus" else z["theta_minus"]
    act = FWD.Action(contrast_sld=a.coord, q_lo=float(a.q_np[0]), q_hi=float(a.q_np[-1]),
                     n_q=len(a.q_np), counting_time=a.meta["count"])
    return FWD.intensity(model, theta, act, device=device, dtype=dtype, resolution=a.meta["res"])


def make_contrast_assay():
    return Assay(name="contrast_matching", propose_batch=_cm_propose, forward_batch=_cm_forward,
                 action_grid=_cm_contrast_grid(), survey_action=_cm_survey(),
                 landmark_batch=lambda z: np.asarray(z["landmark"]),
                 coord_name="contrast", coord_resolution=6.5 / 16.0)


ASSAYS = {
    "contrast_matching": make_contrast_assay,
    "fixed_peak_distractor": make_scale_distractor_assay,
    "hidden_qstar_accumulation": lambda: make_sq_assay("hidden_qstar_accumulation"),
    "dose_limited_transient": lambda: make_sq_assay("dose_limited_transient"),
    "distractor_ffmin": make_distractor_assay,
}


# ---------------------------------------------------------------------------
# Descriptors (batched torch; computed on survey difference curves)
# ---------------------------------------------------------------------------

DESCRIPTOR_NAMES = ["q_peak_absdiff", "q_centroid_absdiff", "q_centroid_diff2",
                    "q_peak_plus", "q_centroid_plus", "spectral_width_absdiff",
                    "log_diff_energy", "Rg_plus", "Rg_minus", "Rg_mean", "Rg_diff"]


def _rg_from_curve_batch(q, I):
    """Guinier Rg proxy from low-q slope of ln I vs q^2. I [N,Q] -> [N]."""
    thr = torch.quantile(q, 0.35)
    lo = q < thr
    if int(lo.sum()) < 3:
        return torch.zeros(I.shape[0], device=I.device, dtype=I.dtype)
    x = (q[lo] ** 2)                                            # [L]
    y = torch.log(torch.clamp(I[:, lo], min=1e-30))            # [N,L]
    xm = x.mean(); ym = y.mean(dim=1, keepdim=True)
    slope = ((x - xm)[None, :] * (y - ym)).sum(dim=1) / ((x - xm) ** 2).sum()
    return torch.sqrt(torch.clamp(-3.0 * slope, min=0.0))


def descriptors_batch(assay, zp, zm, device, dtype) -> np.ndarray:
    a = assay.survey_action; q = a.q(device, dtype)
    Fp = assay.forward_batch(zp, "plus", a, device, dtype)
    Fm = assay.forward_batch(zm, "minus", a, device, dtype)
    dF = Fp - Fm; ad = dF.abs() + EPS                          # [N,Q]
    d = {}
    d["q_peak_absdiff"] = q[ad.argmax(dim=1)]
    d["q_centroid_absdiff"] = (q[None, :] * ad).sum(1) / ad.sum(1)
    d["q_centroid_diff2"] = (q[None, :] * dF ** 2).sum(1) / (dF ** 2 + EPS).sum(1)
    d["q_peak_plus"] = q[Fp.argmax(dim=1)]
    d["q_centroid_plus"] = (q[None, :] * Fp).sum(1) / (Fp.sum(1) + EPS)
    c = d["q_centroid_absdiff"]
    d["spectral_width_absdiff"] = torch.sqrt(torch.clamp(
        (q[None, :] ** 2 * ad).sum(1) / ad.sum(1) - c ** 2, min=0.0))
    d["log_diff_energy"] = torch.log((dF ** 2).sum(1) + EPS)
    d["Rg_plus"] = _rg_from_curve_batch(q, torch.clamp(Fp, min=1e-30))
    d["Rg_minus"] = _rg_from_curve_batch(q, torch.clamp(Fm, min=1e-30))
    d["Rg_mean"] = 0.5 * (d["Rg_plus"] + d["Rg_minus"])
    d["Rg_diff"] = d["Rg_plus"] - d["Rg_minus"]
    M = torch.stack([d[k] for k in DESCRIPTOR_NAMES], dim=1)   # [N, n_desc]
    return M.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Step 1: batched twin sampling
# ---------------------------------------------------------------------------

def _eval_batch(assay, zp, zm, device, dtype):
    """Return (chi2_survey [N], deltas [N, A], argmax [N], maxdelta [N]) — batched."""
    cs = chi2_survey_batch(assay, zp, zm, device, dtype)
    deltas = torch.stack([delta_batch(assay, zp, zm, a, device, dtype)
                          for a in assay.action_grid], dim=1)   # [N, A]
    mx, am = deltas.max(dim=1)
    return cs, deltas, am, mx


def _index_batch(z: dict, idx: torch.Tensor) -> dict:
    out = {}
    for k, v in z.items():
        if torch.is_tensor(v):
            out[k] = v[idx]
        elif isinstance(v, np.ndarray):
            out[k] = v[idx.cpu().numpy()]
        else:
            out[k] = v
    return out


def sample_twins_batched(assay, n_target, tau_survey, tau_resolve, rng, *,
                         batch_pairs, max_rounds, device, dtype):
    acc = {"zp": None, "zm": None, "deltas": [], "a_star_idx": [], "a_star_coord": [],
           "max_delta": [], "landmark": [], "descriptors": []}
    accepted_zp, accepted_zm = [], []
    tries = 0; n_survey_ok = 0; n_resolve_ok = 0; accept_traj = []
    coords = np.array([a.coord for a in assay.action_grid])
    rounds = 0
    while len(acc["a_star_coord"]) < n_target and rounds < max_rounds:
        rounds += 1; tries += batch_pairs
        zp = assay.propose_batch(rng, batch_pairs, device, dtype)
        zm = zp  # S(q)/distractor put both sides in one dict; contrast too
        cs, deltas, am, mx = _eval_batch(assay, zp, zp, device, dtype)
        survey_ok = cs <= tau_survey
        resolve_ok = mx >= tau_resolve
        n_survey_ok += int(survey_ok.sum()); n_resolve_ok += int(resolve_ok.sum())
        keep = (survey_ok & resolve_ok)
        accept_traj.append(float(keep.float().mean()))
        if int(keep.sum()) == 0:
            continue
        idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
        lm = assay.landmark_batch(zp)
        desc = descriptors_batch(assay, _index_batch(zp, idx), _index_batch(zp, idx), device, dtype)
        for jj, i in enumerate(idx.tolist()):
            acc["deltas"].append(deltas[i].detach().cpu().numpy().tolist())
            acc["a_star_idx"].append(int(am[i]))
            acc["a_star_coord"].append(float(coords[int(am[i])]))
            acc["max_delta"].append(float(mx[i]))
            acc["landmark"].append(None if lm is None else float(lm[i]))
            acc["descriptors"].append(desc[jj].tolist())
    # truncate to exactly n_target (proposal order) for cross-config determinism
    for k in ("deltas", "a_star_idx", "a_star_coord", "max_delta", "landmark", "descriptors"):
        acc[k] = acc[k][:n_target]
    twins = [dict(deltas=acc["deltas"][i], a_star_idx=acc["a_star_idx"][i],
                  a_star_coord=acc["a_star_coord"][i], max_delta=acc["max_delta"][i],
                  landmark=acc["landmark"][i], descriptors=acc["descriptors"][i])
             for i in range(len(acc["a_star_coord"]))]
    stats = dict(tries=tries, rounds=rounds, accepted=len(twins),
                 accept_rate=len(twins) / max(1, tries),
                 survey_pass_rate=n_survey_ok / max(1, tries),
                 resolve_pass_rate=n_resolve_ok / max(1, tries),
                 tau_survey=tau_survey, tau_resolve=tau_resolve,
                 accept_traj=accept_traj[:20])
    return twins, stats


# ---------------------------------------------------------------------------
# Step 3-4: discovery + sufficiency (regression on CPU/numpy: device-invariant)
# ---------------------------------------------------------------------------

def _fit_sparse(X, y, k):
    from itertools import combinations
    n, p = X.shape
    if k == 0:
        return [], np.array([]), float(np.mean(y)), 0.0
    best = None
    for combo in combinations(range(p), k):
        Xs = X[:, combo]; A = np.hstack([Xs, np.ones((n, 1))])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        ss = 1 - np.sum((y - pred) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-12)
        if best is None or ss > best[3]:
            best = (list(combo), coef[:-1], coef[-1], ss)
    return best


def _rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def _rank_corr(x, y):
    rx, ry = _rank(x), _rank(y)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _ridge_map(eta_tr, a_tr, eta_eval, deg=2):
    """r_phi: flexible 1-D map from the discovered coordinate eta to the ridge action
    a*. Poly of degree<=2 so it can express reciprocal/curved laws (e.g. a* ~ 4.49/R
    while eta ~ Rg ~ R). Fit on train, applied on eval. h_psi (the linear descriptor
    coordinate) and r_phi (this map) are the two pieces of Step 3 kept separate."""
    eta_tr = np.nan_to_num(np.asarray(eta_tr, float), nan=0.0, posinf=0.0, neginf=0.0)
    eta_eval = np.nan_to_num(np.asarray(eta_eval, float), nan=0.0, posinf=0.0, neginf=0.0)
    s = float(np.std(eta_tr))
    if s < 1e-9 or len(eta_tr) < 3:
        return np.full(len(eta_eval), float(np.mean(a_tr)))
    m = float(np.mean(eta_tr))
    deg = int(min(deg, max(1, len(eta_tr) - 1)))
    zt = np.clip((eta_tr - m) / s, -10, 10)
    ze = np.clip((eta_eval - m) / s, -10, 10)
    try:
        c = np.polyfit(zt, a_tr, deg)
    except np.linalg.LinAlgError:
        c = np.polyfit(zt, a_tr, 1)
    return np.polyval(c, ze)


def discover(assay, twins, rng):
    n = len(twins); idx = rng.permutation(n); cut = int(0.7 * n); tr, te = idx[:cut], idx[cut:]
    X = np.nan_to_num(np.array([t["descriptors"] for t in twins], float),
                      nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array([t["a_star_coord"] for t in twins])
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-9; Xn = (X - mu) / sd
    coords = np.array([a.coord for a in assay.action_grid])

    def suff_for_pred(pred_te):
        num = []; den = []
        for j, ti in enumerate(te):
            t = twins[ti]; ai = int(np.argmin(np.abs(coords - pred_te[j])))
            num.append(t["deltas"][ai]); den.append(t["max_delta"])
        return float(np.sum(num) / max(np.sum(den), 1e-12))

    out = {"n_train": len(tr), "n_test": len(te)}
    const_coord = float(y[tr].mean())
    out["d0"] = dict(suff=suff_for_pred(np.full(len(te), const_coord)), coord=const_coord, features=[])
    etas = {}          # h_psi output per dimension
    ridge_all = {}     # r_phi(eta) over all twins (for mobility / scatter)
    for d in (1, 2):
        if d == 1:
            # rank-correlation feature selection: pick the single descriptor most
            # MONOTONICALLY related to a* (handles reciprocal laws like a*~1/R that
            # a linear R2 selector misses); r_phi then supplies the nonlinear shape.
            rcs = [abs(_rank_corr(Xn[tr, j], y[tr])) for j in range(Xn.shape[1])]
            j = int(np.argmax(rcs)); fsel = [j]; eta_all = Xn[:, j].copy()
            feats = [DESCRIPTOR_NAMES[j]]; r2 = float(rcs[j]); coef = [1.0]; intercept = 0.0
        else:
            fsel, coef, intercept, r2 = _fit_sparse(Xn[tr], y[tr], d)   # h_psi (linear combo)
            eta_all = Xn[:, fsel] @ coef + intercept
            feats = [DESCRIPTOR_NAMES[i] for i in fsel]; coef = coef.tolist()
        pred_te = _ridge_map(eta_all[tr], y[tr], eta_all[te])          # r_phi
        out[f"d{d}"] = dict(suff=suff_for_pred(pred_te), r2_train=r2,
                            features=feats, coef=coef, intercept=float(intercept))
        etas[d] = eta_all
        ridge_all[d] = _ridge_map(eta_all[tr], y[tr], eta_all)

    lms = np.array([t["landmark"] if t["landmark"] is not None else np.nan for t in twins])
    if np.isfinite(lms).sum() > 3 and 1 in etas:
        m = np.isfinite(lms); out["corr_eta_landmark_d1"] = float(np.corrcoef(etas[1][m], lms[m])[0, 1])
    else:
        out["corr_eta_landmark_d1"] = None
    if 1 in etas:
        out["eta_d1"] = etas[1].tolist()
        out["landmarks"] = [None if not np.isfinite(x) else float(x) for x in lms]
    out["chosen_d"] = (0 if out["d0"]["suff"] >= 0.8 else
                       (1 if out["d1"]["suff"] >= 0.8 else
                        (2 if out["d2"]["suff"] >= 0.8 else None)))
    if 1 in ridge_all:
        r_eta = np.clip(ridge_all[1], coords.min(), coords.max())
        out["mobility"] = float(np.std(r_eta) / max(assay.coord_resolution, 1e-9))
    else:
        out["mobility"] = 0.0
    return out


def admission_verdict(disc, n_twins):
    if n_twins < 10:
        return "NOT_ADMITTED_no_twin_family"
    if disc["d0"]["suff"] >= 0.8:
        return "NOT_ADMITTED_ridge_immobile"
    if disc.get("chosen_d") in (1, 2) and disc["mobility"] >= 1.0:
        return "ADMITTED_mobile_ridge"
    return "NOT_ADMITTED_no_sufficient_coordinate"


def run_assay(assay_name, *, n_target=500, tau_survey=3.0, tau_resolve=100.0,
              batch_pairs=8192, max_rounds=200, seed=0, smoke=False,
              device="auto", dtype=torch.float64):
    assay = ASSAYS[assay_name]()
    dev = resolve_device(device) if isinstance(device, str) else device
    rng = np.random.default_rng(seed)
    if smoke:
        n_target = 30; batch_pairs = 512; max_rounds = 40
    twins, tstats = sample_twins_batched(
        assay, n_target, tau_survey, tau_resolve, rng,
        batch_pairs=batch_pairs, max_rounds=max_rounds, device=dev, dtype=dtype)
    result = dict(assay=assay_name, coord_name=assay.coord_name, device=str(dev),
                  dtype=str(dtype), twin_stats=tstats, n_twins=len(twins))
    if len(twins) >= 8:
        disc = discover(assay, twins, rng)
        result["discovery"] = disc
        result["admission"] = admission_verdict(disc, len(twins))
    else:
        result["discovery"] = None
        result["admission"] = admission_verdict({}, len(twins))
    return result


# ---------------------------------------------------------------------------
# equivalence helper (used by tests/test_discovery_gpu.py)
# ---------------------------------------------------------------------------

def eval_fixed_batch(assay_name, n_pairs, seed, device, dtype=torch.float64,
                     tau_survey=3.0, tau_resolve=100.0):
    """Run Step-1 evaluation on a FIXED proposed batch (no acceptance loop) and
    return the device-independent decision tensors + descriptors for equivalence
    checking across devices."""
    assay = ASSAYS[assay_name]()
    dev = resolve_device(device) if isinstance(device, str) else device
    rng = np.random.default_rng(seed)
    z = assay.propose_batch(rng, n_pairs, dev, dtype)
    cs, deltas, am, mx = _eval_batch(assay, z, z, dev, dtype)
    accept = ((cs <= tau_survey) & (mx >= tau_resolve))
    desc = descriptors_batch(assay, z, z, dev, dtype)
    return dict(chi2_survey=cs.detach().cpu().numpy(),
                argmax=am.detach().cpu().numpy(),
                max_delta=mx.detach().cpu().numpy(),
                accept=accept.detach().cpu().numpy(),
                descriptors=desc)
