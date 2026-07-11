"""assay-transfer — second assay: diffraction moving-peak (XRD-like), ENTIRELY different physics
and observable from the S(q) small-angle assay, built to test that the Auto-MRAD
pipeline is a general principle rather than an S(q) artifact.

Physics mapping (documented):
  * Latent state: cubic lattice parameter `a` (Angstrom). During a process
    (lithiation / heating) `a` evolves -> the (200) Bragg reflection at
    2theta*(a) = 2*asin(lambda/a) DRIFTS. Hidden per-episode trajectory
    (initial a, drift rate, transformation onset).
  * Twin ambiguity: TWO-REGION coexistence (peak SPLITS into a-rich/a-poor) vs a
    continuous SOLID SOLUTION (single peak). Distinguishable only by resolving the
    small peak splitting near 2theta* during the TRANSIENT transformation window;
    the split washes out under a coarse survey and after transformation completes.
  * Actions: cheap WIDE low-resolution survey vs expensive NARROW high-resolution
    window centred at a chosen 2theta; dose/time budget (few high-res resolves).

This mirrors the FC5 structure with a new forward (pseudo-Voigt peaks + background),
new latent, and new observable. The generic discovery descriptor library is reused
UNCHANGED -- the discovered coordinate must come out ~ 2theta*(a) with no XRD-
specific descriptor added.
"""
from __future__ import annotations
import math
import numpy as np
import torch

from mrad.discovery import DAction, Assay

LAMBDA = 1.5406          # Cu K-alpha (Angstrom)
A_LO, A_HI = 3.80, 4.20  # lattice-parameter range (Angstrom)
TWO_THETA_LO, TWO_THETA_HI = 40.0, 52.0   # degrees, brackets 2theta*(a) for (200)
NQ = 128
SPLIT_DA = 0.030         # +/- lattice split in the two-region state (Angstrom)
PV_ETA = 0.5             # pseudo-Voigt Gaussian/Lorentzian mix
PEAK_AMP = 1.0
BKG = 0.05
PI = math.pi


def bragg_2theta(a):
    """(200) reflection: d = a/2, 2theta = 2 asin(lambda/(2d)) = 2 asin(lambda/a)."""
    if torch.is_tensor(a):
        return torch.rad2deg(2.0 * torch.asin(torch.clamp(LAMBDA / a, max=0.999)))
    arr = np.asarray(a, dtype=float)
    out = np.degrees(2.0 * np.arcsin(np.clip(LAMBDA / arr, None, 0.999)))
    return float(out) if np.ndim(a) == 0 else out


# ---------------------------------------------------------------------------
# pseudo-Voigt forward (batched torch, fp64)
# ---------------------------------------------------------------------------

def _pseudo_voigt(x, x0, fwhm, eta=PV_ETA):
    """x [Q], x0 [N], fwhm scalar -> [N,Q] unit-height pseudo-Voigt."""
    dx = x[None, :] - x0[:, None]
    sg = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    gauss = torch.exp(-0.5 * (dx / sg) ** 2)
    hl = fwhm / 2.0
    lor = 1.0 / (1.0 + (dx / hl) ** 2)
    return eta * lor + (1.0 - eta) * gauss


def _xrd_intensity(x, centers, weights, fwhm):
    """Sum of pseudo-Voigt peaks. centers/weights: list of [N] tensors. -> [N,Q]."""
    out = torch.full((centers[0].shape[0], x.shape[0]), BKG, device=x.device, dtype=x.dtype)
    for c, w in zip(centers, weights):
        out = out + PEAK_AMP * w[:, None] * _pseudo_voigt(x, c, fwhm)
    return out


# ---------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------

def _twotheta_grid(n=30):
    """High-resolution NARROW windows centred across the 2theta* range. The window
    half-width (~0.7 deg) is comparable to the peak split so that only a window
    centred near 2theta* captures the splitting -> the discriminating ridge MOVES
    with 2theta*(a) (a wide window would see the split from anywhere -> immobile)."""
    grid = []
    for c in np.linspace(bragg_2theta(A_HI) + 0.3, bragg_2theta(A_LO) - 0.3, n):
        q = np.linspace(c - 0.7, c + 0.7, NQ)
        grid.append(DAction(coord=float(c), q_np=q, cost=3.0,
                            meta=dict(fwhm=0.12, count=400.0)))   # sharp, high count
    return grid


def _xrd_survey():
    q = np.linspace(TWO_THETA_LO, TWO_THETA_HI, NQ)
    return DAction(coord=0.5 * (TWO_THETA_LO + TWO_THETA_HI), q_np=q, cost=0.4,
                   meta=dict(fwhm=1.1, count=3.0))               # coarse, low count


# ---------------------------------------------------------------------------
# twin sampling: two-region (split) vs solid-solution (single)
# ---------------------------------------------------------------------------

def _xrd_propose(rng, n, device, dtype):
    a = rng.uniform(A_LO + 0.02, A_HI - 0.02, size=n)     # hidden lattice parameter
    return dict(a=torch.as_tensor(a, device=device, dtype=dtype),
                two_theta_star=bragg_2theta(np.asarray(a)))   # landmark (numpy)


def _noise_var(I, count, rel_floor=0.02):
    return torch.clamp(I / count + (rel_floor * I) ** 2, min=1e-12)


def _xrd_forward(z, side, a, device, dtype):
    x = a.q(device, dtype); fwhm = a.meta["fwhm"]
    aa = z["a"]
    tt = bragg_2theta(aa)                                  # [N] peak center
    if side == "plus":     # TWO-REGION: split into a-rich / a-poor
        c1 = bragg_2theta(aa - SPLIT_DA); c2 = bragg_2theta(aa + SPLIT_DA)
        half = torch.full_like(aa, 0.5)
        return _xrd_intensity(x, [c1, c2], [half, half], fwhm)
    # SOLID SOLUTION: single peak at 2theta*(a)
    one = torch.ones_like(aa)
    return _xrd_intensity(x, [tt], [one], fwhm)


def make_xrd_transient_assay():
    """The transient two-region/solid-solution twin (Stage-A mobile + Stage-B non-
    substitutable in the episode setting: the split is present only in a moving,
    transient window)."""
    g = _twotheta_grid()
    return Assay(name="xrd_transient", propose_batch=_xrd_propose, forward_batch=_xrd_forward,
                 action_grid=g, survey_action=_xrd_survey(),
                 landmark_batch=lambda z: np.asarray(z["two_theta_star"]),
                 coord_name="two_theta", coord_resolution=abs(g[0].coord - g[-1].coord) / len(g))


# static variant: identical observable, but the peak (and any split) is STATIC within
# an episode -> Stage-B substitutable (survey-then-park suffices). Same forward/twin;
# the difference lives in the EPISODE dynamics (below), so at the discovery level it
# reuses the same assay. Provided as a distinct registry name for clarity.
def make_xrd_static_assay():
    a = make_xrd_transient_assay(); a.name = "xrd_static"; return a


XRD_ASSAYS = {"xrd_transient": make_xrd_transient_assay, "xrd_static": make_xrd_static_assay}


# ---------------------------------------------------------------------------
# XRD episode simulator (for F-check dynamics + MRAD tracking evaluation)
# ---------------------------------------------------------------------------

class XRDConfig:
    H = 20                 # time steps
    N_RESOLVE = 4          # dose budget: high-res resolves per episode
    GRID = np.linspace(bragg_2theta(A_HI), bragg_2theta(A_LO), 48)   # 2theta* belief grid
    RES_FWHM = 0.12        # high-res window resolution
    SURVEY_FWHM = 1.1
    WIN_HALF = 0.6         # a resolve "captures" the peak if |center - 2theta*| < WIN_HALF


def sample_xrd_episode(seed, drift_frac, window, static=False):
    """Return dict(two_theta_star[H], split_live[H], onset). In the transient case
    the two-region SPLIT (the decision-relevant event) is present only in a moving
    window [onset, onset+window); a* drifts throughout. In the static case the peak
    (and split) is fixed for the whole episode."""
    rng = np.random.default_rng(seed)
    H = XRDConfig.H
    a0 = rng.uniform(A_LO + 0.03, A_HI - 0.03)
    if static:
        a_path = np.full(H, a0)
        onset = 0; live = np.ones(H, bool)
        return dict(two_theta_star=bragg_2theta(a_path), split_live=live, onset=onset,
                    a_path=a_path)
    sign = rng.choice([-1.0, 1.0])
    a_path = np.clip(a0 * (1 + sign * drift_frac * np.arange(H) / (H - 1)), A_LO, A_HI)
    onset = int(rng.integers(1, max(2, H - window)))
    live = np.array([(onset <= t < onset + window) for t in range(H)])
    return dict(two_theta_star=bragg_2theta(a_path), split_live=live, onset=onset,
                a_path=a_path)


def _resolve_captures(center, tt_star, split_live_t):
    """A high-res resolve at `center` identifies the two-region event iff the window
    sits on the moving peak WHILE the split is live."""
    return bool(split_live_t and abs(center - tt_star) < XRDConfig.WIN_HALF)


# --- belief filter over 2theta* (the discovered-coordinate tracker) ---

def _belief_init():
    return np.full(len(XRDConfig.GRID), -np.log(len(XRDConfig.GRID)))


def _belief_survey(logw, obs_center):
    # a coarse survey cannot resolve the SPLIT, but it DOES localize the peak
    # POSITION well (peaks are sharp features) -> a tight position likelihood.
    ll = -0.5 * ((XRDConfig.GRID - obs_center) / 0.35) ** 2
    logw = logw + ll; return logw - logw.max()


def _belief_resolve(logw, obs_center, hit):
    # a high-res resolve sharply localizes if it saw the peak; else mild down-weight nearby
    if hit:
        ll = -0.5 * ((XRDConfig.GRID - obs_center) / XRDConfig.RES_FWHM) ** 2
    else:
        ll = 0.5 * ((XRDConfig.GRID - obs_center) / (XRDConfig.RES_FWHM * 4)) ** 2
        ll = np.clip(ll, None, 0.0)
    logw = logw + ll; return logw - logw.max()


def _belief_drift(logw, frac=0.15):
    # diffuse the belief to model within-episode drift (simple blur)
    w = np.exp(logw - logw.max()); k = max(1, int(len(w) * frac * 0.1))
    w = np.convolve(w, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    return np.log(np.clip(w, 1e-12, None))


def _mode(logw):
    return float(XRDConfig.GRID[int(np.argmax(logw))])


# --- policies: each returns a list of (kind, center) actions over the episode ---

def _run_policy(ep, policy, seed):
    """Simulate one episode. A cheap coarse SURVEY localizes the peak POSITION (but
    not the split state); an expensive high-res RESOLVE detects the two-region split
    iff its window is on the peak AND the split is live. identified = captured the
    split >=1 time; coverage = frac of steps the chosen window was on-peak;
    captured_onset = captured the split during the live transformation window."""
    H = XRDConfig.H; tt = ep["two_theta_star"]; live = ep["split_live"]
    rng = np.random.default_rng(seed + 991)
    logw = _belief_init(); rl = XRDConfig.N_RESOLVE
    identified = False; captured_onset = False; covered = 0; errs = []
    for t in range(H):
        kind, center = policy(t, logw, rl, rng)
        if kind == "resolve" and rl > 0:
            rl -= 1
            hit = _resolve_captures(center, tt[t], live[t])
            logw = _belief_resolve(logw, center, hit)
            if hit:
                identified = True
                if live[t]:
                    captured_onset = True
        else:  # coarse survey observes the peak POSITION (not the split state)
            obs = tt[t] + rng.normal(0, 0.20)
            logw = _belief_survey(logw, obs)
        logw = _belief_drift(logw, frac=0.05)
        if abs(center - tt[t]) < XRDConfig.WIN_HALF:
            covered += 1
        errs.append(abs(center - tt[t]))
    return dict(identified=int(identified), coverage=covered / H,
                captured_onset=int(captured_onset), track_err=float(np.mean(errs)))


def pol_oracle(ep):
    """Knows the moving peak AND the live window; times its budget onto on-peak,
    live steps (upper bound on achievable capture)."""
    def _p(t, logw, rl, rng):
        if ep["split_live"][t] and rl > 0:
            return "resolve", float(ep["two_theta_star"][t])
        return "survey", float(ep["two_theta_star"][t])
    return _p


def pol_mrad():
    """Discovered-coordinate belief filter: survey to track the DRIFTING peak, then
    resolve at the current belief mode at EVENLY-SPREAD times so a resolve lands on-
    peak during the (hidden, moving) live window. Its edge over open-loop: continued
    tracking keeps the window ON-PEAK for every episode (not just those near a fixed
    centre), while the temporal spread covers the hidden onset."""
    res_steps = set(int(round(x)) for x in
                    np.linspace(3, XRDConfig.H - 2, XRDConfig.N_RESOLVE))
    def _p(t, logw, rl, rng):
        if t in res_steps and rl > 0:
            return "resolve", _mode(logw)
        return "survey", _mode(logw)
    return _p


def pol_survey_park():
    """Survey early to localize, then COMMIT to that fixed centre (park) and resolve
    on a schedule. Matches the oracle when the peak is static; drifts off-peak (and
    mistimes the transient) when it moves."""
    st = {"parked": None}
    def _p(t, logw, rl, rng):
        if t < 4:
            st["parked"] = _mode(logw)
            return "survey", st["parked"]
        c = st["parked"] if st["parked"] is not None else _mode(logw)
        if rl > 0 and (t - 4) % 3 == 0:
            return "resolve", c
        return "survey", c
    return _p


def pol_fixed(center):
    def _p(t, logw, rl, rng):
        return ("resolve" if rl > 0 and (t - 4) % 3 == 0 and t >= 4 else "survey"), float(center)
    return _p


def pol_mean_timed(center, t_resolve):
    def _p(t, logw, rl, rng):
        return ("resolve" if (t in t_resolve and rl > 0) else "survey"), float(center)
    return _p


def pol_periodic(center, period):
    def _p(t, logw, rl, rng):
        return ("resolve" if (t % period == 0 and rl > 0) else "survey"), float(center)
    return _p


def pol_random():
    def _p(t, logw, rl, rng):
        c = float(rng.uniform(XRDConfig.GRID.min(), XRDConfig.GRID.max()))
        return ("resolve" if rl > 0 and rng.random() < 0.3 else "survey"), c
    return _p


# ---------------------------------------------------------------------------
# bank evaluation: MRAD-style tracker vs oracle / open-loop family / random
# ---------------------------------------------------------------------------

def _episodes(seeds, drift, window, static):
    return {s: sample_xrd_episode(s, drift, window, static=static) for s in seeds}


def _best_fixed_center(eps, seeds):
    """Tune the single best fixed window centre on these seeds (open-loop rival)."""
    best_c, best_id = None, -1.0
    for c in np.linspace(XRDConfig.GRID.min(), XRDConfig.GRID.max(), 12):
        ids = [_run_policy(eps[s], pol_fixed(c), s)["identified"] for s in seeds]
        if np.mean(ids) > best_id:
            best_id, best_c = float(np.mean(ids)), float(c)
    return best_c


def run_xrd_bank(drift, window, seeds, static=False):
    """Run every policy on identical episodes. Returns per-policy metric means +
    per-episode records (for paired/bootstrap CI). MRAD uses the discovered-
    coordinate belief filter; open-loop rivals are tuned on the same seeds. The
    substitutability headroom = oracle − best open-loop (incl. survey-then-park)."""
    eps = _episodes(seeds, drift, window, static)
    t_res = [XRDConfig.H // 4, XRDConfig.H // 2, 3 * XRDConfig.H // 4, XRDConfig.H - 2]
    cfix = _best_fixed_center(eps, seeds)
    factories = {
        "oracle": lambda ep: pol_oracle(ep),
        "mrad": lambda ep: pol_mrad(),
        "survey_park": lambda ep: pol_survey_park(),
        "best_fixed": lambda ep: pol_fixed(cfix),
        "mean_timed": lambda ep: pol_mean_timed(cfix, t_res),
        "periodic": lambda ep: pol_periodic(cfix, 3),
        "random": lambda ep: pol_random(),
    }
    out = {}
    for name, fac in factories.items():
        recs = [_run_policy(eps[s], fac(eps[s]), s) for s in seeds]
        out[name] = dict(
            identified=float(np.mean([r["identified"] for r in recs])),
            coverage=float(np.mean([r["coverage"] for r in recs])),
            captured_onset=float(np.mean([r["captured_onset"] for r in recs])),
            track_err=float(np.mean([r["track_err"] for r in recs])),
            per_ep_id=[(s, 0, r["identified"]) for s, r in zip(seeds, recs)],
            per_ep_cov=[r["coverage"] for r in recs],
            per_ep_capture=[r["captured_onset"] for r in recs],
        )
    ol = max(out["survey_park"]["identified"], out["best_fixed"]["identified"],
             out["mean_timed"]["identified"], out["periodic"]["identified"])
    out["_headroom"] = out["oracle"]["identified"] - ol
    out["_best_ol_id"] = ol
    return out
