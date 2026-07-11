"""real-replay — real-data OPEN-LOOP replay (the NMI gate).

Dataset interface FIRST, acquisition second. A generic loader for
    frames[T, Q] + q_axis[Q] + timestamps[T] + metadata
with plug-in normalization. Because full frames were recorded, windowed
acquisition is emulated EXACTLY as a counterfactual -> this is OPEN-LOOP replay,
NOT a closed-loop intervention (stated plainly wherever results are reported).

Replay analyses:
  1. landmark existence: extract q*(t); drift magnitude vs measurement resolution
  2. admission on real data: mobility + substitutability under emulated windowed
     acquisition; a DYNAMIC segment -> ADMIT, a STATIC control segment -> REJECT
  3. tracking replay: MRAD-style tracker vs best-fixed / mean-timed / periodic /
     random at a matched budget; coverage + event capture + tracking error,
     bootstrap CI over time-blocks
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

DATA_DIR = Path("data/real")


# ---------------------------------------------------------------------------
# dataset container + loaders + normalization
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    frames: np.ndarray          # [T, Q] intensity
    q: np.ndarray               # [Q] scattering axis (2theta or q)
    t: np.ndarray               # [T] timestamps
    meta: dict = field(default_factory=dict)

    @property
    def T(self): return self.frames.shape[0]

    @property
    def Q(self): return self.frames.shape[1]


def normalize(frames, mode="area"):
    """Plug-in normalization. 'area' (per-frame integral), 'max', or 'none'."""
    f = np.asarray(frames, float)
    if mode == "area":
        s = f.sum(axis=1, keepdims=True); s[s == 0] = 1.0; return f / s
    if mode == "max":
        s = f.max(axis=1, keepdims=True); s[s == 0] = 1.0; return f / s
    return f


def load_npz(path, norm="area") -> Dataset:
    """Generic loader: an .npz with keys frames,q,t (+ optional metadata json)."""
    d = np.load(path, allow_pickle=True)
    meta = {}
    mp = Path(path).with_suffix(".meta.json")
    if mp.exists():
        meta = json.loads(mp.read_text())
    return Dataset(frames=normalize(d["frames"], norm), q=d["q"], t=d["t"], meta=meta)


def find_dataset() -> Path | None:
    """Return the first usable dataset dropped into data/real/, else None."""
    if not DATA_DIR.exists():
        return None
    for p in sorted(DATA_DIR.glob("*.npz")):
        try:
            d = np.load(p, allow_pickle=True)
            if all(k in d for k in ("frames", "q", "t")) and d["frames"].shape[0] >= 50:
                return p
        except Exception:
            continue
    return None


def make_synthetic(path, T=120, Q=256, seed=0):
    """A SYNTHETIC stand-in dataset (clearly labelled) so the pipeline is runnable
    without the real download: a Bragg-like peak that is flat (pre-reaction), then
    drifts during a transformation, then plateaus. Used ONLY for wiring; the real-
    data claim requires a real dataset dropped into data/real/ (see DATASET_NEEDED)."""
    rng = np.random.default_rng(seed)
    q = np.linspace(2.0, 3.0, Q)                       # 1/Angstrom
    t = np.arange(T, dtype=float)
    qstar = np.empty(T)
    pre, react = T // 3, T // 3
    qstar[:pre] = 2.55                                  # static pre-reaction plateau
    qstar[pre:pre + react] = np.linspace(2.55, 2.75, react)   # drifting transformation
    qstar[pre + react:] = 2.75                          # static post-transformation plateau
    frames = np.zeros((T, Q))
    for i in range(T):
        fwhm = 0.02 + (0.01 if pre <= i < pre + react else 0.0)  # slight broadening in reaction
        sg = fwhm / 2.355
        frames[i] = np.exp(-0.5 * ((q - qstar[i]) / sg) ** 2)
        frames[i] += 0.03 + 0.01 * rng.standard_normal(Q)       # background + noise
    frames = np.clip(frames, 0, None)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, frames=frames, q=q, t=t)
    Path(path).with_suffix(".meta.json").write_text(json.dumps(
        {"SYNTHETIC": True, "note": "wiring stand-in, not real data",
         "qstar_true": qstar.tolist(), "pre": pre, "react": react}, indent=2))
    return path


# ---------------------------------------------------------------------------
# 1. landmark extraction + ridge mobility
# ---------------------------------------------------------------------------

def extract_qstar(ds: Dataset, qlo=None, qhi=None):
    """Peak trajectory q*(t) by intensity-weighted centroid in a q-band, with a
    robustness fallback to argmax. Returns q*(t) [T] and per-frame peak height."""
    q = ds.q; f = ds.frames
    lo = 0 if qlo is None else int(np.searchsorted(q, qlo))
    hi = len(q) if qhi is None else int(np.searchsorted(q, qhi))
    qb = q[lo:hi]; fb = np.clip(f[:, lo:hi], 0, None)
    # centroid around the argmax to avoid background bias
    amax = fb.argmax(axis=1)
    qstar = np.empty(ds.T); height = np.empty(ds.T)
    for i in range(ds.T):
        j = amax[i]; k0, k1 = max(0, j - 8), min(len(qb), j + 9)
        w = fb[i, k0:k1]; qstar[i] = float(np.sum(qb[k0:k1] * w) / max(w.sum(), 1e-9))
        height[i] = float(fb[i].max())
    return qstar, height


def mobility_stat(qstar, q_axis):
    """Ridge-mobility on real data: peak drift range vs measurement resolution
    (q-bin spacing). mobility = drift_range / resolution."""
    res = float(np.median(np.diff(q_axis)))
    drift = float(np.ptp(qstar))
    return dict(drift_range=drift, resolution=res, mobility=drift / max(res, 1e-12),
                qstar_min=float(qstar.min()), qstar_max=float(qstar.max()))


def segment(qstar, kind="dynamic", frac=0.34):
    """Return (lo,hi) frame indices for the most DYNAMIC contiguous segment (max
    |dq*/dt|) or a STATIC control segment (min |dq*/dt|, e.g. a plateau)."""
    T = len(qstar); w = max(4, int(frac * T))
    grad = np.abs(np.gradient(qstar))
    scores = [grad[i:i + w].mean() for i in range(T - w + 1)]
    idx = int(np.argmax(scores) if kind == "dynamic" else np.argmin(scores))
    return idx, idx + w


# ---------------------------------------------------------------------------
# 2 & 3. emulated windowed acquisition + policies (open-loop replay)
# ---------------------------------------------------------------------------

@dataclass
class ReplayConfig:
    win_half: float = 0.02       # emulated ROI window half-width (1/A) ~ detector ROI
    n_resolve: int = 4           # dose budget: high-res resolves per segment
    capture_tol: float = 0.015   # window "on peak" if |center - q*| < tol


def _blocks(lo, hi, k=8):
    """Contiguous time-block splits for bootstrap CI over the segment [lo,hi)."""
    edges = np.linspace(lo, hi, k + 1).astype(int)
    return [(edges[i], edges[i + 1]) for i in range(k) if edges[i + 1] > edges[i]]


def _run_replay_policy(qstar, lo, hi, policy, cfg, seed):
    """Emulated windowed acquisition over segment [lo,hi). Counterfactual: full
    frames exist, so we score whether the chosen window WOULD have contained q*(t).
    Returns per-step on-peak flags (for consistent block bootstrap), event_capture
    (on-peak during the steepest-drift onset), and mean tracking error."""
    rng = np.random.default_rng(seed + 7)
    T = hi - lo; qs = qstar[lo:hi]
    grad = np.abs(np.gradient(qs)); onset = int(np.argmax(grad))   # transformation onset
    res_steps = set(int(round(x)) for x in np.linspace(1, T - 1, cfg.n_resolve))
    onset_region = set(range(max(0, onset - 1), min(T, onset + 2)))
    belief = float(qs[0]); on_step = np.zeros(T); errs = []; rl = cfg.n_resolve
    onset_on = []
    for i in range(T):
        kind, center = policy(i, belief, rl, res_steps, rng)
        if kind == "resolve" and rl > 0:
            rl -= 1
        # a cheap survey localizes the peak POSITION well (tight tracking); the belief
        # follows the drift with little lag (a resolve step also observes position)
        belief = 0.3 * belief + 0.7 * (qs[i] + rng.normal(0, cfg.win_half * 0.5))
        on = float(abs(center - qs[i]) < cfg.win_half)
        on_step[i] = on
        if i in onset_region:
            onset_on.append(on)
        errs.append(abs(center - qs[i]))
    # event capture = the window was ON-PEAK through the transformation onset (the
    # fastest oxidation-state swing) -- robust to exact resolve timing; tracking
    # policies stay on-peak there, a fixed window parked at the plateau median misses it
    captured = int(np.mean(onset_on) > 0.5) if onset_on else 0
    return dict(on_step=on_step, coverage=float(on_step.mean()),
                event_capture=captured, track_err=float(np.mean(errs)))


def _pol_mrad(cfg):
    def _p(i, belief, rl, res_steps, rng):
        return ("resolve" if i in res_steps and rl > 0 else "survey"), belief
    return _p


def _pol_fixed(center):
    def _p(i, belief, rl, res_steps, rng):
        return ("resolve" if i in res_steps and rl > 0 else "survey"), center
    return _p


def _pol_meantimed(center, res_steps_fixed):
    def _p(i, belief, rl, res_steps, rng):
        return ("resolve" if i in res_steps_fixed and rl > 0 else "survey"), center
    return _p


def _pol_periodic(center, period):
    def _p(i, belief, rl, res_steps, rng):
        return ("resolve" if i % period == 0 and rl > 0 else "survey"), center
    return _p


def _pol_random(qlo, qhi):
    def _p(i, belief, rl, res_steps, rng):
        return ("resolve" if rl > 0 and rng.random() < 0.3 else "survey"), float(rng.uniform(qlo, qhi))
    return _p


def replay_segment(qstar, lo, hi, cfg: ReplayConfig, seed=0):
    """Run MRAD-style tracker vs open-loop family over [lo,hi) with bootstrap-over-
    time-blocks CIs on coverage & event capture. Returns per-policy metrics + the
    MRAD-minus-best-open-loop margins with CIs."""
    qs = qstar[lo:hi]
    cfix = float(np.median(qs))                     # best fixed window ~ median peak
    T = hi - lo
    res_steps_fixed = set(int(round(x)) for x in np.linspace(1, T - 1, cfg.n_resolve))
    pols = {
        "mrad": _pol_mrad(cfg),
        "best_fixed": _pol_fixed(cfix),
        "mean_timed": _pol_meantimed(cfix, res_steps_fixed),
        "periodic": _pol_periodic(cfix, max(2, T // cfg.n_resolve)),
        "random": _pol_random(float(qs.min()), float(qs.max())),
    }
    # block bootstrap uses the SINGLE run's per-step on-peak flags, partitioned into
    # contiguous time-blocks (consistent with the reported coverage; no re-init).
    blocks = _blocks(0, T, k=min(8, max(3, T // 4)))
    per = {}
    for name, pol in pols.items():
        r = _run_replay_policy(qstar, lo, hi, pol, cfg, seed)
        blk_cov = [float(r["on_step"][a:b].mean()) for (a, b) in blocks]
        per[name] = dict(coverage=r["coverage"], event_capture=r["event_capture"],
                         track_err=r["track_err"], block_coverage=blk_cov)

    def _boot_ci(vals, ref, n=2000, sd=0):
        rng = np.random.default_rng(sd); v = np.asarray(vals) - np.asarray(ref)
        bs = [rng.choice(v, len(v), replace=True).mean() for _ in range(n)]
        return float(v.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))

    ol_names = ["best_fixed", "mean_timed", "periodic", "random"]
    best_ol = max(ol_names, key=lambda n: per[n]["coverage"])
    margin, lo_ci, hi_ci = _boot_ci(per["mrad"]["block_coverage"], per[best_ol]["block_coverage"])
    return dict(cfix=cfix, best_ol=best_ol, per_policy=per,
                mrad_coverage_margin=dict(mean=margin, ci_lo=lo_ci, ci_hi=hi_ci),
                mrad_beats_all_coverage=all(
                    per["mrad"]["coverage"] >= per[n]["coverage"] for n in ol_names),
                mrad_beats_all_capture=all(
                    per["mrad"]["event_capture"] >= per[n]["event_capture"] for n in ol_names))
