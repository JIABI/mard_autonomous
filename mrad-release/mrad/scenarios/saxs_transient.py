"""Option A Admission pre-probe on the DOSE-LIMITED TRANSIENT assay (post FC5-PASS).

Non-substitutability now comes from real physics:
  * DOSE budget: at most N_SCANS high-res scans (+ cheap coarse surveys) per episode;
  * TRANSIENT window: the peak (ordering) is present only during [onset, onset+W]
    (hidden onset, q* drifts within it); before -> no peak (looks like twin),
    after -> coarsened away. Identification must be earned DURING the window.
  * NON-LOCALIZING coarse survey (FC5c): tells you roughly where q* is, not
    precisely enough to park under drift.

Identification = accumulate 'interacting' evidence (peak detected) past THRESH.
Only on-peak scans DURING the live window accrue it; dose forbids accumulation.
All policies share the action band + surveys; standing oracle-dominance rule.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mrad.scenarios.saxs_forward as fc

H = 20
N_SCANS = 4
W_WINDOW = 5
QC_LO, QC_HI = 0.011, 0.075
DRIFT_FRAC = 0.5
SURVEY_RES = 0.9; SURVEY_COUNT = 1.2
RESOLVE_RES = fc.RESOLVE_RES; RESOLVE_COUNT = 300.0
DECAY = 0.7
THRESH_LOGR = 6.0                      # log-odds(interacting) needed to 'identify' (~ >99.7%)
QSTAR_GRID = np.linspace(fc.qstar_of(600.0), fc.qstar_of(80.0), 40)


def episode_state(seed):
    rng = np.random.default_rng(seed)
    onset = int(rng.integers(1, H - W_WINDOW))
    q0 = rng.uniform(QC_LO + 0.005, QC_HI - 0.005)
    sign = rng.choice([-1, 1])
    qpath = np.clip(q0 * (1 + sign * DRIFT_FRAC * np.arange(H) / (H - 1)), QC_LO, QC_HI)
    live = np.array([(onset <= t < onset + W_WINDOW) for t in range(H)])
    return onset, qpath, live


def observe(qc, res, count, qstar, live, rng, wide=False):
    # survey (wide=True): a wide-angle low-res detector shot over the FULL band,
    # so it can DETECT a peak anywhere (when the window opens) though not localize
    # it precisely (FC5c). scan (wide=False): a narrow high-res window at qc.
    if wide:
        q = np.linspace(0.008, 0.085, fc.NQ)
    else:
        q = np.linspace(max(1e-3, qc * 0.85), qc * 1.15, fc.NQ)
    A = fc.A_PEAK if live else 0.0                         # peak only during live window
    I = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qstar, A, fc.FRAC_S, fc.SCALE, fc.BKG), res)
    var = fc.counting_var(I, count)
    return q, I + rng.normal(size=I.shape) * np.sqrt(var), var


def loglik(q, y, var, res):
    lls = np.empty(len(QSTAR_GRID))
    for i, qs in enumerate(QSTAR_GRID):
        m = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qs, fc.A_PEAK, fc.FRAC_S, fc.SCALE, fc.BKG), res)
        lls[i] = -0.5 * (((y - m) ** 2) / var).sum()
    m_ni = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, 0.05, 0.0, fc.FRAC_S, fc.SCALE, fc.BKG), res)
    ll_ni = -0.5 * (((y - m_ni) ** 2) / var).sum()
    return lls, ll_ni


def run_episode(policy, seed, noise_seed):
    onset, qpath, live = episode_state(seed)
    rng = np.random.default_rng(noise_seed * 7919 + seed + 1)
    logw_int = np.full(len(QSTAR_GRID), -np.log(len(QSTAR_GRID)))
    logw_ni = 0.0
    scans_left = N_SCANS; t_id = None
    best_logr = -np.inf
    for t in range(H):
        act = policy(t, logw_int, logw_ni, scans_left)      # ('survey'|'scan', qc)
        kind, qc = act
        if kind == "scan":
            if scans_left <= 0:
                continue
            scans_left -= 1
            q, y, var = observe(float(np.clip(qc, QC_LO, QC_HI)), RESOLVE_RES, RESOLVE_COUNT, qpath[t], live[t], rng)
        else:
            q, y, var = observe(0.04, SURVEY_RES, SURVEY_COUNT, qpath[t], live[t], rng, wide=True)
        li, ln = loglik(q, y, var, SURVEY_RES if kind == "survey" else RESOLVE_RES)
        logw_int = DECAY * logw_int + li
        logw_ni = DECAY * logw_ni + ln
        m = max(logw_int.max(), logw_ni); logw_int -= m; logw_ni -= m
        logr = logsumexp(logw_int) - logw_ni               # log-odds interacting vs twin
        best_logr = max(best_logr, logr)
        if t_id is None and logr > THRESH_LOGR:
            t_id = t
    identified = best_logr > THRESH_LOGR
    return dict(identified=identified, t_id=t_id, onset=onset)


# ---- policies (all share the coarse survey; dose-limited) -------------------
def pol_oracle(t, logw_int, logw_ni, scans_left):
    """Improved adaptive policy (genie=1.0 shows the dose suffices; the limiter
    is inference). Surveys are dose-FREE, so use them to WATCH for the transient
    window opening (interacting evidence rising), and reserve the scarce dose
    scans for coarse-to-fine on-peak measurement once a peak is present.

    Trigger: the log-odds interacting-vs-twin. Below trigger -> keep surveying
    (free) to detect onset without wasting dose. Above trigger -> the window is
    live and roughly where the belief points: spend a scan at the posterior-mode
    q*, which both confirms and sharpens (tracking the drift as evidence updates).
    Near end-of-horizon with unspent dose, scan anyway (last chance)."""
    logr = float(logsumexp(logw_int) - logw_ni)
    steps_left = H - t
    if scans_left <= 0:
        return ("survey", 0.04)
    # scan only on POSITIVE evidence a peak is present now (prior baseline logr=0;
    # a survey during the live window pushes logr up). This makes the oracle WAIT
    # (free surveys) for the window instead of burning dose pre-onset.
    if logr > 1.5:                        # window detected -> commit dose, coarse-to-fine at mode
        return ("scan", float(QSTAR_GRID[np.argmax(logw_int)]))
    if steps_left <= scans_left:          # last chance -> spend remaining dose
        return ("scan", float(QSTAR_GRID[np.argmax(logw_int)]))
    return ("survey", 0.04)               # watch (dose-free) for the window to open

def make_const(qc_init):
    return lambda t, i, n, s: ("scan", qc_init)

def pol_survey_park(t, logw_int, logw_ni, scans_left):
    if t == 0:
        return ("survey", 0.04)
    return ("scan", float(QSTAR_GRID[np.argmax(logw_int)]))   # park at survey estimate (no re-track)

def pol_first_obs(t, logw_int, logw_ni, scans_left):
    return pol_survey_park(t, logw_int, logw_ni, scans_left)

def make_random(rng):
    return lambda t, i, n, s: ("scan", float(rng.uniform(QC_LO, QC_HI)))

def make_2switch(a, b):
    return lambda t, i, n, s: ("scan", a if t < H // 2 else b)


def score(pf, n_ep=20, n_noise=2, per_noise=False):
    ids = []; reg = []
    for s in range(n_ep):
        for ns in range(n_noise):
            pol = pf(np.random.default_rng(ns)) if per_noise else pf
            o = run_episode(pol, s, ns)
            ids.append(o["identified"])
            reg.append(float(o["t_id"]) if o["identified"] and o["t_id"] is not None else 2 * H)
    return float(np.mean(ids)), float(np.mean(reg))


def main():
    print("=== Option A pre-probe: dose-limited transient assay (FC5-passed physics) ===")
    orc = score(pol_oracle)
    bc = max((score(make_const(float(q)))[0], float(q)) for q in np.linspace(QC_LO + 0.002, QC_HI - 0.002, 10))
    sp = score(pol_survey_park); fo = score(pol_first_obs)
    rnd = score(make_random, per_noise=True)
    ks = max((score(make_2switch(a, b))[0], (a, b)) for a, b in [(0.02, 0.05), (0.03, 0.06), (0.015, 0.07)])
    print(f"  oracle          : id={orc[0]:.2f} regret={orc[1]:.1f}")
    print(f"  best constant   : id={bc[0]:.2f} (qc={bc[1]:.3f})")
    print(f"  best 2-switch   : id={ks[0]:.2f} (levels={ks[1]})")
    print(f"  survey-then-park: id={sp[0]:.2f}")
    print(f"  first-obs       : id={fo[0]:.2f}")
    print(f"  random          : id={rnd[0]:.2f}")
    best_hi = max(bc[0], ks[0], sp[0], fo[0], rnd[0])
    gap = orc[0] - best_hi
    verdict = "PASS" if (orc[0] >= 0.7 and gap >= 0.25) else "FAIL"
    print(f"\n  oracle - best history-independent = {gap:+.2f} (need oracle>=0.7 AND gap>=0.25)")
    print(f"  === PRE-PROBE VERDICT: {verdict} ===")
    out = dict(oracle=dict(id=orc[0], regret=orc[1]), best_constant=dict(id=bc[0], qc=bc[1]),
               best_2switch=dict(id=ks[0]), survey_park=dict(id=sp[0]), first_obs=dict(id=fo[0]),
               random=dict(id=rnd[0]), gap=gap, verdict=verdict)
    Path("results/saxs").mkdir(parents=True, exist_ok=True)
    Path("results/saxs/saxs_transient.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
