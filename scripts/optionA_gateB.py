"""Gate B — observability probes on the dose-limited transient assay.

Question: does the history D_t carry the signal a head would need?
  * D_t -> q*(t)      (regressor)  vs  time-only baseline t -> q*(t)
  * D_t -> window-live (classifier) vs time-only baseline t -> live
History features = belief-derived sufficient statistics of D_t (posterior
mode/mean/sd of q*, log-odds interacting, entropy). Time-only = t (and t, t^2).
The time-only baseline is NONTRIVIAL (onset ~ U, so live has a time profile;
mean-timed catches ~half on timing alone) — so we report both targets separately
with bootstrap CIs and require history to beat time-only clearly.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.optionA_pre_probe_fc5 as pp

N_EP, N_NOISE = 40, 3


def collect(seed, noise_seed):
    """Run the oracle behavior policy; record per-step (belief features, t, true q*, live)."""
    onset, qpath, live = pp.episode_state(seed)
    rng = np.random.default_rng(noise_seed * 7919 + seed + 1)
    logw_int = np.full(len(pp.QSTAR_GRID), -np.log(len(pp.QSTAR_GRID))); logw_ni = 0.0
    scans_left = pp.N_SCANS; rows = []
    for t in range(pp.H):
        kind, qc = pp.pol_oracle(t, logw_int, logw_ni, scans_left)
        if kind == "scan":
            if scans_left <= 0:
                continue
            scans_left -= 1
            q, y, var = pp.observe(float(np.clip(qc, pp.QC_LO, pp.QC_HI)), pp.RESOLVE_RES, pp.RESOLVE_COUNT, qpath[t], live[t], rng)
            res = pp.RESOLVE_RES
        else:
            q, y, var = pp.observe(0.04, pp.SURVEY_RES, pp.SURVEY_COUNT, qpath[t], live[t], rng, wide=True)
            res = pp.SURVEY_RES
        li, ln = pp.loglik(q, y, var, res)
        logw_int = pp.DECAY * logw_int + li; logw_ni = pp.DECAY * logw_ni + ln
        m = max(logw_int.max(), logw_ni); logw_int -= m; logw_ni -= m
        p = np.exp(logw_int - logsumexp(logw_int))
        mode = float(pp.QSTAR_GRID[np.argmax(logw_int)])
        mean = float((p * pp.QSTAR_GRID).sum())
        sd = float(np.sqrt((p * (pp.QSTAR_GRID - mean) ** 2).sum()))
        logr = float(logsumexp(logw_int) - logw_ni)
        ent = float(-(p * np.log(p + 1e-12)).sum())
        rows.append(dict(t=t, mode=mode, mean=mean, sd=sd, logr=logr, ent=ent,
                         qstar=float(qpath[t]), live=int(live[t])))
    return rows


def boot_ci(metric_fn, yt, yp, n=1000, seed=0):
    rng = np.random.default_rng(seed); n_s = len(yt)
    vals = [metric_fn(yt[idx], yp[idx]) for idx in (rng.integers(0, n_s, n_s) for _ in range(n))]
    return float(metric_fn(yt, yp)), float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def main():
    rows = []
    for s in range(N_EP):
        for ns in range(N_NOISE):
            rows += collect(s, ns)
    T = np.array([r["t"] for r in rows], float)
    Xhist = np.array([[r["mode"], r["mean"], r["sd"], r["logr"], r["ent"]] for r in rows])
    Xtime = np.column_stack([T, T ** 2])
    qstar = np.array([r["qstar"] for r in rows]); livey = np.array([r["live"] for r in rows])
    # split
    rng = np.random.default_rng(0); idx = rng.permutation(len(rows)); cut = int(0.7 * len(rows))
    tr, te = idx[:cut], idx[cut:]

    # ---- D_t -> q*(t) (regression, R^2) ----
    rh = Ridge(alpha=1.0).fit(Xhist[tr], qstar[tr]); ph = rh.predict(Xhist[te])
    rt = Ridge(alpha=1.0).fit(Xtime[tr], qstar[tr]); ptt = rt.predict(Xtime[te])
    r2h = boot_ci(r2_score, qstar[te], ph); r2t = boot_ci(r2_score, qstar[te], ptt)

    # ---- D_t -> window-live (classification, AUC) ----
    ch = LogisticRegression(max_iter=500).fit(Xhist[tr], livey[tr]); ah = ch.predict_proba(Xhist[te])[:, 1]
    ct = LogisticRegression(max_iter=500).fit(Xtime[tr], livey[tr]); at = ct.predict_proba(Xtime[te])[:, 1]
    auch = boot_ci(roc_auc_score, livey[te], ah); auct = boot_ci(roc_auc_score, livey[te], at)

    # q*(t) observability CONDITIONED on live-window steps (where q* is knowable
    # and matters) — the all-steps R^2 is diluted by pre-window steps with no
    # peak information yet. This is the honest "when it matters" observability.
    live_mask = livey.astype(bool)
    liv_idx = np.where(live_mask)[0]; rng2 = np.random.default_rng(1)
    li = rng2.permutation(liv_idx); lc = int(0.7 * len(li)); ltr, lte = li[:lc], li[lc:]
    rhl = Ridge(alpha=1.0).fit(Xhist[ltr], qstar[ltr]); phl = rhl.predict(Xhist[lte])
    rtl = Ridge(alpha=1.0).fit(Xtime[ltr], qstar[ltr]); ptl = rtl.predict(Xtime[lte])
    r2hl = boot_ci(r2_score, qstar[lte], phl); r2tl = boot_ci(r2_score, qstar[lte], ptl)

    print("=== GATE B — observability probes (history D_t vs time-only) ===")
    print(f"  D_t -> q*(t)   R^2 (ALL steps):  history {r2h[0]:.2f} [{r2h[1]:.2f},{r2h[2]:.2f}] | "
          f"time-only {r2t[0]:.2f} [{r2t[1]:.2f},{r2t[2]:.2f}]  (diluted by pre-window steps)")
    print(f"  D_t -> q*(t)   R^2 (LIVE steps): history {r2hl[0]:.2f} [{r2hl[1]:.2f},{r2hl[2]:.2f}] | "
          f"time-only {r2tl[0]:.2f} [{r2tl[1]:.2f},{r2tl[2]:.2f}]  (when it matters)")
    print(f"  D_t -> live    AUC: history {auch[0]:.2f} [{auch[1]:.2f},{auch[2]:.2f}] | "
          f"time-only {auct[0]:.2f} [{auct[1]:.2f},{auct[2]:.2f}]")
    q_beats = r2h[1] > r2t[2]          # CI-disjoint
    live_beats = auch[1] > auct[2]
    print(f"\n  history >> time-only on q*(t): {q_beats} (CI-disjoint)")
    print(f"  history >> time-only on live : {live_beats} (CI-disjoint)")
    verdict = "PASS" if (q_beats and live_beats) else ("PARTIAL" if (q_beats or live_beats) else "FAIL")
    print(f"  === GATE B VERDICT: {verdict} ===")
    Path("results/optionA").mkdir(parents=True, exist_ok=True)
    Path("results/optionA/gateB.json").write_text(json.dumps(dict(
        q_r2_history=r2h, q_r2_time=r2t, live_auc_history=auch, live_auc_time=auct,
        q_beats=q_beats, live_beats=live_beats, verdict=verdict), indent=2, default=float))


if __name__ == "__main__":
    main()
