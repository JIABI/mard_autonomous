"""Value decomposition of the +0.39 adaptivity gap (before Gate B).

Two ablated oracles on the SAME 90 episodes:
  * timing-only: adaptive window detection (survey until logr fires), but scans
    at a FIXED q (the mean-timed policy's best q) — value of knowing WHEN.
  * targeting-only: scans at the inferred posterior-mode q*(t), but on the
    mean-timed SCHEDULE (fixed scan steps, no adaptive timing) — value of WHERE.
Ladder: mean-timed (0.53) -> timing-only -> targeting-only -> full oracle (0.92).
Pure analysis; no tuning, no new criteria.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.optionA_pre_probe_fc5 as pp
import scripts.optionA_gateA_full as ga

# best mean-timed config from Gate A: scan a fixed q starting at ~mean onset.
band = np.linspace(pp.QC_LO + 0.002, pp.QC_HI - 0.002, 8)
MEAN_TSCAN = int(pp.H * 0.4)


def _best_meantimed():
    best = (-1.0, None, None)
    for q in band[::2]:
        for ts in (int(pp.H * 0.4), int(pp.H * 0.5)):
            idr = ga.score(ga.make_meantimed(float(q), ts))[0]
            if idr > best[0]:
                best = (idr, float(q), ts)
    return best


def timing_only(fixed_q):
    """Adaptive WHEN (wait for window via logr trigger) + FIXED q."""
    def _p(t, logw_int, logw_ni, scans_left):
        logr = float(logsumexp(logw_int) - logw_ni); steps_left = pp.H - t
        if scans_left <= 0:
            return ("survey", 0.04)
        if logr > 1.5 or steps_left <= scans_left:
            return ("scan", fixed_q)                      # fixed q, adaptive timing
        return ("survey", 0.04)
    return _p


def targeting_only(t_scan):
    """Adaptive WHERE (scan at posterior-mode q*) + FIXED schedule (mean-timed)."""
    def _p(t, logw_int, logw_ni, scans_left):
        if t >= t_scan and scans_left > 0:
            return ("scan", float(pp.QSTAR_GRID[np.argmax(logw_int)]))
        return ("survey", 0.04)                           # surveys before schedule (free, seed belief)
    return _p


def main():
    mt_id, mt_q, mt_ts = _best_meantimed()
    to_id = ga.score(timing_only(mt_q))[0]
    tgt_id = ga.score(targeting_only(mt_ts))[0]
    orc_id = ga.score(pp.pol_oracle)[0]
    print("=== VALUE DECOMPOSITION of the adaptivity gap (90 episodes) ===")
    print(f"  mean-timed (fixed q={mt_q:.3f}, t>={mt_ts}) : id={mt_id:.2f}   [WHEN=no, WHERE=no]")
    print(f"  timing-only (adaptive WHEN, fixed q)        : id={to_id:.2f}   [WHEN=yes, WHERE=no]")
    print(f"  targeting-only (adaptive WHERE, fixed sched): id={tgt_id:.2f}   [WHEN=no, WHERE=yes]")
    print(f"  full oracle (WHEN + WHERE)                  : id={orc_id:.2f}   [WHEN=yes, WHERE=yes]")
    d_when = to_id - mt_id; d_where = tgt_id - mt_id
    print(f"\n  marginal value of WHEN (timing detection) = {d_when:+.2f}")
    print(f"  marginal value of WHERE (q* targeting)    = {d_where:+.2f}")
    interp = ("both load-bearing" if min(d_when, d_where) > 0.1 else
              ("WHEN dominates" if d_when > d_where else "WHERE dominates"))
    print(f"  => R3 head load-bearing output: {interp}")
    Path("results/optionA").mkdir(parents=True, exist_ok=True)
    Path("results/optionA/value_decomp.json").write_text(json.dumps(dict(
        mean_timed=mt_id, timing_only=to_id, targeting_only=tgt_id, full_oracle=orc_id,
        value_when=d_when, value_where=d_where, interp=interp,
        mt_q=mt_q, mt_tscan=mt_ts), indent=2, default=float))


if __name__ == "__main__":
    main()
