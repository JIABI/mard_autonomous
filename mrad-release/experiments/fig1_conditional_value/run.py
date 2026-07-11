"""Figure 1 — Adaptive value is CONDITIONAL: two counterexamples where a mobile
landmark exists yet adaptivity buys nothing.

  (a) Contrast-matching IMMOBILE ridge: the discriminating action Delta(contrast)
      peaks at a FIXED contrast regardless of the hidden matching point m -> nothing
      to track.  (mrad.discovery contrast-matching assay)
  (b) Accumulation SUBSTITUTABLE: the landmark moves across episodes but is static
      within one, so survey-then-park matches the oracle; only the transient
      (dose-limited) variant leaves adaptive headroom.  (mrad.admission)

Self-contained (no cached artifacts):
    python -m experiments.fig1_conditional_value.run [--smoke]
"""
from __future__ import annotations
import argparse

import numpy as np
import torch

from experiments._common import style, savefig, write_numbers
from mrad import discovery as D
from mrad import admission as SB


def _contrast_curves(n=400, seed=0):
    """Mean Delta over the contrast action grid, binned by the hidden matching point
    m -> the peak location is ~invariant to m (immobile ridge)."""
    dev, dt = torch.device("cpu"), torch.float64
    a = D.make_contrast_assay()
    z = a.propose_batch(np.random.default_rng(seed), n, dev, dt)
    coords = np.array([act.coord for act in a.action_grid])
    deltas = torch.stack([D.delta_batch(a, z, z, act, dev, dt) for act in a.action_grid], 1).numpy()
    m = np.asarray(a.landmark_batch(z))                       # matching point (shell SLD)
    order = np.argsort(m)
    bins = np.array_split(order, 3)
    curves = []
    for b in bins:
        cur = deltas[b].mean(0)
        curves.append((float(m[b].mean()), coords, cur / (cur.max() + 1e-12)))
    peak_contrasts = [float(coords[np.argmax(c)]) for _, _, c in curves]
    return curves, peak_contrasts


def _avi_bars(smoke):
    """Policy identification rates for the accumulation (substitutable) vs
    dose-limited (non-substitutable) variants -> adaptivity's value is conditional."""
    out = {}
    for name in ("hidden_qstar_accumulation", "dose_limited_transient"):
        r = SB.stage_b(name, seed=0, smoke=smoke, device="cpu")
        out[name] = dict(oracle=r["id_oracle"], survey_park=r["id_survey_park"],
                         best_fixed=r["id_best_fixed"], headroom=r["headroom"],
                         verdict=r["verdict"])
    return out


def main(smoke=False):
    style()
    import matplotlib.pyplot as plt
    curves, peak_contrasts = _contrast_curves()
    avi = _avi_bars(smoke)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    # (a) immobile ridge
    for m, coords, c in curves:
        ax[0].plot(coords, c, "-o", ms=3, label=f"m={m:.2f}")
    ax[0].axvline(np.mean(peak_contrasts), ls="--", c="k", alpha=0.5,
                  label=f"peak≈{np.mean(peak_contrasts):.2f} (fixed)")
    ax[0].set_xlabel("contrast action"); ax[0].set_ylabel("normalized Δ")
    ax[0].set_title("(a) contrast-matching: immobile ridge"); ax[0].legend(fontsize=7)
    # (b) conditional value
    pols = ["oracle", "survey_park", "best_fixed"]
    x = np.arange(len(pols)); w = 0.36
    for k, (name, lbl) in enumerate([("hidden_qstar_accumulation", "accumulation (substitutable)"),
                                     ("dose_limited_transient", "dose-limited (non-subst.)")]):
        ax[1].bar(x + (k - 0.5) * w, [avi[name][p] for p in pols], w, label=lbl)
    ax[1].set_xticks(x); ax[1].set_xticklabels(pols, fontsize=8)
    ax[1].set_ylabel("identification rate")
    ax[1].set_title("(b) adaptive value is conditional"); ax[1].legend(fontsize=7)
    savefig(fig, "fig1_conditional_value.png")

    write_numbers("fig1", dict(
        immobile_ridge=dict(peak_contrast_per_m_bin=peak_contrasts,
                            peak_spread=float(np.ptp(peak_contrasts)),
                            claim="peak contrast ~invariant to matching point m"),
        adaptive_value_profile=avi,
        generating_command="python -m experiments.fig1_conditional_value.run"))
    print(f"[fig1] immobile-ridge peak contrasts per m-bin = "
          f"{[round(x, 2) for x in peak_contrasts]} (spread {np.ptp(peak_contrasts):.2f})")
    print(f"[fig1] accumulation headroom={avi['hidden_qstar_accumulation']['headroom']:+.2f} "
          f"(subst.) vs dose-limited={avi['dose_limited_transient']['headroom']:+.2f} (non-subst.)")
    print("[fig1] figure -> paper/figures/fig1_conditional_value.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced-scale run (fewer episodes); numbers are NOT paper-final"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); main(smoke=a.quick)
