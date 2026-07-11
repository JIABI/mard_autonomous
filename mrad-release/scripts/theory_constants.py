"""Theory constants + Proposition-1 bound evaluation.

Estimates, per admitted scenario, the constants the capture bound depends on:
  L      Lipschitz constant of Delta over the (discretized) action grid,
  L_r    ridge-map Lipschitz constant (d a*/d eta),
  D_max  ess-sup of the max discriminability Delta*,
  rho    beta=0.5 ridge tolerance (fraction of D_max within the admitted window),
then reports the numerical capture lower bound and compares it to the measured
epsilon-decision-sufficiency (suff) from the discovery run.

    python -m scripts.theory_constants [--smoke]
Writes results/theory/constants.json.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mrad import discovery as D

OUT = Path("results/theory"); OUT.mkdir(parents=True, exist_ok=True)
BETA = 0.5


def _constants_for(assay_name, n=300, seed=0):
    dev, dt = torch.device("cpu"), torch.float64
    make = D.ASSAYS[assay_name]
    a = make()
    rng = np.random.default_rng(seed)
    z = a.propose_batch(rng, n, dev, dt)
    coords = np.array([act.coord for act in a.action_grid], float)
    deltas = torch.stack([D.delta_batch(a, z, z, act, dev, dt) for act in a.action_grid], 1).numpy()
    dmax_per = deltas.max(1)                                    # Delta* per pair
    astar = coords[deltas.argmax(1)]                            # ridge action per pair
    # L: max slope of Delta along the action grid, normalized by Delta*
    dcoord = np.diff(coords)
    slopes = np.abs(np.diff(deltas, axis=1)) / np.where(np.abs(dcoord) > 1e-9, np.abs(dcoord), 1e-9)
    L = float(np.median(slopes.max(1) / (dmax_per + 1e-12)))
    D_max = float(np.quantile(dmax_per, 0.99))
    # L_r: ridge-map Lipschitz via corr(a*, landmark) slope, if a landmark exists
    lm = a.landmark_batch(z)
    if lm is not None and np.std(lm) > 1e-9:
        L_r = float(abs(np.polyfit(np.asarray(lm, float), astar, 1)[0]))
    else:
        L_r = float("nan")
    # rho: fraction of Delta* retained within a beta-window around the ridge
    half = BETA * (coords.max() - coords.min())
    retained = []
    for i in range(len(astar)):
        win = np.abs(coords - astar[i]) <= half
        retained.append(deltas[i, win].mean() / (dmax_per[i] + 1e-12))
    rho = float(np.mean(retained))
    # Proposition-1 style capture lower bound: knowing eta to within the ridge
    # resolution, the retained fraction is at least 1 - L*L_r*res/D_max (clipped).
    res = a.coord_resolution
    bound = float(np.clip(1.0 - L * L_r * res / max(D_max, 1e-12), 0.0, 1.0)) if np.isfinite(L_r) else float("nan")
    return dict(L=L, L_r=L_r, D_max=D_max, rho_beta=rho, coord_resolution=float(res),
                capture_lower_bound=bound)


def main(smoke=False):
    # admitted scenarios (those with a mobile, decision-sufficient ridge)
    scenarios = ["dose_limited_transient", "hidden_qstar_accumulation", "distractor_ffmin"]
    n = 120 if smoke else 300
    out = {"beta": BETA, "scenarios": {}}
    # measured suff from a discovery run, if present
    for s in scenarios:
        c = _constants_for(s, n=n)
        disc_p = Path("results/discovery") / f"{s}.json"
        suff_d1 = None
        if disc_p.exists():
            r = json.loads(disc_p.read_text())
            suff_d1 = ((r.get("stage_a") or {}).get("discovery") or {}).get("d1", {}).get("suff")
        c["measured_suff_d1"] = suff_d1
        c["bound_holds"] = (suff_d1 is not None and c["capture_lower_bound"] is not None
                            and np.isfinite(c["capture_lower_bound"])
                            and suff_d1 >= c["capture_lower_bound"] - 0.05)
        out["scenarios"][s] = c
        print(f"[theory] {s}: L={c['L']:.3g} L_r={c['L_r']:.3g} D_max={c['D_max']:.3g} "
              f"rho={c['rho_beta']:.2f} bound={c['capture_lower_bound']} "
              f"measured_suff={suff_d1} holds={c['bound_holds']}")
    (OUT / "constants.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"[theory] -> {OUT / 'constants.json'}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced-scale")
    a = ap.parse_args(); main(smoke=a.quick)
