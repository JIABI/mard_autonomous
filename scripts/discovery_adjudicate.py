"""N1 adjudication (step 1): is the distractor ridge a genuine form-factor-minimum
R-tracker, or a descriptor-overfit false positive?

For the distractor's accepted twins we compare the discovered ridge location a*_i
(q-window center of argmax_a Delta) against the sphere first-minimum prediction
q_min ~= 4.49 / R_bar, R_bar = mean radius of the pair. High corr => the negative
control was MIS-DESIGNED (removing the S(q) peak left the form-factor minimum as a
real R-tracking landmark). Low corr => genuine false positive; N1 FAIL stands.

Writes results/discovery/adjudication/{adjudication.json, ridge_vs_ffmin.png}.
Cheap: run on CPU (fp64) or GPU; identical by the equivalence invariant.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idcoh import discovery as D

OUT = Path("results/discovery/adjudication"); OUT.mkdir(parents=True, exist_ok=True)
FF_FIRST_MIN = 4.493409  # first zero of (sin x - x cos x): sphere form-factor minimum


def collect_distractor_twins(n_target, device, seed, batch=8192, max_rounds=400,
                             tau_survey=3.0, tau_resolve=100.0):
    assay = D.make_distractor_assay()
    dev = D.resolve_device(device) if isinstance(device, str) else device
    dtype = torch.float64
    rng = np.random.default_rng(seed)
    coords = np.array([a.coord for a in assay.action_grid])
    a_coord, Rp, Rm, desc, maxd, deltas = [], [], [], [], [], []
    rounds = 0; tries = 0; n_survey = 0; n_resolve = 0
    while len(a_coord) < n_target and rounds < max_rounds:
        rounds += 1; tries += batch
        z = assay.propose_batch(rng, batch, dev, dtype)
        cs, dl, am, mx = D._eval_batch(assay, z, z, dev, dtype)
        keep = (cs <= tau_survey) & (mx >= tau_resolve)
        n_survey += int((cs <= tau_survey).sum()); n_resolve += int((mx >= tau_resolve).sum())
        idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        dsc = D.descriptors_batch(assay, D._index_batch(z, idx), D._index_batch(z, idx), dev, dtype)
        rp = z["R_plus"][idx].cpu().numpy(); rm = z["R_minus"][idx].cpu().numpy()
        for jj, i in enumerate(idx.tolist()):
            a_coord.append(float(coords[int(am[i])])); Rp.append(float(rp[jj])); Rm.append(float(rm[jj]))
            desc.append(dsc[jj].tolist()); maxd.append(float(mx[i]))
            deltas.append(dl[i].cpu().numpy().tolist())
    k = min(n_target, len(a_coord))
    twins = [dict(a_star_coord=a_coord[i], max_delta=maxd[i], deltas=deltas[i],
                  descriptors=desc[i], landmark=0.5 * (Rp[i] + Rm[i]))  # landmark = R_bar
             for i in range(k)]
    stats = dict(tries=tries, rounds=rounds, accepted=k,
                 survey_pass_rate=n_survey / max(1, tries),
                 resolve_pass_rate=n_resolve / max(1, tries))
    return assay, twins, np.array(Rp[:k]), np.array(Rm[:k]), np.array(a_coord[:k]), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-target", type=int, default=500)
    ap.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.perf_counter()
    dev = D.resolve_device(args.device)
    print(f"[adjudicate] device={dev} n_target={args.n_target}")
    assay, twins, Rp, Rm, a_coord, stats = collect_distractor_twins(
        args.n_target, dev, args.seed)
    Rbar = 0.5 * (Rp + Rm)
    ffmin = FF_FIRST_MIN / Rbar
    grid_hi = max(a.coord for a in assay.action_grid)
    on_grid = ffmin <= grid_hi  # ff-min inside the resolvable action window

    def safe_corr(x, y):
        if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return None
        return float(np.corrcoef(x, y)[0, 1])

    corr_ridge_ffmin = safe_corr(a_coord, ffmin)
    corr_ridge_ffmin_ongrid = safe_corr(a_coord[on_grid], ffmin[on_grid]) if on_grid.sum() > 3 else None
    corr_ridge_invR = safe_corr(a_coord, 1.0 / Rbar)

    # discovered eta (reuse the module's Step-3/4 discovery); landmark = R_bar
    disc = D.discover(assay, twins, np.random.default_rng(args.seed))
    corr_eta_Rbar = disc.get("corr_eta_landmark_d1")
    drivers = disc.get("d1", {}).get("features", [])

    # which descriptors correlate with the ridge (what drove any overfit)?
    X = np.array([t["descriptors"] for t in twins])
    desc_corr = {D.DESCRIPTOR_NAMES[j]: safe_corr(X[:, j], a_coord)
                 for j in range(X.shape[1])}
    desc_corr_sorted = sorted(desc_corr.items(),
                              key=lambda kv: -(abs(kv[1]) if kv[1] is not None else 0))

    verdict = ("MISDESIGN_ffmin_ridge" if (corr_ridge_ffmin or 0) >= 0.5
               or (corr_ridge_ffmin_ongrid or 0) >= 0.5
               else "FALSE_POSITIVE_overfit")

    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(ffmin, a_coord, s=10, alpha=0.5, c=np.where(on_grid, "C0", "C3"))
    lim = [min(ffmin.min(), a_coord.min()), max(ffmin.max(), a_coord.max())]
    ax[0].plot(lim, lim, "k--", alpha=0.4, label="a* = q_min")
    ax[0].axhline(grid_hi, ls=":", c="gray", label="action-grid q_hi")
    ax[0].set_xlabel("form-factor minimum  4.49 / R_bar  [1/A]")
    ax[0].set_ylabel("discovered ridge a*  (q-window center) [1/A]")
    ax[0].set_title(f"ridge vs ff-min   corr={corr_ridge_ffmin}\n"
                    f"(on-grid corr={corr_ridge_ffmin_ongrid}; red=ff-min off grid)")
    ax[0].legend(fontsize=7)
    if disc.get("eta_d1"):
        eta = np.array(disc["eta_d1"])
        ax[1].scatter(Rbar, eta, s=10, alpha=0.5)
        ax[1].set_xlabel("R_bar  [A]"); ax[1].set_ylabel("discovered eta (d=1)")
        ax[1].set_title(f"eta vs R_bar   corr={corr_eta_Rbar}")
    fig.tight_layout(); fig.savefig(OUT / "ridge_vs_ffmin.png", dpi=140); plt.close(fig)

    out = dict(generated_at=datetime.now().isoformat(timespec="seconds"),
               device=str(dev), n_twins=len(twins), twin_stats=stats,
               R_range=[float(Rbar.min()), float(Rbar.max())],
               ffmin_range=[float(ffmin.min()), float(ffmin.max())],
               action_grid_q_hi=float(grid_hi),
               frac_ffmin_on_grid=float(on_grid.mean()),
               corr_ridge_ffmin=corr_ridge_ffmin,
               corr_ridge_ffmin_ongrid=corr_ridge_ffmin_ongrid,
               corr_ridge_invR=corr_ridge_invR,
               corr_eta_Rbar=corr_eta_Rbar,
               discovery_d1_features=drivers,
               descriptor_corr_with_ridge=dict(desc_corr_sorted),
               mobility=disc.get("mobility"), chosen_d=disc.get("chosen_d"),
               verdict=verdict, wall_s=time.perf_counter() - t0)
    (OUT / "adjudication.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: out[k] for k in
                      ["verdict", "corr_ridge_ffmin", "corr_ridge_ffmin_ongrid",
                       "corr_ridge_invR", "corr_eta_Rbar", "discovery_d1_features",
                       "frac_ffmin_on_grid", "R_range", "ffmin_range", "action_grid_q_hi"]},
                     indent=2, default=float))
    print(f"[adjudicate] verdict={verdict} -> {OUT}/adjudication.json ({out['wall_s']:.0f}s)")


if __name__ == "__main__":
    main()
