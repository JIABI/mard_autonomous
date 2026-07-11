"""Per-field characterization: on held-out episodes, how does the head's
interface diverge from the oracle's — kappa (argmax/ranking), rho, witness?
Localizes why dec-frac is high despite oracle-level identification outcomes.

Since sigma consumes only kappa for the action choice (rho only gates stopping,
disabled here), dec-frac is determined by kappa-argmax disagreement. This script
quantifies HOW different the head's kappa policy is (argmax agreement, top-3
overlap, Spearman), and whether rho/witness are learned accurately.
"""
from __future__ import annotations
import json, sys, random
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idcoh import (actions as A, belief as B, config as C, controller as Ctrl,
                   dynamics as Dy, episode as Ep, forward, latent, oracle as ORC)
from idcoh.interface_head import InterfaceHead, encode_history
from scripts.phase_c01 import _cfg_paths
from scripts.rethink2_pipeline import run_head_episode, WIT_IDX, record_trace, train_head

def main():
    cfg = C.load("configs/stage1.yaml"); forward.set_backend("analytic")
    dev = torch.device("cpu"); dt = torch.float64
    y_dim = int(cfg.get_path("action.n_q", 64)); grid = A.grid_from_config(cfg, y_dim)
    cp = _cfg_paths(cfg); H = cp["horizon"]
    proto = Ctrl.KappaGreedyController(grid, cp["budget"], rho_stop=0.0, device=dev, dtype=dt)

    # retrain a head quickly (BC on 120 eps) — deterministic, matches pipeline BC head
    print("[perfield] recording + training BC head...")
    recs = []
    for i, s in enumerate(range(200, 320)):
        recs += record_trace(s, "random" if i % 2 == 0 else "oracle", grid, cp, dev, dt, y_dim, proto)
    head = InterfaceHead(y_dim, len(grid), hidden=96).to(dt)
    train_head(head, recs, y_dim=y_dim, h_max=H, dev=dev, dt=dt, n_steps=1500, seed=0)

    pj = json.load(open("results/phaseC0.1/population_c01.json"))
    eval_seeds = [s + 100000 for s in pj["banks"]["primary"]][:10]

    argmax_agree, top3, spear, rho_relerr, wit_acc = [], [], [], [], []
    for s in eval_seeds:
        traj = Dy.generate_trajectory(seed=s, horizon=H, min_dwell=cp["min_dwell"], device=dev, dtype=dt)
        gen = torch.Generator("cpu").manual_seed(9000 + s)
        # roll out head, collecting histories
        ep, ha, hy, visited = run_head_episode(head, traj, Ctrl.KappaGreedyController(
            grid, cp["budget"], rho_stop=0.0, device=dev, dtype=dt), grid, cp, dev, dt, y_dim, gen, collect=True)
        # at each visited state, compare head vs oracle interface
        gb = torch.Generator("cpu").manual_seed(9000 + s)
        bel = B.Belief.from_prior(cp["n_per_class"], gb, dev, dt, resolution=cp["resolution"],
                                  rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
        for (hist_a, hist_y) in visited:
            # rebuild belief for this prefix
            gb2 = torch.Generator("cpu").manual_seed(9000 + s)
            bel = B.Belief.from_prior(cp["n_per_class"], gb2, dev, dt, resolution=cp["resolution"],
                                      rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
            for a, y in zip(hist_a, hist_y):
                if cp["belief_decay"] != 1.0:
                    for m in latent.MODEL_CLASSES: bel.chi2[m] = cp["belief_decay"] * bel.chi2[m]
                bel.update(a, y)
            iface = ORC.compute_interface(bel, grid, tau_n_sigma=cp["tau_n_sigma"], min_consistent=cp["min_consistent"])
            kstar = iface.kappa; rstar = iface.rho
            wit_star = WIT_IDX[(iface.witness.model_plus, iface.witness.model_minus)]
            af, yf, lengths = encode_history(hist_a, hist_y, y_dim, dev, dt)
            with torch.no_grad():
                khat, rhat, wlog = head.forward_at(af, yf, lengths, max(0, len(hist_a) - 1))
            khat = khat[0]; rhat = float(rhat[0]); what = int(wlog[0].argmax())
            argmax_agree.append(int(khat.argmax() == kstar.argmax()))
            t3h = set(torch.topk(khat, 3).indices.tolist()); t3s = set(torch.topk(kstar, 3).indices.tolist())
            top3.append(len(t3h & t3s) / 3.0)
            # spearman of kappa fields
            kh = khat.numpy(); ks = kstar.numpy()
            spear.append(float(np.corrcoef(np.argsort(np.argsort(kh)), np.argsort(np.argsort(ks)))[0, 1]))
            rho_relerr.append(abs(rhat - rstar) / (abs(rstar) + 1e-6))
            wit_acc.append(int(what == wit_star))

    out = dict(n=len(argmax_agree),
               kappa_argmax_agreement=float(np.mean(argmax_agree)),
               kappa_top3_overlap=float(np.mean(top3)),
               kappa_rank_spearman=float(np.nanmean(spear)),
               rho_rel_error=float(np.mean(rho_relerr)),
               witness_accuracy=float(np.mean(wit_acc)))
    Path("results/rethink2/perfield.json").write_text(json.dumps(out, indent=2))
    print("\n=== PER-FIELD (head vs oracle at head-visited states) ===")
    for k, v in out.items(): print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

if __name__ == "__main__":
    main()
