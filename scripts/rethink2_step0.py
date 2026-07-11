"""Step 0 rescore: oracle + random under identification-gated regret, and
confirm the D-pilot FAIL is unchanged under the gated metric."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idcoh import (actions as A, config as C, controller as Ctrl, dynamics as Dy,
                   episode as Ep, forward, metrics)
from idcoh.data import _random_action_controller
from scripts.phase_c01 import _cfg_paths
import random

def main():
    cfg = C.load("configs/stage1.yaml")
    dev = torch.device("cpu"); dt = torch.float64
    forward.set_backend("analytic")
    y_dim = int(cfg.get_path("action.n_q", 64)); grid = A.grid_from_config(cfg, y_dim)
    cp = _cfg_paths(cfg)
    pj = json.load(open("results/phaseC0.1/population_c01.json"))
    primary = pj["banks"]["primary"]; full = pj["banks"]["full"]
    B_MAX = cp["horizon"]; PEN = cp["horizon"]
    describe = Ep.oracle_descriptor(grid, tau_n_sigma=cp["tau_n_sigma"], min_consistent=cp["min_consistent"])

    def run(kind, seed):
        traj = Dy.generate_trajectory(seed=seed, horizon=cp["horizon"], min_dwell=cp["min_dwell"], device=dev, dtype=dt)
        gen = torch.Generator("cpu").manual_seed(9000+seed)
        if kind=="oracle":
            ctrl = Ctrl.KappaGreedyController(grid, cp["budget"], rho_stop=0.0, device=dev, dtype=dt)
        else:
            ctrl = _random_action_controller(grid, cp["budget"], random.Random(9000+seed))
        return Ep.run_episode(traj, ctrl, describe, grid, n_per_class=cp["n_per_class"], generator=gen,
                              device=dev, dtype=dt, resolution=cp["resolution"], rel_floor=cp["rel_floor"],
                              noise_model=cp["noise_model"], belief_decay=cp["belief_decay"])

    out = {}
    for kind in ("oracle","random"):
        for bank,seeds in (("primary",primary),("full",full)):
            eps=[run(kind,s) for s in seeds]
            gated=[metrics.identification_gated_regret(e,b_max=B_MAX,penalty=PEN) for e in eps]
            ids=[metrics.identification_correct(e) for e in eps]
            out[f"{kind}_{bank}"]=dict(id_rate=float(np.mean(ids)), gated_regret=float(np.mean(gated)))
            print(f"{kind}/{bank}: id={np.mean(ids):.2f} gated_regret={np.mean(gated):.1f}")

    # D-pilot arm3 confirmation (analytic from saved id-rates; no checkpoints for arm3)
    d = json.load(open("results/phaseD_pilot/results.json"))
    a3 = [x for x in d["arms"] if x["arm"]=="arm3"]
    # under gated regret: regret ~ id*mean_bt + (1-id)*(Bmax+pen). arm1 has higher id -> lower gated regret.
    def approx_gated(id_rate):  # upper-bounds the improvement: assume identified episodes cost ~half horizon
        return id_rate*(B_MAX*0.5) + (1-id_rate)*(B_MAX+PEN)
    arm1_id = np.mean([x["arm1_id_primary"] for x in a3]); arm3_id = np.mean([x["id_primary"] for x in a3])
    out["dpilot_arm3_check"]=dict(arm1_id=float(arm1_id), arm3_id=float(arm3_id),
        arm1_gated_approx=float(approx_gated(arm1_id)), arm3_gated_approx=float(approx_gated(arm3_id)),
        fail_confirmed=bool(approx_gated(arm3_id) > approx_gated(arm1_id)))
    print(f"\nD-pilot arm3 under gated regret: arm1 id {arm1_id:.2f} (gated~{approx_gated(arm1_id):.1f}) "
          f"vs arm3 id {arm3_id:.2f} (gated~{approx_gated(arm3_id):.1f}) -> "
          f"FAIL {'UNCHANGED (arm3 worse)' if out['dpilot_arm3_check']['fail_confirmed'] else 'CHANGED?!'}")
    Path("results/rethink2").mkdir(parents=True, exist_ok=True)
    Path("results/rethink2/step0_gated.json").write_text(json.dumps(out, indent=2))

if __name__=="__main__":
    main()
