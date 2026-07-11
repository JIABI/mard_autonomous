"""Gate-A decomposition P0 (assay-gating autopsy) + P2 (witness autopsy).

P0: for the true cross-class twin pair (true core-shell z_cs and its best-fit
    polydisperse twin z_pd), plot noise-weighted discriminability
    ||F_c(z_cs) - F_c(z_pd)||^2_Sigma vs continuous contrast c, at several q-windows.
    If discriminable far from the matching point m, R1 physics failed (no
    revelation-by-absence).

P2: over an oracle episode, is argmax_{z,z'} D_phys(z,z') an INTRA-class pair
    (parameter ambiguity) or CROSS-class (decision-relevant)? Report composition.
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idcoh import latent, dynamics_v2 as D2, rv2, forward, fit, belief as B, oracle as ORC

dev = torch.device("cpu"); dt = torch.float64
cp = dict(horizon=20, min_dwell=4, budget=1500.0, resolution=0.05, rel_floor=0.02,
          noise_model="poisson_gaussian", n_per_class=2500, tau_n_sigma=3.0,
          min_consistent=40, belief_decay=0.7)


def p0_autopsy():
    forward.set_backend("analytic")
    print("=== P0: assay-gating autopsy (true cross-class twin discriminability vs c) ===")
    results = {}
    with latent.shell_sld_override(0.0, 6.5):
        # pick an episode; take a post-transition true core-shell state
        traj = D2.generate_trajectory_v2(0, cp["horizon"], cp["min_dwell"], device=dev, dtype=dt)
        m = traj.m_path[traj.t_transition + 2]
        z_cs = traj.steps[traj.t_transition + 2]      # true core-shell, shell SLD = m
        print(f"  episode 0: m={m:.2f} (matching c), true class={z_cs.model}")
        # fit best polydisperse twin at the WINNING constant action (c=0.2, qw=1, short)
        ref = rv2.contrast_action(0.2, 1, 0)
        y_ref = forward.intensity(z_cs.model, z_cs.theta[None, :], ref, device=dev, dtype=dt)[0]
        chi2, z_pd = fit.best_chi2_fit("polydisperse_sphere", [(ref, y_ref)], device=dev, dtype=dt,
                                       n_pool=6000, n_starts=16, n_iters=250, seed=1)
        print(f"  best polydisperse twin fit at ref(c=0.2,qw=1): chi2/dof={chi2/ref.n_q:.2f} "
              f"(low => a real twin exists there)")
        # discriminability vs c at each qw
        cgrid = np.linspace(0.02, 0.98, 40)
        for qw in range(3):
            disc = []
            for c in cgrid:
                a = rv2.contrast_action(float(c), qw, 0)
                Ics = forward.intensity(z_cs.model, z_cs.theta[None, :], a, device=dev, dtype=dt)[0]
                Ipd = forward.intensity("polydisperse_sphere", z_pd[None, :], a, device=dev, dtype=dt)[0]
                var = forward.noise_cov(0.5 * (Ics + Ipd), a, cp["rel_floor"], cp["noise_model"])
                disc.append(float((((Ics - Ipd) ** 2) / var).sum().item()))
            disc = np.array(disc)
            dof = a.n_q
            at02 = disc[np.argmin(np.abs(cgrid - 0.2))] / dof
            atm = disc[np.argmin(np.abs(cgrid - m))] / dof
            peak_c = float(cgrid[np.argmax(disc)])
            results[f"qw{qw}"] = {"disc_at_c0.2_over_dof": at02, "disc_at_m_over_dof": atm,
                                  "peak_c": peak_c, "m": float(m)}
            print(f"  qw={qw}: chi2/dof @c=0.2 = {at02:6.1f} | @c=m({m:.2f}) = {atm:6.1f} | "
                  f"peak at c={peak_c:.2f}  [threshold ~1; >>1 = discriminable]")
    return results


def p2_witness_autopsy():
    forward.set_backend("analytic")
    print("\n=== P2: witness class-composition over an oracle episode ===")
    comp = {"intra_cs": 0, "intra_pd": 0, "cross": 0}
    with latent.shell_sld_override(0.0, 6.5):
        traj = D2.generate_trajectory_v2(0, cp["horizon"], cp["min_dwell"], device=dev, dtype=dt)
        gen = torch.Generator("cpu").manual_seed(9000)
        bel = B.Belief.from_prior(cp["n_per_class"], gen, dev, dt, resolution=cp["resolution"],
                                  rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
        for t, z in enumerate(traj.steps):
            iface = ORC.compute_interface(bel, [rv2.contrast_action(0.5, 1, 0)],
                                          tau_n_sigma=cp["tau_n_sigma"], min_consistent=cp["min_consistent"])
            mp, mm = iface.witness.model_plus, iface.witness.model_minus
            if mp != mm:
                comp["cross"] += 1
            elif mp == "core_shell_sphere":
                comp["intra_cs"] += 1
            else:
                comp["intra_pd"] += 1
            # advance belief with the oracle-field action
            d = rv2.oracle_field_decision(bel)
            a = rv2.contrast_action(d.c_star, d.qw, d.count)
            I = forward.intensity(z.model, z.theta[None, :], a, device=dev, dtype=dt, resolution=cp["resolution"])[0]
            y = forward.add_noise(I, a, gen, rel_floor=cp["rel_floor"], noise_model=cp["noise_model"])
            for mm2 in latent.MODEL_CLASSES:
                bel.chi2[mm2] = cp["belief_decay"] * bel.chi2[mm2]
            bel.update(a, y)
    tot = sum(comp.values())
    print(f"  witness composition over {tot} steps: {comp}")
    print(f"  cross-class fraction = {comp['cross']/max(1,tot):.2f}  "
          f"(low => oracle chases INTRA-class parameter ambiguity, not the decision-relevant twin)")
    return comp


if __name__ == "__main__":
    r0 = p0_autopsy()
    r2 = p2_witness_autopsy()
    Path("results/Rv2").mkdir(parents=True, exist_ok=True)
    Path("results/Rv2/p0p2.json").write_text(json.dumps({"P0": r0, "P2": r2}, indent=2))
