"""Figure 5 — Generality: the Auto-MRAD pipeline transfers to a SECOND assay (XRD
moving Bragg peak, N4a) with the discovery library UNCHANGED, and to REAL operando
XAS data (DANOISE replay, N4b). Drives scripts/n4.py.

    python -m experiments.fig5_generality.run --smoke     # ~3 min (synthetic N4b stand-in)
    python -m experiments.fig5_generality.run             # full N4a
    python -m experiments.fig5_generality.run --real      # + DANOISE download + real replay
"""
from __future__ import annotations
import argparse
import json

from experiments._common import style, collect, write_numbers, RESULTS
from scripts import n4 as N4


def main(smoke=False, real=False, force=True):
    style()
    # N4a: XRD second assay (F-check, discovery, two-stage admission, MRAD banks)
    N4.fcheck(smoke=smoke)
    N4.discovery(smoke=smoke)
    N4.admission(smoke=smoke)
    N4.mrad(smoke=smoke)
    # N4b: real-data replay (DANOISE if --real, else synthetic stand-in)
    if real:
        N4.real_download(smoke=False)
        N4.real_preprocess(smoke=False, force=force)
        N4.real_validate(smoke=False, force=force)
        N4.real_admit(smoke=False, force=force)
        N4.real_replay(smoke=False, force=force)
    else:
        N4.real_admit(smoke=smoke)
        N4.real_replay(smoke=smoke)

    collect(RESULTS / "n4/figs/discovery_eta_vs_lattice.png", "fig5_xrd_discovery.png")
    collect(RESULTS / "n4/figs/mrad_per_bank.png", "fig5_xrd_dominance.png")
    collect(RESULTS / "n4/figs/real_replay_windows.png", "fig5_real_replay_windows.png")

    nums = {}
    for key, path in [("n4a_discovery", "n4/discovery.json"),
                      ("n4a_mrad", "n4/mrad.json"),
                      ("n4b_validate", "n4/real_validate.json"),
                      ("n4b_replay", "n4/real_replay.json")]:
        p = RESULTS / path
        if p.exists():
            d = json.loads(p.read_text())
            if key == "n4a_discovery":
                nums[key] = dict(corr_eta_landmark=d.get("corr_eta_landmark"),
                                 library_unchanged=d.get("library_unchanged"),
                                 d1_features=d.get("d1_features"), source=f"results/{path}")
            elif key == "n4a_mrad":
                nums[key] = dict(conditional_dominance=d.get("conditional_dominance"),
                                 pooled_admitted_margin=d.get("pooled_admitted_margin"),
                                 source=f"results/{path}")
            elif key == "n4b_validate":
                nums[key] = dict(verdict=d.get("verdict"), primary=d.get("primary"),
                                 series=[(s["name"], s["mobility_ratio"], s["qualified"])
                                         for s in d.get("series", [])], source=f"results/{path}")
            elif key == "n4b_replay":
                nums[key] = dict(tracker_dominates=d.get("tracker_dominates"),
                                 backend=d.get("backend"), sample=d.get("sample"),
                                 source=f"results/{path}")
    nums["generating_command"] = "python -m experiments.fig5_generality.run" + (" --real" if real else "")
    write_numbers("fig5", nums)
    print(f"[fig5] XRD discovery corr={nums.get('n4a_discovery', {}).get('corr_eta_landmark')} | "
          f"N4b {'REAL' if real else 'synthetic'} verdict="
          f"{nums.get('n4b_validate', {}).get('verdict')}")
    print("[fig5] figures -> paper/figures/fig5_{xrd_discovery,xrd_dominance,real_replay_windows}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--real", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); main(smoke=a.smoke, real=a.real, force=True)
