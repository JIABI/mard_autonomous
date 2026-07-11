"""Figure 5 - Generality: the pipeline transfers to a SECOND assay (XRD moving
Bragg peak) with the discovery library UNCHANGED, and to REAL operando XAS data
(DANOISE replay). The replay uses the real dataset ONLY (auto-download, md5-verified);
there is no synthetic fallback.

    python -m experiments.fig5_generality.run            # full
    python -m experiments.fig5_generality.run --quick    # reduced-scale (not paper-final)
"""
from __future__ import annotations
import argparse
import json

from experiments._common import style, collect, write_numbers, RESULTS
from mrad import generality as G


def main(quick=False, force=True):
    style()
    # second assay (XRD): forward-check, discovery (unchanged library), admission, tracker
    G.forward_check(smoke=quick)
    G.discovery(smoke=quick)
    G.admission(smoke=quick)
    G.mrad(smoke=quick)
    # real operando-XAS replay (real dataset only; hard error if unavailable)
    G.real_download(smoke=False)
    G.real_preprocess(smoke=False, force=force)
    G.real_validate(smoke=False, force=force)
    G.real_admit(smoke=False, force=force)
    G.real_replay(smoke=False, force=force)

    collect(RESULTS / "generality/figs/discovery_eta_vs_lattice.png", "fig5_xrd_discovery.png")
    collect(RESULTS / "generality/figs/mrad_per_bank.png", "fig5_xrd_dominance.png")
    collect(RESULTS / "generality/figs/real_replay_windows.png", "fig5_real_replay_windows.png")

    nums = {}
    for key, path in [("xrd_discovery", "generality/discovery.json"),
                      ("xrd_dominance", "generality/mrad.json"),
                      ("real_validate", "generality/real_validate.json"),
                      ("real_replay", "generality/real_replay.json")]:
        p = RESULTS / path
        if p.exists():
            d = json.loads(p.read_text())
            nums[key] = {k: d.get(k) for k in
                         ("corr_eta_landmark", "library_unchanged", "conditional_dominance",
                          "pooled_admitted_margin", "verdict", "primary", "tracker_dominates",
                          "backend", "sample") if k in d}
            nums[key]["source"] = f"results/{path}"
    nums["generating_command"] = "python -m experiments.fig5_generality.run"
    write_numbers("fig5", nums)
    print(f"[fig5] XRD discovery corr={nums.get('xrd_discovery', {}).get('corr_eta_landmark')} | "
          f"real replay verdict={nums.get('real_validate', {}).get('verdict')}")
    print("[fig5] figures -> paper/figures/fig5_*.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="reduced-scale run (fewer episodes); numbers are NOT paper-final")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(quick=a.quick, force=True)
