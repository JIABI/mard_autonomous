"""Figure 2 — Auto-discovery of the decision-sufficient coordinate + two-stage
admission on the five-control suite (contrast_matching, fixed_peak_distractor,
hidden_qstar_accumulation, distractor_ffmin, dose_limited_transient).

Reproduces: the discovered coordinate correlates with the true landmark using an
UNCHANGED generic descriptor library, and the two-stage gate admits exactly the one
non-substitutable control. Drives the discovery-suite pipeline (mrad/discovery.py +
admission.py via scripts/discovery_run.py).

    python -m experiments.fig2_discovery.run --smoke     # ~1 min
    python -m experiments.fig2_discovery.run             # full (~20 min)
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from experiments._common import style, collect, write_numbers, RESULTS
from mrad import discovery_suite as DR


def main(smoke=False, force=True):
    style()
    # 1. run the five-control suite end-to-end (Stage A discovery + Stage B probe)
    for name in DR.ASSAY_ORDER:
        DR.run_one(name, smoke=smoke, force=force)
    DR.run_sens(smoke=smoke, force=force)
    DR.report()

    # 2. collect the paper figure (suff-vs-dimension across the five controls)
    collect(RESULTS / "discovery/figs/suff_vs_dim.png", "fig2_discovery_suff_vs_dim.png")

    # 3. headline numbers: per-control final verdict + the positive-control corr
    nums = {"controls": {}}
    for name in DR.ASSAY_ORDER:
        p = RESULTS / "discovery" / f"{name}.json"
        if p.exists():
            r = json.loads(p.read_text())
            disc = (r.get("stage_a") or {}).get("discovery") or {}
            nums["controls"][name] = dict(
                final_verdict=r["final_verdict"],
                stage_a=r["admission_stage_a"],
                corr_eta_landmark=disc.get("corr_eta_landmark_d1"),
                n_twins=r["n_twins"],
                source=str(p.relative_to(RESULTS.parent)))
    dose = nums["controls"].get("dose_limited_transient", {})
    nums["headline"] = dict(
        positive_control="dose_limited_transient",
        corr_discovered_eta_vs_qstar=dose.get("corr_eta_landmark"),
        n_admitted=sum(1 for v in nums["controls"].values() if v["final_verdict"] == "ADMITTED"),
        generating_command="python -m experiments.fig2_discovery.run")
    write_numbers("fig2", nums)
    print(f"[fig2] admitted={nums['headline']['n_admitted']}/5  "
          f"corr(eta,q*)={nums['headline']['corr_discovered_eta_vs_qstar']}")
    print("[fig2] figure -> paper/figures/fig2_discovery_suff_vs_dim.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced-scale run (fewer episodes); numbers are NOT paper-final")
    ap.add_argument("--force", action="store_true", default=True)
    a = ap.parse_args()
    main(smoke=a.quick, force=True)
