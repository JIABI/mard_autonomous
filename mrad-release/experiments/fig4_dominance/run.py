"""Figure 4 — Conditional dominance under the certified gate: admission-gated MRAD
vs the open-loop family / learned arms / black-box filter on admitted vs rejected
banks, plus the observability panels (window-live discriminability). Drives certificatec
(scripts/certificate.py n3c) and the per-episode monitor OC.

    python -m experiments.fig4_dominance.run --smoke     # ~2 min
    python -m experiments.fig4_dominance.run             # full (~30 min)
"""
from __future__ import annotations
import argparse
import json

from experiments._common import style, collect, write_numbers, RESULTS
from mrad import certificate as certificate


def main(smoke=False, force=True):
    style()
    # certified-gate admission-gated MRAD evaluation (conditional dominance) +
    # the demoted per-episode evidence monitor (diagnostic OC)
    certificate.n3c_gated_mrad(smoke=smoke, force=force)
    certificate.n3b_monitor_oc(smoke=smoke, force=force)

    collect(RESULTS / "certificate/figs/n3b_monitor_oc.png", "fig4_observability_monitor_oc.png")

    nums = {}
    n3c = RESULTS / "certificate/n3c_gated.json"
    if n3c.exists():
        d = json.loads(n3c.read_text())
        pooled = d.get("pooled", {})
        nums["dominance"] = dict(
            gate=d.get("gate"), coordinate=d.get("coordinate"),
            n_admitted=pooled.get("n_admitted"), n_rejected=pooled.get("n_rejected"),
            pooled_admitted_margin=pooled.get("admitted"),
            never_worse=pooled.get("never_worse"),
            source="results/certificate/n3c_gated.json")
    n3b = RESULTS / "certificate/n3b_monitor.json"
    if n3b.exists():
        d = json.loads(n3b.read_text())
        nums["observability_monitor"] = dict(
            role=d.get("role"), best_operating=d.get("best_operating"),
            ratio_percentiles=d.get("ratio_percentiles"),
            source="results/certificate/n3b_monitor.json")
    nums["generating_command"] = "python -m experiments.fig4_dominance.run"
    write_numbers("fig4", nums)
    ap = nums.get("dominance", {}).get("pooled_admitted_margin") or {}
    print(f"[fig4] admitted margin={ap.get('mean_diff')} never_worse="
          f"{nums.get('dominance', {}).get('never_worse')}")
    print("[fig4] figure -> paper/figures/fig4_observability_monitor_oc.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced-scale run (fewer episodes); numbers are NOT paper-final"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); main(smoke=a.quick, force=True)
