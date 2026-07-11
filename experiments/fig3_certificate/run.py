"""Figure 3 — Bank-level admission certificate: estimator quality (bias/RMSE, ROC,
value-safety frontier) + calibration (declared vs realized false-admit over the
guarantee region). Drives the N23 pipeline (scripts/n23.py).

    python -m experiments.fig3_certificate.run --smoke    # ~2 min
    python -m experiments.fig3_certificate.run            # full (~40 min, bank ground-truth)
"""
from __future__ import annotations
import argparse
import json

from experiments._common import style, collect, write_numbers, RESULTS
from scripts import n23 as N23


def main(smoke=False, force=True):
    style()
    # Part 0 anchoring + N2 estimator + N3a certified-gate calibration
    N23.anchor(smoke=smoke)
    N23.n2_analysis(smoke=smoke, force=force)
    N23.n3a_calibration(smoke=smoke, force=force)

    collect(RESULTS / "n23/figs/n2_roc_frontier.png", "fig3_certificate_frontier.png")
    collect(RESULTS / "n23/figs/n3a_calibration.png", "fig3_certificate_calibration.png")

    nums = {}
    n2 = RESULTS / "n23/n2_analysis.json"
    if n2.exists():
        d = json.loads(n2.read_text())
        op = d.get("operating_point", {})
        nums["n2"] = dict(bias_rmse=d.get("bias_rmse"), operating_point=op,
                          criterion_met=d.get("criterion_met"),
                          source="results/n23/n2_analysis.json")
    n3a = RESULTS / "n23/n3a_calibration.json"
    if n3a.exists():
        d = json.loads(n3a.read_text())
        nums["n3a"] = dict(
            resolution=d.get("resolution"),
            all_conservative_guarantee_region=d.get("all_conservative"),
            calibration={k: v.get("realized_clear") for k, v in d.get("calibration", {}).items()},
            value_certified=d.get("value_certified"), value_raw=d.get("value_raw_point"),
            source="results/n23/n3a_calibration.json")
    nums["generating_command"] = "python -m experiments.fig3_certificate.run"
    write_numbers("fig3", nums)
    print("[fig3] figures -> paper/figures/fig3_certificate_{frontier,calibration}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); main(smoke=a.smoke, force=True)
