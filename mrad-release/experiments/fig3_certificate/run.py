"""Figure 3 — Bank-level admission certificate: estimator quality (bias/RMSE, ROC,
value-safety frontier) + calibration (declared vs realized false-admit over the
guarantee region). Drives the certificate pipeline (scripts/certificate.py).

    python -m experiments.fig3_certificate.run --smoke    # ~2 min
    python -m experiments.fig3_certificate.run            # full (~40 min, bank ground-truth)
"""
from __future__ import annotations
import argparse
import json

from experiments._common import style, collect, write_numbers, RESULTS
from mrad import certificate as certificate


def main(smoke=False, force=True):
    style()
    # Part 0 anchoring + N2 estimator + N3a certified-gate calibration
    certificate.anchor(smoke=smoke)
    certificate.n2_analysis(smoke=smoke, force=force)
    certificate.n3a_calibration(smoke=smoke, force=force)

    collect(RESULTS / "certificate/figs/n2_roc_frontier.png", "fig3_certificate_frontier.png")
    collect(RESULTS / "certificate/figs/n3a_calibration.png", "fig3_certificate_calibration.png")

    nums = {}
    n2 = RESULTS / "certificate/n2_analysis.json"
    if n2.exists():
        d = json.loads(n2.read_text())
        op = d.get("operating_point", {})
        nums["n2"] = dict(bias_rmse=d.get("bias_rmse"), operating_point=op,
                          criterion_met=d.get("criterion_met"),
                          source="results/certificate/n2_analysis.json")
    n3a = RESULTS / "certificate/n3a_calibration.json"
    if n3a.exists():
        d = json.loads(n3a.read_text())
        nums["n3a"] = dict(
            resolution=d.get("resolution"),
            all_conservative_guarantee_region=d.get("all_conservative"),
            calibration={k: v.get("realized_clear") for k, v in d.get("calibration", {}).items()},
            value_certified=d.get("value_certified"), value_raw=d.get("value_raw_point"),
            source="results/certificate/n3a_calibration.json")
    nums["generating_command"] = "python -m experiments.fig3_certificate.run"
    write_numbers("fig3", nums)
    print("[fig3] figures -> paper/figures/fig3_certificate_{frontier,calibration}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced-scale run (fewer episodes); numbers are NOT paper-final"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); main(smoke=a.quick, force=True)
