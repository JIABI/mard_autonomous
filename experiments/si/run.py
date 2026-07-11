"""Supplementary reproductions:
  S1 — failure ledger: the two-stage suite's negative controls each rejected at the
       correct stage (contrast=no-coordinate, fixed_peak=immobile, accumulation &
       ff-distractor=substitutable).  (reuses the fig2 discovery artifacts)
  S4 — per-episode evidence monitor operating characteristic (demoted to a
       diagnostic).  (N23 n3b)
  S5 — certificate calibration table across delta.  (N23 n3a)

    python -m experiments.si.run [--smoke]
"""
from __future__ import annotations
import argparse
import json

from experiments._common import style, collect, write_numbers, RESULTS
from scripts import discovery_run as DR
from scripts import n23 as N23


def main(smoke=False, force=True):
    style()
    # S1 failure ledger — ensure the five-control discovery artifacts exist
    need = [RESULTS / "discovery" / f"{n}.json" for n in DR.ASSAY_ORDER]
    if force or not all(p.exists() for p in need):
        for name in DR.ASSAY_ORDER:
            DR.run_one(name, smoke=smoke, force=force)
    ledger = {}
    for name in DR.ASSAY_ORDER:
        p = RESULTS / "discovery" / f"{name}.json"
        if p.exists():
            r = json.loads(p.read_text())
            ledger[name] = r["final_verdict"]

    # S4 monitor OC + S5 calibration
    N23.n3b_monitor_oc(smoke=smoke, force=force)
    N23.n3a_calibration(smoke=smoke, force=force)
    collect(RESULTS / "n23/figs/n3b_monitor_oc.png", "S4_monitor_oc.png", ed=True)
    collect(RESULTS / "n23/figs/n3a_calibration.png", "S5_calibration.png", ed=True)

    nums = {"S1_failure_ledger": ledger}
    n3a = RESULTS / "n23/n3a_calibration.json"
    if n3a.exists():
        d = json.loads(n3a.read_text())
        nums["S5_calibration"] = {k: dict(declared=v["declared"], realized_clear=v["realized_clear"],
                                          conservative=v["conservative"])
                                  for k, v in d.get("calibration", {}).items()}
    nums["generating_command"] = "python -m experiments.si.run"
    write_numbers("si", nums)
    print(f"[si] failure ledger: {ledger}")
    print("[si] figures -> paper/extended_data/{S4_monitor_oc,S5_calibration}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); main(smoke=a.smoke, force=True)
