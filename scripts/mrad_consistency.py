"""Consistency check: dump the effective config MRAD's episodes use and diff it
against the reference (Gate A / R3) values. Fail non-zero on any drift."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.optionA_pre_probe_fc5 as pp
import scripts.optionA_fcheck as fc

# reference values used by Gate A (`optionA_gateA_full.py`) and R3 (`optionA_r3.py`),
# both of which imported the same `pp` module. Anchoring here so any future drift
# breaks the CI.
REF = dict(H=20, N_SCANS=4, W_WINDOW=5, QC_LO=0.011, QC_HI=0.075,
           DRIFT_FRAC=0.5, SURVEY_RES=0.9, SURVEY_COUNT=1.2,
           RESOLVE_RES=0.02, RESOLVE_COUNT=300.0, DECAY=0.7,
           THRESH_LOGR=6.0, A_PEAK=0.5, FRAC_S=0.025)


def main():
    active = dict(H=pp.H, N_SCANS=pp.N_SCANS, W_WINDOW=pp.W_WINDOW,
                  QC_LO=pp.QC_LO, QC_HI=pp.QC_HI, DRIFT_FRAC=pp.DRIFT_FRAC,
                  SURVEY_RES=pp.SURVEY_RES, SURVEY_COUNT=pp.SURVEY_COUNT,
                  RESOLVE_RES=pp.RESOLVE_RES, RESOLVE_COUNT=pp.RESOLVE_COUNT,
                  DECAY=pp.DECAY, THRESH_LOGR=pp.THRESH_LOGR,
                  A_PEAK=fc.A_PEAK, FRAC_S=fc.FRAC_S)
    diffs = {}
    for k, want in REF.items():
        got = active[k]
        if abs(float(got) - float(want)) > 1e-9:
            diffs[k] = dict(reference=want, active=got)
    Path("results/mrad").mkdir(parents=True, exist_ok=True)
    Path("results/mrad/consistency.json").write_text(json.dumps(
        dict(active=active, reference=REF, drift=diffs), indent=2))
    if diffs:
        print("[consistency] DRIFT DETECTED — do NOT trust cross-stage comparisons:")
        for k, v in diffs.items():
            print(f"  {k}: reference={v['reference']}  active={v['active']}")
        sys.exit(2)
    print("[consistency] OK — all Gate-A/R3 physical params byte-identical")


if __name__ == "__main__":
    main()
