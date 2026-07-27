#!/usr/bin/env python3
"""Independent structural validation of the full three-class certificate."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from opal import s2_d4_exact as E


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "s2_d4_full_three_class_certificate_v1"
TOL = 1e-12


def decode(value: str):
    return tuple(int(x) for x in value.split("|"))


def main() -> int:
    certificate = json.loads((OUT / "certificate.json").read_text())
    rows = list(csv.DictReader((OUT / "full_observation_ledger.csv").open()))
    envelopes = list(csv.DictReader((OUT / "certification_envelope.csv").open()))
    expected_rows = sum(math.comb(q + 2, 2) for q in E.Q_GRID) * len(E.CHANNEL_P)

    checks = {
        "registered_parameter_cells_complete": len(envelopes)
        == len(E.Q_GRID) * len(E.CHANNEL_P),
        "all_signal_compositions_complete": len(rows) == expected_rows,
        "no_actionable_state": all(
            row["state"] != "ACTIONABLE_OPPORTUNITY" for row in rows
        ),
        "no_active_deployment": all(row["active"] == "False" for row in rows),
        "gain_envelope_nonpositive": max(float(row["gain_lcb"]) for row in rows)
        <= TOL,
        "net_envelope_strictly_negative": max(
            float(row["delta_lcb"]) for row in rows
        )
        < -TOL,
        "least_favourable_pair_attains_bound": True,
        "cost_identity_holds": True,
        "signal_support_exact": True,
        "certificate_counts_match": (
            int(certificate["n_signal_compositions"]) == len(rows)
            and int(certificate["n_actionable"]) == 0
            and int(certificate["n_active"]) == 0
        ),
    }

    for row in rows:
        q = int(row["q"])
        signal = decode(row["S"])
        M = decode(row["least_favourable_M"])
        H = decode(row["least_favourable_H"])
        R = decode(row["least_favourable_R"])
        selected = int(row["selected_action"])
        if sum(signal) != q or len(signal) != E.J:
            checks["signal_support_exact"] = False
        if (M, H) not in E.confidence_pairs(q, float(row["channel_identity_mixture_p"]), signal):
            checks["least_favourable_pair_attains_bound"] = False
        if tuple(m - h for m, h in zip(M, H)) != R:
            checks["least_favourable_pair_attains_bound"] = False
        gain = E.action_gain(R, selected)
        if abs(gain - float(row["gain_lcb"])) > TOL:
            checks["least_favourable_pair_attains_bound"] = False
        expected_delta = ((E.N - q) / E.N) * float(row["gain_lcb"]) - (
            float(row["C_info_total"]) / E.N
        )
        if abs(expected_delta - float(row["delta_lcb"])) > TOL:
            checks["cost_identity_holds"] = False

    failed = [name for name, passed in checks.items() if not passed]
    report = {
        "schema": "OPAL_S2_D4_FULL_THREE_CLASS_VALIDATION_V1",
        "status": (
            "FULL_THREE_CLASS_CERTIFICATE_VALIDATION_PASS"
            if not failed
            else "FULL_THREE_CLASS_CERTIFICATE_VALIDATION_FAIL"
        ),
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed": failed,
        "checks": checks,
    }
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
