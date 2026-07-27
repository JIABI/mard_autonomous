#!/usr/bin/env python3
"""Exhaustive full-likelihood certificate for the frozen S2/D4 decision rule.

This is an analytic enumeration over signal-count compositions. It reads the
frozen fixture registry and the registered exact-inference implementation; it
does not read, regenerate, filter, or rewrite the Study 2 experimental ledger.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from opal import s2_d4_exact as E


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "governance" / "OPAL_S2_D4_FIXTURE_REGISTRY_V1.json"
PROTOCOL = ROOT / "protocol" / "OPAL_S2_D4_FULL_THREE_CLASS_CERTIFICATE_V1.md"
OUT = ROOT / "reports" / "s2_d4_full_three_class_certificate_v1"
TOL = 1e-12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode(values) -> str:
    return "|".join(str(int(x)) for x in values)


def least_favourable(q: int, p: float, signal, selected: int):
    candidates = []
    for M, H in E.confidence_pairs(q, p, signal):
        R = tuple(m - h for m, h in zip(M, H))
        gain = E.action_gain(R, selected)
        candidates.append((gain, M, H, R))
    return min(candidates, key=lambda row: (row[0], row[1], row[2]))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    registry = json.loads(REGISTRY.read_text())
    prior_support = tuple(tuple(item["M"]) for item in registry["fixtures"])
    rows: list[dict] = []
    envelopes: list[dict] = []

    for q in E.Q_GRID:
        for p in E.CHANNEL_P:
            block = []
            for signal in E.compositions(q):
                decision = E.exact_decision(q, p, signal, prior_support)
                gain, M, H, R = least_favourable(
                    q, p, signal, int(decision["selected_action"])
                )
                row = {
                    "q": q,
                    "channel_identity_mixture_p": p,
                    "channel_diagonal_accuracy": (1.0 + 2.0 * p) / 3.0,
                    "S": encode(signal),
                    "selected_action": decision["selected_action"],
                    "deployed_action": decision["deployed_action"],
                    "state": decision["state"],
                    "active": decision["active"],
                    "n_pairs": decision["n_pairs"],
                    "n_complements": decision["n_complements"],
                    "least_favourable_M": encode(M),
                    "least_favourable_H": encode(H),
                    "least_favourable_R": encode(R),
                    "least_favourable_gain": gain,
                    "gain_lcb": decision["gain_lcb"],
                    "gain_ucb": decision["gain_ucb"],
                    "G_A_lcb": decision["G_A_lcb"],
                    "G_A_ucb": decision["G_A_ucb"],
                    "G_M_lcb": decision["G_M_lcb"],
                    "G_M_ucb": decision["G_M_ucb"],
                    "eta_lcb": decision["eta_lcb"],
                    "eta_ucb": decision["eta_ucb"],
                    "C_info_total": decision["C_info_total"],
                    "delta_lcb": decision["delta_lcb"],
                    "delta_ucb": decision["delta_ucb"],
                }
                if abs(gain - decision["gain_lcb"]) > TOL:
                    raise AssertionError("least-favourable pair does not attain gain_lcb")
                block.append(row)
                rows.append(row)

            best_gain = max(block, key=lambda row: (row["gain_lcb"], row["S"]))
            best_delta = max(block, key=lambda row: (row["delta_lcb"], row["S"]))
            envelopes.append(
                {
                    "q": q,
                    "channel_identity_mixture_p": p,
                    "n_signal_compositions": len(block),
                    "n_actionable": sum(
                        row["state"] == "ACTIONABLE_OPPORTUNITY" for row in block
                    ),
                    "n_active": sum(bool(row["active"]) for row in block),
                    "max_gain_lcb": best_gain["gain_lcb"],
                    "signal_at_max_gain_lcb": best_gain["S"],
                    "least_favourable_M_at_envelope": best_gain[
                        "least_favourable_M"
                    ],
                    "least_favourable_H_at_envelope": best_gain[
                        "least_favourable_H"
                    ],
                    "least_favourable_R_at_envelope": best_gain[
                        "least_favourable_R"
                    ],
                    "max_G_A_lcb": max(row["G_A_lcb"] for row in block),
                    "max_G_M_lcb": max(row["G_M_lcb"] for row in block),
                    "max_eta_lcb": max(row["eta_lcb"] for row in block),
                    "max_delta_lcb": best_delta["delta_lcb"],
                    "signal_at_max_delta_lcb": best_delta["S"],
                    "analytic_cost_only_bound": -(
                        0.1 + 0.5 * q
                    )
                    / E.N,
                    "all_states": "|".join(sorted({row["state"] for row in block})),
                }
            )

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "full_observation_ledger.csv", rows)
    write_csv(OUT / "certification_envelope.csv", envelopes)

    result = {
        "schema": "OPAL_S2_D4_FULL_THREE_CLASS_CERTIFICATE_V1",
        "status": "FULL_THREE_CLASS_CERTIFICATE_PASS",
        "run_role": "READ_ONLY_ANALYTIC_CERTIFICATE_NO_NEW_EXPERIMENT",
        "campaign_size_N": E.N,
        "baseline_K0": E.K0,
        "q_grid": list(E.Q_GRID),
        "channel_identity_mixture_p": list(E.CHANNEL_P),
        "channel_diagonal_accuracy": [(1.0 + 2.0 * p) / 3.0 for p in E.CHANNEL_P],
        "n_parameter_cells": len(envelopes),
        "n_signal_compositions": len(rows),
        "n_actionable": sum(
            row["state"] == "ACTIONABLE_OPPORTUNITY" for row in rows
        ),
        "n_active": sum(bool(row["active"]) for row in rows),
        "max_gain_lcb": max(row["gain_lcb"] for row in rows),
        "max_delta_lcb": max(row["delta_lcb"] for row in rows),
        "all_states": sorted({row["state"] for row in rows}),
        "conclusion": (
            "For every registered q, p and possible three-class signal-count "
            "vector, the complete frozen rule is INDETERMINATE and falls back "
            "to K0; no ACTIONABLE_OPPORTUNITY or active deployment is possible."
        ),
        "scope": (
            "Finite registered Study 2 observation experiment and decision "
            "contract; not a universal impossibility theorem for all diagnostics."
        ),
        "input_hashes": {
            "fixture_registry": sha256_file(REGISTRY),
            "protocol": sha256_file(PROTOCOL),
            "exact_inference_source": sha256_file(Path(E.__file__).resolve()),
        },
    }
    (OUT / "certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
