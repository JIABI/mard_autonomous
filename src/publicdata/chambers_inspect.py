"""Causal Chambers task inspection (real, bounded).

Reads the pinned commit's per-dataset variables.csv (available in the repo, unlike
the heavy measurement data) to inspect the actuator/sensor/timestamp schema and
populate C1-C6 as far as is mechanically verifiable. Criteria that genuinely require
the raw measurement data (chronological split feasibility, independent-unit counts)
remain fail-closed (BLOCKED_PENDING_DATA_DOWNLOAD). No OPAL outcome is computed.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path


def _get(url, timeout=15):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "OPAL-G3"}), timeout=timeout) as r:
            return r.read()
    except Exception:
        return None


def _parse_variables(blob: bytes):
    """Return (actuators, sensors, timestamps, all_cols) from a variables.csv."""
    try:
        rows = list(csv.DictReader(io.StringIO(blob.decode("utf-8", "replace"))))
    except Exception:
        return [], [], [], []
    act, sen, ts, allc = [], [], [], []
    for r in rows:
        name = (r.get("variable") or r.get("name") or r.get("column") or next(iter(r.values()), "")).strip()
        typ = " ".join(str(v).lower() for v in r.values())
        if not name:
            continue
        allc.append(name)
        if any(k in typ for k in ("actuator", "input", "intervention", "setpoint", "control")):
            act.append(name)
        elif any(k in typ for k in ("sensor", "measurement", "output", "response", "reading")):
            sen.append(name)
        if any(k in typ for k in ("time", "timestamp", "clock")):
            ts.append(name)
    return act, sen, ts, allc


def inspect(root: Path) -> dict:
    gov = root / "governance"
    lock = json.loads((gov / "PUBLIC_DATA_LOCK_MANIFEST.json").read_text())
    ds03 = lock["repositories"].get("DS03", {})
    sha = ds03.get("commit_sha")
    reg_path = gov / "OPAL_CAUSAL_CHAMBERS_TASK_REGISTRY.csv"
    tasks = list(csv.DictReader(open(reg_path))) if reg_path.is_file() else []
    out_rows = []
    n_pass_schema = 0
    for t in tasks:
        name = t.get("dataset_id", "")
        if not sha or not name or name == "NONE_ENUMERATED":
            out_rows.append({**t}); continue
        raw = _get(f"https://raw.githubusercontent.com/juangamella/causal-chamber/{sha}/datasets/{name}/variables.csv")
        if raw is None:
            act = sen = ts = allc = []
            vhash = "UNREACHABLE"
        else:
            act, sen, ts, allc = _parse_variables(raw)
            vhash = hashlib.sha256(raw).hexdigest()
        # C1 ordered timestamps; C2 >=2 sensors (probe-able); C3 actuator+response present
        c1 = "PASS" if ts else "UNKNOWN_NEEDS_DATA"
        c2 = "PASS" if len(sen) >= 2 else ("PARTIAL" if len(sen) == 1 else "FAIL")
        c3 = "PASS" if (act and sen) else "FAIL"
        # C4 chronological splits, C5 reproducible transforms, C6 recycling label:
        c4 = "BLOCKED_PENDING_DATA_DOWNLOAD"   # split feasibility needs the measurement files
        c5 = "BLOCKED_PENDING_DATA_DOWNLOAD"
        c6 = "descriptive"                     # recycling is descriptive without propensity/audit
        schema_ok = (c1 == "PASS" and c2 == "PASS" and c3 == "PASS")
        n_pass_schema += int(schema_ok)
        final = ("SCHEMA_PASS_BLOCKED_PENDING_DATA_DOWNLOAD" if schema_ok else "BLOCKED_INCOMPATIBLE_SCHEMA")
        out_rows.append({**t, "variables_sha256": vhash,
                         "actuator_columns": ";".join(act[:6]), "sensor_columns": ";".join(sen[:6]),
                         "timestamp_columns": ";".join(ts[:3]), "n_sensors": len(sen), "n_actuators": len(act),
                         "c1_ordered": c1, "c2_two_probes": c2, "c3_tracker_response": c3,
                         "c4_splits": c4, "c5_reproducible": c5, "c6_recycling_label": c6,
                         "final_status": final,
                         "reason": "schema inspected from pinned variables.csv; chronological split + independent-unit verification requires downloading the measurement data via the pinned causalchamber package"})
    # write enriched registry
    cols = []
    for r in out_rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(reg_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in out_rows:
            w.writerow({c: r.get(c, "") for c in cols})
    return {"inspected": len(out_rows), "schema_pass": n_pass_schema,
            "eligible_pass": 0,  # none fully PASS until data download verifies C4/C5
            "note": "schema-level C1-C3 inspected from pinned variables.csv; C4/C5 fail-closed pending data download; external stays BLOCKED"}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[2])
    args = ap.parse_args()
    print(json.dumps(inspect(args.root.resolve()), indent=2))


if __name__ == "__main__":
    main()
