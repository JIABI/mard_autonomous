#!/usr/bin/env python3
"""Run the four OPAL-G3 D2 test suites and write REAL test evidence bound to the code tree.

Produces reports/adoption_v4_test_gate.json recording, per suite: the exact command, exit code,
test count, plus a timestamp, the config hashes, and a code-tree hash over src/opal/*.py and
tests/test_*.py. The final gate later refuses to emit readiness unless this recorded code-tree
hash still equals the current source/test tree — so tests must post-date any later code edit.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUITES = ["test_opal", "test_costaligned_v2", "test_costaligned_v3", "test_adoption_v4",
          "test_final_gate", "test_opal_s_g3_d3_design"]
CONFIGS = ["config/opal_g3_d2_adoption_v4.json", "config/opal_g3_d2_adoption_v4_development.json",
           "config/opal_g3_d2_adoption_v4_internal_validation.json", "config/opal_g3_d2_v3_reanalysis.json"]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_tree_hash() -> str:
    rels = sorted([str(p.relative_to(ROOT)) for p in (ROOT / "src" / "opal").glob("*.py")]
                  + [str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("test_*.py")])
    h = hashlib.sha256()
    for rel in rels:
        p = ROOT / rel
        h.update(rel.encode()); h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def run_suite(name: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl-opal")
    cmd = [sys.executable, "-m", "unittest", name]
    r = subprocess.run(cmd, cwd=str(ROOT / "tests"), env=env, capture_output=True, text=True)
    tail = (r.stderr or "") + (r.stdout or "")
    m = re.search(r"Ran (\d+) tests", tail)
    passed = ("\nOK" in tail) or tail.strip().endswith("OK")
    return {"name": name, "command": "python3 -m unittest " + name + "  (cwd=tests, PYTHONPATH=src)",
            "exit_code": r.returncode, "tests": int(m.group(1)) if m else -1, "passed": bool(passed)}


def main() -> int:
    suites = [run_suite(s) for s in SUITES]
    total = sum(max(s["tests"], 0) for s in suites)
    all_passed = all(s["exit_code"] == 0 and s["passed"] for s in suites)
    evidence = {
        "schema": "OPAL-G3-D2-ADOPTION-v4-TEST-GATE",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "suites": suites,
        "total_tests": total,
        "all_passed": all_passed,
        "code_tree_hash": code_tree_hash(),
        "config_hashes": {c: _sha(ROOT / c) for c in CONFIGS if (ROOT / c).is_file()},
    }
    out = ROOT / "reports"; out.mkdir(parents=True, exist_ok=True)
    (out / "adoption_v4_test_gate.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({"all_passed": all_passed, "total_tests": total,
                      "suites": {s["name"]: s["exit_code"] for s in suites}}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
