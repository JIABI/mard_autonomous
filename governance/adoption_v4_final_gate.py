#!/usr/bin/env python3
"""OPAL-G3 D2 ADOPTION-v4 FINAL GATE — binds readiness to the exact pipeline code + evidence.

Two modes:
  --write-readiness   run every gate; ATOMICALLY write FINAL_ADOPTION_V4_READINESS.{json,md}.
                      READY only if ALL gates pass; otherwise the file records NOT_READY /
                      development_permitted=false. Requires --smoke, --reanalysis, --test-evidence.
  --check-only        re-verify the *existing* readiness file against the CURRENT files: status
                      READY + development_permitted=true + every recorded hash still matches +
                      the recorded smoke / reanalysis / test-evidence still PASS. Non-zero exit if
                      anything is off (used by the --development runner gate). No files written.

Gates (all must hold):
  * completion ledger: B3..B7,B9 == FIXED_VERIFIED AND prior B1,B2,B8 == FIXED_VERIFIED
    (a bare "FIXED" is NOT accepted); no OPEN / PARTIAL / FIXED_CODE anywhere.
  * D1 immutability manifest: 37/37 files unchanged.
  * protected-history tree hashes (governance/adoption_v4_baseline_hashes.json) unchanged.
  * canonical adoption-v4 SMOKE validator report: status == PASS.
  * full v3-DEVELOPMENT reanalysis validator report: status == PASS AND development-reanalysis
    semantics (run_role, source_is_full_development, smoke_semantics=false, source_ok).
  * real test evidence (reports/adoption_v4_test_gate.json): all four suites green AND its recorded
    code-tree hash equals the CURRENT source/test tree (tests must post-date any later code edit).
  * readiness is bound to the SHA-256 of every load-bearing file (pipeline modules, runner, the three
    adoption configs, the V2 contract, the H registry, the completion ledger, and the test evidence).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
READY_MARKER = "READY_TO_RUN_ADOPTION_V4_DEVELOPMENT_HREF1000"
NOT_READY = "NOT_READY_ADOPTION_V4_FINAL_GATE_INCOMPLETE"

# --- files whose SHA-256 the readiness marker is bound to (any edit invalidates the marker) ---
HASH_BINDING = [
    "src/opal/k_selector_v4.py", "src/opal/soft_experts_v4.py", "src/opal/inference_d2.py",
    "src/opal/generate_d2.py", "src/opal/reduce_d2.py", "src/opal/validate_d2.py", "src/opal/cost_contract.py",
    "run_opal_g3_d2_adoption_v4.sh",
    "config/opal_g3_d2_adoption_v4.json", "config/opal_g3_d2_adoption_v4_development.json",
    "config/opal_g3_d2_adoption_v4_internal_validation.json",
    "governance/DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json",
    "governance/H_SCENARIO_REGISTRY_V1.csv",
    "governance/ADOPTION_V4_B3_B9_COMPLETION_LEDGER.json",
]
# source + tests that the test-evidence code-tree hash must cover
CODE_TREE = sorted([str(p.relative_to(ROOT)) for p in (ROOT / "src" / "opal").glob("*.py")]
                   + [str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("test_*.py")])
LEDGER = "governance/ADOPTION_V4_B3_B9_COMPLETION_LEDGER.json"
D1_MANIFEST = "governance/d1_immutability/d1_manifest.sha256"
BASELINE = "governance/adoption_v4_baseline_hashes.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tree_hash(paths) -> str:
    h = hashlib.sha256()
    for rel in sorted(paths):
        p = ROOT / rel
        h.update(rel.encode()); h.update(hashlib.sha256(p.read_bytes()).digest() if p.is_file() else b"MISSING")
    return h.hexdigest()


def code_hashes() -> dict:
    return {m: (_sha(ROOT / m) if (ROOT / m).is_file() else "MISSING") for m in HASH_BINDING}


def d1_unchanged() -> tuple[int, int, int]:
    ok = bad = miss = 0
    for line in (ROOT / D1_MANIFEST).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        h, rel = parts[0], parts[1].strip()
        p = ROOT / rel
        if not p.exists():
            miss += 1
        elif _sha(p) == h:
            ok += 1
        else:
            bad += 1
    return ok, bad, miss


def protected_history_ok() -> tuple[bool, list]:
    base = json.loads((ROOT / BASELINE).read_text())
    bad = []

    def tree(d):
        p = ROOT / d
        h = hashlib.sha256()
        for f in sorted(p.rglob("*")):
            if f.is_file():
                h.update(f.relative_to(p).as_posix().encode()); h.update(hashlib.sha256(f.read_bytes()).digest())
        return h.hexdigest()

    for k, v in base.items():
        if k == "D1_manifest":
            if _sha(ROOT / "governance/d1_immutability/d1_manifest.sha256") != v["sha256"]:
                bad.append(k)
        elif "sha256" in v and (ROOT / k).is_file():
            if _sha(ROOT / k) != v["sha256"]:
                bad.append(k)
        elif "tree_sha256" in v and (ROOT / k).is_dir():
            if tree(k) != v["tree_sha256"]:
                bad.append(k)
    return (len(bad) == 0), bad


def ledger_gate() -> tuple[bool, dict]:
    led = json.loads((ROOT / LEDGER).read_text())
    items = {k: v["status"] for k, v in led["items"].items()}
    prior = led.get("already_fixed_prior", {})
    need_items = ["B3_soft_experts", "B4_probe_remainder", "B5_real_factorial", "B6_bootstrap_plan",
                  "B7_independent_hstar", "B9_validator_tests_reanalysis"]
    need_prior = ["B1", "B2", "B8"]
    items_ok = all(items.get(k) == "FIXED_VERIFIED" for k in need_items)
    prior_ok = all(prior.get(k) == "FIXED_VERIFIED" for k in need_prior)  # bare "FIXED" is NOT accepted
    no_open = all(s not in ("OPEN", "PARTIAL", "IN_PROGRESS", "FIXED_CODE", "FIXED") for s in items.values())
    return (items_ok and prior_ok and no_open), {"items": items, "prior": prior,
            "items_ok": items_ok, "prior_ok": prior_ok, "no_open_partial_fixed": no_open}


def validator_status(out_dir: str | None) -> str:
    if not out_dir:
        return "NOT_PROVIDED"
    for base in (ROOT / out_dir, Path(out_dir)):
        p = base / "reports" / "d2_validation.json"
        if p.is_file():
            return json.loads(p.read_text()).get("status", "UNKNOWN")
    return "MISSING_REPORT"


def _read_validation(out_dir: str | None) -> dict:
    if not out_dir:
        return {}
    for base in (ROOT / out_dir, Path(out_dir)):
        p = base / "reports" / "d2_validation.json"
        if p.is_file():
            return json.loads(p.read_text())
    return {}


def reanalysis_gate(out_dir: str | None) -> tuple[bool, dict]:
    v = _read_validation(out_dir)
    d = {"status": v.get("status"), "run_role": v.get("run_role"),
         "source_is_full_development": v.get("source_is_full_development"),
         "smoke_semantics": v.get("smoke_semantics"),
         "development_reanalysis_source_ok": v.get("development_reanalysis_source_ok")}
    ok = (v.get("status") == "PASS" and v.get("run_role") == "DEVELOPMENT_REANALYSIS_NOT_CONFIRMATORY"
          and v.get("source_is_full_development") is True and v.get("smoke_semantics") is False
          and v.get("development_reanalysis_source_ok") is True)
    return ok, d


def test_evidence_gate(path: str | None) -> tuple[bool, dict]:
    if not path:
        return False, {"error": "no test evidence path"}
    p = ROOT / path if (ROOT / path).is_file() else Path(path)
    if not p.is_file():
        return False, {"error": f"missing test evidence {path}"}
    ev = json.loads(p.read_text())
    cur_tree = _tree_hash(CODE_TREE)
    suite_names = {s.get("name") for s in ev.get("suites", [])}
    required = {"test_opal", "test_costaligned_v2", "test_costaligned_v3", "test_adoption_v4"}
    d = {"all_passed": ev.get("all_passed"), "total_tests": ev.get("total_tests"),
         "recorded_code_tree_hash": ev.get("code_tree_hash"), "current_code_tree_hash": cur_tree,
         "code_tree_matches": (ev.get("code_tree_hash") == cur_tree),
         "suites": sorted(suite_names), "required_present": required <= suite_names}
    ok = bool(ev.get("all_passed")) and d["code_tree_matches"] and int(ev.get("total_tests", 0)) >= 220 \
        and required <= suite_names and all(int(s.get("exit_code", 1)) == 0 for s in ev.get("suites", []))
    return ok, d


def compute_gates(smoke, reanalysis, test_evidence) -> tuple[dict, dict]:
    ledger_ok, ledger_detail = ledger_gate()
    d1_ok, d1_bad, d1_miss = d1_unchanged()
    hist_ok, hist_bad = protected_history_ok()
    smoke_status = validator_status(smoke)
    reanalysis_ok, reanalysis_detail = reanalysis_gate(reanalysis)
    tests_ok, tests_detail = test_evidence_gate(test_evidence)
    gates = {
        "ledger_all_fixed_verified": ledger_ok,
        "d1_immutability_37_37": (d1_ok == 37 and d1_bad == 0 and d1_miss == 0),
        "protected_history_unchanged": hist_ok,
        "smoke_validator_pass": (smoke_status == "PASS"),
        "reanalysis_development_pass": reanalysis_ok,
        "test_evidence_pass_and_bound": tests_ok,
    }
    detail = {
        "ledger": ledger_detail,
        "d1": {"unchanged": d1_ok, "changed": d1_bad, "missing": d1_miss},
        "protected_history_changed": hist_bad,
        "smoke_validator_status": smoke_status,
        "reanalysis": reanalysis_detail,
        "test_evidence": tests_detail,
        "recorded_paths": {"smoke": smoke, "reanalysis": reanalysis, "test_evidence": test_evidence},
    }
    return gates, detail


def build_verdict(gates, detail) -> dict:
    all_pass = all(gates.values())
    return {
        "status": (READY_MARKER if all_pass else NOT_READY),
        "development_permitted": all_pass,
        "gates": gates,
        "gate_detail": detail,
        "readiness_bound_to_code_hashes": code_hashes(),
        "code_tree_hash": _tree_hash(CODE_TREE),
        "evidentiary_status": "DEVELOPMENT_ONLY_NOT_CONFIRMATORY",
        "author_signed": False,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "note": ("All gates PASS. Marker is valid ONLY for the recorded code hashes; any pipeline / config /"
                 " contract / ledger / test-evidence edit changes a hash and invalidates it."
                 if all_pass else "One or more gates not satisfied; development remains NOT permitted."),
    }


def _atomic_write(path: Path, text: str):
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=path.suffix)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def _readiness_md(verdict) -> str:
    if verdict["development_permitted"]:
        body = (f"# OPAL-G3 D2 adoption-v4 readiness\n\n**{READY_MARKER}**\n\n"
                f"`development_permitted = true`\n\nAll final gates passed "
                f"(generated {verdict['generated_utc']}). This marker is bound to the recorded "
                f"code/config/contract/ledger/test-evidence hashes; any edit invalidates it.\n\n")
        for g, ok in verdict["gates"].items():
            body += f"- {'PASS' if ok else 'FAIL'} — {g}\n"
        return body
    body = (f"# OPAL-G3 D2 adoption-v4 readiness\n\n**{NOT_READY}**\n\n"
            f"`development_permitted = false`\n\nOutstanding gates:\n\n")
    for g, ok in verdict["gates"].items():
        body += f"- {'PASS' if ok else 'FAIL'} — {g}\n"
    return body


def _readiness_json_path(args) -> Path:
    return Path(args.readiness) if args.readiness else (ROOT / "FINAL_ADOPTION_V4_READINESS.json")


def cmd_write(args) -> int:
    gates, detail = compute_gates(args.smoke, args.reanalysis, args.test_evidence)
    verdict = build_verdict(gates, detail)
    jpath = _readiness_json_path(args); mpath = jpath.with_suffix(".md")
    _atomic_write(jpath, json.dumps(verdict, indent=2) + "\n")
    _atomic_write(mpath, _readiness_md(verdict))
    print(json.dumps({"status": verdict["status"], "development_permitted": verdict["development_permitted"],
                      "gates": gates}, indent=2))
    return 0 if verdict["development_permitted"] else 1


def cmd_check(args) -> int:
    p = _readiness_json_path(args)
    if not p.is_file():
        print(json.dumps({"status": "NO_READINESS_FILE", "development_permitted": False})); return 1
    r = json.loads(p.read_text())
    cur = code_hashes()
    hashes_match = (r.get("readiness_bound_to_code_hashes") == cur)
    # re-verify the live gates too (defence in depth: readiness could be stale even if hashes match)
    recorded = r.get("gate_detail", {}).get("recorded_paths", {})
    gates, detail = compute_gates(recorded.get("smoke"), recorded.get("reanalysis"), recorded.get("test_evidence"))
    live_ok = all(gates.values())
    ok = (r.get("status") == READY_MARKER and r.get("development_permitted") is True
          and hashes_match and live_ok)
    out = {"status": (READY_MARKER if ok else "NOT_READY_GATE_CHECK_FAILED"),
           "development_permitted": ok, "readiness_status": r.get("status"),
           "readiness_development_permitted": r.get("development_permitted"),
           "code_hashes_match_current": hashes_match, "live_gates": gates,
           "stale_readiness": (not hashes_match) or (r.get("development_permitted") and not live_ok)}
    print(json.dumps(out, indent=2))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-readiness", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    ap.add_argument("--smoke", default=None)
    ap.add_argument("--reanalysis", default=None)
    ap.add_argument("--test-evidence", default=None)
    ap.add_argument("--readiness", default=None, help="readiness json path (default FINAL_ADOPTION_V4_READINESS.json)")
    args = ap.parse_args()
    return cmd_check(args) if args.check_only else cmd_write(args)


if __name__ == "__main__":
    raise SystemExit(main())
