"""Phase 0: automatic, fail-closed public-data lock.

Genuinely pins the consumed public repositories (real immutable commit SHAs and
license-file hashes retrieved from the public hosting API), enumerates Olympus
benchmark children and Causal Chambers tasks, snapshots facility-policy metadata,
and freezes the deterministic eligible pool.

Fail-closed law: a source becomes PASS only when every required field is supported
by a recorded public artifact. Repository *pinning* (commit + license + scope) can
pass. But the repository software license does NOT prove that every embedded
third-party dataset shares it: Olympus benchmark children and Causal Chambers task
compatibility remain BLOCKED until their own provenance/compatibility is documented,
which cannot be fabricated. Ambiguous => excluded/blocked, never PASS. Raw
third-party data are never copied into the release; only pins, hashes, manifests
and OPAL-derived summaries are.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path


SALT = "OPAL-G3-PUBLIC-DATA-20260720-v1"
REPOS = {
    "DS01": {"name": "olympus", "slug": "aspuru-guzik-group/olympus", "branch": "main",
             "license": "MIT", "scope": "software", "role": "tooling_and_emulator_runtime"},
    "DS03": {"name": "causal-chamber", "slug": "juangamella/causal-chamber", "branch": "main",
             "license": "CC BY 4.0", "scope": "data", "role": "real_dynamics_probe_tracker_chain"},
    "DS04": {"name": "causal-chamber-package", "slug": "juangamella/causal-chamber-package", "branch": "main",
             "license": "MIT", "scope": "software", "role": "tooling_only"},
}
FACILITIES = {
    "DS05": "https://www.synchrotron-soleil.fr/en/users/current-call-proposals/beamtime-availability-and-partition",
    "DS06": "https://www-ssrl.slac.stanford.edu/ssrl/web/node/28",
    "DS07": "https://www.aps.anl.gov/files/APS-sync/centraldocs/policy_procedures/user/docs/APS_1700813.pdf",
    "DS08": "https://www.bnl.gov/nsls2/docs/pdf/proprietaryresearchpolicyandprocedure.pdf",
}
ALLOWLIST_SOFTWARE = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "CC0"}
ALLOWLIST_DATA = {"CC BY 4.0", "CC0"}


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get(url: str, timeout=15, accept=None) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "OPAL-G3-phase0", **({"Accept": accept} if accept else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None


def _json(url: str, timeout=15):
    b = _get(url, timeout, accept="application/vnd.github+json")
    if b is None:
        return None
    try:
        return json.loads(b)
    except Exception:
        return None


def pin_repository(slug: str, branch: str):
    """Return (commit_sha, license_text_bytes) or (None, None) on failure."""
    data = _json(f"https://api.github.com/repos/{slug}/commits?sha={branch}&per_page=1")
    if not isinstance(data, list) or not data:
        return None, None
    sha = data[0]["sha"]
    lic = None
    for cand in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
        lic = _get(f"https://raw.githubusercontent.com/{slug}/{sha}/{cand}")
        if lic:
            break
    return sha, lic


def run_phase0(root: Path, cache: Path) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    gov = root / "governance"
    audit_log = gov / "audit_log"
    audit_log.mkdir(exist_ok=True)
    pins, hashes = [], []
    lock = {"salt": SALT, "generated_utc": utc(), "repositories": {}}
    repo_status = {}

    # --- 0.1 pin repositories ------------------------------------------------
    for sid, r in REPOS.items():
        sha, lic = pin_repository(r["slug"], r["branch"])
        if sha is None:
            repo_status[sid] = ("BLOCKED_PENDING_PIN", "commit SHA could not be retrieved from public API")
            pins.append({"source_id": sid, "repo": r["slug"], "branch": r["branch"], "commit_sha": "UNRESOLVED",
                         "commit_url": "", "retrieved_utc": utc(), "status": "BLOCKED_PENDING_PIN"})
            continue
        lic_hash = hashlib.sha256(lic).hexdigest() if lic else "LICENSE_NOT_FOUND"
        allow = (r["scope"] == "software" and r["license"] in ALLOWLIST_SOFTWARE) or \
                (r["scope"] == "data" and r["license"] in ALLOWLIST_DATA)
        ok = (lic is not None) and allow
        repo_status[sid] = ("PASS" if ok else "BLOCKED_PENDING_PIN",
                            "pinned; license present and in allowlist" if ok else "license file/allowlist check failed")
        pins.append({"source_id": sid, "repo": r["slug"], "branch": r["branch"], "commit_sha": sha,
                     "commit_url": f"https://github.com/{r['slug']}/commit/{sha}",
                     "retrieved_utc": utc(), "status": repo_status[sid][0]})
        hashes.append({"source_id": sid, "artifact": "LICENSE", "sha256": lic_hash,
                       "license": r["license"], "scope": r["scope"]})
        lock["repositories"][sid] = {"slug": r["slug"], "commit_sha": sha, "license_sha256": lic_hash,
                                     "license": r["license"], "scope": r["scope"], "status": repo_status[sid][0]}

    _write_csv(gov / "PUBLIC_REPOSITORY_PINS.csv", pins)
    _write_csv(gov / "PUBLIC_ARTIFACT_HASHES.csv", hashes)
    (gov / "PUBLIC_DATA_LOCK_MANIFEST.json").write_text(json.dumps(lock, indent=2, sort_keys=True))

    # --- 0.2 Olympus benchmark children (fail-closed provenance) -------------
    olympus_pass = repo_status.get("DS01", ("BLOCKED",))[0] == "PASS"
    benchmarks = _enumerate_olympus(REPOS["DS01"]["slug"], lock["repositories"].get("DS01", {}).get("commit_sha")) if olympus_pass else []
    bench_rows = []
    for name in benchmarks:
        # Repo MIT does NOT establish the original experimental dataset license.
        # Mechanical provenance of each original experimental source is not
        # available => fail-closed. This is the correct governance outcome.
        bench_rows.append({
            "child_source_id": f"DS02-{name}", "benchmark_name": name, "task_family": "UNRESOLVED",
            "experimentally_derived": "UNKNOWN", "original_publication": "UNRESOLVED", "doi": "UNRESOLVED",
            "original_data_source": "UNRESOLVED", "artifact_sha256": "PENDING", "repo_license": "MIT",
            "original_dataset_license": "UNVERIFIED", "redistribution_allowed": "no",
            "opal_redistributes_raw": "no", "predictive_emulator": "UNKNOWN", "candidate_banks": 0,
            "o1_child_record": "PASS", "o2_experimental": "UNKNOWN", "o3_emulator": "UNKNOWN",
            "o4_mapping": "UNKNOWN", "o5_family": "UNKNOWN", "o6_support": "UNKNOWN", "o7_calibration": "UNKNOWN",
            "final_status": "BLOCKED_MISSING_PROVENANCE",
            "reason": "repository MIT does not establish original experimental dataset license/provenance; not machine-verifiable"})
    if not bench_rows:
        bench_rows.append({"child_source_id": "DS02-NONE", "benchmark_name": "NONE_ENUMERATED",
                           "task_family": "NA", "final_status": "BLOCKED_MISSING_PROVENANCE",
                           "reason": "olympus repo not pinned or enumeration unavailable"})
    _write_csv(gov / "OPAL_OLYMPUS_BENCHMARK_REGISTRY.csv", bench_rows)

    # --- 0.3 Causal Chambers task audit (fail-closed compatibility) ----------
    cc_pass = repo_status.get("DS03", ("BLOCKED",))[0] == "PASS"
    cc_tasks = _enumerate_chambers(REPOS["DS03"]["slug"], lock["repositories"].get("DS03", {}).get("commit_sha")) if cc_pass else []
    cc_rows = []
    for t in cc_tasks:
        cc_rows.append({
            "chamber_type": t.get("chamber", "UNKNOWN"), "dataset_id": t["name"], "public_path": t["path"],
            "artifact_hash": "PENDING", "license": "CC BY 4.0", "ordered_timestamps": "UNVERIFIED",
            "actuator_columns": "UNVERIFIED", "sensor_columns": "UNVERIFIED",
            "independent_units": 0, "propensity_or_audit": "no",
            "c1_ordered": "UNKNOWN", "c2_two_probes": "UNKNOWN", "c3_tracker_response": "UNKNOWN",
            "c4_splits": "UNKNOWN", "c5_reproducible": "UNKNOWN", "c6_recycling_label": "descriptive",
            "final_status": "BLOCKED_PENDING_COMPATIBILITY",
            "reason": "physical-dynamics compatibility (columns/splits/probes) requires downloading and inspecting the pinned dataset files"})
    if not cc_rows:
        cc_rows.append({"chamber_type": "NA", "dataset_id": "NONE_ENUMERATED", "public_path": "NA",
                        "final_status": "BLOCKED_PENDING_COMPATIBILITY",
                        "reason": "causal-chamber repo not pinned or enumeration unavailable"})
    _write_csv(gov / "OPAL_CAUSAL_CHAMBERS_TASK_REGISTRY.csv", cc_rows)

    # --- 0.5 facility snapshots (cite-only) ----------------------------------
    fac_rows, fac_hashes = [], []
    for sid, url in FACILITIES.items():
        blob = _get(url, timeout=20)
        if blob is None:
            fac_rows.append({"source_id": sid, "url": url, "access_date": "2026-07-20",
                             "snapshot_sha256": "UNREACHABLE", "status": "BLOCKED_PENDING_SNAPSHOT"})
            continue
        h = hashlib.sha256(blob).hexdigest()
        # snapshot stored in the READ-ONLY cache (never released)
        (cache / f"facility_{sid}.snapshot").write_bytes(blob[:2_000_000])
        fac_rows.append({"source_id": sid, "url": url, "access_date": "2026-07-20",
                         "snapshot_sha256": h, "status": "PASS_CITE_ONLY"})
        fac_hashes.append({"source_id": sid, "snapshot_sha256": h, "bytes": len(blob)})
    _write_csv(gov / "FACILITY_POLICY_SOURCE_REGISTRY.csv", fac_rows)
    _write_csv(gov / "FACILITY_POLICY_SNAPSHOT_HASHES.csv", fac_hashes or [{"source_id": "NONE", "snapshot_sha256": "NA", "bytes": 0}])
    # facts remain author-curated cite-only; emit the schema, not fabricated facts
    _write_csv(gov / "FACILITY_POLICY_FACTS.csv", [{
        "source_id": "TEMPLATE", "url": "", "access_date": "2026-07-20", "revision": "",
        "page_or_section": "", "paraphrase": "AUTHOR_TO_EXTRACT_CITE_ONLY", "snapshot_sha256": "",
        "contract_component": "", "uncertainty_range": ""}])

    # --- 0.4/0.6 eligible pool + registry update (fail-closed) ---------------
    eligible = []  # only benchmark/task PASS rows enter; here none pass -> empty pool
    _write_csv(gov / "OPAL_EXTERNAL_ELIGIBLE_POOL.csv",
               eligible or [{"source_id": "NONE", "reason": "no benchmark/task passed provenance+compatibility"}])
    exclusions = [{"child_source_id": r.get("child_source_id", ""), "status": r["final_status"], "reason": r["reason"]}
                  for r in bench_rows] + \
                 [{"child_source_id": r.get("dataset_id", ""), "status": r["final_status"], "reason": r["reason"]}
                  for r in cc_rows]
    _write_csv(gov / "OPAL_EXTERNAL_EXCLUSION_LOG.csv", exclusions)
    sel_manifest = {"salt": SALT, "generated_utc": utc(), "candidates": len(bench_rows) + len(cc_rows),
                    "selected": 0, "frozen_families": [], "family_count": 0, "bank_count": 0,
                    "power_requirements_satisfied": False,
                    "note": "eligible pool empty: no external benchmark/task passed fail-closed provenance/compatibility"}
    _write_csv(gov / "OPAL_EXTERNAL_SELECTION_MANIFEST.csv", [sel_manifest])
    # hash the ACTUAL manifest CSV bytes (stored == recomputed)
    (gov / "OPAL_EXTERNAL_SELECTION_MANIFEST.sha256").write_text(
        hashlib.sha256((gov / "OPAL_EXTERNAL_SELECTION_MANIFEST.csv").read_bytes()).hexdigest())

    # preserve historical BLOCKED decisions + record transitions; update fields consistently
    fac_status_map = {r["source_id"]: r["status"] for r in fac_rows}
    fac_hash_map = {r["source_id"]: r["snapshot_sha256"] for r in fac_hashes}
    transitions = _update_registry(gov / "OPAL_DATA_SOURCE_REGISTRY.csv", repo_status,
                                   fac_status_map, pins, hashes, fac_hash_map)
    (audit_log / f"registry_transitions_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json").write_text(
        json.dumps(transitions, indent=2))

    # --- final status --------------------------------------------------------
    core_pass = [s for s, (st, _) in repo_status.items() if st == "PASS"]
    external_authorized = False  # no benchmark/task PASS => not authorized (fail-closed)
    status = {
        "phase0": "COMPLETE",
        "machine_audit_status": "MACHINE_AUDIT_PASS" if core_pass else "BLOCKED",
        "external_evaluation_status": "EXTERNAL_EVALUATION_AUTHORIZED" if external_authorized else "BLOCKED_EXTERNAL_EVALUATION",
        "repositories_pinned": {s: st for s, (st, _) in repo_status.items()},
        "olympus_benchmarks_pass": 0, "causal_chamber_tasks_pass": 0,
        "facility_cite_only_pass": sum(1 for r in fac_rows if r["status"] == "PASS_CITE_ONLY"),
        "olympus_family_count_sufficient": False, "chamber_physical_task_count_sufficient": False,
        "blockers": [
            "DS02 Olympus benchmark children: provenance not machine-verifiable -> BLOCKED_MISSING_PROVENANCE (fail-closed)",
            "DS03 Causal Chambers tasks: physical compatibility requires dataset download+inspection -> BLOCKED_PENDING_COMPATIBILITY",
            "data selection protocol + power report still DRAFT -> external evaluation not frozen",
        ],
        "claims_to_downgrade_if_proceeding": [
            "external benchmark transfer (Olympus) — no eligible family",
            "public physical-dynamics generalization (Causal Chambers) — no eligible task",
        ],
        "generated_utc": utc(),
    }
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports" / "OPAL_PUBLIC_DATA_PREFLIGHT.json").write_text(json.dumps(status, indent=2, sort_keys=True))
    return status


def _enumerate_olympus(slug, sha):
    if not sha:
        return []
    tree = _json(f"https://api.github.com/repos/{slug}/git/trees/{sha}?recursive=1")
    if not isinstance(tree, dict) or "tree" not in tree:
        return []
    names = set()
    for node in tree["tree"]:
        p = node.get("path", "")
        if "/datasets/dataset_" in p:
            seg = p.split("/datasets/dataset_", 1)[1].split("/", 1)[0]
            if seg:
                names.add(seg)
    return sorted(names)[:64]


def _enumerate_chambers(slug, sha):
    """Enumerate real dataset directories from the pinned tree. The Causal Chambers
    repo organizes datasets by directory; we detect a 'datasets' root and list its
    immediate children, and infer chamber type from the name (lt=light tunnel,
    wt=wind tunnel). Fails closed to [] if the tree is unavailable."""
    if not sha:
        return []
    tree = _json(f"https://api.github.com/repos/{slug}/git/trees/{sha}?recursive=1")
    if not isinstance(tree, dict) or "tree" not in tree:
        return []
    tasks, seen = [], set()
    for node in tree["tree"]:
        if node.get("type") != "tree":
            continue
        parts = node.get("path", "").split("/")
        # child directory immediately under a 'datasets' root
        if len(parts) == 2 and parts[0].lower() in ("datasets", "data"):
            name = parts[1]
            if name and name not in seen:
                seen.add(name)
                low = name.lower()
                chamber = ("light_tunnel" if ("lt" in low or "light" in low) else
                           "wind_tunnel" if ("wt" in low or "wind" in low) else "unknown_chamber")
                tasks.append({"name": name, "path": node["path"], "chamber": chamber})
    # fallback: top-level directories that look like chambers
    if not tasks:
        for node in tree["tree"]:
            if node.get("type") == "tree" and "/" not in node.get("path", ""):
                low = node["path"].lower()
                if "tunnel" in low or low.startswith(("lt", "wt")):
                    tasks.append({"name": node["path"], "path": node["path"],
                                  "chamber": "light_tunnel" if "l" in low[:2] else "wind_tunnel"})
    return tasks[:32]


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        rows = [{"_empty": ""}]
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def _update_registry(path: Path, repo_status: dict, fac_status: dict, pins: list, hashes: list, fac_hash_map: dict):
    """Update core_status AND the version/hash/blocking-reason fields consistently
    so a PASS row never co-exists with PENDING version/hash placeholders."""
    rows = list(csv.DictReader(open(path, newline="")))
    pin_by = {p["source_id"]: p for p in pins}
    hash_by = {h["source_id"]: h for h in hashes}
    transitions = []
    for r in rows:
        sid = r["source_id"]
        new = None
        if sid in repo_status and repo_status[sid][0] == "PASS":
            new = "PASS"
            # keep version/hash/blocking-reason consistent
            if sid in pin_by:
                r["exact_version_or_commit"] = pin_by[sid]["commit_sha"]
            if sid in hash_by:
                r["artifact_sha256"] = hash_by[sid]["sha256"]
            r["blocking_reason"] = "none: pinned commit + hashed license in allowlist"
        elif sid in fac_status and fac_status[sid] == "PASS_CITE_ONLY":
            new = "PASS_CITE_ONLY"
            if sid in fac_hash_map:
                r["artifact_sha256"] = fac_hash_map[sid]
            r["blocking_reason"] = "none: cite-only snapshot hashed (metadata only)"
        if new and r["core_status"] != new:
            transitions.append({"source_id": sid, "old_status": r["core_status"], "new_status": new,
                                "evidence": repo_status.get(sid, ("", ""))[1] if sid in repo_status else "facility snapshot hashed",
                                "utc": utc()})
            r["core_status"] = new
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)
    return transitions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("cache", type=Path)
    args = ap.parse_args()
    status = run_phase0(args.root.resolve(), args.cache.resolve())
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
