"""OPAL-FRONTIER G3-D6 Corrigendum V1 — implementation gate / runner backend.

Modes (dispatched by run_opal_frontier_g3_d6.sh):
  --audit-only                      read-only contract + immutability audit (no experiment data)
  --smoke-only <dir>                generate -> reduce -> validate a fresh non-evidentiary smoke
  --validate-only <dir>            validate an existing output dir (never mutates it)
  --implementation-gate            code/config/test/smoke/hash/history readiness gate
  --register-run-commitments ...   register the two SHA-256 seed commitments (no data)
  --calibration --seed-file P      REJECTS unless readiness+commitment+seedfile all valid (NOT run here)
  --independent-validation ...      REJECTS unless frozen calibration+val commitment valid (NOT run here)
  --full-evidence-check            end-to-end readiness assembly

Governance: NEVER modifies protected D1-D6 history. Secret seeds are read only from an external file; only their
SHA-256 commitment is ever persisted. This module implements + gates the ceremony; it does not execute a formal
calibration or validation (the author has not supplied the external secret seeds).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

from opal import frontier_d6_common as D6
from opal import frontier_d5_common as FC
from opal import generate_frontier_d6 as GEN
from opal import reduce_frontier_d6 as RED

ROOT = D6.ROOT
GOV = ROOT / "governance"
BASELINE = GOV / "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_BASELINE_V1.json"
SCOPE_NOTE = GOV / "OPAL_FRONTIER_G3_D6_CERTIFICATION_SCOPE_NOTE_V1.json"
COMMITMENTS = GOV / "OPAL_FRONTIER_G3_D6_RUN_COMMITMENTS_V1.json"
CAL_FREEZE = GOV / "OPAL_FRONTIER_G3_D6_CALIBRATION_FREEZE_V1.json"
VAL_SEAL = GOV / "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_SEAL_V1.json"
READINESS_V1 = GOV / "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V1.json"
READINESS_V2 = GOV / "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V2.json"
READINESS_V3 = GOV / "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V3.json"
READINESS = READINESS_V3                                     # the ONLY readiness that may authorize a formal run
V1_SUPERSESSION = GOV / "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V1_SUPERSESSION.json"
V2_SUPERSESSION = GOV / "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V2_SUPERSESSION.json"
V3_TEST_EVIDENCE = GOV / "OPAL_FRONTIER_G3_D6_RUNTIME_HASH_GATE_TEST_EVIDENCE_V3.json"
CERT_STATUS = GOV / "OPAL_FRONTIER_G3_D6_DESIGN_CERTIFICATION_V1_STATUS.json"
REVOKED = GOV / "OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1.json"
SMOKE_DIR = ROOT / "reports" / "opal_frontier_g3_d6_implementation_smoke_v1"
CAL_OUTPUT_DIR = ROOT / "outputs" / "opal_frontier_g3_d6_calibration_v1"
VAL_OUTPUT_DIR = ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1"
CAL_CONFIG = ROOT / "config" / "opal_frontier_g3_d6_calibration_v1.json"
VAL_CONFIG = ROOT / "config" / "opal_frontier_g3_d6_independent_validation_v1.json"
READY_MARKER_V2 = "D6_FORMAL_EXECUTION_PATH_V2_FIXED_VERIFIED"
READY_MARKER_V3 = "D6_RUNTIME_HASH_GATE_V3_FIXED_VERIFIED"
READY_MARKER = "READY_FOR_D6_SECRET_SEED_CEREMONY"
# files whose SHA-256 the V3 readiness binds and the runtime gate re-verifies at every formal-run launch
_BOUND_FILES = ["run_opal_frontier_g3_d6.sh", "src/opal/frontier_d6_gate.py", "src/opal/frontier_d6_common.py",
                "src/opal/generate_frontier_d6.py", "src/opal/reduce_frontier_d6.py",
                "src/opal/validate_frontier_d6.py", "config/opal_frontier_g3_d6_calibration_v1.json",
                "config/opal_frontier_g3_d6_independent_validation_v1.json",
                "config/opal_frontier_g3_d6_corrigendum_v1_frozen.json",
                "design/frontier_d6/corrigendum_v1/d6c_common.py",
                "tests/test_frontier_d6_formal_execution_v2.py", "tests/test_frontier_d6_runtime_hash_gate_v3.py"]

# new implementation artifacts are NOT part of the protected (frozen) history baseline
_IMPL_SRC = {"frontier_d6_common.py", "generate_frontier_d6.py", "reduce_frontier_d6.py",
             "validate_frontier_d6.py", "frontier_d6_gate.py"}
_IMPL_CONFIGS = {"opal_frontier_g3_d6_implementation_smoke_v1.json", "opal_frontier_g3_d6_calibration_v1.json",
                 "opal_frontier_g3_d6_independent_validation_v1.json", "opal_frontier_g3_d6_run_gate_v1.template.json"}


# ============================================================ Step 0: baseline + scope note
def _protected_files():
    files = {}
    for d, pat in [(GOV, "*.json"), (ROOT / "config", "*.json"), (ROOT / "protocol", "*.md")]:
        for p in sorted(d.glob(pat)):
            if not p.is_file() or "implementation" in p.name or p.name in _IMPL_CONFIGS:
                continue                                          # exclude the new impl configs/governance
            files[str(p.relative_to(ROOT))] = FC.sha_file(p)
    for rd in sorted((ROOT / "reports").glob("opal_frontier_g3_d6_design*")):
        for p in sorted(rd.rglob("*")):
            if p.is_file():
                files[str(p.relative_to(ROOT))] = FC.sha_file(p)
    for p in sorted((ROOT / "src" / "opal").glob("*.py")):
        if p.name not in _IMPL_SRC:
            files[str(p.relative_to(ROOT))] = FC.sha_file(p)
    for p in sorted((ROOT / "design" / "frontier_d6").rglob("*.py")):
        files[str(p.relative_to(ROOT))] = FC.sha_file(p)
    return files


def build_baseline():
    files = _protected_files()
    snap = {"schema": "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_BASELINE_V1",
            "purpose": "protected D1-D6 history; implementation writes only NEW paths and must not change these",
            "n_files": len(files), "files": files,
            "tree_hash": FC.sha_obj(files),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(BASELINE, snap)
    return snap


def build_scope_note():
    equiv = D6.scorer_equivalence(200)
    note = {"schema": "OPAL_FRONTIER_G3_D6_CERTIFICATION_SCOPE_NOTE_V1",
            "design_certification_role": "the certification outer-replicate exact-CP assurance is a DESIGN "
            "guarantee under the frozen independent empirical fixture library and registered RNG; it is not a "
            "formal experimental result.",
            "batch_means_role": "the batch-means variance ratio (~1.006) is a REPLICATE-CORRELATION DIAGNOSTIC; "
            "it does NOT mathematically prove the finite library represents the continuous population.",
            "formal_validation_requirement": "the formal D6 independent validation MUST draw FRESH fixtures from "
            "the registered continuous mechanism population; it may not reuse the certification library.",
            "primary_cp_unit": "the formal primary Clopper-Pearson n is the number of INDEPENDENT distinct "
            "fixtures; it does not depend on any certification-library reuse.",
            "campaign_score_information_role": {
                "endpoint_type": "SIMULATION_EVALUATION_DIAGNOSTIC_ENDPOINT",
                "definition": "mean greedy net-value delta of the frozen global-model policy vs the deployed K0 "
                "over 200 synthetic banks, computed with POTENTIAL OUTCOMES (counterfactual success/net-value).",
                "not_a_real_time_observable": True,
                "not_a_deployed_field_measurement": True,
                "deployment_isomorphism": "the policy sees only the survey signal + the frozen global model; the "
                "latent need and potential outcomes are evaluation-only and never enter the decision.",
                "must_not_be_overstated_as": "a physically deployed, field-validated, real-time observable at a "
                "real facility.",
                "scorer_equivalence_to_frozen": equiv},
            "does_not_change_frozen_statistical_design": True,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(SCOPE_NOTE, note)
    return note


# ============================================================ audits
def immutability_drift():
    if not BASELINE.is_file():
        return {"baseline_present": False, "changed": [], "n_changed": 0}
    snap = FC.load_json(BASELINE)
    drift = [rel for rel, h in snap["files"].items()
             if (not (ROOT / rel).is_file() or FC.sha_file(ROOT / rel) != h)]
    from opal import corrective_reanalysis_v1 as CR
    return {"baseline_present": True, "n_changed": len(drift), "changed": drift[:30],
            "d5_dev_raw_changed": CR.verify_source_unchanged()["source_raw_changed_files"],
            "zero_drift": len(drift) == 0}


def audit_only():
    cert = FC.load_json(CERT_STATUS) if CERT_STATUS.is_file() else {}
    revoked = FC.load_json(REVOKED) if REVOKED.is_file() else {}
    imm = immutability_drift()
    ok = (cert.get("status") == "PASS" and cert.get("implementation_permitted") is True
          and cert.get("experiment_run_permitted") is False
          and revoked.get("status") == "D6_DESIGN_READINESS_REVOKED"
          and imm["zero_drift"])
    return {"mode": "audit-only", "certification_status": cert.get("status"),
            "implementation_permitted_by_certification": cert.get("implementation_permitted"),
            "old_revoked_readiness_cannot_authorize": revoked.get("status") == "D6_DESIGN_READINESS_REVOKED",
            "immutability": imm, "PASS": bool(ok)}


# ============================================================ smoke
def smoke_only(config_path):
    cfg = FC.load_json(config_path)
    assert cfg["run_role"] == "SMOKE" and cfg["evidentiary"] is False
    if SMOKE_DIR.exists():
        import shutil
        shutil.rmtree(SMOKE_DIR)                       # smoke dir is disposable and non-evidentiary
    provider = D6.SeedProvider("public", public_namespace=cfg["seed"]["public_namespace"])
    meta = GEN.generate(cfg, SMOKE_DIR, provider)
    red = RED.reduce_run(SMOKE_DIR)
    from opal import validate_frontier_d6 as VAL
    val = VAL.validate(SMOKE_DIR)
    return {"mode": "smoke-only", "output_dir": str(SMOKE_DIR.relative_to(ROOT)),
            "total_fixtures": meta["total_fixtures"], "total_banks": meta["total_banks"],
            "max_partition_overlap": meta["max_partition_overlap"], "reduced_status": red["status"],
            "validator_status": val["status"], "validator_checks": val["n_checks"],
            "validator_failed": val["n_failed"]}


def validate_only(output_dir):
    from opal import validate_frontier_d6 as VAL
    return {"mode": "validate-only", **VAL.validate(Path(output_dir))}


# ============================================================ seed ceremony (implemented + gated; NOT executed)
def _is_sha256(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s.lower())


def register_run_commitments(cal_commit, val_commit, commitments_path=None):
    commitments_path = Path(commitments_path) if commitments_path else COMMITMENTS
    if not (_is_sha256(cal_commit) and _is_sha256(val_commit)):
        return {"registered": False, "reason": "COMMITMENT_NOT_SHA256"}
    if cal_commit.lower() == val_commit.lower():
        return {"registered": False, "reason": "CALIBRATION_AND_VALIDATION_COMMITMENTS_IDENTICAL"}
    if commitments_path.is_file():
        return {"registered": False, "reason": "COMMITMENT_REGISTRY_ALREADY_EXISTS_REFUSING_OVERWRITE"}
    doc = {"schema": "OPAL_FRONTIER_G3_D6_RUN_COMMITMENTS_V1",
           "calibration_commitment_sha256": cal_commit.lower(),
           "validation_commitment_sha256": val_commit.lower(),
           "note": "commitments only; no plaintext seed; secrets live in external files supplied at run time",
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(commitments_path, doc)
    return {"registered": True, "commitments_file": str(commitments_path)}


def _verify_seed(seed_file, expected_commitment):
    """Read an EXTERNAL seed file, return (ok, digest, reason). Never returns or logs the seed content."""
    try:
        raw = D6.read_seed_file(seed_file)
    except Exception as e:
        return False, None, f"SEED_FILE_ERROR:{type(e).__name__}"     # message never contains seed content
    digest = hashlib.sha256(raw).hexdigest()
    del raw
    if not expected_commitment:
        return False, digest, "NO_REGISTERED_COMMITMENT"
    if digest != expected_commitment.lower():
        return False, digest, "SEED_COMMITMENT_MISMATCH"
    return True, digest, "OK"


# ---- run seal / integrity (no seed, no self-hash cycle) ----
def _code_tree_sha():
    return FC.sha_obj({f: FC.sha_file(ROOT / "src" / "opal" / f) for f in sorted(_IMPL_SRC)}
                      | {"runner": FC.sha_file(ROOT / "run_opal_frontier_g3_d6.sh")})


# ============================================================ runtime hash gate (V3)
def _sha_if(p):
    p = Path(p)
    return FC.sha_file(p) if p.is_file() else None


def compose_v3_readiness(*, evidence_path, evidence_sha, supersession_path, supersession_sha,
                         status=None, marker=None):
    """Build a V3 readiness dict binding the CURRENT code tree + per-file SHAs + the test-evidence and V2
    supersession (path + sha). It deliberately does NOT store its own SHA-256 (no self-hash cycle)."""
    return {"schema": "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V3",
            "status": status or READY_MARKER_V3, "readiness_marker": marker or READY_MARKER,
            "implementation_permitted": True, "calibration_run_permitted": False, "experiment_run_permitted": False,
            "independent_validation_permitted": False,
            "supersedes": "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V2 (via ..._V2_SUPERSESSION)",
            "code_tree_sha256": _code_tree_sha(),
            "bound_file_sha256": {f: _sha_if(ROOT / f) for f in _BOUND_FILES},
            "runtime_hash_gate_test_evidence": {"path": str(evidence_path), "sha256": evidence_sha},
            "v2_supersession": {"path": str(supersession_path), "sha256": supersession_sha},
            "frozen_scorer_sha256": D6.frozen_score_hash(), "frozen_config_sha256": FC.sha_file(D6.FROZEN_CONFIG),
            "calibration_config_sha256": FC.sha_file(CAL_CONFIG), "validation_config_sha256": FC.sha_file(VAL_CONFIG),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def build_temp_v3_readiness(work_dir, *, status=None, marker=None, mutate=None):
    """Compose a VALID V3 readiness (binding the CURRENT code tree + real governance invariants + TEMP evidence
    and TEMP supersession) at a temp path — for run_e2e_evidence and mutation tests. `mutate(dict)->dict` may
    corrupt one field to exercise the fail path. Never touches the real governance readiness files."""
    work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
    ev = work / "temp_test_evidence.json"; FC.write_json(ev, {"schema": "TEMP_V3_TEST_EVIDENCE", "note": "test only"})
    sup = work / "temp_v2_supersession.json"; FC.write_json(sup, {"schema": "TEMP_V2_SUPERSESSION", "note": "test only"})
    doc = compose_v3_readiness(evidence_path=str(ev), evidence_sha=FC.sha_file(ev),
                               supersession_path=str(sup), supersession_sha=FC.sha_file(sup),
                               status=status, marker=marker)
    if mutate:
        doc = mutate(doc)
    rp = work / "readiness_v3.json"; FC.write_json(rp, doc)
    return rp


def verify_runtime_readiness(readiness_path=None, *, require_zero_history_drift=True):
    """Fail-closed re-verification of the runtime hash gate. Recomputes every bound hash from the CURRENT tree
    (never trusts a PASS field). Any missing file / parse error / mismatch => FAIL (never raises)."""
    readiness_path = Path(readiness_path) if readiness_path else READINESS_V3
    ch = {}
    cur_ct = _code_tree_sha()
    exp_ct = None
    try:
        if not readiness_path.is_file():
            return {"status": "FAIL", "runtime_ready": False, "n_checks": 1, "failed": ["readiness_file_missing"],
                    "current_code_tree_sha256": cur_ct, "expected_code_tree_sha256": None}
        rd = FC.load_json(readiness_path)
        ch["01_schema"] = rd.get("schema") == "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V3"
        ch["02_status"] = rd.get("status") == READY_MARKER_V3
        ch["03_marker"] = rd.get("readiness_marker") == READY_MARKER
        exp_ct = rd.get("code_tree_sha256")
        ch["04_code_tree_matches"] = (exp_ct == cur_ct)
        bfs = rd.get("bound_file_sha256") or {}
        ch["05_bound_files_present"] = bool(bfs) and set(bfs) == set(_BOUND_FILES)
        ch["06_bound_files_match"] = all((ROOT / f).is_file() and _sha_if(ROOT / f) == h and h for f, h in bfs.items())
        ev = rd.get("runtime_hash_gate_test_evidence") or {}
        ch["07_test_evidence_matches"] = bool(ev.get("path")) and _sha_if(ev["path"]) == ev.get("sha256") and ev.get("sha256")
        sup = rd.get("v2_supersession") or {}
        ch["08_v2_supersession_matches"] = bool(sup.get("path")) and _sha_if(sup["path"]) == sup.get("sha256") and sup.get("sha256")
        ch["09_v1_supersession_exists"] = V1_SUPERSESSION.is_file()
        ch["10_v2_readiness_exists"] = READINESS_V2.is_file()
        ch["11_frozen_scorer"] = rd.get("frozen_scorer_sha256") == D6.frozen_score_hash()
        ch["12_frozen_config"] = rd.get("frozen_config_sha256") == FC.sha_file(D6.FROZEN_CONFIG)
        ch["13_calibration_config"] = rd.get("calibration_config_sha256") == FC.sha_file(CAL_CONFIG)
        ch["14_validation_config"] = rd.get("validation_config_sha256") == FC.sha_file(VAL_CONFIG)
        ch["15_no_self_hash"] = ("readiness_sha256" not in rd and "self_sha256" not in rd)
        ch["16_permissions_false"] = (rd.get("experiment_run_permitted") is False
                                      and rd.get("calibration_run_permitted") is False
                                      and rd.get("independent_validation_permitted") is False)
        # no AUTHOR_PENDING / NaN / empty hash anywhere in the readiness
        blob = json.dumps(rd)
        ch["17_no_pending_or_empty_hash"] = ("AUTHOR_PENDING" not in blob and "NaN" not in blob
                                             and None not in (list(bfs.values()) + [exp_ct, ev.get("sha256"), sup.get("sha256")]))
        if require_zero_history_drift:
            imm = immutability_drift()
            ch["18_zero_history_drift"] = imm.get("zero_drift", False)
            ch["19_d5_dev_raw_unchanged"] = (imm.get("d5_dev_raw_changed") == [])
    except Exception:
        ch["EXCEPTION_FAIL_CLOSED"] = False
    failed = [k for k, v in ch.items() if not v]
    return {"status": "PASS" if not failed else "FAIL", "runtime_ready": not failed, "n_checks": len(ch),
            "failed": failed, "current_code_tree_sha256": cur_ct, "expected_code_tree_sha256": exp_ct}


def _write_run_seal(run_dir, cfg, role, red, val, commitment):
    """Bind the reducer manifest + validator report + config/code hashes + role/counts/status. No seed."""
    rep = Path(run_dir) / "reports"
    seal = {"schema": "D6_RUN_SEAL", "study_id": D6.STUDY_ID, "run_role": role, "evidentiary": cfg["evidentiary"],
            "reducer_manifest_sha256": FC.sha_file(rep / "09_output_manifest.json"),
            "validator_report_sha256": FC.sha_file(rep / "d6_formal_validation.json"),
            "config_sha256": FC.sha_obj(cfg), "frozen_config_sha256": FC.sha_file(D6.FROZEN_CONFIG),
            "frozen_scorer_sha256": D6.frozen_score_hash(), "code_tree_sha256": _code_tree_sha(),
            "commitment_sha256": commitment, "partition_counts": cfg["partition_counts"],
            "primary_claim_status": red["status"], "calibration_lock_status": red.get("calibration_lock_status"),
            "validator_status": val["status"], "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(rep / "run_seal.json", seal)
    return FC.sha_file(rep / "run_seal.json")


def _run_seal_sha(run_dir):
    p = Path(run_dir) / "reports" / "run_seal.json"
    return FC.sha_file(p) if p.is_file() else None


def _verify_run_integrity(run_dir):
    """Re-hash a published run's raw+summary files against its reducer manifest (byte-level; reads no scientific
    scores). Returns True iff nothing drifted."""
    d = Path(run_dir)
    man = FC.load_json(d / "reports" / "09_output_manifest.json")
    for n, h in man["raw_hashes"].items():
        if not (d / "raw" / n).is_file() or FC.sha_file(d / "raw" / n) != h:
            return False
    for n, h in man["summary_report_hashes"].items():
        p = d / "summary" / n if (d / "summary" / n).is_file() else d / "reports" / n
        if not p.is_file() or FC.sha_file(p) != h:
            return False
    return True


def _mark_incomplete(tmp, payload):
    try:
        (Path(tmp) / "INCOMPLETE_INVALID_IMPLEMENTATION.json").write_text(
            json.dumps({"status": "INCOMPLETE_INVALID_IMPLEMENTATION", **payload}))
    except Exception:
        pass


def _run_into_tmp(cfg, provider, final_dir, role, commitment, frozen_tau=None, calibration_dir=None):
    """Generate -> phase reduce -> role validate -> run seal into a UNIQUE temp sibling dir; NEVER renames. The
    caller re-verifies the runtime gate before publishing. Returns {ran, validator_ok, tmp, red, val}."""
    final = Path(final_dir)
    if final.exists():
        return {"ran": False, "reason": "OUTPUT_ALREADY_EXISTS_REFUSING_OVERWRITE"}
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.parent / f"{final.name}.INCOMPLETE.{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        GEN.generate(cfg, tmp, provider)
        red = RED.reduce_run(tmp, frozen_tau=frozen_tau)
        from opal import validate_frontier_d6 as VAL
        val = VAL.validate(tmp, frozen_tau=frozen_tau, calibration_dir=calibration_dir)
        _write_run_seal(tmp, cfg, role, red, val, commitment)
    except Exception as e:
        _mark_incomplete(tmp, {"error": type(e).__name__})
        return {"ran": False, "validator_ok": False, "reason": f"RUN_CRASHED:{type(e).__name__}", "tmp": str(tmp)}
    return {"ran": True, "validator_ok": val["status"] == "D6_FORMAL_VALIDATION_PASS",
            "tmp": str(tmp), "red": red, "val": val}


def _publish_atomic(tmp, final):
    os.rename(str(tmp), str(final))                             # atomic within the same filesystem


def calibration(seed_file, *, output_dir=None, commitments_path=None, freeze_path=None, readiness_path=None,
                config_path=None, evidentiary=None):
    output_dir = Path(output_dir) if output_dir else CAL_OUTPUT_DIR
    commitments_path = Path(commitments_path) if commitments_path else COMMITMENTS
    freeze_path = Path(freeze_path) if freeze_path else CAL_FREEZE
    readiness_path = Path(readiness_path) if readiness_path else READINESS_V3
    config_path = Path(config_path) if config_path else CAL_CONFIG
    # ---- START gate: enforce the runtime hash gate BEFORE reading the secret seed ----
    rr = verify_runtime_readiness(readiness_path)
    if rr["status"] != "PASS":
        return {"ran": False, "reason": "RUNTIME_READINESS_HASH_DRIFT", "failed": rr["failed"]}
    if not commitments_path.is_file():
        return {"ran": False, "reason": "NO_REGISTERED_COMMITMENTS"}
    com = FC.load_json(commitments_path)
    ok, digest, reason = _verify_seed(seed_file, com.get("calibration_commitment_sha256"))
    if not ok:
        return {"ran": False, "reason": reason}
    if output_dir.exists():
        return {"ran": False, "reason": "CALIBRATION_OUTPUT_EXISTS_REFUSING_RERUN"}
    secret = D6.read_seed_file(seed_file)
    provider = D6.SeedProvider("secret", secret_bytes=secret, audit_commitment=com["calibration_commitment_sha256"])
    cfg = FC.load_json(config_path)
    if evidentiary is not None:
        cfg["evidentiary"] = evidentiary
    run = _run_into_tmp(cfg, provider, output_dir, "CALIBRATION", com["calibration_commitment_sha256"])
    provider.drop_secret(); del secret
    if not run.get("ran"):
        return run
    if not run["validator_ok"]:
        _mark_incomplete(run["tmp"], {"validator": run["val"]["status"], "failed": run["val"]["failed"]})
        return {"ran": True, "published": False, "reason": "VALIDATOR_FAILED_NOT_PUBLISHED",
                "validator": run["val"], "reduced": run["red"], "incomplete_dir": run["tmp"]}
    # ---- BEFORE-PUBLISH gate: re-verify nothing drifted during the run ----
    rr2 = verify_runtime_readiness(readiness_path)
    if rr2["status"] != "PASS":
        _mark_incomplete(run["tmp"], {"reason": "RUNTIME_DRIFT_DETECTED_BEFORE_FORMAL_PUBLISH", "failed": rr2["failed"]})
        return {"ran": True, "published": False, "reason": "RUNTIME_DRIFT_DETECTED_BEFORE_FORMAL_PUBLISH",
                "failed": rr2["failed"], "incomplete_dir": run["tmp"]}
    _publish_atomic(run["tmp"], output_dir)
    red = run["red"]
    lock_passed = red["calibration_lock_status"] == "CALIBRATION_LOCK_PASSED"
    rd = FC.load_json(readiness_path)
    freeze = {"schema": "OPAL_FRONTIER_G3_D6_CALIBRATION_FREEZE_V1", "status": red["calibration_lock_status"],
              "tau": (red["tau"] if lock_passed else None), "tau_hash": (red["tau_hash"] if lock_passed else None),
              "n_tune": 140, "n_lock": 500, "lock_k": red["lock_k"], "lock_ucb": red["lock_ucb"],
              "risk_alpha": D6.RISK_ALPHA, "fpr_target": D6.FPR_TARGET,
              "calibration_commitment_sha256": com["calibration_commitment_sha256"],
              "calibration_config_sha256": FC.sha_obj(cfg), "frozen_config_sha256": FC.sha_file(D6.FROZEN_CONFIG),
              "frozen_scorer_sha256": D6.frozen_score_hash(),
              "implementation_code_tree_sha256": _code_tree_sha(),
              "runtime_readiness_v3_sha256": FC.sha_file(readiness_path),
              "runtime_test_evidence_sha256": rd["runtime_hash_gate_test_evidence"]["sha256"],
              "calibration_output_run_seal_sha256": _run_seal_sha(output_dir),
              "calibration_output_dir": str(output_dir), "second_tau_tried": False,
              "validation_permitted": bool(lock_passed),
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(freeze_path, freeze)
    return {"ran": True, "published": True, "output_dir": str(output_dir), "primary_status": red["status"],
            "calibration_lock_status": red["calibration_lock_status"], "validation_permitted": bool(lock_passed),
            "freeze": str(freeze_path)}


def independent_validation(seed_file, *, output_dir=None, commitments_path=None, freeze_path=None, seal_path=None,
                           calibration_dir=None, config_path=None, readiness_path=None, evidentiary=None):
    output_dir = Path(output_dir) if output_dir else VAL_OUTPUT_DIR
    commitments_path = Path(commitments_path) if commitments_path else COMMITMENTS
    freeze_path = Path(freeze_path) if freeze_path else CAL_FREEZE
    seal_path = Path(seal_path) if seal_path else VAL_SEAL
    config_path = Path(config_path) if config_path else VAL_CONFIG
    readiness_path = Path(readiness_path) if readiness_path else READINESS_V3
    # ---- START gate: runtime hash gate ----
    rr = verify_runtime_readiness(readiness_path)
    if rr["status"] != "PASS":
        return {"ran": False, "reason": "RUNTIME_READINESS_HASH_DRIFT", "failed": rr["failed"]}
    if not freeze_path.is_file():
        return {"ran": False, "reason": "NO_FROZEN_CALIBRATION"}
    frz = FC.load_json(freeze_path)
    if frz.get("status") != "CALIBRATION_LOCK_PASSED" or frz.get("validation_permitted") is not True:
        return {"ran": False, "reason": "CALIBRATION_LOCK_NOT_PASSED_VALIDATION_PROHIBITED"}
    if frz.get("tau") is None or FC.sha_obj({"tau": frz["tau"]}) != frz.get("tau_hash"):
        return {"ran": False, "reason": "CALIBRATION_FREEZE_TAU_HASH_MISMATCH"}
    # ---- nothing may have drifted since calibration: code tree, V3 readiness, test evidence ----
    rd = FC.load_json(readiness_path)
    if _code_tree_sha() != frz.get("implementation_code_tree_sha256"):
        return {"ran": False, "reason": "CODE_OR_READINESS_DRIFT_SINCE_CALIBRATION", "detail": "code_tree"}
    if FC.sha_file(readiness_path) != frz.get("runtime_readiness_v3_sha256"):
        return {"ran": False, "reason": "CODE_OR_READINESS_DRIFT_SINCE_CALIBRATION", "detail": "readiness"}
    if _sha_if(rd.get("runtime_hash_gate_test_evidence", {}).get("path")) != frz.get("runtime_test_evidence_sha256"):
        return {"ran": False, "reason": "CODE_OR_READINESS_DRIFT_SINCE_CALIBRATION", "detail": "test_evidence"}
    cal_dir = Path(calibration_dir) if calibration_dir else Path(frz["calibration_output_dir"])
    if _run_seal_sha(cal_dir) != frz.get("calibration_output_run_seal_sha256") or not _verify_run_integrity(cal_dir):
        return {"ran": False, "reason": "CALIBRATION_OUTPUT_DRIFT"}
    cal_seal = FC.load_json(cal_dir / "reports" / "run_seal.json") if (cal_dir / "reports" / "run_seal.json").is_file() else {}
    if cal_seal.get("code_tree_sha256") != frz.get("implementation_code_tree_sha256"):
        return {"ran": False, "reason": "CALIBRATION_OUTPUT_DRIFT", "detail": "run_seal_code_tree"}
    if not commitments_path.is_file():
        return {"ran": False, "reason": "NO_REGISTERED_COMMITMENTS"}
    com = FC.load_json(commitments_path)
    if com.get("validation_commitment_sha256") == com.get("calibration_commitment_sha256"):
        return {"ran": False, "reason": "VALIDATION_AND_CALIBRATION_COMMITMENTS_IDENTICAL"}
    ok, digest, reason = _verify_seed(seed_file, com.get("validation_commitment_sha256"))
    if not ok:
        return {"ran": False, "reason": reason}
    if digest == frz.get("calibration_commitment_sha256") or digest == com.get("calibration_commitment_sha256"):
        return {"ran": False, "reason": "VALIDATION_SEED_EQUALS_CALIBRATION_SEED"}
    if output_dir.exists():
        return {"ran": False, "reason": "VALIDATION_OUTPUT_EXISTS_REFUSING_RERUN"}
    if seal_path.is_file():
        return {"ran": False, "reason": "VALIDATION_ALREADY_SEALED_SINGLE_RUN_ONLY"}
    frozen_tau = frz["tau"]
    secret = D6.read_seed_file(seed_file)
    provider = D6.SeedProvider("secret", secret_bytes=secret, audit_commitment=com["validation_commitment_sha256"])
    cfg = FC.load_json(config_path)
    if evidentiary is not None:
        cfg["evidentiary"] = evidentiary
    run = _run_into_tmp(cfg, provider, output_dir, "INDEPENDENT_VALIDATION", com["validation_commitment_sha256"],
                        frozen_tau=frozen_tau, calibration_dir=str(cal_dir))
    provider.drop_secret(); del secret
    if not run.get("ran"):
        return run
    if not run["validator_ok"]:
        _mark_incomplete(run["tmp"], {"validator": run["val"]["status"], "failed": run["val"]["failed"]})
        return {"ran": True, "published": False, "reason": "VALIDATOR_FAILED_NOT_PUBLISHED",
                "validator": run["val"], "reduced": run["red"], "incomplete_dir": run["tmp"]}
    rr2 = verify_runtime_readiness(readiness_path)
    if rr2["status"] != "PASS" or _code_tree_sha() != frz.get("implementation_code_tree_sha256"):
        _mark_incomplete(run["tmp"], {"reason": "RUNTIME_DRIFT_DETECTED_BEFORE_FORMAL_PUBLISH"})
        return {"ran": True, "published": False, "reason": "RUNTIME_DRIFT_DETECTED_BEFORE_FORMAL_PUBLISH",
                "incomplete_dir": run["tmp"]}
    _publish_atomic(run["tmp"], output_dir)
    red = run["red"]
    seal = {"schema": "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_SEAL_V1",
            "validation_commitment_sha256": com["validation_commitment_sha256"],
            "calibration_freeze_sha256": FC.sha_file(freeze_path), "frozen_tau": frozen_tau,
            "tau_hash": frz.get("tau_hash"), "validation_config_sha256": FC.sha_obj(cfg),
            "frozen_scorer_sha256": D6.frozen_score_hash(), "code_tree_sha256": _code_tree_sha(),
            "runtime_readiness_v3_sha256": FC.sha_file(readiness_path),
            "validation_output_run_seal_sha256": _run_seal_sha(output_dir), "validator_status": run["val"]["status"],
            "primary_claim_status": red["status"], "null_val_ucb": red["null_val_ucb"], "null_val_n": red["null_val_n"],
            "sensitivity_role": "ESTIMATION_ONLY", "sensitivity_point": red["sensitivity_point"],
            "single_run_completed": True, "rerun_permitted": False,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(seal_path, seal)
    return {"ran": True, "published": True, "output_dir": str(output_dir), "primary_status": red["status"],
            "null_val_ucb": red["null_val_ucb"], "sensitivity_point": red["sensitivity_point"], "seal": str(seal_path)}


# ============================================================ implementation gate
def implementation_gate(readiness_path=None):
    readiness_path = Path(readiness_path) if readiness_path else READINESS_V3
    checks = {}
    # code present
    checks["production_code_present"] = all((ROOT / "src" / "opal" / f).is_file() for f in _IMPL_SRC) \
        and (ROOT / "run_opal_frontier_g3_d6.sh").is_file()
    # configs present, no plaintext seed
    cfgs = ["opal_frontier_g3_d6_implementation_smoke_v1.json", "opal_frontier_g3_d6_calibration_v1.json",
            "opal_frontier_g3_d6_independent_validation_v1.json", "opal_frontier_g3_d6_run_gate_v1.template.json"]
    checks["configs_present"] = all((ROOT / "config" / c).is_file() for c in cfgs)
    checks["no_plaintext_seed_in_configs"] = _no_seed_plaintext([ROOT / "config" / c for c in cfgs if (ROOT / "config" / c).is_file()])
    # scorer equivalence
    eq = D6.scorer_equivalence(200)
    checks["scorer_equivalence"] = eq["equivalent"]
    # smoke present + validated
    checks["smoke_validated"] = (SMOKE_DIR / "reports" / "00_run_status.json").is_file()
    if checks["smoke_validated"]:
        from opal import validate_frontier_d6 as VAL
        v = VAL.validate(SMOKE_DIR)
        checks["smoke_validator_pass"] = (v["status"] == "D6_FORMAL_VALIDATION_PASS")
    else:
        checks["smoke_validator_pass"] = False
    # certification authorizes; revoked cannot; immutability zero drift
    cert = FC.load_json(CERT_STATUS) if CERT_STATUS.is_file() else {}
    checks["certification_authorizes"] = (cert.get("status") == "PASS" and cert.get("implementation_permitted") is True)
    checks["experiment_still_not_permitted"] = (cert.get("experiment_run_permitted") is False)
    imm = immutability_drift(); checks["zero_history_drift"] = imm["zero_drift"]
    checks["run_gate_refuses_without_commitment"] = (calibration("/nonexistent/seed.txt")["ran"] is False)
    # ---- V3 runtime hash gate must be current (no drift since the readiness was published) ----
    rr = verify_runtime_readiness(readiness_path)
    rd = FC.load_json(readiness_path) if Path(readiness_path).is_file() else {}
    checks["runtime_readiness_v3_current"] = (rr["status"] == "PASS")
    checks["code_tree_matches_readiness"] = (rr["current_code_tree_sha256"] == rr["expected_code_tree_sha256"])
    checks["all_bound_hashes_current"] = ("06_bound_files_match" not in rr["failed"] and "05_bound_files_present" not in rr["failed"])
    checks["runtime_test_evidence_current"] = ("07_test_evidence_matches" not in rr["failed"])
    # the readiness-bound V2 supersession must exist and match (verifier check 08; real V3 binds the real file)
    checks["v2_superseded"] = ("08_v2_supersession_matches" not in rr["failed"])
    checks["v1_v2_cannot_authorize"] = _v1_v2_cannot_authorize()
    passed = all(checks.values())
    return {"mode": "implementation-gate", "readiness_verifier": rr, "checks": checks, "PASS": bool(passed)}


def _v1_v2_cannot_authorize():
    """V1 and V2 readiness must not carry the V3 authorization marker (only V3 may authorize a formal run)."""
    for p in (READINESS_V1, READINESS_V2):
        if p.is_file() and FC.load_json(p).get("status") == READY_MARKER_V3:
            return False
    return True


def _no_seed_plaintext(paths):
    import re
    for p in paths:
        t = p.read_text()
        for m in re.finditer(r'"[^"]*seed[^"]*"\s*:\s*"([^"]*)"', t, re.I):
            v = m.group(1)
            if _is_sha256(v) or v in ("", "AUTHOR_PENDING") or "path" in v.lower() or "commitment" in v.lower() or "namespace" in v.lower():
                continue
            return False
    return True


def full_evidence_check(readiness_path=None):
    readiness_path = Path(readiness_path) if readiness_path else READINESS_V3
    audit = audit_only()
    gate = implementation_gate(readiness_path)
    rr = verify_runtime_readiness(readiness_path)
    fields = {"runtime_readiness_v3_current": rr["status"] == "PASS",
              "all_bound_hashes_current": gate["checks"].get("all_bound_hashes_current", False),
              "runtime_test_evidence_current": gate["checks"].get("runtime_test_evidence_current", False),
              "v2_superseded": gate["checks"].get("v2_superseded", False),
              "code_tree_matches_readiness": gate["checks"].get("code_tree_matches_readiness", False),
              "zero_history_drift": gate["checks"].get("zero_history_drift", False)}
    passed = bool(audit["PASS"] and gate["PASS"] and all(fields.values()))
    return {"mode": "full-evidence-check", "audit_PASS": audit["PASS"], "gate_PASS": gate["PASS"],
            "runtime_verifier": rr, "fields": fields, "PASS": passed}


_V2_FILES = ["run_opal_frontier_g3_d6.sh", "src/opal/generate_frontier_d6.py", "src/opal/reduce_frontier_d6.py",
             "src/opal/validate_frontier_d6.py", "src/opal/frontier_d6_gate.py", "src/opal/frontier_d6_common.py",
             "config/opal_frontier_g3_d6_calibration_v1.json", "config/opal_frontier_g3_d6_independent_validation_v1.json",
             "config/opal_frontier_g3_d6_corrigendum_v1_frozen.json",
             "protocol/OPAL_FRONTIER_G3_D6_PREREGISTRATION_CORRIGENDUM_V1.md",
             "governance/OPAL_FRONTIER_G3_D6_DESIGN_CERTIFICATION_V1_STATUS.json",
             "tests/test_frontier_d6_implementation_v1.py", "tests/test_frontier_d6_formal_execution_v2.py"]


def run_e2e_evidence():
    """Run one REAL forward-path calibration + validation in a TEMP workspace (temp secret seeds OUTSIDE the
    repo, temp readiness/registry/outputs, non-evidentiary) to record execution evidence. Touches no formal
    output/registry; cleans up. Returns the evidence dict."""
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="d6ev_"))
    try:
        cal_seed = work / "cal.bin"; cal_seed.write_bytes(os.urandom(48))
        val_seed = work / "val.bin"; val_seed.write_bytes(os.urandom(48))
        commits = work / "commitments.json"
        register_run_commitments(hashlib.sha256(cal_seed.read_bytes()).hexdigest(),
                                 hashlib.sha256(val_seed.read_bytes()).hexdigest(), commitments_path=str(commits))
        readiness = build_temp_v3_readiness(work)              # a VALID V3 readiness that passes the runtime gate
        freeze = work / "freeze.json"; seal = work / "seal.json"
        cal_out = work / "cal"; val_out = work / "val"
        rc = calibration(str(cal_seed), output_dir=str(cal_out), commitments_path=str(commits), freeze_path=str(freeze),
                         readiness_path=str(readiness), config_path=str(CAL_CONFIG), evidentiary=False)
        ev = {"calibration_ran": bool(rc.get("ran")), "calibration_published": bool(rc.get("published")),
              "calibration_lock_status": rc.get("calibration_lock_status")}
        if rc.get("published"):
            m = FC.load_json(cal_out / "generate_meta.json")
            ev.update(calibration_fixtures=m["total_fixtures"], calibration_banks=m["total_banks"],
                      calibration_validator=FC.load_json(cal_out / "reports" / "d6_formal_validation.json")["status"])
        if rc.get("validation_permitted"):
            rv = independent_validation(str(val_seed), output_dir=str(val_out), commitments_path=str(commits),
                                        freeze_path=str(freeze), seal_path=str(seal), calibration_dir=str(cal_out),
                                        config_path=str(VAL_CONFIG), readiness_path=str(readiness), evidentiary=False)
            ev["validation_ran"] = bool(rv.get("ran")); ev["validation_published"] = bool(rv.get("published"))
            if rv.get("published"):
                m = FC.load_json(val_out / "generate_meta.json")
                ev.update(validation_fixtures=m["total_fixtures"], validation_banks=m["total_banks"],
                          validation_primary_status=rv.get("primary_status"),
                          validation_validator=FC.load_json(val_out / "reports" / "d6_formal_validation.json")["status"])
        else:
            ev["validation_ran"] = False
        return ev
    finally:
        shutil.rmtree(work, ignore_errors=True)


def finalize_readiness_v3(full_suite_passed, full_suite_count, d6_impl_tests, formal_tests, hash_gate_tests,
                          e2e_evidence=None):
    """Supersede the premature V2 readiness (its bound hashes were recorded but NOT enforced at run time) and,
    ONLY if every condition holds, publish V3 readiness whose bound hashes the runtime gate re-verifies at every
    formal-run launch. Order (avoids hash cycles): compute base conditions -> write V2 supersession -> write V3
    test evidence -> compose+write V3 readiness -> final independent verify. Never grants any run permission."""
    if e2e_evidence is None:
        e2e_evidence = run_e2e_evidence()
    audit = audit_only()
    eq = D6.scorer_equivalence(200)
    from opal import validate_frontier_d6 as VAL
    smoke = VAL.validate(SMOKE_DIR) if (SMOKE_DIR / "reports" / "00_run_status.json").is_file() else {"status": None}
    base = {
        "audit_only_pass": audit["PASS"],
        "d6_behavior_tests_ge_30": d6_impl_tests >= 30,
        "forward_path_tests_pass": formal_tests.get("passed", 0) >= 1 and formal_tests.get("failed", 1) == 0,
        "runtime_hash_gate_tests_pass": hash_gate_tests.get("passed", 0) >= 1 and hash_gate_tests.get("failed", 1) == 0,
        "e2e_calibration_executed": e2e_evidence.get("calibration_ran") is True,
        "e2e_validation_executed": e2e_evidence.get("validation_ran") is True,
        "full_regression_pass": bool(full_suite_passed),
        "smoke_validator_pass": (smoke["status"] == "D6_FORMAL_VALIDATION_PASS"),
        "scorer_equivalence": eq["equivalent"],
        "zero_history_drift": audit["immutability"]["zero_drift"],
        "no_formal_calibration_output": not CAL_OUTPUT_DIR.exists(),
        "no_formal_validation_output": not VAL_OUTPUT_DIR.exists(),
        "no_formal_commitment_registry": not COMMITMENTS.is_file(),
        "no_formal_freeze_or_seal": (not CAL_FREEZE.is_file() and not VAL_SEAL.is_file()),
        "v1_v2_cannot_authorize": _v1_v2_cannot_authorize(),
    }
    ready_base = all(base.values())
    # 1) V2 supersession
    v2 = FC.load_json(READINESS_V2) if READINESS_V2.is_file() else {}
    FC.write_json(V2_SUPERSESSION, {
        "schema": "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V2_SUPERSESSION",
        "superseded_readiness": "governance/OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V2.json",
        "superseded_readiness_sha256": (FC.sha_file(READINESS_V2) if READINESS_V2.is_file() else None),
        "superseded_status_was": v2.get("status"),
        "reason": "RUNTIME_BOUND_HASHES_WERE_RECORDED_BUT_NOT_ENFORCED_BY_FORMAL_RUN_GATE",
        "V2_may_not_authorize_formal_run": True, "old_readiness_deleted": False,
        "authoritative_readiness_now": "governance/OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V3.json",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    sup_sha = FC.sha_file(V2_SUPERSESSION)
    # 2) V3 runtime-hash-gate test evidence
    FC.write_json(V3_TEST_EVIDENCE, {
        "schema": "OPAL_FRONTIER_G3_D6_RUNTIME_HASH_GATE_TEST_EVIDENCE_V3",
        "runtime_hash_gate_tests": hash_gate_tests, "forward_path_tests": formal_tests,
        "d6_implementation_tests": d6_impl_tests, "full_regression_tests": full_suite_count,
        "end_to_end_temp_secret": e2e_evidence, "smoke_validator": smoke.get("status"),
        "scorer_equivalence": {"equivalent": eq["equivalent"], "max_abs_diff": eq["max_abs_diff"]},
        "no_author_secret_used": True,
        "no_formal_output_published": (not CAL_OUTPUT_DIR.exists() and not VAL_OUTPUT_DIR.exists()),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    ev_sha = FC.sha_file(V3_TEST_EVIDENCE)
    # 3) compose + write V3 readiness (binds current code tree + files + evidence sha + supersession sha)
    status = READY_MARKER_V3 if ready_base else "NOT_READY_D6_RUNTIME_HASH_GATE_V3"
    marker = READY_MARKER if ready_base else "NOT_READY"
    doc = compose_v3_readiness(evidence_path=str(V3_TEST_EVIDENCE), evidence_sha=ev_sha,
                               supersession_path=str(V2_SUPERSESSION), supersession_sha=sup_sha,
                               status=status, marker=marker)
    doc.update({"base_conditions": base, "not_ready_reasons": [k for k, v in base.items() if not v],
                "actual_formal_calibration_run": False, "actual_independent_validation_run": False,
                "runtime_hash_gate_enforced_at_calibration_start": True,
                "runtime_hash_gate_enforced_before_calibration_publish": True,
                "runtime_hash_gate_enforced_at_validation_start": True,
                "runtime_hash_gate_enforced_before_validation_publish": True,
                "test_evidence": {"d6_behavior_tests_passed": d6_impl_tests, "forward_path_tests": formal_tests,
                                  "runtime_hash_gate_tests": hash_gate_tests, "full_regression_tests_passed": full_suite_count,
                                  "end_to_end": e2e_evidence},
                "next_step": "author runs the external SECRET seed ceremony; this task created no seed and ran no "
                             "formal calibration/validation", "author_signed": False})
    FC.write_json(READINESS_V3, doc)
    # 4) final independent verification of the just-written V3 readiness
    rr = verify_runtime_readiness(READINESS_V3)
    gate = implementation_gate(READINESS_V3)
    final_ready = ready_base and rr["status"] == "PASS" and gate["PASS"]
    if not final_ready and doc["status"] == READY_MARKER_V3:
        doc["status"] = "NOT_READY_D6_RUNTIME_HASH_GATE_V3"; doc["readiness_marker"] = "NOT_READY"
        doc["implementation_permitted"] = False
        doc["not_ready_reasons"] = doc["not_ready_reasons"] + ["final_verify_or_gate_failed"]
        FC.write_json(READINESS_V3, doc)
    return {"readiness": doc, "runtime_verifier": rr, "implementation_gate": gate, "final_ready": final_ready}


# ============================================================ CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--build-baseline", action="store_true")
    ap.add_argument("--scope-note", action="store_true")
    ap.add_argument("--smoke-only")
    ap.add_argument("--validate-only")
    ap.add_argument("--implementation-gate", action="store_true")
    ap.add_argument("--register-run-commitments", action="store_true")
    ap.add_argument("--calibration-commitment")
    ap.add_argument("--validation-commitment")
    ap.add_argument("--calibration", action="store_true")
    ap.add_argument("--independent-validation", action="store_true")
    ap.add_argument("--seed-file")
    ap.add_argument("--full-evidence-check", action="store_true")
    a = ap.parse_args()

    if a.build_baseline:
        r = {"baseline": build_baseline()["n_files"]}
    elif a.scope_note:
        r = {"scope_note": build_scope_note()["schema"]}
    elif a.audit_only:
        r = audit_only()
    elif a.smoke_only:
        r = smoke_only(a.smoke_only)
    elif a.validate_only:
        r = validate_only(a.validate_only)
    elif a.implementation_gate:
        r = implementation_gate()
    elif a.register_run_commitments:
        r = register_run_commitments(a.calibration_commitment, a.validation_commitment)
    elif a.calibration:
        if not a.seed_file:
            r = {"ran": False, "reason": "NO_SEED_FILE"}
        else:
            r = calibration(a.seed_file)
    elif a.independent_validation:
        if not a.seed_file:
            r = {"ran": False, "reason": "NO_SEED_FILE"}
        else:
            r = independent_validation(a.seed_file)
    elif a.full_evidence_check:
        r = full_evidence_check()
    else:
        ap.error("no mode selected")
    marker = None
    if a.calibration or a.independent_validation:
        if not r.get("ran"):
            code = 1                                            # gate / seed / commitment refusal
        elif not r.get("published"):
            code = 1                                            # ran but validator failed -> not published (invalid)
        else:
            code = 0                                            # experiment legitimately COMPLETED
            if a.calibration and r.get("calibration_lock_status") == "CALIBRATION_LOCK_FAILED_FALLBACK":
                marker = "CALIBRATION_COMPLETE_LOCK_FAILED_VALIDATION_PROHIBITED"
    else:
        fail = (isinstance(r, dict) and (r.get("PASS") is False
                or (r.get("mode") == "smoke-only" and r.get("validator_failed", 1) != 0)))
        code = 1 if fail else 0
    print(json.dumps(r, indent=2, default=str))
    if marker:
        print(marker)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
