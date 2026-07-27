"""OPAL-S / G3-D3B H3/H4 corrective final gate (corrigendum v1).

Binds freeze v3, the corrigendum, the preserved H3-omitted original run, the corrected sample-size
contract, the top-up registry template, implementation code hashes, test evidence, smoke validation,
runner/validator hashes and the disk preflight into
governance/FINAL_READINESS_OPAL_S_G3_D3B_H3_H4_V1.json. `check-gate` re-verifies everything and
creates NO corrective development output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from . import d3_gate, d3_invalid_run, d3_v1_failure
from . import d3b_h3h4_preserve as PRES
from . import d3b_h4_topup as TOPUP
from . import d3b_sample_size as SS

ROOT = Path(__file__).resolve().parents[2]
CODE = ["src/opal/d3b_diagnostic.py", "src/opal/d3b_inference.py", "src/opal/d3b_h4_topup.py",
        "src/opal/d3b_h3h4_preserve.py", "src/opal/d3b_h3h4_gate.py", "src/opal/d3b_state.py",
        "src/opal/generate_d3b.py", "src/opal/reduce_d3b.py", "src/opal/validate_d3b.py",
        "src/opal/d3b_environment.py", "src/opal/d3b_folds.py", "src/opal/d3b_features.py",
        "src/opal/d3b_policy.py", "src/opal/d3b_sample_size.py", "run_opal_s_g3_d3b.sh",
        "tests/test_opal_s_g3_d3b_h3h4.py", "config/opal_s_g3_d3b_h3h4_development.json",
        "config/opal_s_g3_d3b_h3h4_smoke.json"]
FROZEN = {"design_freeze_v3": "governance/D3B_DESIGN_FREEZE_MANIFEST_V3.json",
          "design_freeze_v2": "governance/D3B_DESIGN_FREEZE_MANIFEST_V2.json",
          "design_freeze_v1": "governance/D3B_DESIGN_FREEZE_MANIFEST.json",
          "freeze_v2_v3_diff": "governance/D3B_DESIGN_FREEZE_V2_V3_DIFF.json",
          "corrigendum_md": "protocol/OPAL_S_G3_D3B_H3_H4_CORRIGENDUM_V1.md",
          "power_corrigendum": "design/opal_s_g3_d3b_power_corrigendum_h4_v1.json",
          "corrigendum_decision_record": "governance/D3B_H3_H4_CORRIGENDUM_DECISION_RECORD.json",
          "invalid_original_run_manifest": "governance/D3B_INVALID_IMPLEMENTATION_H3_CALIBRATION_OMITTED_MANIFEST.json",
          "preregistration": "protocol/OPAL_S_G3_D3B_PREREGISTRATION.md"}
DEV_CONFIG = "config/opal_s_g3_d3b_h3h4_development.json"
RUN_COMMAND = "./run_opal_s_g3_d3b.sh --h3h4-development"
RESUME_COMMAND = "./run_opal_s_g3_d3b.sh --h3h4-development --resume"
READINESS = ROOT / "governance" / "FINAL_READINESS_OPAL_S_G3_D3B_H3_H4_V1.json"
FORECAST_GIB = 24.49


def _sha(rel):
    p = ROOT / rel
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def code_hashes():
    return {rel: _sha(rel) for rel in CODE}


def _original_tree_hash():
    m = json.loads((ROOT / FROZEN["invalid_original_run_manifest"]).read_text())
    return hashlib.sha256(json.dumps(m["per_file_sha256"], sort_keys=True).encode()).hexdigest()


def _preconditions(smoke_out):
    reasons = []
    if not d3_gate.freeze_check()[0]:
        reasons.append("D2/D3 freeze drift")
    if not (d3_invalid_run.verify()[0] and d3_v1_failure.verify()[0]):
        reasons.append("protected D3 history drift")
    ok_orig, drift = PRES.verify()
    if not ok_orig:
        reasons.append(f"preserved H3-omitted original run drifted ({drift[:3]})")
    v3 = ROOT / FROZEN["design_freeze_v3"]
    if not v3.is_file() or json.loads(v3.read_text())["status"] != "D3B_DESIGN_FREEZE_V3_H3_H4_CORRIGENDUM_ACTIVE":
        reasons.append("design freeze v3 missing/inactive")
    dev = json.loads((ROOT / DEV_CONFIG).read_text())
    pf = SS.preflight(dev, smoke=False)
    if not pf["ok"]:
        reasons.append("corrected sample-size/compute preflight failed")
    reg = TOPUP.build_registry(dev)
    if not reg["meets_required_n"]:
        reasons.append("D3B_H4_POWER_CORRIGENDUM_NOT_FEASIBLE: guaranteed K0-routed < required n")
    if reg["topup_counts"] != {"LATENT_NULL": 269, "LATENT_POSITIVE_NONACTIONABLE": 269}:
        reasons.append(f"top-up counts not the registered +269/+269 ({reg['topup_counts']})")
    free = shutil.disk_usage(ROOT).free / (1024 ** 3)
    if free < 1.5 * FORECAST_GIB:
        reasons.append(f"insufficient disk ({free:.1f} GiB < 1.5x {FORECAST_GIB})")
    val = None
    if smoke_out is not None:
        vp = Path(smoke_out) / "reports" / "d3b_validation.json"
        if not vp.is_file():
            reasons.append("H3/H4 smoke validation report missing")
        else:
            val = json.loads(vp.read_text())
            if val.get("status") != "PASS":
                reasons.append(f"H3/H4 smoke validation not PASS ({val.get('failed')})")
    return (not reasons), reasons, {"preflight": pf, "topup": reg, "smoke_validation": val,
                                    "disk_free_gib": round(free, 1)}


def write_readiness(smoke_out: Path):
    ok, reasons, art = _preconditions(smoke_out)
    if not ok:
        raise SystemExit("REFUSED_READINESS: " + "; ".join(reasons))
    r = {"schema": "OPAL_S_G3_D3B_H3_H4_FINAL_READINESS_V1",
         "written_utc": datetime.now(timezone.utc).isoformat(), "author_signed": False,
         "authorization": "D3B_H3_H4_IMPLEMENTATION_AND_POWER_CORRIGENDUM_V1",
         "author_approval_status": "AUTHOR_APPROVED_NOT_SIGNED",
         "h3h4_development_permitted": True, "run_command": RUN_COMMAND, "resume_command": RESUME_COMMAND,
         "new_output_directory": "outputs/opal_s_g3_d3b_development_corrective_h3h4_v1",
         "must_not_overwrite": "outputs/opal_s_g3_d3b_development",
         "frozen_reference_hashes": {k: _sha(v) for k, v in FROZEN.items()},
         "original_invalid_run_tree_hash": _original_tree_hash(),
         "implementation_code_hashes": code_hashes(),
         "corrected_sample_size": {k: art["preflight"][k] for k in
                                   ("ok", "endpoint_meets", "total_cells", "total_banks",
                                    "total_eval_episodes", "counterfactual_rows", "approx_storage_gib",
                                    "within_episode_cap", "within_storage_cap")},
         "topup_registry": {"namespace": art["topup"]["namespace"],
                            "counts": art["topup"]["topup_counts"], "total": art["topup"]["topup_total"],
                            "registry_sha256": art["topup"]["registry_sha256"],
                            "minimum_guaranteed_K0_routed": art["topup"]["minimum_guaranteed_K0_routed"],
                            "required_K0_routed_n": art["topup"]["required_K0_routed_n"],
                            "meets_required_n": art["topup"]["meets_required_n"]},
         "test_evidence_sha256": _sha("governance/D3B_H3_H4_TEST_EVIDENCE.json"),
         "smoke_validation": {"status": art["smoke_validation"]["status"],
                              "n_checks": art["smoke_validation"].get("n_checks"),
                              "n_failed": art["smoke_validation"].get("n_failed")},
         "runner_sha256": _sha("run_opal_s_g3_d3b.sh"),
         "validator_sha256": _sha("src/opal/validate_d3b.py"),
         "disk_free_gib": art["disk_free_gib"], "storage_forecast_gib": FORECAST_GIB,
         "unchanged": {"primary_endpoints": ["H1", "H2", "H3", "H4", "H5"],
                       "scientific_thresholds": "0.90 / 0.95 / 0.95 / -0.005 / 0.50 unchanged",
                       "required_H4_n": 10208, "truth_strata": "unchanged", "value_model": "unchanged",
                       "costs": "unchanged"}}
    READINESS.write_text(json.dumps(r, indent=2))
    return r


def check_gate(smoke_out=None):
    ok, reasons, _ = _preconditions(smoke_out)
    if not ok:
        return False, reasons
    if not READINESS.is_file():
        return False, ["h3h4 readiness missing (run --h3h4-smoke-only first)"]
    r = json.loads(READINESS.read_text())
    if not r.get("h3h4_development_permitted"):
        reasons.append("readiness.h3h4_development_permitted is false")
    for rel, h in r.get("implementation_code_hashes", {}).items():
        if _sha(rel) != h:
            reasons.append(f"code drift: {rel}")
    for name, rel in FROZEN.items():
        if _sha(rel) != r["frozen_reference_hashes"].get(name):
            reasons.append(f"frozen reference drift: {name}")
    if _original_tree_hash() != r.get("original_invalid_run_tree_hash"):
        reasons.append("preserved original run tree hash drift")
    return (not reasons), reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["write-readiness", "check-gate", "code-hashes"])
    ap.add_argument("--smoke-output", type=Path)
    args = ap.parse_args(); so = args.smoke_output.resolve() if args.smoke_output else None
    if args.mode == "code-hashes":
        print(json.dumps(code_hashes(), indent=2)); return 0
    if args.mode == "write-readiness":
        r = write_readiness(so)
        print(json.dumps({"readiness_written": str(READINESS.relative_to(ROOT)),
                          "h3h4_development_permitted": r["h3h4_development_permitted"]}, indent=2)); return 0
    ok, reasons = check_gate(so)
    print(json.dumps({"gate_ok": ok, "h3h4_development_permitted": ok, "reasons": reasons}, indent=2))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
