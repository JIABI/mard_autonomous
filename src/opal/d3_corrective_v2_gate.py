"""OPAL-S / G3-D3 corrective v2 gate: readiness ONLY when PC1/AXIS-T feasibility is met.

If the v2 smoke's PC1 feasibility diagnostic reports a conflict (no registered threshold pair meets
S_min & Sp_min over all AXIS-T levels), this writes an author-facing conflict deliverable and REFUSES
readiness. Readiness is written only when the smoke is feasible AND every implementation check passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from . import d3_gate
from . import d3_invalid_run
from . import d3_v1_failure
from . import d3_sample_size as SS

ROOT = Path(__file__).resolve().parents[2]

CORRECTIVE_V2_MODULES = [
    "src/opal/generate_d3_corrective_v2.py", "src/opal/reduce_d3_corrective_v2.py",
    "src/opal/validate_d3_corrective_v2.py", "src/opal/d3_policy_v2.py", "src/opal/d3_pc1.py",
    "src/opal/d3_runstate.py", "src/opal/d3_features.py", "src/opal/d3_folds.py", "src/opal/d3_crn.py",
    "src/opal/d3_inference.py", "src/opal/d3_sample_size.py", "src/opal/d3_v1_failure.py",
    "src/opal/d3_corrective_v2_gate.py", "src/opal/d3_environment.py", "src/opal/d3_cost.py",
    "src/opal/d3_diagnostic.py", "src/opal/d3_safe_k.py", "src/opal/d3_safe_probe.py",
]
RUNNER = "run_opal_s_g3_d3.sh"
TESTS = "tests/test_opal_s_g3_d3_corrective_v2.py"
DEV_CONFIG = "config/opal_s_g3_d3_corrective_v2.json"
SMOKE_CONFIG = "config/opal_s_g3_d3_corrective_v2_smoke.json"
FROZEN_REFS = {
    "d2_freeze": "governance/D2_V4_CORRECTED_FREEZE_MANIFEST.json",
    "d3_design_freeze": "governance/D3_DESIGN_FREEZE_MANIFEST.json",
    "invalid_run_manifest": "governance/D3_INVALID_IMPLEMENTATION_RUN_MANIFEST.json",
    "v1_calibration_failure_manifest": "governance/D3_CORRECTIVE_V1_CALIBRATION_FAILURE_MANIFEST.json",
    "sample_size_contract": "governance/D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT.json",
    "power_v3": "design/opal_s_g3_d3_power_scenarios_v3.json",
}
RUN_COMMAND = "./run_opal_s_g3_d3.sh --corrective-development-v2"
RESUME_COMMAND = "./run_opal_s_g3_d3.sh --corrective-development-v2 --resume"
READINESS = ROOT / "governance" / "FINAL_READINESS_OPAL_S_G3_D3_CORRECTIVE_V2.json"
IMPL_MANIFEST = ROOT / "governance" / "D3_CORRECTIVE_V2_IMPLEMENTATION_MANIFEST.json"
CONFLICT = ROOT / "governance" / "D3_CORRECTIVE_V2_PC1_CONFLICT.json"

AUTHOR_PROTOCOL_QUESTION = (
    "The registered PC1 operating characteristic (sensitivity >= 0.90 AND safe-specificity >= 0.95 "
    "over ALL AXIS-T levels jointly) is unachievable at the frozen AXIS-T values (T_LATE=0.20, "
    "T_PARTIAL=0.55, T_EARLY=0.92): POSITIVE cells at T_LATE and T_PARTIAL carry NO observable routing "
    "value (the value model penalises under-provisioning ~10x more than over-provisioning, so a noisy "
    "survey cannot safely route), and the probe option value Omega_hat = 0 (probe cost 0.14 exceeds the "
    "maximum per-bank routing gain ~0.05), so those cells are indistinguishable from NULL. Overall "
    "sensitivity is therefore capped near the T_EARLY prevalence (< 0.90). This is an AUTHOR protocol "
    "decision, not an implementation choice: e.g. (a) make the sensitivity target conditional on the "
    "information-timing regime (per-T OC); (b) revise the estimand / value-cost model; (c) accept a "
    "lower overall sensitivity target; or (d) change the AXIS-T construction. The implementation must "
    "NOT unilaterally change S_min/Sp_min, drop T strata, raise signal fidelity, or alter frozen "
    "quantities, and must not proceed to evaluation or emit readiness.")


def _sha(rel):
    p = ROOT / rel
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def code_hashes():
    return {rel: _sha(rel) for rel in CORRECTIVE_V2_MODULES + [RUNNER, TESTS, DEV_CONFIG, SMOKE_CONFIG]}


def _preconditions(smoke_out):
    reasons = []
    ok_fr, drift = d3_gate.freeze_check()
    if not ok_fr:
        reasons.append("D3_DESIGN_FREEZE_DRIFT_DETECTED")
    if not d3_invalid_run.verify()[0]:
        reasons.append("invalid-run drift")
    if not d3_v1_failure.verify()[0]:
        reasons.append("v1 calibration-failure partial drift")
    if not SS.build_contract()["consistent"]:
        reasons.append("D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT_INCONSISTENT")
    dev = json.loads((ROOT / DEV_CONFIG).read_text())
    if not SS.preflight_config(dev)["meets_all_and_within_cap"]:
        reasons.append("dev sizing preflight failed")
    val = None
    if smoke_out is not None:
        vp = Path(smoke_out) / "reports" / "d3_corrective_v2_validation.json"
        if not vp.is_file():
            reasons.append("v2 smoke validation report missing")
        else:
            val = json.loads(vp.read_text())
            if val.get("status") != "PASS":
                reasons.append(f"v2 smoke implementation validation not PASS ({val.get('failed')})")
    return (not reasons), reasons, val


def _impl_manifest(val):
    IMPL_MANIFEST.write_text(json.dumps({
        "schema": "D3_CORRECTIVE_V2_IMPLEMENTATION_MANIFEST_V1",
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "D3_CORRECTIVE_IMPLEMENTATION_RERUN_V1 (v2 implementation fixes)",
        "fixes": ["observable feature key now (survey_vote, signal_context, freq_bucket) -> no AXIS-T pooling",
                  "true cell-level cross-fitting with OOF + separate final model",
                  "PC1/AXIS-T pre-evaluation feasibility diagnostic consuming GX + Omega + uncertainty",
                  "explicit run_state machine; --resume never crashes on pre-freeze failure",
                  "K0/Safe-K leakage-free; paired CRN / streaming / shard-resume retained"],
        "v1_calibration_failure_preserved": "governance/D3_CORRECTIVE_V1_CALIBRATION_FAILURE_MANIFEST.json",
        "corrective_v2_code_hashes": code_hashes(),
        "frozen_reference_hashes": {k: _sha(v) for k, v in FROZEN_REFS.items()},
        "smoke_implementation_validation": {"status": val.get("status") if val else None,
                                            "pc1_status": val.get("pc1_status") if val else None,
                                            "pc1_feasible": val.get("pc1_feasible") if val else None},
    }, indent=2))


def write_readiness(smoke_out: Path):
    ok, reasons, val = _preconditions(smoke_out)
    if not ok:
        raise SystemExit("REFUSED_READINESS: " + "; ".join(reasons))
    _impl_manifest(val)
    if not val.get("pc1_feasible"):
        _write_conflict(smoke_out, val)
        raise SystemExit("D3_PC1_AXIS_T_FEASIBILITY_CONFLICT reason=" + str(val.get("pc1_reason")))
    readiness = {
        "schema": "OPAL_S_G3_D3_CORRECTIVE_V2_FINAL_READINESS",
        "written_utc": datetime.now(timezone.utc).isoformat(), "author_signed": False,
        "corrective_v2_development_permitted": True, "run_command": RUN_COMMAND, "resume_command": RESUME_COMMAND,
        "new_output_directory": "outputs/opal_s_g3_d3_development_corrective_v2",
        "frozen_reference_hashes": {k: _sha(v) for k, v in FROZEN_REFS.items()},
        "corrective_v2_code_hashes": code_hashes(),
        "smoke_validation": {"status": val["status"], "pc1_feasible": True},
    }
    READINESS.write_text(json.dumps(readiness, indent=2))
    return readiness


def _write_conflict(smoke_out, val):
    pc1 = json.loads((Path(smoke_out) / "reports" / "pc1_axis_t_feasibility.json").read_text())
    CONFLICT.write_text(json.dumps({
        "schema": "OPAL_S_G3_D3_CORRECTIVE_V2_PC1_CONFLICT_V1",
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "status": "D3_PC1_AXIS_T_FEASIBILITY_CONFLICT",
        "reason": pc1.get("reason"), "corrective_v2_development_permitted": False,
        "implementation_status": "D3_CORRECTIVE_V2_IMPLEMENTATION_COMPLETE (all v2 checks PASS; blocked on feasibility)",
        "S_min": pc1["S_min"], "Sp_min": pc1["Sp_min"],
        "overall": pc1["overall"], "per_T": pc1["per_T"], "omega_active": pc1.get("omega_active"),
        "positive_detectable_T_levels": pc1.get("positive_detectable_T_levels"),
        "gx_omega_decomposition_note": "diagnostic_calibration_ledger.csv carries ghat_x, omega_hat, "
                                       "gx_uncertainty, omega_uncertainty, combined_diagnostic_score per cell",
        "author_protocol_question": AUTHOR_PROTOCOL_QUESTION,
        "forbidden_workarounds_not_taken": ["raise signal fidelity", "change frequency bucket edge",
                                            "drop T_LATE / failed strata", "lower S_min/Sp_min",
                                            "compute sensitivity only on T_EARLY", "manufacture epsilon threshold",
                                            "select threshold on evaluation", "create a v3"],
    }, indent=2))


def check_gate(smoke_out=None):
    ok, reasons, val = _preconditions(smoke_out)
    if not ok:
        return False, reasons, val
    if val is not None and not val.get("pc1_feasible"):
        return False, ["D3_PC1_AXIS_T_FEASIBILITY_CONFLICT reason=" + str(val.get("pc1_reason"))], val
    if not READINESS.is_file():
        return False, ["v2 readiness missing"], val
    r = json.loads(READINESS.read_text())
    for rel, h in r.get("corrective_v2_code_hashes", {}).items():
        if _sha(rel) != h:
            reasons.append(f"v2 code drift: {rel}")
    return (not reasons), reasons, val


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["write-readiness", "check-gate", "code-hashes"])
    ap.add_argument("--smoke-output", type=Path)
    args = ap.parse_args()
    if args.mode == "code-hashes":
        print(json.dumps(code_hashes(), indent=2)); return 0
    so = args.smoke_output.resolve() if args.smoke_output else None
    if args.mode == "write-readiness":
        r = write_readiness(so)
        print(json.dumps({"readiness_written": str(READINESS.relative_to(ROOT)),
                          "corrective_v2_development_permitted": r["corrective_v2_development_permitted"]}, indent=2))
        return 0
    ok, reasons, val = check_gate(so)
    print(json.dumps({"gate_ok": ok, "corrective_v2_development_permitted": ok, "reasons": reasons}, indent=2))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
