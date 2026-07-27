"""Run gate for the D3B deployment-isomorphic corrective V2 evaluation (Phase C).

Fail-closed. The official evaluation may start only if EVERY condition below is independently
re-derived as true. A missing artifact, a NOT_FEASIBLE calibration, a failed lock, a drifted freeze
or an already-present output directory all refuse.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from . import d3b_pilot_v2 as PV2
from . import d3b_pilot_mismatch_preserve as PRES

ROOT = Path(__file__).resolve().parents[2]
CAL_OUT = ROOT / "outputs" / "opal_s_g3_d3b_pilot_calibration_v2"
DEV_OUT = ROOT / "outputs" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2"
FREEZE_V4 = ROOT / "governance" / "D3B_DESIGN_FREEZE_MANIFEST_V4.json"
READINESS = ROOT / "governance" / "FINAL_READINESS_OPAL_S_G3_D3B_PILOT_V2.json"
EVAL_CFG = ROOT / "config" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2.json"

CODE = ["src/opal/d3b_pilot_v2.py", "src/opal/d3b_calibrate_v2.py",
        "src/opal/validate_pilot_v2.py", "src/opal/d3b_pilot_v2_gate.py",
        "src/opal/d3b_pilot_mismatch_preserve.py", "src/opal/generate_d3b.py",
        "src/opal/reduce_d3b.py", "src/opal/validate_d3b.py", "src/opal/d3b_diagnostic.py",
        "src/opal/d3b_inference.py"]


def _sha(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def freeze_ok(manifest=FREEZE_V4):
    if not Path(manifest).is_file():
        return False
    m = json.loads(Path(manifest).read_text())
    for grp in ("design_file_hashes", "d3_provenance_hashes"):
        for rel, h in m.get(grp, {}).items():
            if _sha(ROOT / rel) != h:
                return False
    return True


def check_gate():
    reasons = []

    st_p = CAL_OUT / "reports" / "calibration_status.json"
    if not st_p.is_file():
        reasons.append("no calibration: run ./run_opal_s_g3_d3b.sh --pilot-v2-calibrate")
        st = {}
    else:
        st = json.loads(st_p.read_text())
        if st.get("status") != "CALIBRATION_FROZEN":
            reasons.append(f"calibration status is {st.get('status')}, not CALIBRATION_FROZEN")
        if not st.get("evaluation_permitted"):
            reasons.append("calibration did not permit evaluation")

    lock_p = CAL_OUT / "reports" / "pilot_lock_validation_frozen.json"
    lock = json.loads(lock_p.read_text()) if lock_p.is_file() else {}
    if lock.get("lock_status") != "PASS":
        reasons.append(f"lock status is {lock.get('lock_status')}, not PASS")
    else:
        for e, b in lock.get("bounds", {}).items():
            recomputed = PV2.cp_lower(b["count"], b["n"], PV2.ALPHA_PER_ENDPOINT)
            if abs(recomputed - b["cp_lower_bound"]) > 1e-12:
                reasons.append(f"{e} CP lower bound not reproducible")
            if recomputed < PV2.OC_TARGETS[e]:
                reasons.append(f"{e} CP lower bound {recomputed:.6f} < target {PV2.OC_TARGETS[e]}")
            if b["n"] < PV2.lock_sample_sizes()[e]["n"]:
                reasons.append(f"{e} lock n {b['n']} below required {PV2.lock_sample_sizes()[e]['n']}")

    h4_p = CAL_OUT / "reports" / "h4_assurance_frozen.json"
    h4 = json.loads(h4_p.read_text()) if h4_p.is_file() else {}
    if h4.get("computed_eligible_N") is None:
        reasons.append("H4 assurance N not computed")
    else:
        b = lock.get("bounds", {})
        p_lb = min(b["H2"]["cp_lower_bound"], b["H3"]["cp_lower_bound"])
        if abs(h4["p_lb"] - p_lb) > 1e-15:
            reasons.append("p_lb is not min(CP_L(H2), CP_L(H3))")
        tail = PV2.exact_tail_ge(PV2.REQUIRED_K0_ROUTED_N, h4["computed_eligible_N"], h4["p_lb"])
        if tail < 1 - PV2.BETA_H4_ROUTING:
            reasons.append(f"assurance tail {tail:.6f} < {1 - PV2.BETA_H4_ROUTING}")
        if h4.get("required_actual_K0_routed_n") != 10208:
            reasons.append("required actual K0-routed n changed")
        if PV2.OVERALL_ASSURANCE_LOWER_BOUND < 0.95 - 1e-12:
            reasons.append("overall assurance below 0.95")

    if not EVAL_CFG.is_file():
        reasons.append("no frozen V2 evaluation config")
    else:
        ev = json.loads(EVAL_CFG.read_text())
        c = ev.get("compute_prediction", {})
        if not c.get("within_episode_cap") or not c.get("within_storage_cap"):
            reasons.append("compute/storage cap exceeded")

    val_p = CAL_OUT / "reports" / "pilot_v2_validation.json"
    if not val_p.is_file() or json.loads(val_p.read_text()).get("status") != "PASS":
        reasons.append("calibration validator did not PASS")

    if not freeze_ok():
        reasons.append("design freeze v4 drift")
    ok, msg = PRES.verify()
    if not ok:
        reasons.append(f"preserved invalid run drift: {msg}")
    if DEV_OUT.exists():
        reasons.append(f"{DEV_OUT.relative_to(ROOT)} already exists")

    return {"gate_ok": not reasons, "pilot_v2_development_permitted": not reasons,
            "reasons": reasons,
            "calibration_status": st.get("status"), "lock_status": lock.get("lock_status"),
            "code_hashes": {c: _sha(ROOT / c) for c in CODE},
            "freeze_v4_sha256": _sha(FREEZE_V4)}


def write_readiness():
    g = check_gate()
    r = {"schema": "FINAL_READINESS_OPAL_S_G3_D3B_PILOT_V2",
         "authorization": "D3B_DEPLOYMENT_ISOMORPHISM_AND_H4_ASSURANCE_CORRIGENDUM_V2",
         "author_approval_status": "AUTHOR_APPROVED_NOT_SIGNED", "author_signature": None,
         "run_role": "DEVELOPMENT_CORRECTIVE_NOT_CONFIRMATORY",
         "pilot_v2_development_permitted": g["pilot_v2_development_permitted"],
         "reasons_blocking": g["reasons"],
         "calibration_status": g["calibration_status"], "lock_status": g["lock_status"],
         "calibration_freeze_sha256": _sha(CAL_OUT / "reports" / "pilot_calibration_frozen.json"),
         "freeze_v4_sha256": g["freeze_v4_sha256"], "code_hashes": g["code_hashes"],
         "software": PV2.software_versions()}
    READINESS.write_text(json.dumps(r, indent=2))
    return r


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check-gate"
    if cmd == "write-readiness":
        r = write_readiness()
        print(json.dumps({k: r[k] for k in ("pilot_v2_development_permitted", "reasons_blocking",
                                            "calibration_status", "lock_status")}, indent=2))
        raise SystemExit(0)
    g = check_gate()
    print(json.dumps({k: g[k] for k in ("gate_ok", "pilot_v2_development_permitted", "reasons",
                                        "calibration_status", "lock_status")}, indent=2))
    raise SystemExit(0 if g["gate_ok"] else 3)


if __name__ == "__main__":
    main()
