#!/usr/bin/env bash
# OPAL-S / G3-D3 runner.
#   --status                         show freeze/readiness/ledger state (no side effects)
#   --smoke-only                     generate -> reduce -> validate (NON_EVIDENTIARY smoke) + write readiness
#   --validate-only <output_dir>     reduce + validate an existing run (config resolved from its manifest)
#   --development --gate-check-only   re-verify freeze + code + smoke readiness; exit 0; CREATE NO OUTPUT
#   --development                     final gate -> iter1 -> iter2 -> evaluation -> reduce -> validate
# Fail-closed: any frozen D2/D3 file drift -> D3_DESIGN_FREEZE_DRIFT_DETECTED (exit 3).
source "$(dirname "$0")/scripts/_common.sh"

SMOKE_CONFIG="${ROOT_DIR}/config/opal_s_g3_d3_smoke.json"
DEV_CONFIG="${ROOT_DIR}/config/opal_s_g3_d3_development.json"
SMOKE_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3_smoke"
DEV_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3_development"

freeze_or_die() {
  "$PY" -m opal.d3_gate freeze-check >/dev/null || {
    echo "D3_DESIGN_FREEZE_DRIFT_DETECTED"; "$PY" -m opal.d3_gate freeze-check; exit 3; }
}

resolve_config_from_manifest() {  # $1 = output dir -> echoes config path (fail-closed on smoke/dev mismatch)
  local dir="$1" man="$1/reports/generation_manifest.json"
  [[ -f "$man" ]] || { echo "REFUSED: no generation_manifest.json in $dir" >&2; exit 3; }
  "$PY" - "$man" "$SMOKE_CONFIG" "$DEV_CONFIG" <<'PY'
import json, sys, hashlib
from pathlib import Path
man, smoke_cfg, dev_cfg = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], sys.argv[3]
cfg = smoke_cfg if man.get("smoke") else dev_cfg   # NEVER validate a dev run with the smoke config
want = man.get("config_sha256")
got = hashlib.sha256(Path(cfg).read_bytes()).hexdigest()
if want and got != want:
    sys.stderr.write(f"REFUSED: config sha mismatch (manifest={want} {Path(cfg).name}={got})\n"); sys.exit(3)
print(cfg)
PY
}

MODE=""; GATE_CHECK_ONLY=0; VALIDATE_DIR=""; RESUME=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --status) MODE="status" ;;
    --smoke-only) MODE="smoke" ;;
    --validate-only) MODE="validate"; VALIDATE_DIR="${2:?--validate-only needs an output dir}"; shift ;;
    --development) MODE="development" ;;
    --gate-check-only) GATE_CHECK_ONLY=1 ;;
    --corrective-status) MODE="corrective_status" ;;
    --corrective-smoke-only) MODE="corrective_smoke" ;;
    --corrective-development-v1) MODE="corrective_development_v1_retired" ;;
    --corrective-validate-only) MODE="corrective_validate"; VALIDATE_DIR="${2:?--corrective-validate-only needs an output dir}"; shift ;;
    --corrective-v2-status) MODE="corrective_v2_status" ;;
    --corrective-v2-smoke-only) MODE="corrective_v2_smoke" ;;
    --corrective-development-v2) MODE="corrective_development_v2" ;;
    --corrective-v2-validate-only) MODE="corrective_v2_validate"; VALIDATE_DIR="${2:?--corrective-v2-validate-only needs an output dir}"; shift ;;
    --resume) RESUME=1 ;;
    *) echo "unknown arg: $1"; exit 2 ;;
  esac
  shift
done
[[ -z "$MODE" ]] && { echo "usage: $0 [--status|--smoke-only|--validate-only <dir>|--development [--gate-check-only]] | [--corrective-status|--corrective-smoke-only|--corrective-development-v1 [--gate-check-only|--resume]|--corrective-validate-only <dir>]"; exit 2; }

CORR_SMOKE_CONFIG="${ROOT_DIR}/config/opal_s_g3_d3_corrective_smoke.json"
CORR_DEV_CONFIG="${ROOT_DIR}/config/opal_s_g3_d3_corrective_v1.json"
CORR_SMOKE_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3_corrective_smoke"
CORR_DEV_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3_development_corrective_v1"
INVALID_RUN_DIR="${ROOT_DIR}/outputs/opal_s_g3_d3_development"
CORR_V2_SMOKE_CONFIG="${ROOT_DIR}/config/opal_s_g3_d3_corrective_v2_smoke.json"
CORR_V2_DEV_CONFIG="${ROOT_DIR}/config/opal_s_g3_d3_corrective_v2.json"
CORR_V2_SMOKE_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3_corrective_v2_smoke"
CORR_V2_DEV_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3_development_corrective_v2"

case "$MODE" in
  status)
    echo "== OPAL-S/G3-D3 status =="
    "$PY" -m opal.d3_gate freeze-check || true
    if [[ -f "${ROOT_DIR}/governance/FINAL_READINESS_OPAL_S_G3_D3.json" ]]; then
      "$PY" - <<PY
import json;from pathlib import Path
r=json.loads(Path("${ROOT_DIR}/governance/FINAL_READINESS_OPAL_S_G3_D3.json").read_text())
print("readiness: development_permitted=",r.get("development_permitted"),"| smoke_validation=",r.get("smoke_validation",{}).get("status"))
print("run_command:",r.get("run_command"))
PY
    else echo "readiness: (none)"; fi
    "$PY" - <<PY
import json;from pathlib import Path
l=json.loads(Path("${ROOT_DIR}/governance/OPAL_S_G3_D3_COMPLETION_LEDGER.json").read_text())
print("ledger items:")
for k,v in l["items"].items(): print(f"  {v['status']:16} {k}")
PY
    ;;

  smoke)
    freeze_or_die
    echo "== D3 smoke: generate -> reduce -> validate =="
    rm -rf "$SMOKE_OUT"
    "$PY" -m opal.generate_d3 --config "$SMOKE_CONFIG" --output "$SMOKE_OUT" --smoke
    "$PY" -m opal.reduce_d3   --config "$SMOKE_CONFIG" --output "$SMOKE_OUT" --smoke
    "$PY" -m opal.validate_d3 --config "$SMOKE_CONFIG" --output "$SMOKE_OUT" --smoke
    "$PY" -m opal.d3_gate write-readiness --smoke-output "$SMOKE_OUT"
    echo "D3_SMOKE_VALIDATION_PASS"
    ;;

  validate)
    freeze_or_die
    CFG="$(resolve_config_from_manifest "$VALIDATE_DIR")"
    echo "== D3 validate-only ($VALIDATE_DIR) with $(basename "$CFG") =="
    "$PY" -m opal.reduce_d3   --config "$CFG" --output "$VALIDATE_DIR"
    "$PY" -m opal.validate_d3 --config "$CFG" --output "$VALIDATE_DIR"
    ;;

  development)
    # The original --development run is now INVALID and SUPERSEDED. It is preserved (never rerun)
    # under governance/D3_INVALID_IMPLEMENTATION_RUN_MANIFEST.json. Refuse to protect it and redirect.
    echo "REFUSED: ./run_opal_s_g3_d3.sh --development is retired."
    echo "The first --development run is D3_INVALID_IMPLEMENTATION_RUN_NOT_EVIDENTIARY and is preserved"
    echo "byte-for-byte at outputs/opal_s_g3_d3_development (append-only manifest:"
    echo "governance/D3_INVALID_IMPLEMENTATION_RUN_MANIFEST.json). Rerunning it would overwrite the"
    echo "preserved invalid run. Use the corrective mode instead:"
    echo "    ./run_opal_s_g3_d3.sh --corrective-development-v1 --gate-check-only"
    echo "    ./run_opal_s_g3_d3.sh --corrective-development-v1"
    exit 3
    ;;

  corrective_status)
    echo "== OPAL-S/G3-D3 CORRECTIVE status =="
    "$PY" -m opal.d3_gate freeze-check || true
    "$PY" -m opal.d3_invalid_run verify || true
    "$PY" - <<PY
import json;from pathlib import Path
from opal import d3_sample_size as SS
dev=json.loads(Path("${CORR_DEV_CONFIG}").read_text())
pf=SS.preflight_config(dev)
print("dev sizing preflight: meets_all=",pf["all_meet"],"within_cap=",pf["within_episode_cap"],"provisioned=",pf["provisioned_cells_per_endpoint"])
rp=Path("${ROOT_DIR}/governance/FINAL_READINESS_OPAL_S_G3_D3_CORRECTIVE_V1.json")
if rp.is_file():
    r=json.loads(rp.read_text()); print("corrective readiness: permitted=",r.get("corrective_development_permitted"),"| smoke=",r.get("corrective_smoke_validation",{}).get("status"),"| run:",r.get("run_command"))
else: print("corrective readiness: (none)")
PY
    ;;

  corrective_smoke)
    freeze_or_die
    echo "== D3 CORRECTIVE smoke: generate -> reduce -> validate =="
    rm -rf "$CORR_SMOKE_OUT"
    "$PY" -m opal.generate_d3_corrective --config "$CORR_SMOKE_CONFIG" --output "$CORR_SMOKE_OUT" --smoke
    "$PY" -m opal.reduce_d3_corrective   --config "$CORR_SMOKE_CONFIG" --output "$CORR_SMOKE_OUT" --smoke
    "$PY" -m opal.validate_d3_corrective --config "$CORR_SMOKE_CONFIG" --output "$CORR_SMOKE_OUT" --smoke
    "$PY" -m opal.d3_corrective_gate write-readiness --smoke-output "$CORR_SMOKE_OUT"
    echo "D3_CORRECTIVE_SMOKE_VALIDATION_PASS"
    ;;

  corrective_validate)
    freeze_or_die
    CFG="$CORR_DEV_CONFIG"
    if "$PY" - "$VALIDATE_DIR" <<'PY' >/dev/null 2>&1
import json,sys
from pathlib import Path
m=json.loads((Path(sys.argv[1])/"reports"/"generation_manifest.json").read_text())
sys.exit(0 if m.get("smoke") else 1)
PY
    then CFG="$CORR_SMOKE_CONFIG"; fi
    echo "== D3 corrective validate-only ($VALIDATE_DIR) with $(basename "$CFG") =="
    "$PY" -m opal.reduce_d3_corrective   --config "$CFG" --output "$VALIDATE_DIR"
    "$PY" -m opal.validate_d3_corrective --config "$CFG" --output "$VALIDATE_DIR"
    ;;

  corrective_development_v1_retired)
    echo "REFUSED: --corrective-development-v1 is retired."
    echo "The corrective-v1 --development run fail-closed at diagnostic calibration and is preserved at"
    echo "outputs/opal_s_g3_d3_development_corrective_v1 (append-only manifest:"
    echo "governance/D3_CORRECTIVE_V1_CALIBRATION_FAILURE_MANIFEST.json). It must not be rerun or resumed."
    echo "Use the corrective-v2 pipeline (fixed observable features + real cross-fitting + PC1 gate):"
    echo "    ./run_opal_s_g3_d3.sh --corrective-v2-smoke-only"
    echo "    ./run_opal_s_g3_d3.sh --corrective-development-v2 --gate-check-only"
    exit 3
    ;;

  corrective_v2_status)
    echo "== OPAL-S/G3-D3 CORRECTIVE v2 status =="
    "$PY" -m opal.d3_gate freeze-check || true
    "$PY" -m opal.d3_invalid_run verify || true
    "$PY" -m opal.d3_v1_failure verify || true
    "$PY" - <<PY
import json;from pathlib import Path
from opal import d3_sample_size as SS
dev=json.loads(Path("${CORR_V2_DEV_CONFIG}").read_text()); pf=SS.preflight_config(dev)
print("v2 dev sizing preflight: meets_all=",pf["all_meet"],"within_cap=",pf["within_episode_cap"])
for name,path in [("readiness","${ROOT_DIR}/governance/FINAL_READINESS_OPAL_S_G3_D3_CORRECTIVE_V2.json"),
                  ("pc1_conflict","${ROOT_DIR}/governance/D3_CORRECTIVE_V2_PC1_CONFLICT.json")]:
    p=Path(path)
    if p.is_file():
        d=json.loads(p.read_text()); print(f"{name}: present |", {k:d.get(k) for k in ("corrective_v2_development_permitted","status","reason")})
    else: print(f"{name}: (none)")
PY
    ;;

  corrective_v2_smoke)
    freeze_or_die
    echo "== D3 CORRECTIVE v2 smoke: generate -> reduce -> validate -> gate =="
    [[ -d "$CORR_V2_SMOKE_OUT" ]] && rm -rf "$CORR_V2_SMOKE_OUT"   # smoke scratch dir only (never a development dir)
    "$PY" -m opal.generate_d3_corrective_v2 --config "$CORR_V2_SMOKE_CONFIG" --output "$CORR_V2_SMOKE_OUT" --smoke || echo "(v2 smoke fail-closed at PC1 feasibility — expected when the OC is infeasible)"
    "$PY" -m opal.reduce_d3_corrective_v2   --config "$CORR_V2_SMOKE_CONFIG" --output "$CORR_V2_SMOKE_OUT" --smoke
    "$PY" -m opal.validate_d3_corrective_v2 --config "$CORR_V2_SMOKE_CONFIG" --output "$CORR_V2_SMOKE_OUT" --smoke
    if "$PY" -m opal.d3_corrective_v2_gate write-readiness --smoke-output "$CORR_V2_SMOKE_OUT"; then
      echo "D3_CORRECTIVE_V2_SMOKE_PASS"
    else
      echo "D3_PC1_AXIS_T_FEASIBILITY_CONFLICT (readiness withheld; see governance/D3_CORRECTIVE_V2_PC1_CONFLICT.json)"
    fi
    ;;

  corrective_v2_validate)
    freeze_or_die
    CFG="$CORR_V2_DEV_CONFIG"
    if "$PY" - "$VALIDATE_DIR" <<'PY' >/dev/null 2>&1
import json,sys
from pathlib import Path
m=json.loads((Path(sys.argv[1])/"reports"/"generation_manifest.json").read_text())
sys.exit(0 if m.get("smoke") else 1)
PY
    then CFG="$CORR_V2_SMOKE_CONFIG"; fi
    echo "== D3 corrective v2 validate-only ($VALIDATE_DIR) with $(basename "$CFG") =="
    "$PY" -m opal.reduce_d3_corrective_v2   --config "$CFG" --output "$VALIDATE_DIR"
    "$PY" -m opal.validate_d3_corrective_v2 --config "$CFG" --output "$VALIDATE_DIR"
    ;;

  corrective_development_v2)
    freeze_or_die
    if [[ "$GATE_CHECK_ONLY" == "1" ]]; then
      echo "== D3 corrective development-v2 gate-check-only (NO output will be created) =="
      if "$PY" -m opal.d3_corrective_v2_gate check-gate --smoke-output "$CORR_V2_SMOKE_OUT"; then
        [[ -d "$CORR_V2_DEV_OUT" ]] && echo "note: existing $CORR_V2_DEV_OUT left untouched"
        echo "D3_CORRECTIVE_V2_DEVELOPMENT_GATE_CHECK_PASS corrective_v2_development_permitted=true (gate-check-only; no output created)"
        exit 0
      else
        echo "CORRECTIVE_V2_GATE_CHECK_REFUSED (see reasons above; likely D3_PC1_AXIS_T_FEASIBILITY_CONFLICT)"; exit 3
      fi
    fi
    echo "== D3 CORRECTIVE development-v2 (evidentiary, ~20M episodes) =="
    "$PY" -m opal.d3_corrective_v2_gate check-gate --smoke-output "$CORR_V2_SMOKE_OUT" || { echo "CORRECTIVE_V2_GATE_CHECK_REFUSED"; exit 3; }
    for guard in "$INVALID_RUN_DIR" "$CORR_DEV_OUT"; do
      if [[ "$(cd "$CORR_V2_DEV_OUT" 2>/dev/null && pwd)" == "$(cd "$guard" 2>/dev/null && pwd)" && -n "$(cd "$guard" 2>/dev/null && pwd)" ]]; then
        echo "REFUSED: v2 output dir resolves to a preserved run ($guard)"; exit 3; fi
    done
    if [[ "$RESUME" != "1" && -d "$CORR_V2_DEV_OUT" ]]; then
      echo "REFUSED: $CORR_V2_DEV_OUT exists; pass --resume to continue, or move it deliberately (runner never rm -rf a development dir)"; exit 3; fi
    RESUME_FLAG=""; [[ "$RESUME" == "1" ]] && RESUME_FLAG="--resume"
    "$PY" -m opal.generate_d3_corrective_v2 --config "$CORR_V2_DEV_CONFIG" --output "$CORR_V2_DEV_OUT" --development $RESUME_FLAG
    "$PY" -m opal.reduce_d3_corrective_v2   --config "$CORR_V2_DEV_CONFIG" --output "$CORR_V2_DEV_OUT"
    "$PY" -m opal.validate_d3_corrective_v2 --config "$CORR_V2_DEV_CONFIG" --output "$CORR_V2_DEV_OUT"
    echo "D3_CORRECTIVE_DEVELOPMENT_V2_COMPLETE"
    ;;
esac
