#!/usr/bin/env bash
# OPAL-S / G3-D3B runner (implementation of the FROZEN D3B design).
#   --status                        read-only freeze/preflight/readiness state
#   --smoke-only                    NON-EVIDENTIARY generate -> reduce -> validate -> readiness
#   --validate-only <output_dir>    reduce + validate an existing run (config resolved from its manifest)
#   --development --gate-check-only  re-verify gate; CREATE NO output
#   --development                    preflight -> iter1 -> freeze -> iter2 -> freeze -> evaluation -> reduce -> validate
#   --development --resume           strict run-state resume
# Never uses rm -rf on a development output; never invokes the D3 runner.
source "$(dirname "$0")/scripts/_common.sh"

SMOKE_CFG="${ROOT_DIR}/config/opal_s_g3_d3b_smoke.json"
DEV_CFG="${ROOT_DIR}/config/opal_s_g3_d3b_development.json"
SMOKE_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3b_smoke_freeze_v2"   # freeze-v2 smoke (old smoke preserved)
DEV_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3b_development"
H3H4_SMOKE_CFG="${ROOT_DIR}/config/opal_s_g3_d3b_h3h4_smoke.json"
H3H4_DEV_CFG="${ROOT_DIR}/config/opal_s_g3_d3b_h3h4_development.json"
H3H4_SMOKE_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3b_h3h4_smoke"
H3H4_DEV_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3b_development_corrective_h3h4_v1"
PV2_CAL_CFG="${ROOT_DIR}/config/opal_s_g3_d3b_pilot_calibration_v2.json"
PV2_SMOKE_CFG="${ROOT_DIR}/config/opal_s_g3_d3b_pilot_v2_smoke.json"
PV2_DEV_CFG="${ROOT_DIR}/config/opal_s_g3_d3b_deployment_isomorphic_corrective_v2.json"
PV2_CAL_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3b_pilot_calibration_v2"
PV2_SMOKE_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3b_pilot_v2_smoke"
PV2_DEV_OUT="${ROOT_DIR}/outputs/opal_s_g3_d3b_deployment_isomorphic_corrective_v2"

freeze_or_die() {
  "$PY" - <<'PY' || { echo "D3B_IMPLEMENTATION_BLOCKED_DESIGN_FREEZE_DRIFT"; exit 3; }
import hashlib, json, sys
from pathlib import Path
root=Path(".")
m=json.loads((root/"governance/D3B_DESIGN_FREEZE_MANIFEST_V4.json").read_text())
cur=hashlib.sha256((root/"governance/D3B_DESIGN_FREEZE_MANIFEST_V4.json").read_bytes()).hexdigest()
if cur!="d9eaa8d173f41ec9e56795d6471df1ab29d7f5625f6d14c00bf16c70ea0fca52": sys.exit(1)
for rel,h in {**m["design_file_hashes"],**m["d3_provenance_hashes"]}.items():
    if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=h: sys.exit(1)
PY
}

MODE=""; GATE_CHECK_ONLY=0; RESUME=0; VDIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --status) MODE="status" ;;
    --smoke-only) MODE="smoke" ;;
    --validate-only) MODE="validate"; VDIR="${2:?--validate-only needs an output dir}"; shift ;;
    --development) MODE="development_retired" ;;
    --h3h4-status) MODE="h3h4_status" ;;
    --h3h4-smoke-only) MODE="h3h4_smoke" ;;
    --h3h4-development) MODE="h3h4_development_retired" ;;
    --h3h4-validate-only) MODE="h3h4_validate"; VDIR="${2:?--h3h4-validate-only needs an output dir}"; shift ;;
    --pilot-v2-status) MODE="pilot_v2_status" ;;
    --pilot-v2-calibrate) MODE="pilot_v2_calibrate" ;;
    --pilot-v2-smoke-only) MODE="pilot_v2_smoke" ;;
    --pilot-v2-development) MODE="pilot_v2_development" ;;
    --pilot-v2-validate-only) MODE="pilot_v2_validate"; VDIR="${2:?--pilot-v2-validate-only needs an output dir}"; shift ;;
    --gate-check-only) GATE_CHECK_ONLY=1 ;;
    --resume) RESUME=1 ;;
    *) echo "unknown arg: $1"; exit 2 ;;
  esac; shift
done
[[ -z "$MODE" ]] && { echo "usage: $0 [--status|--smoke-only|--validate-only <dir>|--development [--gate-check-only|--resume]]"; exit 2; }

case "$MODE" in
  status)
    echo "== OPAL-S/G3-D3B status =="
    freeze_or_die && echo "design freeze: ACTIVE v4 intact; v1/v2/v3 preserved+superseded"
    "$PY" - <<PY
import json;from pathlib import Path
from opal import d3b_sample_size as SS
dev=json.loads(Path("${DEV_CFG}").read_text()); pf=SS.preflight(dev,smoke=False)
print("dev preflight: ok=",pf["ok"],"endpoints=",pf["endpoint_meets"],"episodes=",pf["total_eval_episodes"],"storage_GiB=",round(pf["approx_storage_gib"],2))
rp=Path("${ROOT_DIR}/governance/FINAL_READINESS_OPAL_S_G3_D3B.json")
print("readiness:", (json.loads(rp.read_text()).get("development_permitted") if rp.is_file() else "(none)"))
PY
    ;;

  smoke)
    freeze_or_die
    echo "== D3B smoke: generate -> reduce -> validate -> readiness =="
    [[ -d "$SMOKE_OUT" ]] && rm -rf "$SMOKE_OUT"   # smoke scratch dir only (never a development dir)
    "$PY" -m opal.generate_d3b --config "$SMOKE_CFG" --output "$SMOKE_OUT" --smoke
    "$PY" -m opal.reduce_d3b   --config "$SMOKE_CFG" --output "$SMOKE_OUT" --smoke
    "$PY" -m opal.validate_d3b --config "$SMOKE_CFG" --output "$SMOKE_OUT" --smoke
    "$PY" -m opal.d3b_gate write-readiness --smoke-output "$SMOKE_OUT"
    echo "D3B_SMOKE_VALIDATION_PASS"
    ;;

  validate)
    freeze_or_die
    CFG="$DEV_CFG"
    if "$PY" - "$VDIR" <<'PY' >/dev/null 2>&1
import json,sys
from pathlib import Path
m=json.loads((Path(sys.argv[1])/"reports"/"generation_manifest.json").read_text())
sys.exit(0 if m.get("smoke") else 1)
PY
    then CFG="$SMOKE_CFG"; fi
    echo "== D3B validate-only ($VDIR) with $(basename "$CFG") =="
    "$PY" -m opal.reduce_d3b   --config "$CFG" --output "$VDIR"
    "$PY" -m opal.validate_d3b --config "$CFG" --output "$VDIR"
    ;;

  development_retired)
    echo "REFUSED: ./run_opal_s_g3_d3b.sh --development is retired."
    echo "The completed run at outputs/opal_s_g3_d3b_development is preserved as"
    echo "D3B_INVALID_IMPLEMENTATION_H3_CALIBRATION_OMITTED (H3 never entered diagnostic threshold"
    echo "eligibility; achieved K0-routed n=5898 < required 10208). It must not be overwritten or rerun."
    echo "Use the H3/H4 corrective mode instead:"
    echo "    ./run_opal_s_g3_d3b.sh --h3h4-development --gate-check-only"
    echo "    ./run_opal_s_g3_d3b.sh --h3h4-development"
    exit 3
    ;;

  h3h4_status)
    echo "== OPAL-S/G3-D3B H3/H4 corrective status =="
    freeze_or_die && echo "design freeze: ACTIVE v4 intact"
    "$PY" -m opal.d3b_h3h4_preserve verify || true
    "$PY" -c "
import json
from pathlib import Path
from opal import d3b_sample_size as SS, d3b_h4_topup as T
cfg=json.loads(Path('${H3H4_DEV_CFG}').read_text()); pf=SS.preflight(cfg,smoke=False); reg=T.build_registry(cfg)
print('corrected preflight: ok=',pf['ok'],'episodes=',pf['total_eval_episodes'],'storage_GiB=',round(pf['approx_storage_gib'],2))
print('top-up:',reg['topup_counts'],'guaranteed K0-routed=',reg['minimum_guaranteed_K0_routed'],'>=10208:',reg['meets_required_n'])
rp=Path('${ROOT_DIR}/governance/FINAL_READINESS_OPAL_S_G3_D3B_H3_H4_V1.json')
print('h3h4 readiness:', (json.loads(rp.read_text()).get('h3h4_development_permitted') if rp.is_file() else '(none)'))
"
    ;;

  h3h4_smoke)
    freeze_or_die
    echo "== D3B H3/H4 smoke: generate -> reduce -> validate -> readiness =="
    [[ -d "$H3H4_SMOKE_OUT" ]] && rm -rf "$H3H4_SMOKE_OUT"
    "$PY" -m opal.generate_d3b --config "$H3H4_SMOKE_CFG" --output "$H3H4_SMOKE_OUT" --smoke
    "$PY" -m opal.reduce_d3b   --config "$H3H4_SMOKE_CFG" --output "$H3H4_SMOKE_OUT" --smoke
    "$PY" -m opal.validate_d3b --config "$H3H4_SMOKE_CFG" --output "$H3H4_SMOKE_OUT" --smoke
    "$PY" -m opal.d3b_h3h4_gate write-readiness --smoke-output "$H3H4_SMOKE_OUT"
    echo "D3B_H3_H4_SMOKE_PASS"
    ;;

  h3h4_validate)
    freeze_or_die
    CFG="$H3H4_DEV_CFG"
    if "$PY" -c "
import json,sys
from pathlib import Path
m=json.loads((Path('$VDIR')/'reports'/'generation_manifest.json').read_text())
sys.exit(0 if m.get('smoke') else 1)
" >/dev/null 2>&1; then CFG="$H3H4_SMOKE_CFG"; fi
    echo "== D3B H3/H4 validate-only ($VDIR) with $(basename "$CFG") =="
    "$PY" -m opal.reduce_d3b   --config "$CFG" --output "$VDIR"
    "$PY" -m opal.validate_d3b --config "$CFG" --output "$VDIR"
    ;;

  h3h4_development_retired)
    echo "REFUSED: ./run_opal_s_g3_d3b.sh --h3h4-development is retired."
    echo "The completed run at outputs/opal_s_g3_d3b_development_corrective_h3h4_v1 is preserved as"
    echo "D3B_INVALID_IMPLEMENTATION_PILOT_CALIBRATION_MISMATCH (its diagnostic threshold was"
    echo "calibrated on all 16 banks but deployed on a fixed 4-bank prefix that is deterministically"
    echo "coupled to the latent k* ordering). It must not be overwritten, resumed or reinterpreted."
    echo "Use the deployment-isomorphic V2 modes instead:"
    echo "    ./run_opal_s_g3_d3b.sh --pilot-v2-calibrate"
    echo "    ./run_opal_s_g3_d3b.sh --pilot-v2-development --gate-check-only"
    exit 3
    ;;

  h3h4_development_unreachable)
    freeze_or_die
    if [[ "$GATE_CHECK_ONLY" == "1" ]]; then
      echo "== D3B H3/H4 corrective development gate-check-only (NO output will be created) =="
      "$PY" -m opal.d3b_h3h4_gate check-gate --smoke-output "$H3H4_SMOKE_OUT" || { echo "D3B_H3H4_GATE_CHECK_FAILED"; exit 3; }
      [[ -d "$H3H4_DEV_OUT" ]] && echo "note: existing $H3H4_DEV_OUT left untouched"
      echo "D3B_H3H4_DEVELOPMENT_GATE_CHECK_PASS h3h4_development_permitted=true (gate-check-only; no output created)"
      exit 0
    fi
    echo "== D3B H3/H4 CORRECTIVE development (evidentiary, ~17.12M episodes) =="
    "$PY" -m opal.d3b_h3h4_gate check-gate --smoke-output "$H3H4_SMOKE_OUT" || { echo "D3B_H3H4_GATE_CHECK_FAILED"; exit 3; }
    if [[ "$(cd "$H3H4_DEV_OUT" 2>/dev/null && pwd)" == "$(cd "$DEV_OUT" 2>/dev/null && pwd)" && -n "$(cd "$DEV_OUT" 2>/dev/null && pwd)" ]]; then
      echo "REFUSED: corrective output resolves to the preserved original run"; exit 3; fi
    if [[ "$RESUME" != "1" && -d "$H3H4_DEV_OUT" ]]; then
      echo "REFUSED: $H3H4_DEV_OUT exists; pass --resume (runner never rm -rf a development dir)"; exit 3; fi
    RF=""; [[ "$RESUME" == "1" ]] && RF="--resume"
    "$PY" -m opal.generate_d3b --config "$H3H4_DEV_CFG" --output "$H3H4_DEV_OUT" --development $RF
    "$PY" -m opal.reduce_d3b   --config "$H3H4_DEV_CFG" --output "$H3H4_DEV_OUT"
    "$PY" -m opal.validate_d3b --config "$H3H4_DEV_CFG" --output "$H3H4_DEV_OUT"
    echo "D3B_H3H4_CORRECTIVE_DEVELOPMENT_COMPLETE"
    ;;

  pilot_v2_status)
    echo "== OPAL-S/G3-D3B pilot-v2 (deployment-isomorphic) status =="
    freeze_or_die && echo "design freeze: ACTIVE v4 intact"
    "$PY" -m opal.d3b_pilot_mismatch_preserve verify || true
    "$PY" -c "
import json
from pathlib import Path
from opal import d3b_pilot_v2 as PV2
p=Path('${PV2_CAL_OUT}')/'reports'/'calibration_status.json'
print('calibration:', json.loads(p.read_text()) if p.is_file() else '(not run)')
print('lock sizes:', {e:r['n'] for e,r in PV2.lock_sample_sizes().items()})
print('gamma=',PV2.GAMMA_OC_TOTAL,'alpha/endpoint=',round(PV2.ALPHA_PER_ENDPOINT,9),'beta=',PV2.BETA_H4_ROUTING,'overall>=',PV2.OVERALL_ASSURANCE_LOWER_BOUND)
rp=Path('${ROOT_DIR}/governance/FINAL_READINESS_OPAL_S_G3_D3B_PILOT_V2.json')
print('pilot_v2 readiness:', (json.loads(rp.read_text()).get('pilot_v2_development_permitted') if rp.is_file() else '(none)'))
print('official V2 evaluation output exists:', Path('${PV2_DEV_OUT}').exists())
"
    ;;

  pilot_v2_calibrate)
    freeze_or_die
    echo "== D3B pilot-v2 Phase A: CALIBRATION ONLY (no evaluation cell outcome is generated) =="
    if [[ "$RESUME" != "1" && -d "$PV2_CAL_OUT" ]]; then
      echo "note: $PV2_CAL_OUT exists; calibration is deterministic and will be rewritten in place"
    fi
    "$PY" -m opal.d3b_calibrate_v2 --config "$PV2_CAL_CFG" --output "$PV2_CAL_OUT" || {
      echo "D3B_DEPLOYMENT_MATCHED_DIAGNOSTIC_NOT_FEASIBLE"; exit 4; }
    "$PY" -m opal.validate_pilot_v2 --config "$PV2_CAL_CFG" --output "$PV2_CAL_OUT"
    echo "D3B_PILOT_V2_CALIBRATION_COMPLETE"
    ;;

  pilot_v2_smoke)
    freeze_or_die
    echo "== D3B pilot-v2 smoke (NON-EVIDENTIARY) =="
    [[ -d "$PV2_SMOKE_OUT" ]] && rm -rf "$PV2_SMOKE_OUT"
    "$PY" -m opal.d3b_calibrate_v2 --config "$PV2_SMOKE_CFG" --output "$PV2_SMOKE_OUT" || true
    "$PY" -m opal.validate_pilot_v2 --config "$PV2_SMOKE_CFG" --output "$PV2_SMOKE_OUT" --smoke
    echo "D3B_PILOT_V2_SMOKE_PASS"
    ;;

  pilot_v2_validate)
    freeze_or_die
    CFG="$PV2_CAL_CFG"
    [[ "$VDIR" == *smoke* ]] && CFG="$PV2_SMOKE_CFG"
    echo "== D3B pilot-v2 validate-only ($VDIR) =="
    "$PY" -m opal.validate_pilot_v2 --config "$CFG" --output "$VDIR"
    ;;

  pilot_v2_development)
    freeze_or_die
    ST="${PV2_CAL_OUT}/reports/calibration_status.json"
    if [[ ! -f "$ST" ]]; then
      echo "REFUSED: no calibration. Run: $0 --pilot-v2-calibrate"; exit 3; fi
    if ! "$PY" -c "
import json,sys
s=json.load(open('$ST'))
sys.exit(0 if s.get('status')=='CALIBRATION_FROZEN' and s.get('evaluation_permitted') else 1)
"; then
      echo "REFUSED: calibration did not freeze a (q, tau_high) pair."
      "$PY" -c "import json;s=json.load(open('$ST'));print('  calibration status:',s.get('status'));print('  lock status:',s.get('lock_status'));print('  evaluation_permitted:',s.get('evaluation_permitted'))"
      echo "D3B_DEPLOYMENT_MATCHED_DIAGNOSTIC_NOT_FEASIBLE"
      echo "Reselecting q, tau_high, the grid, the targets or the costs is PROHIBITED."
      exit 4
    fi
    if [[ "$GATE_CHECK_ONLY" == "1" ]]; then
      echo "== D3B pilot-v2 development gate-check-only (NO output will be created) =="
      "$PY" -m opal.d3b_pilot_v2_gate check-gate || { echo "D3B_PILOT_V2_GATE_CHECK_FAILED"; exit 3; }
      echo "D3B_PILOT_V2_DEVELOPMENT_GATE_CHECK_PASS pilot_v2_development_permitted=true (no output created)"
      exit 0
    fi
    "$PY" -m opal.d3b_pilot_v2_gate check-gate || { echo "D3B_PILOT_V2_GATE_CHECK_FAILED"; exit 3; }
    if [[ "$RESUME" != "1" && -d "$PV2_DEV_OUT" ]]; then
      echo "REFUSED: $PV2_DEV_OUT exists; pass --resume (the runner never rm -rf a development dir)"; exit 3; fi
    echo "== D3B pilot-v2 DEPLOYMENT-ISOMORPHIC CORRECTIVE development (evidentiary) =="
    RF=""; [[ "$RESUME" == "1" ]] && RF="--resume"
    "$PY" -m opal.generate_d3b --config "$PV2_DEV_CFG" --output "$PV2_DEV_OUT" --development $RF
    "$PY" -m opal.reduce_d3b   --config "$PV2_DEV_CFG" --output "$PV2_DEV_OUT"
    "$PY" -m opal.validate_d3b --config "$PV2_DEV_CFG" --output "$PV2_DEV_OUT"
    echo "D3B_PILOT_V2_CORRECTIVE_DEVELOPMENT_COMPLETE"
    ;;

esac
