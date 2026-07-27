#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Development preflight: production integration must be connected; D1 immutable; config candidate.
CONFIG="${1:-${ROOT_DIR}/config/opal_g3_d2.json}"
OUT="${2:-${ROOT_DIR}/outputs/opal_g3_d2_development}"
"$PY" -m opal.d2_integration_check --config "$CONFIG" || { echo "REFUSED — production disconnected"; exit 4; }
"$PY" - "$CONFIG" "$OUT" "$ROOT_DIR" <<'PY'
import sys, json, hashlib
from pathlib import Path
cfg=json.loads(Path(sys.argv[1]).read_text()); out=Path(sys.argv[2]); root=Path(sys.argv[3]); b=[]
if cfg.get("protocol_status")!="DRAFT_D2_FREEZE_CANDIDATE": b.append(f"status={cfg.get('protocol_status')} (need DRAFT_D2_FREEZE_CANDIDATE)")
if out.exists(): b.append(f"development output already exists at {out}")
d1=root/"governance"/"d1_immutability"/"d1_manifest.sha256"
if d1.is_file():
    for line in d1.read_text().splitlines():
        if not line.strip(): continue
        h,p=line.split(None,1); pth=Path(p)
        if pth.is_file() and hashlib.sha256(pth.read_bytes()).hexdigest()!=h: b.append(f"D1 changed: {pth.name}")
todo=["confirm sizes (16/cell,96 ep,seeds 0-3/4-7)","confirm d2_inference margins -> margin_status=AUTHOR_CONFIRMED",
      "decide probe cost + mode economics findings","freeze via freeze_opal_g3_d2_development.sh"]
print(json.dumps({"status":"PASS" if not b else "FAIL","blockers":b,"author_decisions_remaining":todo},indent=2))
sys.exit(0 if not b else 4)
PY
