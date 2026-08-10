#!/usr/bin/env bash
# OPAL-G3 D2 GUARDED AUTHOR-FREEZE TOOL.
# Requires EXPLICIT author acknowledgement. Refuses unless the preflight passes and the
# author has confirmed the power report + margins. It NEVER invents approval: without the
# exact acknowledgement token it makes no changes. On success it flips protocol_status and
# the freeze-manifest state to AUTHOR_FROZEN_D2, hashes the bundle, and records a freeze
# amendment with before/after hashes.
#
# Usage:
#   ./freeze_opal_g3_d2.sh --author "Name <email>" --date YYYY-MM-DD \
#        --ack "I_HAVE_REVIEWED_THE_POWER_REPORT_AND_MARGINS_AND_AUTHORIZE_D2_FREEZE"
source "$(dirname "$0")/scripts/_common.sh"
CONFIG="${ROOT_DIR}/config/opal_g3_d2.json"
AUTHOR=""; DATE=""; ACK=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --author) AUTHOR="$2"; shift 2;;
    --date) DATE="$2"; shift 2;;
    --ack) ACK="$2"; shift 2;;
    --config) CONFIG="$2"; shift 2;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
EXPECTED_ACK="I_HAVE_REVIEWED_THE_POWER_REPORT_AND_MARGINS_AND_AUTHORIZE_D2_FREEZE"
if [[ -z "$AUTHOR" || -z "$DATE" || "$ACK" != "$EXPECTED_ACK" ]]; then
  echo "REFUSED — explicit author acknowledgement required."
  echo "  Provide: --author \"Name <email>\" --date YYYY-MM-DD --ack \"$EXPECTED_ACK\""
  echo "  This tool does not invent author approval; no files changed."
  exit 3
fi

echo "== preflight must pass before freeze =="
if ! bash "${ROOT_DIR}/preflight_opal_g3_d2_freeze_candidate.sh" "$CONFIG" >/tmp/d2_preflight.json 2>&1; then
  cat /tmp/d2_preflight.json; echo "REFUSED — preflight failed. No files changed."; exit 4
fi

"$PY" - "$CONFIG" "$ROOT_DIR" "$AUTHOR" "$DATE" <<'PY'
import sys, json, hashlib, datetime
from pathlib import Path
cfgp, root, author, date = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
cfg = json.loads(cfgp.read_text())

# author must have confirmed margins in the config first (tool does not confirm on their behalf)
if cfg.get("d2_inference", {}).get("margin_status") != "AUTHOR_CONFIRMED":
    print("REFUSED — d2_inference.margin_status must be AUTHOR_CONFIRMED (set by the author) before freeze. No files changed.")
    sys.exit(5)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
bundle = [
    "config/opal_g3_d2.json",
    "protocol/OPAL_D2_DESIGN_AMENDMENT_FREEZE_CANDIDATE.md",
    "protocol/OPAL_D2_DEVELOPMENT_COMPUTE_PLAN.md",
    "protocol/OPAL_D2_PROBE_CONTRACT.md",
    "protocol/OPAL_D2_COMMITMENT_CONTRACT.md",
    "protocol/OPAL_D2_ESTIMAND_AND_INFERENCE_PLAN.md",
    "protocol/OPAL_D2_POWER_AND_FEASIBILITY_REPORT.md",
    "governance/OPAL_D2_STOPPING_RULE.md",
    "governance/OPAL_D2_ALLOWED_CHANGES.md",
    "governance/OPAL_D2_FREEZE_CHECKLIST.csv",
]
before = {f: sha(root/f) for f in bundle if (root/f).is_file()}

# flip config status
cfg["protocol_status"] = "AUTHOR_FROZEN_D2"
cfg.setdefault("freeze_record", {}).update({"author": author, "date": date, "acknowledged": True})
cfgp.write_text(json.dumps(cfg, indent=2))

after = {f: sha(root/f) for f in bundle if (root/f).is_file()}
man = {"state": "AUTHOR_FROZEN_D2", "author": author, "date": date,
       "frozen_utc": datetime.datetime.utcnow().isoformat()+"Z",
       "files": after, "before_hashes": before,
       "acknowledgement": "author reviewed power report and margins"}
(root/"governance"/"OPAL_D2_FREEZE_MANIFEST.json").write_text(json.dumps(man, indent=2))

amend = root/"governance"/"OPAL_D2_FREEZE_AMENDMENTS.md"
prev = amend.read_text() if amend.is_file() else "# OPAL-G3 D2 Freeze Amendments\n\n"
lines = [f"## Freeze {date} by {author}", ""]
for f in bundle:
    lines.append(f"- `{f}`: {before.get(f,'(new)')[:12]} -> {after.get(f,'(missing)')[:12]}")
amend.write_text(prev + "\n".join(lines) + "\n\n")
print(json.dumps({"status": "AUTHOR_FROZEN_D2", "author": author, "date": date,
                  "files_hashed": len(after)}, indent=2))
PY
echo "FROZEN. You may now run: ./run_opal_g3_d2_development.sh config/opal_g3_d2.json outputs/opal_g3_d2_development"
