#!/usr/bin/env bash
source "$(dirname "$0")/scripts/_common.sh"
# Full-size exploratory D2 run. This path deliberately cannot create formal evidence or a freeze.
CONFIG="${1:-${ROOT_DIR}/config/opal_g3_d2_exploratory_full.json}"
OUT="${2:-${ROOT_DIR}/outputs/opal_g3_d2_exploratory_full}"

[[ -e "$OUT" ]] && { echo "REFUSED — exploratory output already exists: $OUT"; exit 3; }

# The 20M-row counterfactual stream, oracle ledger and temporary SQLite validation copy need
# substantial headroom. Refuse before creating output if the filesystem is already too full.
MIN_FREE_GIB="${OPAL_MIN_FREE_GIB:-12}"
FREE_KIB=$(df -Pk "$ROOT_DIR" | awk 'NR==2 {print $4}')
MIN_FREE_KIB=$((MIN_FREE_GIB * 1024 * 1024))
[[ "$FREE_KIB" -lt "$MIN_FREE_KIB" ]] && {
  echo "REFUSED — only $((FREE_KIB / 1024 / 1024)) GiB free; exploratory full run requires at least ${MIN_FREE_GIB} GiB"; exit 3;
}

"$PY" - "$CONFIG" "$ROOT_DIR" <<'PY'
import json, platform, sys
from pathlib import Path
from opal.governance import load_config

cfg = load_config(Path(sys.argv[1]))
root = Path(sys.argv[2])
problems = []
if cfg.get("run_role") != "non_evidentiary_exploratory_full":
    problems.append("run_role is not non_evidentiary_exploratory_full")
if cfg.get("protocol_status") != "EXPLORATORY_FULL_NON_EVIDENTIARY_NOT_AUTHOR_FROZEN":
    problems.append("protocol_status is not the exploratory non-frozen state")
if cfg.get("d2_inference", {}).get("margin_status") == "AUTHOR_CONFIRMED":
    problems.append("exploratory config must not claim AUTHOR_CONFIRMED")
if "exploratory_full" not in cfg.get("seeds", {}):
    problems.append("exploratory_full seed is missing")
installed = {"python": platform.python_version()}
for package in ("numpy", "pandas", "scipy", "matplotlib"):
    installed[package] = __import__(package).__version__
locked = {}
for line in (root / "requirements_lock.txt").read_text().splitlines():
    if "==" in line and not line.lstrip().startswith("#"):
        name, version = line.split("==", 1)
        locked[name.strip()] = version.strip()
for name, wanted in locked.items():
    if installed.get(name) != wanted:
        problems.append(f"environment mismatch: {name}={installed.get(name)}; lock requires {wanted}")
print(json.dumps({"status": "PASS" if not problems else "REFUSED", "problems": problems}, indent=2))
raise SystemExit(0 if not problems else 3)
PY

echo "== full-size NON-EVIDENTIARY exploratory generation =="
"$PY" -m opal.generate_d2 --config "$CONFIG" --output "$OUT" --exploratory-full
echo "== exploratory reduction =="
"$PY" -m opal.reduce_d2 --config "$CONFIG" --output "$OUT" --exploratory-full
echo "== exploratory integrity validation =="
"$PY" -m opal.validate_d2 --config "$CONFIG" --output "$OUT" --exploratory-full
echo "== exploratory figures =="
"$PY" -m opal.figures_d2 --output "$OUT" --run-role non_evidentiary_exploratory_full
echo "NON_EVIDENTIARY_EXPLORATORY_FULL_COMPLETE — not author-frozen; not formal evidence."
