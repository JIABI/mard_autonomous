#!/usr/bin/env bash
# OPAL-G3 D2 adoption-v4 runner. Named-argument, fail-closed. Never overwrites a directory, never
# touches D1 / v1 contract / v2 or v3 development outputs / exploratory / output_sythetic.
#
#   bash run_opal_g3_d2_adoption_v4.sh --smoke-only         [--output /abs/new/path]
#   bash run_opal_g3_d2_adoption_v4.sh --reanalyze-v3       [--output /abs/new/path]
#   bash run_opal_g3_d2_adoption_v4.sh --development        [--output /abs/new/path]
#   bash run_opal_g3_d2_adoption_v4.sh --internal-validation [--output /abs/new/path]
#   bash run_opal_g3_d2_adoption_v4.sh --validate-only --output /abs/existing/run
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/opal_mplconfig}"; mkdir -p "$MPLCONFIGDIR" 2>/dev/null || true
PY="${PYTHON_BIN:-python3}"

MODE=""; OUT_OVERRIDE=""; CONFIG_OVERRIDE=""; GATE_CHECK_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke-only)         [ -n "$MODE" ] && { echo "REFUSED: multiple modes"; exit 2; }; MODE="smoke"; shift ;;
    --reanalyze-v3)       [ -n "$MODE" ] && { echo "REFUSED: multiple modes"; exit 2; }; MODE="reanalyze_dev"; shift ;;
    --reanalyze-v3-smoke) [ -n "$MODE" ] && { echo "REFUSED: multiple modes"; exit 2; }; MODE="reanalyze_smoke"; shift ;;
    --development)        [ -n "$MODE" ] && { echo "REFUSED: multiple modes"; exit 2; }; MODE="development"; shift ;;
    --internal-validation)[ -n "$MODE" ] && { echo "REFUSED: multiple modes"; exit 2; }; MODE="iv"; shift ;;
    --validate-only)      [ -n "$MODE" ] && { echo "REFUSED: multiple modes"; exit 2; }; MODE="validate"; shift ;;
    --gate-check-only)    GATE_CHECK_ONLY=1; shift ;;
    --config)             CONFIG_OVERRIDE="${2:-}"; [ -z "$CONFIG_OVERRIDE" ] && { echo "REFUSED: --config needs a path"; exit 2; }; shift 2 ;;
    --output)             OUT_OVERRIDE="${2:-}"; [ -z "$OUT_OVERRIDE" ] && { echo "REFUSED: --output needs a path"; exit 2; }; shift 2 ;;
    *) echo "REFUSED: unknown argument '$1'"; exit 2 ;;
  esac
done
[ -z "$MODE" ] && { echo "REFUSED: pass exactly one mode"; exit 2; }

verify_hist () {   # protected history must be unchanged
  "$PY" - "$ROOT_DIR" <<'PYEOF' || { echo "FAIL: protected history changed"; exit 1; }
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1]); base = json.loads((root / "governance" / "adoption_v4_baseline_hashes.json").read_text())
def tree(d):
    p = root / d; h = hashlib.sha256()
    for f in sorted(p.rglob("*")):
        if f.is_file():
            h.update(f.relative_to(p).as_posix().encode()); h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()
bad = []
for k, v in base.items():
    if k == "D1_manifest":
        if hashlib.sha256((root/"governance/d1_immutability/d1_manifest.sha256").read_bytes()).hexdigest() != v["sha256"]: bad.append(k)
    elif "sha256" in v and (root/k).is_file():
        if hashlib.sha256((root/k).read_bytes()).hexdigest() != v["sha256"]: bad.append(k)
    elif "tree_sha256" in v and (root/k).is_dir():
        if tree(k) != v["tree_sha256"]: bad.append(k)
print("protected history unchanged:", not bad, bad or "")
sys.exit(1 if bad else 0)
PYEOF
}

run_tests () {
  echo ">> tests: base + v2 + v3 + adoption_v4"
  ( cd "${ROOT_DIR}/tests" && "$PY" -m unittest test_opal test_costaligned_v2 test_costaligned_v3 test_adoption_v4 ) || { echo "FAIL: tests"; exit 1; }
}

if [ "$MODE" = "smoke" ]; then
  CFG="${ROOT_DIR}/config/opal_g3_d2_adoption_v4.json"
  OUT="${OUT_OVERRIDE:-${ROOT_DIR}/outputs/opal_g3_d2_adoption_v4_smoke_HREF1000}"
  [ -e "$OUT" ] && { echo "REFUSED: output exists: $OUT"; exit 3; }
  verify_hist; run_tests
  echo ">> generate"; "$PY" -m opal.generate_d2 --config "$CFG" --output "$OUT" --smoke || { echo "FAIL: generate"; exit 1; }
  echo ">> reduce"; "$PY" -m opal.reduce_d2 --config "$CFG" --output "$OUT" --smoke || { echo "FAIL: reduce"; exit 1; }
  echo ">> validate"; "$PY" -m opal.validate_d2 --config "$CFG" --output "$OUT" --smoke || { echo "FAIL: validate"; exit 1; }
  verify_hist
  # smoke-only NO LONGER emits readiness. Readiness is produced ONLY by the final gate after the
  # full-development reanalysis + real test evidence also pass (governance/adoption_v4_final_gate.py).
  SM_STATUS="$("$PY" -c "import json,sys;print(json.load(open('${OUT}/reports/d2_validation.json'))['status'])")"
  echo ">> canonical smoke validator: ${SM_STATUS} (output: ${OUT})"
  [ "$SM_STATUS" = "PASS" ] || { echo "FAIL: smoke validator not PASS"; exit 1; }
  echo ">> smoke gate PASS. Readiness is NOT emitted here; run the final gate to bind READY."

elif [ "$MODE" = "reanalyze_dev" ] || [ "$MODE" = "reanalyze_smoke" ]; then
  CFG="${ROOT_DIR}/config/opal_g3_d2_v3_reanalysis.json"
  if [ "$MODE" = "reanalyze_dev" ]; then
    # B8: --reanalyze-v3 uses the FULL v3 DEVELOPMENT raw ONLY (no silent fallback to smoke).
    SRC="${ROOT_DIR}/outputs/opal_g3_d2_costaligned_v3_development_H100000"
    [ -d "$SRC" ] || { echo "REFUSED: v3 development source missing (use --reanalyze-v3-smoke for the smoke source)"; exit 2; }
    OUT="${OUT_OVERRIDE:-${ROOT_DIR}/outputs/opal_g3_d2_v3_corrected_multiplicity_reanalysis_FROM_DEVELOPMENT_H100000}"
  else
    SRC="${ROOT_DIR}/outputs/opal_g3_d2_costaligned_v3_smoke_H100000"
    [ -d "$SRC" ] || { echo "REFUSED: v3 smoke source missing"; exit 2; }
    OUT="${OUT_OVERRIDE:-${ROOT_DIR}/outputs/opal_g3_d2_v3_corrected_multiplicity_reanalysis_FROM_SMOKE_H100000}"
  fi
  [ -e "$OUT" ] && { echo "REFUSED: output exists: $OUT"; exit 3; }
  [ -d "$SRC" ] || { echo "REFUSED: no v3 source run"; exit 2; }
  verify_hist
  echo ">> read-only copy of frozen v3 raw -> $OUT (source untouched)"
  mkdir -p "$OUT"; cp -R "$SRC/raw" "$OUT/raw"; cp -R "$SRC/models" "$OUT/models" 2>/dev/null || true
  mkdir -p "$OUT/reports"; cp "$SRC/reports/generation_manifest.json" "$OUT/reports/" 2>/dev/null || true
  echo "DEVELOPMENT_REANALYSIS_NOT_CONFIRMATORY" > "$OUT/REANALYSIS_LABEL.txt"
  # provenance: source path + frozen raw tree hash + bank count + source run_role (validator re-verifies)
  SRC="$SRC" OUT="$OUT" "$PY" - <<'PROV'
import hashlib, json, os, glob
src=os.environ["SRC"]; out=os.environ["OUT"]
def tree_hash(d):
    h=hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(d,"*.csv"))):
        h.update(os.path.basename(f).encode()); h.update(hashlib.sha256(open(f,'rb').read()).digest())
    return h.hexdigest()
role="UNKNOWN"
gm=os.path.join(src,"reports","generation_manifest.json")
if os.path.isfile(gm):
    try: role=json.load(open(gm)).get("run_role") or json.load(open(gm)).get("phase") or "UNKNOWN"
    except Exception: role="UNKNOWN"
mp=os.path.join(src,"raw","mechanism_parameters.csv")
import csv as _c
nbank=len(list(_c.DictReader(open(mp)))) if os.path.isfile(mp) else -1
json.dump({"mode":"development_reanalysis","source_path":src,
           "source_raw_tree_hash":tree_hash(os.path.join(src,"raw")),
           "source_bank_count":nbank,"source_run_role":role},
          open(os.path.join(out,"reports","reanalysis_provenance.json"),"w"), indent=2)
print(">> provenance written: role=%s banks=%s" % (role, nbank))
PROV
  if [ "$MODE" = "reanalyze_dev" ]; then RA_FLAG="--development-reanalysis"; else RA_FLAG="--smoke"; fi
  echo ">> reduce (corrected multiplicity family + manifests) [$RA_FLAG]"; "$PY" -m opal.reduce_d2 --config "$CFG" --output "$OUT" $RA_FLAG || { echo "FAIL: reduce"; exit 1; }
  echo ">> validate [$RA_FLAG]"; "$PY" -m opal.validate_d2 --config "$CFG" --output "$OUT" $RA_FLAG || { echo "FAIL: validate"; exit 1; }
  verify_hist
  echo ">> v3 corrected reanalysis complete (DEVELOPMENT_REANALYSIS_NOT_CONFIRMATORY): $OUT"

elif [ "$MODE" = "validate" ]; then
  [ -z "$OUT_OVERRIDE" ] && { echo "REFUSED: --validate-only needs --output"; exit 2; }
  # Resolve the config + the correct run-kind flag from the TARGET's reduction summary — never
  # blindly validate a development / reanalysis output with the smoke config + --smoke.
  RESOLVED="$(OUT="$OUT_OVERRIDE" ROOT_DIR="$ROOT_DIR" CFG_OVR="$CONFIG_OVERRIDE" "$PY" - <<'RES'
import hashlib, json, os, glob
out=os.environ["OUT"]; root=os.environ["ROOT_DIR"]; ovr=os.environ.get("CFG_OVR") or ""
red_p=os.path.join(out,"reports","d2_reduction_summary.json")
red=json.load(open(red_p)) if os.path.isfile(red_p) else {}
role=red.get("run_role") or red.get("phase") or ""
want=red.get("config_sha256")
def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
cfg=""
if ovr:
    cfg=ovr if os.path.isabs(ovr) else os.path.join(root,ovr)
    if want and os.path.isfile(cfg) and sha(cfg)!=want:
        print("ERR config hash mismatch vs reduction summary"); raise SystemExit(0)
else:
    # find the config whose sha256 matches the one the reduction actually used
    for c in glob.glob(os.path.join(root,"config","*.json")):
        if want and sha(c)==want: cfg=c; break
    if not cfg:
        print("ERR cannot resolve config from manifest; pass --config"); raise SystemExit(0)
flag={"DEVELOPMENT_REANALYSIS_NOT_CONFIRMATORY":"--development-reanalysis",
      "development":"--development-prespecified",
      "non_evidentiary_smoke":"--smoke",
      "non_evidentiary_exploratory_full":"--exploratory-full"}.get(role,"--smoke")
print("OK %s %s" % (cfg, flag))
RES
)"
  case "$RESOLVED" in
    ERR*) echo "REFUSED: $RESOLVED"; exit 2 ;;
    OK\ *) CFG="$(echo "$RESOLVED" | awk '{print $2}')"; VFLAG="$(echo "$RESOLVED" | awk '{print $3}')" ;;
    *) echo "REFUSED: could not resolve validate config/flag"; exit 2 ;;
  esac
  echo ">> validate-only: config=$CFG flag=$VFLAG output=$OUT_OVERRIDE"
  "$PY" -m opal.validate_d2 --config "$CFG" --output "$OUT_OVERRIDE" $VFLAG

elif [ "$MODE" = "development" ]; then
  CFG="${ROOT_DIR}/config/opal_g3_d2_adoption_v4_development.json"
  OUT="${OUT_OVERRIDE:-${ROOT_DIR}/outputs/opal_g3_d2_adoption_v4_development_HREF1000}"
  # HARD GATE: the final gate must re-verify readiness == READY + development_permitted + every
  # recorded hash still matching + smoke/reanalysis/test-evidence still PASS. A stale NOT_READY file
  # (or any post-readiness code edit) fails here and NO development output dir is created.
  echo ">> final-gate --check-only"
  "$PY" "${ROOT_DIR}/governance/adoption_v4_final_gate.py" --check-only \
    || { echo "REFUSED: final gate not satisfied (readiness missing/NOT_READY/hash-mismatch/gate-fail)"; exit 4; }
  if [ "$GATE_CHECK_ONLY" = "1" ]; then echo ">> gate-check-only PASS (no development output created)"; exit 0; fi
  [ -e "$OUT" ] && { echo "REFUSED: output exists: $OUT"; exit 3; }
  verify_hist; run_tests
  echo ">> full development generate (author PRE-SPECIFIED, H reference 1000)"
  "$PY" -m opal.generate_d2 --config "$CFG" --output "$OUT" --development-prespecified || { echo "FAIL: generate"; exit 1; }
  "$PY" -m opal.reduce_d2 --config "$CFG" --output "$OUT" --development-prespecified || { echo "FAIL: reduce"; exit 1; }
  "$PY" -m opal.validate_d2 --config "$CFG" --output "$OUT" --development-prespecified || { echo "FAIL: validate"; exit 1; }
  verify_hist
  echo ">> ADOPTION_V4_DEVELOPMENT_COMPLETE_HREF1000: $OUT"

else   # internal-validation: fail-closed until development frozen + power report + disjoint IV seed
  echo "REFUSED: internal validation is fail-closed until development artifacts are frozen, a power report"
  echo "         exists, IV seeds are disjoint from development, and the config hash matches the freeze"
  echo "         manifest. Run --development first; IV is never auto-run."
  exit 2
fi
