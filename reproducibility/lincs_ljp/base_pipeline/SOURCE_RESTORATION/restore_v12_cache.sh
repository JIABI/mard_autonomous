#!/bin/sh
set -eu

# Files created in the fresh V1.5 custody remain private.  This wrapper and the
# Python helper never write to the supplied V1.2 cache.
umask 077

case $0 in
  /*) source_restoration_script=$0 ;;
  *) source_restoration_script=$(pwd -P)/$0 ;;
esac
source_restoration_script_dir=${source_restoration_script%/*}
if ! source_restoration_dir=$(
  CDPATH= cd -P -- "$source_restoration_script_dir" && pwd -P
); then
  printf '%s\n' '{"action":"FRESH_V1_5_CUSTODY_REQUIRED","code":"STOP_SOURCE_RESTORATION_PACKAGE_STATIC_VERIFY_FAILED","status":"STOP","terminal":true}'
  exit 2
fi
package_root=${source_restoration_dir%/SOURCE_RESTORATION}
custody_root=${package_root%/*}
venv_python=$custody_root/environment/venv/bin/python
if test "$source_restoration_dir" = "$package_root" || \
   test "$package_root" = "$custody_root" || \
   ! test -f "$venv_python" || ! test -x "$venv_python"; then
  printf '%s\n' '{"action":"FRESH_V1_5_CUSTODY_REQUIRED","code":"STOP_SOURCE_RESTORATION_PACKAGE_STATIC_VERIFY_FAILED","status":"STOP","terminal":true}'
  exit 2
fi

if ! "$venv_python" -I -S -B -X pycache_prefix=/dev/null -c '
import runpy
import sys
from pathlib import Path
script = Path(sys.argv[1]).resolve(strict=True)
sys.argv = [str(script), *sys.argv[2:]]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
' "$package_root/EXECUTION/verify_package_freeze.py" \
  --package-root "$package_root" --runtime-static >/dev/null 2>&1; then
  printf '%s\n' '{"action":"FRESH_V1_5_CUSTODY_REQUIRED","code":"STOP_SOURCE_RESTORATION_PACKAGE_STATIC_VERIFY_FAILED","status":"STOP","terminal":true}'
  exit 2
fi

expected_preflight='{"code":"NUMERICAL_PREFLIGHT_PASS","environment_check":"PASS","implementation_check":"PASS","official_data_accessed":false,"parity_check":"PASS","preflight_protocol_id":"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821","result":"PASS"}'
preflight_sentinel='__LINCS_LJP_GATE1_PREFLIGHT_EXIT__'
expected_preflight_capture="${expected_preflight}
${preflight_sentinel}0"
numerical_preflight_capture=$(
  set +e
  "$venv_python" -I -S -B -X pycache_prefix=/dev/null \
    "$package_root/EXECUTION/numerical_bootstrap.py" preflight \
    --package-root "$package_root" 2>/dev/null
  numerical_preflight_status=$?
  printf '%s%s' "$preflight_sentinel" "$numerical_preflight_status"
)
if test "$numerical_preflight_capture" != "$expected_preflight_capture"; then
  printf '%s\n' '{"action":"FRESH_V1_5_CUSTODY_REQUIRED","code":"STOP_SOURCE_RESTORATION_NUMERICAL_PREFLIGHT_NOT_PASS","status":"STOP","terminal":true}'
  exit 2
fi

inputs_dir="$package_root/INPUTS"
if ! test -d "$inputs_dir" || test -L "$inputs_dir"; then
  printf '%s\n' '{"action":"FRESH_V1_5_CUSTODY_REQUIRED","code":"STOP_SOURCE_RESTORATION_INPUTS_NOT_EMPTY_BEFORE_PREPARATION","status":"STOP","terminal":true}'
  exit 2
fi
if ! first_input_entry=$(/usr/bin/find "$inputs_dir" -mindepth 1 -maxdepth 1 \
  -print -quit 2>/dev/null); then
  printf '%s\n' '{"action":"FRESH_V1_5_CUSTODY_REQUIRED","code":"STOP_SOURCE_RESTORATION_INPUTS_NOT_EMPTY_BEFORE_PREPARATION","status":"STOP","terminal":true}'
  exit 2
fi
if test -n "$first_input_entry"; then
  printf '%s\n' '{"action":"FRESH_V1_5_CUSTODY_REQUIRED","code":"STOP_SOURCE_RESTORATION_INPUTS_NOT_EMPTY_BEFORE_PREPARATION","status":"STOP","terminal":true}'
  exit 2
fi

exec "$venv_python" -I -S -B -X pycache_prefix=/dev/null \
  "$source_restoration_dir/restore_v12_cache.py" "$@"
