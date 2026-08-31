#!/bin/sh
set -eu

# The custody shell is intentionally entered with umask 077.  The runner also
# emits a public, contract-bound OUTBOX whose directories/files must be exactly
# 0755/0644, while private state is explicitly created as 0700/0600/0400.
# Normalize only this child process so both classes retain their exact modes.
umask 022

case $0 in
  /*) runner_script=$0 ;;
  *) runner_script=$(pwd -P)/$0 ;;
esac
runner_script_dir=${runner_script%/*}
if ! execution_dir=$(CDPATH= cd -P -- "$runner_script_dir" && pwd -P); then
  printf '%s\n' '{"code":"SEALED_RUNNER_FAIL_CLOSED","result":"FAIL_CLOSED","return_index":null,"route":null,"runner_protocol_id":"LINCS_LJP_GATE1_SEALED_RUNNER_V5_20260821","stage":null,"terminal":true}'
  exit 2
fi
package_root=${execution_dir%/EXECUTION}
custody_root=${package_root%/*}
venv_python=$custody_root/environment/venv/bin/python
if test "$execution_dir" = "$package_root" || \
   test "$package_root" = "$custody_root" || \
   ! test -f "$venv_python" || ! test -x "$venv_python"; then
  printf '%s\n' '{"code":"SEALED_RUNNER_FAIL_CLOSED","result":"FAIL_CLOSED","return_index":null,"route":null,"runner_protocol_id":"LINCS_LJP_GATE1_SEALED_RUNNER_V5_20260821","stage":null,"terminal":true}'
  exit 2
fi
PYTHONDONTWRITEBYTECODE=1
MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE
export MKL_NUM_THREADS NUMEXPR_NUM_THREADS OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS VECLIB_MAXIMUM_THREADS

if ! "$venv_python" -I -S -B -X pycache_prefix=/dev/null \
  "$execution_dir/verify_package_freeze.py" \
  --package-root "$package_root" --runtime-static >/dev/null 2>&1; then
  printf '%s\n' '{"code":"SEALED_RUNNER_FAIL_CLOSED","result":"FAIL_CLOSED","return_index":null,"route":null,"runner_protocol_id":"LINCS_LJP_GATE1_SEALED_RUNNER_V5_20260821","stage":null,"terminal":true}'
  exit 2
fi

preflight_pass='{"code":"NUMERICAL_PREFLIGHT_PASS","environment_check":"PASS","implementation_check":"PASS","official_data_accessed":false,"parity_check":"PASS","preflight_protocol_id":"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821","result":"PASS"}'
preflight_sentinel='__LINCS_LJP_GATE1_PREFLIGHT_EXIT__'
expected_preflight_capture="${preflight_pass}
${preflight_sentinel}0"
preflight_capture=$(
  set +e
  "$venv_python" -I -S -B -X pycache_prefix=/dev/null \
    "$execution_dir/numerical_bootstrap.py" preflight \
    --package-root "$package_root" 2>/dev/null
  preflight_status=$?
  printf '%s%s' "$preflight_sentinel" "$preflight_status"
)
if test "$preflight_capture" != "$expected_preflight_capture"; then
  printf '%s\n' '{"code":"SEALED_RUNNER_FAIL_CLOSED","result":"FAIL_CLOSED","return_index":null,"route":null,"runner_protocol_id":"LINCS_LJP_GATE1_SEALED_RUNNER_V5_20260821","stage":null,"terminal":true}'
  exit 2
fi

exec "$venv_python" -I -S -B -X pycache_prefix=/dev/null \
  "$execution_dir/numerical_bootstrap.py" runner \
  --package-root "$package_root" -- "$@"
