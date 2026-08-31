# LINCS–LJP Gate 1：Yufei 从这里开始

Yufei 是本次 archival replay 的指定数据保管人。无需联系数据开发者，也无需第三方 broker。只使用以下两个签发文件：

```text
LINCS_LJP_GATE1_YUFEI_V1_5_20260821.zip
LINCS_LJP_GATE1_YUFEI_V1_5_20260821.zip.sha256
```

## V1.5 技术修订透明记录

V1.5 替换 archive SHA-256 为 `d5e6d994e14746c88f586f9d5246e896b63f8c2c4b49dd92c4a848fe017ae332` 的正式 V1.4 签发包。经独立验证的 V1.4 safe return（archive SHA-256 `92157334e5feb499212b672b8a37adc112e5e4598af7029c3404d06c4dc5ba04`）以 `route=STOP_NUMERICAL_CONTRACT`、`scientific_gate=NOT_ASSESSED` 终态闭合，且 development、calibration、certification 和 final outcome access 全部为 `UNOPENED`。该 safe return 证明这些公开状态，但 V1.4 的 classifier 缺陷使终态路由不能区分精确的直接失败原因；因此本包不推断、不补写也不把任何具体 numerical cause 当作已证明事实。

本次是新的 prospective runner revision，为无数据 numerical 合同检查增加签发 preflight 和可区分的失败分类。该 preflight 在任何 source restoration/acquisition 之前强制运行；两次 `advance` 入口也都重新执行同一签发代码，独立对 fixed golden runtime lock 和 provenance 做无写入验证，不读取或复用任何持久化 receipt，且不消耗 `advance` 计数。这不是 V1.4 custody 的修复、复制、改名或重跑，也不是数据失败或科学结果。冻结六来源身份、105-component complete-case estimand、数值方法、Gate 1 阈值和 claim ceiling 均不变。Fresh-download helper 只更新到 V1.5 package-root 及 preflight binding；V1.5 restoration helper 重新签名，仍只读接受同一个完成的 V1.2 外部 source cache。

V1.4 终态 custody 必须原样冻结保存，不得再执行 `advance`，不得修复或替换代码，不得复制或改名为 V1.5，也不得复用其中的 `INPUTS/`、venv、runtime、OUTBOX、环境或状态。必须为 V1.5 建立从未存在的全新 custody root 和 venv。完成的 V1.2 外部 source cache 与 V1.4 custody 不同；只能通过 V1.5 签发 restoration helper 以只读方式核验并恢复，不得人工打开、复制、修复或修改。

## 1. 在全新保管目录中验包

下面的 `gate1_custody_root` 必须从未存在。不要复用 Gate 0、V1.2、V1.3、V1.4 终态 custody、Gate 1 测试或其他尝试的目录；不得复制或改名 V1.4 目录作为 V1.5。`custody_records` 也必须由本次命令全新建立。外部 cache 路径在第 4 节的两条互斥路线中设置。

```bash
umask 077
gate1_delivery_dir="/absolute/path/to/the_two_received_files"
gate1_custody_root="/absolute/path/to/new_lincs_ljp_gate1_custody"
gate1_python="/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12"

if test -e "$gate1_custody_root" || test -L "$gate1_custody_root"; then
  printf '%s\n' 'STOP_CUSTODY_ROOT_ALREADY_EXISTS'
  exit 2
fi
if ! /bin/mkdir "$gate1_custody_root" || \
   ! /bin/mkdir "$gate1_custody_root/environment" \
     "$gate1_custody_root/custody_records"; then
  printf '%s\n' 'STOP_CUSTODY_ROOT_PREPARATION_FAILED'
  exit 2
fi

cd "$gate1_delivery_dir" || exit 2
/usr/bin/shasum -a 256 -c LINCS_LJP_GATE1_YUFEI_V1_5_20260821.zip.sha256 || {
  printf '%s\n' 'STOP_PACKAGE_SHA256_FAILED'
  exit 2
}
if ! /usr/bin/unzip -q LINCS_LJP_GATE1_YUFEI_V1_5_20260821.zip \
    -d "$gate1_custody_root"; then
  printf '%s\n' 'STOP_PACKAGE_EXTRACT_FAILED'
  exit 2
fi

gate1_package_root="$gate1_custody_root/LINCS_LJP_GATE1_YUFEI_V1_5_20260821"
if ! test -d "$gate1_package_root" || test -L "$gate1_package_root"; then
  printf '%s\n' 'STOP_PACKAGE_ROOT_SHAPE_FAILED'
  exit 2
fi
gate1_issued_root_count=$(/usr/bin/find "$gate1_custody_root" -mindepth 1 -maxdepth 1 \
  -type d ! -name environment ! -name custody_records | /usr/bin/wc -l | /usr/bin/tr -d ' ')
gate1_custody_top_count=$(/usr/bin/find "$gate1_custody_root" -mindepth 1 -maxdepth 1 \
  | /usr/bin/wc -l | /usr/bin/tr -d ' ')
if test "$gate1_issued_root_count" != '1' || \
   test "$gate1_custody_top_count" != '3'; then
  printf '%s\n' 'STOP_PACKAGE_ROOT_SHAPE_FAILED'
  exit 2
fi

"$gate1_python" -I -S -B -X pycache_prefix=/dev/null \
  "$gate1_package_root/EXECUTION/verify_package_freeze.py" \
  --package-root "$gate1_package_root" || {
    printf '%s\n' 'STOP_PACKAGE_INTERNAL_FREEZE_FAILED'
    exit 2
  }
```

必须依次看到 package sidecar 的 `OK` 和 `PACKAGE FREEZE PASS`。内部 freeze 验证必须在 `INPUTS/` 仍为空时完成。任一检查失败都不要放置输入、不要运行，保留收到的两文件并只告知 Bella 对应 STOP code。

`PACKAGE_ISSUANCE.json` 是外层签发授权。`EXECUTION/gate1model/SIGN.json` 是模块作者的 `SIGN_MODULE`，但仍明确 `package_issuable=false`、`gate1_outcome_access_authorized=false` 和 `OUTER_PACKAGE_AUDIT_REQUIRED`；它不能单独授权运行或结果访问，也不会被外层签发改写。只有已通过内部 freeze 验证的外层签发文件授权本次最多两次调用。

同一静态 freeze 会在每次获授权的 `advance` 入口重新核验；此时 `INPUTS/`、`.gate1_runtime/` 和 `OUTBOX/` 的内容保持不透明，只核对其根目录安全性。任一签发代码、合同或公开文档在首次调用前或两次调用之间发生变化，入口都会在来源访问前停止。

签发 runner protocol 固定为 `LINCS_LJP_GATE1_SEALED_RUNNER_V5_20260821`。私有 hash-chain 状态把 `advance` 调用数单调绑定并硬性限制为最多 2 次：第一次结构 HOLD 或 STOP 后不得执行第二次；只有第一次 `GO_STRUCTURAL_PREFLIGHT` 才允许第二次。第三次在任何 phase 都不被授权。对 HOLD/STOP 后的第二次或任何第三次误调用，runner 会在 backend、source/outcome access 和新 return 之前纯拒绝，不改变 private state、ledger 或 OUTBOX；不要用该拒绝作为重试机会。

## 2. 建立精确 Python 环境

本包不授权一般的“macOS arm64 + CPython 3.12”环境。签发 runtime lock 只接受 macOS 14.7.6 build 23H626、Darwin 23.6.0 的精确 T8103 kernel、python.org CPython 3.12.0 的精确 executable/framework/libpython bytes、canonical stdlib 与 `lib-dynload` tree、private framework dylibs（包括 libcrypto/libssl）、精确 sys.path/loader policy 和不存在的 `python312.zip`、Apple Accelerate，以及签发 requirements 中的 NumPy 2.1.3、SciPy 1.17.1、h5py 3.16.0 三个精确 wheel。其他 macOS build、Python build 或 wheel 必须在建立 venv 或准备来源前闭合停止，不得尝试容差、替代包或源码编译。

先用 shell 核对签发 host 和 interpreter 的快速闭合子集；下面文件路径是 python.org CPython 3.12.0 在该锁定 host 上的签发位置。这些 shell hash 不代替第 3 节；只有签发 preflight 会核对完整 stdlib/lib-dynload/private-dylib tree、loader policy 和 exact parity：

```bash
gate1_framework_binary="/Library/Frameworks/Python.framework/Versions/3.12/Python"
gate1_libpython="/Library/Frameworks/Python.framework/Versions/3.12/lib/libpython3.12.dylib"
gate1_bundled_pip_wheel="/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/ensurepip/_bundled/pip-23.2.1-py3-none-any.whl"
gate1_expected_kernel='Darwin Kernel Version 23.6.0: Thu Apr 24 20:27:36 PDT 2025; root:xnu-10063.141.1.705.2~1/RELEASE_ARM64_T8103'

if test "$(/usr/bin/sw_vers -productVersion 2>/dev/null)" != '14.7.6' || \
   test "$(/usr/bin/sw_vers -buildVersion 2>/dev/null)" != '23H626' || \
   test "$(/usr/bin/uname -r 2>/dev/null)" != '23.6.0' || \
   test "$(/usr/bin/uname -m 2>/dev/null)" != 'arm64' || \
   test "$(/usr/bin/uname -v 2>/dev/null)" != "$gate1_expected_kernel"; then
  printf '%s\n' 'STOP_ENVIRONMENT_HOST_MISMATCH'
  exit 2
fi
if ! test -f "$gate1_python" || test -L "$gate1_python" || \
   ! test -f "$gate1_framework_binary" || \
   ! test -f "$gate1_libpython" || \
   ! test -f "$gate1_bundled_pip_wheel" || \
   test -L "$gate1_bundled_pip_wheel" || \
   test "$(/usr/bin/shasum -a 256 "$gate1_python" | /usr/bin/awk '{print $1}')" != \
     'f4cd716d4b54f205398bec6932cc59361b087494ca2ddb157a5e8631d4d6f863' || \
   test "$(/usr/bin/shasum -a 256 "$gate1_framework_binary" | /usr/bin/awk '{print $1}')" != \
     'a480e8293d5d904fd549783bedeccc218f1cf9c5776369a855945bdaee0d39ef' || \
   test "$(/usr/bin/shasum -a 256 "$gate1_libpython" | /usr/bin/awk '{print $1}')" != \
     'a480e8293d5d904fd549783bedeccc218f1cf9c5776369a855945bdaee0d39ef' || \
   test "$(/usr/bin/shasum -a 256 "$gate1_bundled_pip_wheel" | /usr/bin/awk '{print $1}')" != \
     '7ccf472345f20d35bdc9d1841ff5f313260c2c33fe417f48c30ac46cccabf5be'; then
  printf '%s\n' 'STOP_ENVIRONMENT_INTERPRETER_MISMATCH'
  exit 2
fi
```

然后建立一个不含 pip/setuptools 的空 venv，并且只通过签发的 `EXECUTION/NUMERICAL_REQUIREMENTS_V1.txt` 从 PyPI HTTPS index 安装三个 hash-locked binary wheel。安装器是 venv 之外、上面已单独核对 hash 的 python.org CPython bundled pip wheel；它只能经下面的 `-I -S -B -X pycache_prefix=/dev/null` 固定 zip-path/runpy bootstrap 加载，不会被安装进 venv，也不处理已有 `.pyc`、`.pth` 或 site customization。它仍不是数值环境的权威证明；第 3 节签发 preflight 对最终 installed tree、wheel metadata/native bytes、interpreter/OS build 和 exact parity 的重新核对才是权威证明。

```bash
gate1_venv="$gate1_custody_root/environment/venv"
gate1_venv_python="$gate1_venv/bin/python"
gate1_requirements="$gate1_package_root/EXECUTION/NUMERICAL_REQUIREMENTS_V1.txt"

if test -e "$gate1_venv" || test -L "$gate1_venv"; then
  printf '%s\n' 'STOP_ENVIRONMENT_ALREADY_EXISTS'
  exit 2
fi
if ! "$gate1_python" -I -S -B -X pycache_prefix=/dev/null \
     -m venv --without-pip "$gate1_venv" || \
   ! "$gate1_python" -I -S -B -X pycache_prefix=/dev/null -c '
import runpy
import sys
wheel = sys.argv[1]
sys.path.insert(0, wheel)
sys.argv = ["pip", *sys.argv[2:]]
runpy.run_module("pip", run_name="__main__")
' "$gate1_bundled_pip_wheel" \
     --isolated --python "$gate1_venv_python" install \
     --index-url 'https://pypi.org/simple' \
     --only-binary=:all: --require-hashes --no-compile --no-deps \
     --no-cache-dir --no-input --disable-pip-version-check \
     -r "$gate1_requirements"; then
  printf '%s\n' 'STOP_ENVIRONMENT_PREPARATION_FAILED'
  exit 2
fi

gate1_expected_site_entries='h5py
h5py-3.16.0.dist-info
numpy
numpy-2.1.3.dist-info
scipy
scipy-1.17.1.dist-info'
gate1_site_packages="$gate1_venv/lib/python3.12/site-packages"
gate1_observed_site_entries=$(/usr/bin/find "$gate1_site_packages" -mindepth 1 -maxdepth 1 \
  -exec /usr/bin/basename '{}' \; 2>/dev/null | LC_ALL=C /usr/bin/sort)
if test "$gate1_observed_site_entries" != "$gate1_expected_site_entries" || \
   /usr/bin/find "$gate1_venv" \( -name '__pycache__' -o -name '*.pyc' -o \
     -name '*.pth' -o -name 'sitecustomize.py' -o \
     -name 'usercustomize.py' \) -print -quit | /usr/bin/grep -q .; then
  printf '%s\n' 'STOP_ENVIRONMENT_INSTALLED_TREE_MISMATCH'
  exit 2
fi
if /usr/bin/env | /usr/bin/sed 's/=.*//' | LC_ALL=C /usr/bin/grep -E \
     '^(BLAS_|DYLD_|HDF5_|LAPACK_|NPY_|SCIPY_|MKL_|OPENBLAS_|OMP_|VECLIB_)' | \
   LC_ALL=C /usr/bin/grep -Ev \
     '^(MKL_NUM_THREADS|NUMEXPR_NUM_THREADS|OMP_NUM_THREADS|OPENBLAS_NUM_THREADS|VECLIB_MAXIMUM_THREADS)$' | \
   /usr/bin/grep -q .; then
  printf '%s\n' 'STOP_ENVIRONMENT_CONTROL_VARIABLE_PRESENT'
  exit 2
fi
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
if ! . "$gate1_venv/bin/activate"; then
  printf '%s\n' 'STOP_ENVIRONMENT_ACTIVATION_FAILED'
  exit 2
fi
```

不要运行普通的 `python -c 'import ...'`、`pip check`、notebook 或任何其他 post-install import；它们可能生成 `.pyc` 并使签发 tree 失配。不得在 venv 中安装 pip、setuptools、额外 distribution、`.pth`、`sitecustomize.py` 或 `usercustomize.py`。只允许下一节的 `-I -S -B -X pycache_prefix=/dev/null` 签发 bootstrap 导入这三个数值包。若任何锁定项不完全匹配，必须安全停止；不要修改运行器、runtime lock 或容差绕过检查。

所有 source/runner wrapper 都从自身 physical package path 推导唯一解释器 `$gate1_custody_root/environment/venv/bin/python`，不通过 `PATH` 查找 `python3`，也不调用可被 `PATH` 替换的 `dirname`。因此激活 venv 只是保管人操作便利，不是解释器选择授权；不要移动 `environment/venv`，不要用 PATH alias、shim 或其他 Python 替代这一固定解释器。

## 3. 强制执行签发的无数据 numerical preflight

必须在 `INPUTS/` 仍为空、任何外部 source cache 还没有被恢复或获取时，先运行包内唯一签发的 no-data numerical preflight 入口。该入口只核验冻结数值合同、隔离依赖加载和 fixed golden runtime lock；它不读取官方来源、cache、private state 或 outcomes，不写入 receipt/lock/state/OUTBOX，也不消耗两次 `advance` 计数。

必须按下面的精确顺序运行：隔离 static verifier 先 PASS，然后才以另一个 `-I -S -B -X pycache_prefix=/dev/null` 子进程运行签发 bootstrap。下面这一条完整命令只授权 `numerical_bootstrap.py preflight` 模式；不得直接运行 `numerical_preflight.py`，不得直接运行 `numerical_bootstrap.py runner` 或 `run_gate1.py`，不得用普通 site import、添加 phase 参数、保存或复用 preflight receipt：

```bash
"$gate1_venv_python" -I -S -B -X pycache_prefix=/dev/null \
  "$gate1_package_root/EXECUTION/verify_package_freeze.py" \
  --package-root "$gate1_package_root" || {
    printf '%s\n' 'STOP_PACKAGE_INTERNAL_FREEZE_FAILED'
    exit 2
  }

gate1_expected_preflight='{"code":"NUMERICAL_PREFLIGHT_PASS","environment_check":"PASS","implementation_check":"PASS","official_data_accessed":false,"parity_check":"PASS","preflight_protocol_id":"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821","result":"PASS"}'
gate1_environment_stop_bootstrap='{"code":"STOP_NUMERICAL_ENVIRONMENT","environment_check":"FAIL","implementation_check":"NOT_REACHED","official_data_accessed":false,"parity_check":"NOT_REACHED","preflight_protocol_id":"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821","result":"STOP"}'
gate1_environment_stop_initial='{"code":"STOP_NUMERICAL_ENVIRONMENT","environment_check":"FAIL","implementation_check":"PASS","official_data_accessed":false,"parity_check":"NOT_REACHED","preflight_protocol_id":"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821","result":"STOP"}'
gate1_environment_stop_post_parity='{"code":"STOP_NUMERICAL_ENVIRONMENT","environment_check":"FAIL","implementation_check":"PASS","official_data_accessed":false,"parity_check":"PASS","preflight_protocol_id":"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821","result":"STOP"}'
gate1_contract_stop_binding='{"code":"STOP_NUMERICAL_CONTRACT","environment_check":"NOT_REACHED","implementation_check":"FAIL","official_data_accessed":false,"parity_check":"NOT_REACHED","preflight_protocol_id":"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821","result":"STOP"}'
gate1_contract_stop_parity='{"code":"STOP_NUMERICAL_CONTRACT","environment_check":"PASS","implementation_check":"PASS","official_data_accessed":false,"parity_check":"FAIL","preflight_protocol_id":"LINCS_LJP_GATE1_NUMERICAL_PREFLIGHT_V1_20260821","result":"STOP"}'
gate1_preflight_sentinel='__LINCS_LJP_GATE1_PREFLIGHT_EXIT__'
gate1_expected_preflight_capture="${gate1_expected_preflight}
${gate1_preflight_sentinel}0"
gate1_preflight_capture=$(
  set +e
  "$gate1_venv_python" -I -S -B -X pycache_prefix=/dev/null \
    "$gate1_package_root/EXECUTION/numerical_bootstrap.py" preflight \
    --package-root "$gate1_package_root" 2>/dev/null
  gate1_preflight_status=$?
  printf '%s%s' "$gate1_preflight_sentinel" "$gate1_preflight_status"
)
if test "$gate1_preflight_capture" = "$gate1_expected_preflight_capture"; then
  printf '%s\n' "$gate1_expected_preflight"
elif test "$gate1_preflight_capture" = "${gate1_environment_stop_bootstrap}
${gate1_preflight_sentinel}2"; then
  printf '%s\n' "$gate1_environment_stop_bootstrap"
  exit 2
elif test "$gate1_preflight_capture" = "${gate1_environment_stop_initial}
${gate1_preflight_sentinel}2"; then
  printf '%s\n' "$gate1_environment_stop_initial"
  exit 2
elif test "$gate1_preflight_capture" = "${gate1_environment_stop_post_parity}
${gate1_preflight_sentinel}2"; then
  printf '%s\n' "$gate1_environment_stop_post_parity"
  exit 2
elif test "$gate1_preflight_capture" = "${gate1_contract_stop_binding}
${gate1_preflight_sentinel}2"; then
  printf '%s\n' "$gate1_contract_stop_binding"
  exit 2
elif test "$gate1_preflight_capture" = "${gate1_contract_stop_parity}
${gate1_preflight_sentinel}2"; then
  printf '%s\n' "$gate1_contract_stop_parity"
  exit 2
else
  printf '%s\n' 'STOP_NUMERICAL_PREFLIGHT_NOT_PASS'
  exit 2
fi
if /usr/bin/find "$gate1_venv" \( -name '__pycache__' -o -name '*.pyc' -o \
     -name '*.pth' -o -name 'sitecustomize.py' -o \
     -name 'usercustomize.py' \) -print -quit | /usr/bin/grep -q .; then
  printf '%s\n' 'STOP_ENVIRONMENT_POST_PREFLIGHT_TREE_MISMATCH'
  exit 2
fi
```

只有上述 PASS 一行完整 JSON、精确一个结尾换行且 exit 0 可以继续；内存中的 sentinel 使 shell 不会吞掉受验输出的结尾换行。五个签发的 canonical STOP 形态只在 exit 2 且整行字节精确匹配时，分别原样打印对应的固定安全 JSON 并立即停止，从而保留 `STOP_NUMERICAL_ENVIRONMENT` 与 `STOP_NUMERICAL_CONTRACT` 的公开分类。字段数、字段名、排序、值、大小写、结尾换行、额外 stdout 或 exit code 任一不同都不是已分类结果，只打印 aggregate `STOP_NUMERICAL_PREFLIGHT_NOT_PASS`。Stderr 始终丢弃，任何路径都不回显 traceback、loader 文本、本地路径或任意子进程原始输出。

| preflight 闭合结果 | 授权动作 |
|---|---|
| exit 0 且 stdout 精确等于上述 `NUMERICAL_PREFLIGHT_PASS` canonical JSON | 继续第 4 节；source wrapper 和每个 runner 入口仍会重新核验 |
| exit 2、canonical `STOP_NUMERICAL_ENVIRONMENT` | 立即停止；不准备来源、不调用 `advance`、不修复或重跑 |
| exit 2、canonical `STOP_NUMERICAL_CONTRACT` | 立即停止；不准备来源、不调用 `advance`、不修复或重跑 |
| 任何其他 exit code、非 canonical/多行输出、无输出或 static verifier 非 PASS | 闭合失败；立即停止，不准备来源或调用 `advance` |

任何 STOP、非零退出、非规范输出或 provenance/binding 不匹配都要立即停止，不恢复来源、不下载、不调用 `advance`、不修复或重跑。后续如获新授权，也必须使用全新 V1.5 custody root 和 venv。

V1.5 的两个 source wrapper 会在触及 cache 或 source bytes 前重新调用同一 preflight；唯一获授权的 `advance` 入口 `/bin/sh -p EXECUTION/run_gate1.sh advance` 也会在两次调用的 state/backend/source import 或 access 之前独立调用它。绝对 `/bin/sh -p` 入口屏蔽继承的 `BASH_ENV`/`ENV` startup hook，并阻止 `SHELLOPTS=xtrace` 与恶意 `PS4` 在首条脚本命令前执行；wrapper 又只调用 custody 内固定的 `environment/venv/bin/python`，不会执行 PATH 中伪造的 `python3` 或 `dirname`。`run_gate1.py` 及 bootstrap 的 runner mode 只属于签发 wrapper 的内部防御，不是保管人入口；`numerical_preflight.py` 也不是直接入口。这些重新验证是幂等、无写入的同一 fixed-golden 证明，不是额外 `advance`。

## 4. 准备六个官方来源和外部保管记录

严格按照 [SOURCE_DOWNLOADS.md](SOURCE_DOWNLOADS.md) 在两条来源准备路线中选择且只选择一条。只有第 3 节的签发 no-data preflight 已 PASS 才能调用任一 source wrapper；wrapper 自身还会在读取 cache/source 前重新验证。推荐路线使用 V1.5 签发 restoration helper 只读核验已经完整 PASS 的同一个 V1.2 外部 source cache；替代路线仅在没有该 cache 时使用 V1.5 签发 acquisition helper 和全新的 V1.5 外部 download cache。两类 cache 均必须位于 package root 和 custody root 外。不得从 V1.4 或更早的终态 custody、`INPUTS/`、runtime、OUTBOX 或 venv 复制任何内容。

Restoration 不存在 HOLD 或同 custody 重试：任何 STOP 都立即停止，不修复、不改用 download route、不调用 runner；后续如获授权也必须另建全新 V1.5 custody root 和 venv。Fresh-download route 只有明确 exit 75 acquisition HOLD 才允许在 `INPUTS/` 为空时继续同一全新 V1.5 cache；此时只重复 `SOURCE_DOWNLOADS.md` 标出的 helper invocation，不重复仅首次执行的 cache-nonexistence preflight。每次获准的 acquisition helper 续传调用仍会先幂等重验签发 numerical preflight。任何 STOP 均不可修复或重试。不要人工改名、移动或查看 cache 内容。

只有助手报告完整成功后，六个已验证来源才会安装到：

```text
LINCS_LJP_GATE1_YUFEI_V1_5_20260821/INPUTS/
```

不得解压 `.gz`，不得用编辑器、表格软件、notebook、预览器或自写脚本打开来源或 cache 内容。V1.5 只授权签发 no-data preflight 和两条签发来源助手路线，不授权 Gate 0 复用、任何旧 custody 复用、手工复制或自定义下载。这不改变六个来源的冻结身份或科学合同。

放置后做精确集合和权限检查：

```bash
gate1_input_files=(
  "$gate1_package_root/INPUTS/GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz"
  "$gate1_package_root/INPUTS/GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz"
  "$gate1_package_root/INPUTS/GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz"
  "$gate1_package_root/INPUTS/GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz"
  "$gate1_package_root/INPUTS/GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz"
  "$gate1_package_root/INPUTS/41467_2017_1383_MOESM5_ESM.txt"
)

gate1_input_set_status=PASS
test -d "$gate1_package_root/INPUTS" || gate1_input_set_status=FAIL
test ! -L "$gate1_package_root/INPUTS" || gate1_input_set_status=FAIL
gate1_input_entry_count=$(/usr/bin/find "$gate1_package_root/INPUTS" -mindepth 1 \
  -maxdepth 1 2>/dev/null | /usr/bin/wc -l | /usr/bin/tr -d ' ')
test "$gate1_input_entry_count" = '6' || gate1_input_set_status=FAIL
for gate1_input_file in "${gate1_input_files[@]}"; do
  test -f "$gate1_input_file" || gate1_input_set_status=FAIL
  test ! -L "$gate1_input_file" || gate1_input_set_status=FAIL
  gate1_input_link_count=$(/usr/bin/stat -f '%l' "$gate1_input_file" 2>/dev/null || printf '')
  test "$gate1_input_link_count" = '1' || gate1_input_set_status=FAIL
done
if test "$gate1_input_set_status" != 'PASS'; then
  printf '%s\n' 'STOP_INPUT_SET_INVALID'
  exit 2
fi
if ! /bin/chmod 700 "$gate1_package_root/INPUTS" || \
   ! /bin/chmod 600 "${gate1_input_files[@]}"; then
  printf '%s\n' 'STOP_INPUT_PERMISSION_FAILED'
  exit 2
fi
```

随后执行 [SOURCE_DOWNLOADS.md](SOURCE_DOWNLOADS.md) 中的 SHA-512、SHA-256 和适用 byte-size 核验。所有 hash 行必须显示 `OK`。

保管记录只复制到包外已经新建且仍为空的 `custody_records/`；不要编辑包内模板：

```bash
gate1_custody_records="$gate1_custody_root/custody_records"
if test -n "$(/usr/bin/find "$gate1_custody_records" -mindepth 1 -maxdepth 1 -print -quit)"; then
  printf '%s\n' 'STOP_CUSTODY_RECORD_DIRECTORY_NOT_EMPTY'
  exit 2
fi
if ! /bin/cp "$gate1_package_root/CUSTODY_DECLARATION_TEMPLATE.md" \
    "$gate1_custody_records/CUSTODY_DECLARATION.md" || \
   ! /bin/cp "$gate1_package_root/ACCESS_LOG_TEMPLATE.csv" \
    "$gate1_custody_records/ACCESS_LOG.csv" || \
   ! /bin/chmod 600 "$gate1_custody_records/CUSTODY_DECLARATION.md" \
    "$gate1_custody_records/ACCESS_LOG.csv"; then
  printf '%s\n' 'STOP_CUSTODY_RECORD_PREPARATION_FAILED'
  exit 2
fi
```

填写外部副本，但 `Package SHA-256` 一栏保持空白；匹配 sidecar 是 archive hash 的唯一记录。Access log 不写本地路径、来源内容或 scientific values。

本包的 prospective V2 estimand 固定为 `FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY`：105 components、105 direct IDs、4049 episodes。`X∩Z` 中无 M 的排除集只以安全 aggregate 记录：2 components、2 direct IDs、70 episodes、与 primary component/direct-ID overlap 均为 0，其中 cross-source candidate-inventory direct ID 为 1、signature-only direct ID 为 1。该排除集不分区、不授权 action/registry/sensitivity，也不返回 ID；`missing_only_generalization=NOT_CLAIMED`。这些边界冻结于任何 Gate 1 outcome access 之前。

## 5. 第一次调用：结构预检

确保同一 venv 已激活，然后只运行：

```bash
cd "$gate1_package_root"
/bin/sh -p EXECUTION/run_gate1.sh advance
```

| 第一次调用结果 | 下一步 |
|---|---|
| exit 0、`route=GO_STRUCTURAL_PREFLIGHT`、`return_index=1`、`terminal=false` | 立即执行第 6 节的第二次调用 |
| exit 0、`route=HOLD_STRUCTURAL_PREFLIGHT`、`return_index=1`、`terminal=false` | 不修复、不重跑；验证并返回 `RETURN_000001` |
| exit 0、结构 STOP、`return_index=1`、`terminal=true` | 不重跑；验证并返回 `RETURN_000001` |
| exit 2 | 没有可发送的新 return；保留目录，只告知 Bella 闭合错误码 |

结构报告中的 collective six-source FAIL sentinel 仅表示“精确六来源集合”谓词失败，例如出现额外文件或替换文件；它不表示六个逐文件 hash 全部失败。若来源缺失或不可读且尚未观察到相互矛盾，结构结果仍为 HOLD，不触发该 sentinel。不要据此人工检查文件内容。

第一次 route 只要不是 `GO_STRUCTURAL_PREFLIGHT`，本次 runner 调用即在 1 次处停止；不要执行第 6 节。HOLD 的 `terminal=false` 只描述 safe-return schema 的结构阶段状态，不授权修复、补输入或第二次调用。

## 6. 第二次调用：仅在结构 GO 后运行一次

```bash
cd "$gate1_package_root"
/bin/sh -p EXECUTION/run_gate1.sh advance
```

第二次调用自动完成 development、dual support、certification；只有内部 certification 通过时才自动进入 final。中间没有人工暂停或确认。正常闭合必须为 exit 0、`return_index=2`、`terminal=true`，并生成 `OUTBOX/RETURN_000002/`。

无论 route 是限定范围内的科学 PASS、HOLD 或 STOP，都不要再次运行。第二次调用已经耗尽精确上限 2；第三次永远禁止。若第二次调用 exit 2 或没有 `RETURN_000002`，不能把第一次的 `RETURN_000001` 当作完成结果发送；保留目录，只告知 Bella 闭合错误码。不得通过第三次调用尝试生成或修复 return。

## 7. 验证并返回

严格按 [RETURN_CHECKLIST.md](RETURN_CHECKLIST.md) 选择 `RETURN_000001` 或 `RETURN_000002`。只发送：

```text
LINCS_LJP_GATE1_SAFE_RETURN.zip
LINCS_LJP_GATE1_SAFE_RETURN.zip.sha256
```

不要发送来源、执行包、runtime、OUTBOX 全目录、保管记录、验证报告、终端全文或截图；也不要人工解压 safe return。

Runner `code=PASS` 与 archive validator `PASS` 都只代表技术闭合。只有经验证 return 中 `route=FINAL_PASS_COMPLETE_CASE_ONLY`、`detail=FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS` 且 `scientific_gate=FINAL_PASS` 才是上述 complete-case claim ceiling 内的科学 PASS。旧的 conditional observed-M robustness 路线、known-missing partition/action/registry/sensitivity 和 missing-only generalization 均不属于 V1.5 合同。Gate 1 return 收到并完成独立审计前，Science Advances 路线保持 `HOLD`；最终科学 PASS 也不自动保证投稿结果。
