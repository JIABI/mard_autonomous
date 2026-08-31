# Gate 1 安全返回检查表

本检查表只适用于全新 `LINCS_LJP_GATE1_YUFEI_V1_5_20260821` custody root 生成的 return。不得从 V1.4 或更早终态 custody、复制或改名的旧目录或任何先前 OUTBOX 选择、复制或发送内容。

## 选择最新 return

- [ ] 如果第一次调用为结构 HOLD 或 STOP 且已生成 safe return，选择 `OUTBOX/RETURN_000001/` 并停止；不要执行第二次 `advance`。HOLD 的 `terminal=false` 不授权修复或重试。
- [ ] 如果第一次结构 GO 且第二次调用正常生成 return，选择 `OUTBOX/RETURN_000002/`。
- [ ] 如果第二次调用退出码为 2 或未生成 `RETURN_000002/`，不发送先前的 structural `RETURN_000001/`；保留目录并只告知 Bella 闭合错误码。
- [ ] 不把两个 return 混在一起；只在上述可返回条件下选择相应的最新版本。
- [ ] 若终端显示 `terminal=true`，不再运行 `advance`。
- [ ] `advance` 的精确上限是 2；任何第三次调用都被禁止。HOLD/STOP 后的第二次或任何第三次误调用只会被纯拒绝，不生成新 return，也不授权再次尝试。

## 机器验证

先根据调用分支设置唯一允许的 return 路径。第一次为结构 HOLD 或 STOP 且正常生成 safe return、并且没有执行第二次调用时，只能使用：

```bash
gate1_latest_return="$gate1_package_root/OUTBOX/RETURN_000001"
```

第一次结构 GO 且第二次正常闭合时，只能使用：

```bash
gate1_latest_return="$gate1_package_root/OUTBOX/RETURN_000002"
```

然后执行以下完全相同的机器验证，并把报告写到包外：

```bash
gate1_custody_records="$gate1_custody_root/custody_records"
gate1_venv_python="$gate1_custody_root/environment/venv/bin/python"

if ! test -d "$gate1_latest_return" || test -L "$gate1_latest_return"; then
  printf '%s\n' 'STOP_SAFE_RETURN_DIRECTORY_INVALID'
  exit 2
fi

cd "$gate1_latest_return"
/usr/bin/shasum -a 256 -c LINCS_LJP_GATE1_SAFE_RETURN.zip.sha256 || {
  printf '%s\n' 'STOP_SAFE_RETURN_SHA256_FAILED'
  exit 2
}

"$gate1_venv_python" -I -S -B -X pycache_prefix=/dev/null -c '
import runpy
import sys
from pathlib import Path
script = Path(sys.argv[1]).resolve(strict=True)
sys.argv = [str(script), *sys.argv[2:]]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
' "$gate1_package_root/RETURN_CONTRACT/validate_return_archive.py" \
  "$gate1_latest_return/LINCS_LJP_GATE1_SAFE_RETURN.zip" \
  --report "$gate1_custody_records/VALIDATION_REPORT.json" || {
    printf '%s\n' 'STOP_SAFE_RETURN_VALIDATION_FAILED'
    exit 2
  }
```

- [ ] Sidecar 检查显示 `OK`。
- [ ] Archive validator 退出码为 0。
- [ ] `VALIDATION_REPORT.json` 保存在包外且不发送。

任一检查非 `OK`、退出码非 0 或打印上述 STOP code 时：两个附件都不发送，不重跑，不手工解压 safe ZIP，也不尝试修复。保留整个目录，只告知 Bella 对应的闭合错误码。

## 只发送两个文件

- [ ] `LINCS_LJP_GATE1_SAFE_RETURN.zip`
- [ ] `LINCS_LJP_GATE1_SAFE_RETURN.zip.sha256`

不要发送或额外压缩以下内容：

- `RETURN/` 目录中的展开文件；
- `INPUTS/`、外部 source cache 或任何官方来源；
- `.gate1_runtime/`、artifacts、staging、quarantine 或完整 `OUTBOX/`；
- 执行包、venv、缓存、custody declaration、access log 或 validation report；
- 截图、终端全文或人工结果摘要。

无需人工打开 safe ZIP。Runner 的 `code=PASS` 与 validator `PASS` 只表示技术执行和安全返回验证成功；它们不是科学 PASS。只有独立审计确认 `route=FINAL_PASS_COMPLETE_CASE_ONLY`、`detail=FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS` 与 `scientific_gate=FINAL_PASS` 时，才是固定 105-component complete-case claim ceiling 内的成功；missing-only generalization 不在授权范围。若没有生成 safe ZIP，只保留目录不动并告知 Bella 终端显示的闭合错误码，不发送任何其他运行文件。
