# Gate 1 包授权边界

## V1.5 技术修订边界

`PACKAGE_ISSUANCE.json` 与 `REVISION_CHAIN.json` 公开绑定正式 V1.4 archive SHA-256 `d5e6d994e14746c88f586f9d5246e896b63f8c2c4b49dd92c4a848fe017ae332` 及其终态 safe-return archive SHA-256 `92157334e5feb499212b672b8a37adc112e5e4598af7029c3404d06c4dc5ba04`。经独立验证的 safe return 以 `route=STOP_NUMERICAL_CONTRACT`、`scientific_gate=NOT_ASSESSED` 终态闭合，且 development、calibration、certification 和 final outcome access 全部为 `UNOPENED`。V1.4 classifier 把该失败闭合为不可区分的公开 route，因此正确证据边界是“精确直接原因未被 V1.4 区分”，而不是对任何具体 numerical cause 的推断。

V1.5 增加强制签发 no-data numerical preflight，并修正失败分类边界。每个获授权入口的顺序都是：先隔离核验 package static freeze，再以独立子进程执行幂等、无写入、不读数据的 fixed-golden preflight，最后才能启动 source helper 或 runner。所有签发 Python 入口统一使用 `-I -S -B -X pycache_prefix=/dev/null`，并只调用由 package physical path 推导的固定 `custody_root/environment/venv/bin/python`；禁止 PATH `python3`/`dirname`、旧 `.pyc`、`.pth` 或 site customization。Preflight 不使用持久化 receipt，不消耗 `advance` 计数。这是新的 prospective runner revision，不是 V1.4 custody 的修复、复制、改名或重跑，也不是数据失败或科学结果。冻结六来源、105-component complete-case estimand、数值算法、阈值和 claim ceiling 不变。Fresh-download helper 只更新 V1.5 package-root/preflight binding；restoration helper 重新签名但仍只读处理同一个完成的 V1.2 外部 cache。

V1.4 终态 custody 必须保持不变，不得再执行 `advance`，不得检查、修复、替换代码、复制、改名或复用；其中的 `INPUTS/`、runtime、OUTBOX、venv、环境和状态均不得迁移，也不得作为 V1.5 目录。V1.5 必须在从未存在的全新 custody root 和 venv 中开始。已经完整 PASS 的 V1.2 外部 source cache 不是 custody 或 runner state；它只能通过 V1.5 签发 restoration helper 以只读方式核验并恢复 exact-six 来源，不能人工查看、复制、修改或放入任何旧 custody。机器可读 revision chain 保留 V1→V1.1、V1.1→V1.2、V1.2→V1.3、V1.3→V1.4 和 V1.4→V1.5 五次记录。

## 本包授权的操作

Yufei 是本次 archival replay 的指定保管人。无需数据开发者再次确认，也无需第三方 broker。最终签发包只授权：

1. 在全新隔离目录中验包并建立全新环境；
2. 在 `INPUTS/` 为空时，只按主说明中完整的 fresh-venv `-I -S -B -X pycache_prefix=/dev/null` 命令运行 `numerical_bootstrap.py preflight --package-root ...`；只有精确 PASS 才能继续，且后续每个 source/runner wrapper 都会先做 static verify，再独立重执行同一 preflight；
3. 在以下两条来源准备路线中严格选择一条：
   - 通过 `/bin/sh -p SOURCE_RESTORATION/restore_v12_cache.sh --v12-cache ABSOLUTE_PATH`，从完成的 V1.2 外部 cache 只读核验并恢复六来源；
   - 如果没有可用的完成 V1.2 外部 cache，通过 `/bin/sh -p SOURCE_ACQUISITION/acquire_sources.sh --cache-dir ABSOLUTE_PATH` 在全新 V1.5 外部 cache 中下载六来源；
4. restoration 只允许一次，不存在 HOLD 或同 custody 重试；任何 STOP 都要求立即停止，且后续如获授权也必须另建全新 V1.5 custody root 和 venv；
5. download route 只在包内列明的八个 exit 75 acquisition HOLD 之一且 `INPUTS/` 为空时，允许只重复签发 helper invocation 继续同一 V1.5 download cache；仅首次执行的 cache-nonexistence preflight 不得重复，但 wrapper 仍必须幂等重验 numerical preflight；任何 STOP 都不可修复或重试；
6. 助手完整 PASS 后，由助手把 exact-six 单链接普通文件原子安装到 `INPUTS/`；
7. 使用唯一 runner 入口 `/bin/sh -p EXECUTION/run_gate1.sh advance`；`-p` 禁止继承的 `SHELLOPTS`/`PS4` 在首条脚本命令前执行，runner wrapper 随后会在 state/backend/source import 或 access 之前重执行签发 preflight，私有 hash-chain `advance` 调用计数的精确上限为 2；
8. 第一次 `advance` 执行结构预检；结构 HOLD 或 STOP 后不得执行第二次，HOLD 不是修复或重试点；
9. 仅在第一次 `GO_STRUCTURAL_PREFLIGHT` 后执行第二次相同调用；任何第三次调用均被禁止；
10. 由第二次调用自动完成 development、dual support、certification，并在内部 certification GO 后自动进入 final；
11. 返回最新 safe ZIP 和 matching SHA-256 sidecar。

签发 preflight、两种来源助手的调用以及 download route 的允许续传均不计入 runner 的两次 `advance` 授权。`numerical_bootstrap.py runner`、`run_gate1.py` 和 `numerical_preflight.py` 均不是保管人直接入口，只能由签发 wrapper 内部调用；直接调用不能替代或增加 `/bin/sh -p EXECUTION/run_gate1.sh advance` 的授权。对结构 HOLD/STOP 后的第二次或任何第三次误调用，runner 在 backend、source/outcome access 和新 return 之前纯拒绝，并保持 private state、ledger 和 OUTBOX 不变；该拒绝不构成重试授权。除主说明中精确签发的数值环境建立命令外，包不授权人工 source 下载或安装、数据预览、修复、重跑或从任何 custody 复制来源。它不接受人工选择 stage、partition、seed、threshold、rerun、repair 或 force。任何 runner 终态都结束本次执行。

## 签发层级

`PACKAGE_ISSUANCE.json` 与 `EXECUTION/PACKAGE_SHA256SUMS` 共同构成本包的外层签发边界。`EXECUTION/gate1model/SIGN.json` 记录模块作者的 `SIGN_MODULE`，同时刻意保持 `package_issuable=false`、`gate1_outcome_access_authorized=false` 和 `OUTER_PACKAGE_AUDIT_REQUIRED`；这些字段说明该模块不能脱离完整 runner 单独签发或授权结果访问，不与外层整包签发冲突，也不会被外层文件改写。

Allowlist 中的 `CALIBRATION_PRIMARY_OUTCOME_PREDICTION` scope 状态固定为 `RESERVED_INERT_NOT_MINTED_BY_ISSUED_BACKEND_NO_AUTHORIZATION_EFFECT`。正式 backend 不签发、不消费该 capability，它对访问授权和科学结论均无作用。

## 保管人可见与不可见内容

可以查看：

- 包的公开说明；
- 机器 hash 检查的 PASS/FAIL；
- `advance` 输出的闭合状态 JSON；
- safe return 的文件名和 sidecar 验证结果。

不得人工查看：

- 六个 `INPUTS/` 文件的内容；
- 完整或部分外部 source cache 内容；
- V1.4 或更早终态 custody 的任何内容；
- `.gate1_runtime/`、private artifacts、staging 或 quarantine；
- component membership、split、row map、action map、模型参数、预测、阈值或逐行 scientific values。

哈希、签发 preflight/source helper 的自动读取和 runner 的自动读取属于授权的机器操作，不等同于人工预览。No-data preflight 不枚举、读取或写入 `INPUTS/`、cache、private state 或 outcomes。Restoration helper 只读处理完成的 V1.2 外部 cache，不读取 V1.4 或更早 custody。无论采用哪条路线，cache 均位于 issued package root 和 custody root 外，不进入静态 package freeze、custody records 或 safe return。

结构 safe aggregate 中的 collective six-source FAIL sentinel 只表示精确六来源集合谓词失败，例如额外文件或替换文件；它不声称六个逐文件 hash 全部失败。缺失或不可读且尚未观察到矛盾时仍按 HOLD 处理，不触发该 sentinel。

## 返回边界

唯一可发送的运行产物是：

```text
LINCS_LJP_GATE1_SAFE_RETURN.zip
LINCS_LJP_GATE1_SAFE_RETURN.zip.sha256
```

Safe ZIP 采用固定四文件闭合 schema；source cache、custody declaration、access log 和 validation report 留在保管环境中。

## 科学与 Science Advances 边界

V1.4 的 `STOP_NUMERICAL_CONTRACT` 是在任何 scientific outcome 打开或评估之前的技术 STOP，不是官方数据失败、科学阴性结果，也不证明某个具体直接原因。V1.5 estimand 继续固定为 `FIXED_COMPLETE_CASE_105_COMPONENT_FRAME_ONLY`：105 components、105 direct IDs、4049 episodes。排除集只公开 aggregate：2 components、2 direct IDs、70 episodes、与 primary overlap 为 0、candidate-inventory direct ID 1、signature-only direct ID 1；不返回 ID，不分区，也不授权 action、registry 或 sensitivity，`missing_only_generalization=NOT_CLAIMED`。V1.5 的结构 GO 不是科学 PASS；只有 `FINAL_PASS_COMPLETE_CASE_ONLY` / `FINAL_PRIMARY_COMPLETE_CASE_GATES_PASS` 才是该 claim ceiling 内的成功。它不建立 missingness robustness、transportability、完整原生 AFA、部署政策安全性、外部独立复现或算法优越性。Science Advances 路线在收到并审计新 safe return 后仍保持 `HOLD`，Gate 1 包本身不承诺投稿结论。
