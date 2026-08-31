# LINCS–LJP Gate 1 保管声明

填写后的声明副本由指定保管人留存在独立 `custody_records/` 中。包内模板保持不变；副本不放回运行包，也不随 safe return 发出。

## 基本信息

- Custodian: Yufei Wang
- Package archive: `LINCS_LJP_GATE1_YUFEI_V1_5_20260821.zip`
- Package SHA-256: ______________________________（保持空白；以外部 matching sidecar 为唯一记录）
- Isolated V1.5 custody directory: ______________________________
- Source preparation route（只选一项）: `V1.2_CACHE_RESTORATION` / `FRESH_V1.5_DOWNLOAD`
- External source cache directory: ______________________________
- Machine / OS: ______________________________
- UTC start time: ______________________________

## 开始前确认

- [ ] 我在全新目录中解压了已通过 SHA-256 sidecar 验证的 V1.5 签发包。
- [ ] 我没有检查、修复、重跑、复制、改名或复用先前 V1.4 终态 custody。本记录对应从未存在的全新 V1.5 custody root 和 venv。
- [ ] 我没有从 V1.4 或更早 custody 的 `INPUTS/`、runtime、OUTBOX、venv 或任何其他目录复制文件或状态。
- [ ] 我理解完成的 V1.2 外部 source cache 与 V1.4 custody 是不同保管对象；只有 V1.5 签发 restoration helper 可以只读核验并从该 cache 原子安装六来源。
- [ ] 我在建立 venv 前核对了 macOS 14.7.6 build 23H626 / Darwin 23.6.0 T8103、python.org CPython 3.12.0 executable/framework/libpython 及 bundled pip wheel 的精确签发 hash。
- [ ] 我使用 `venv --without-pip` 建立全新 venv，只按签发 requirements 安装了三个 hash-locked binary wheel；venv 最终只有六个允许的 site-package roots，没有 pip、setuptools、`.pyc`、`.pth` 或 site/user customization。
- [ ] 我只使用 `-I -S -B -X pycache_prefix=/dev/null` 签发 Python 入口，安装后没有运行普通 import 或 `pip check`；完整环境由签发 runtime lock 和 exact parity 机械核验。
- [ ] 我保留了固定 `custody_root/environment/venv/bin/python` 布局；source/runner 均通过 `/bin/sh -p` 签发入口调用该解释器，没有使用 PATH Python、PATH `dirname`、普通 `/bin/sh` 或 `bash` 替代。
- [ ] 我在 `INPUTS/` 仍为空时执行了签发 no-data numerical preflight，并且只在精确 PASS 后开始来源准备；该 preflight 未写入状态也不计入 `advance`。
- [ ] 我只选择以下一条互斥来源路线：通过 V1.5 签发 restoration helper 使用已完成的同一个 V1.2 外部 cache；或者通过 V1.5 签发 acquisition helper 建立全新的 V1.5 外部下载 cache。
- [ ] 助手报告 PASS 前，`INPUTS/` 始终为空且我没有调用 runner；PASS 后 `INPUTS/` 恰好包含六个精确命名、通过冻结身份核验的单链接普通文件。
- [ ] 我没有人工预览、搜索、编辑、解压、解码或导入任何 source cache 或输入内容，也没有使用表格软件、notebook 或自写脚本读取它们。

## 来源准备记录

| Numerical preflight 调用 | UTC 时间 | 退出码 | 闭合 code | protocol/fixed-golden runtime-lock ID | `INPUTS/` 状态 | 下一步 |
|---|---|---:|---|---|---|---|
| 首次必须的 no-data preflight |  |  |  |  |  |  |

| 助手调用 | UTC 时间 | 路线 | 退出码 | 闭合 code | `INPUTS/` 状态 | 下一步 |
|---|---|---|---:|---|---|---|
| restoration 或第一次 acquisition |  |  |  |  |  |  |
| acquisition exit 75 后相同命令续传（仅下载路线，如有） |  |  |  |  |  |  |

## 调用记录

| 调用 | UTC 时间 | 退出码 | public result | public code | stage | 安全 route | terminal | return index |
|---|---|---:|---|---|---|---|---|---:|
| 第一次 `advance`（结构） |  |  |  |  |  |  |  |  |
| 第二次 `advance`（仅结构 GO 后） |  |  |  |  |  |  |  |  |

## 结束确认

- [ ] 第一次调用使用的唯一 runner 入口是 `/bin/sh -p EXECUTION/run_gate1.sh advance`。
- [ ] 签发 numerical preflight、来源 restoration、acquisition 或允许的 acquisition 续传均不计入两次 `advance`；每个 source wrapper 都在触及 cache/source 前幂等重验 preflight，我只在助手 PASS 并完成 exact-six 安装后才第一次调用 runner。
- [ ] Restoration 没有 HOLD 或重试授权；任何 restoration STOP 后我没有重试、修复或调用 runner，并知悉后续如获授权也必须另建全新 V1.5 custody root 和 venv。
- [ ] Download 路线只有明确 exit 75 acquisition HOLD 才允许在 `INPUTS/` 为空时续传同一全新 V1.5 cache；我只重复签发 helper invocation，没有重复仅首次执行的 cache-nonexistence preflight；任何 STOP 后没有重试、修复或调用 runner。
- [ ] 只有第一次 route 为 `GO_STRUCTURAL_PREFLIGHT` 时，我才执行了第二次相同命令。
- [ ] 第一次结构 HOLD 或 STOP 后我没有执行第二次；HOLD 的 `terminal=false` 没有被当作修复或重试授权。
- [ ] `advance` 的精确上限为 2；我没有执行第三次。任何被拒绝的误调用都没有被当作生成、替换或修复 return 的授权。
- [ ] 我没有选择 stage、partition、seed、threshold、rerun、repair 或 force 参数。
- [ ] 若出现终态，我没有重跑或修改输入、环境、runner、validator、runtime 或 OUTBOX。
- [ ] 我没有打开 `.gate1_runtime/`、private artifacts、staging、quarantine、source cache 或输入内容。
- [ ] 我仅机器验证并返回最新的 `LINCS_LJP_GATE1_SAFE_RETURN.zip` 及其 `.sha256` sidecar。
- [ ] 我没有返回来源文件、source cache、私有标识、逐行值、custody records、验证报告或其他附件。

UTC completion time: ______________________________

Custodian signature: ______________________________

Date: ______________________________
