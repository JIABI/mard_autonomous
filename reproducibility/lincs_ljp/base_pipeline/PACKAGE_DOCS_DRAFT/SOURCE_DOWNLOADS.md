# Gate 1 六个官方来源

本说明只用于主说明设置的全新 `LINCS_LJP_GATE1_YUFEI_V1_5_20260821` package root。不得读取或复用 V1.4 或更早终态 custody 的 `INPUTS/`、runtime、OUTBOX、venv、环境或状态；不得复制或改名 V1.4 目录作为 V1.5，也不得把来源、cache、环境或状态放回任何旧 custody。完成的 V1.2 外部 source cache 不是 custody state，只能由本说明的 V1.5 签发 restoration helper 只读核验。

调用本文任何 source wrapper 前，必须先按主说明运行签发的 no-data numerical preflight 并得到精确 PASS。每个 wrapper 还会先隔离核验 package static freeze，再以独立子进程幂等重验同一 fixed-golden preflight；只有 PASS 才会启动 helper。这两步都必须在 helper 枚举、读取或写入 cache/source bytes 之前完成，且不消耗 `advance` 计数。

两个 wrapper 都从自身 physical package path 推导固定的 `custody_root/environment/venv/bin/python`，不使用 `PATH` 中的 `python3` 或 `dirname`。必须保留主说明创建的精确 custody/venv 布局；激活其他环境或调整 PATH 不能替代该解释器。

`INPUTS/` 必须最终恰好包含下列六个普通文件。机器 hash 是身份判据；不要通过打开内容来判断文件是否正确。

## 冻结来源表

| Role | 精确文件名 | 冻结 hash | Byte size |
|---|---|---|---:|
| `LEVEL5_MATRIX` | `GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz` | SHA-512 `9d078903d3d028f37b0bae584c1afe48f5bab0082e61f6e542de471674c78946cff710132b8e95beb997a39dc2dd6442fdda0fbb1cc9b2399ef21cf636975c9f` | 5,365,179,698（传输检查；未冻结） |
| `GENE_ANNOTATION` | `GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz` | SHA-512 `b2df105ebf7a69799b23130d03b7da769bfd6ab83fd69cbb419c91c78ae069ae3e5d474e09d36e3ac4271f3b7fc56b24caaf1ac5ece9554ea7738b15535dfefd` | 216,692（传输检查；未冻结） |
| `SIGNATURE_METADATA` | `GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz` | SHA-256 `b78284478d62029f600d4397334c538d363123110affd2454bf0055bd0678e01`; SHA-512 `8d16dfc3a8fdfba572797f2519f9bc96b687c3666c78d386b53fc997164dd2a8ab5953c0b323795ec7f62de5de4ddbd0285e79f8be48487156479dc8ee0128c9` | 1,943,865（冻结） |
| `PERTURBAGEN_METADATA` | `GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz` | SHA-256 `000171e8ce17cb00a3e80a907d97f0bc4218077eb4cb2ac03f4e0f9f4f2e5493`; SHA-512 `b0df8aaa5653c581bd69a3dddd6eaa64e6296a70f40f50b1b80a2854abbee17a9d66e874dc00657c045be738df521f2e673115c1aae9f5972e820e88f0032ddc` | 82,376（冻结） |
| `CELL_METADATA` | `GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz` | SHA-256 `88c6ca5ff8bb3cf3af22c2eb8cbe769f9ae8e305a760959b18711877d730d61c`; SHA-512 `75b5d4cf9b6f3955bfe888ce22ae85134dd9fd053111c0f0d7b02298640269454267b0bdfcb2dc9ab562e0281b332703eb1d94337e57355945ccc3505b609b4a` | 2,528（冻结） |
| `GR_DATA2` | `41467_2017_1383_MOESM5_ESM.txt` | SHA-256 `ac74d5e002f9e8125bc544da09fc487ab8fd0521602f9dcf15bb1b674dc0572e` | 867,410（冻结） |

Matrix 与 gene annotation 的冻结合同只采用 exact filename + SHA-512，不把下载时观察到的 byte size 当作合同判据。

## 两条互斥的授权来源路线

严格选择且只选择一条路线：推荐路线 A 从已经完整 PASS 的外部 V1.2 source cache 只读恢复；仅在没有该 cache 时使用路线 B，在全新 V1.5 外部 cache 中重新下载。不授权手工 `curl`、自写 wrapper、浏览器下载、任何旧 custody 复用或人工 cache 复制。两条路线使用相同的六来源身份判据。

路线 B 中，五个 LINCS 文件使用官方 `ftp.ncbi.nlm.nih.gov` 的直接 HTTPS 路径；GR Data 2 使用 Nature Communications 官方补充材料 HTTPS 路径：

| Role | 签发助手使用的官方 HTTPS endpoint |
|---|---|
| `LEVEL5_MATRIX` | <https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz> |
| `GENE_ANNOTATION` | <https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz> |
| `SIGNATURE_METADATA` | <https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz> |
| `PERTURBAGEN_METADATA` | <https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz> |
| `CELL_METADATA` | <https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz> |
| `GR_DATA2` | <https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-017-01383-w/MediaObjects/41467_2017_1383_MOESM5_ESM.txt> |

### 路线 A（推荐）：只读恢复完成的 V1.2 外部 cache

`gate1_v12_source_cache` 必须指向 V1.2 acquisition 已报告 `SOURCE_ACQUISITION_PASS` 的同一个完成外部 cache，并且位于 V1.2、V1.3、V1.4、V1.5 custody root 和所有 issued package root 之外。不要打开、复制、改名、修复或修改 cache；不要指向任何 custody 或其 `INPUTS/`。`gate1_package_root/INPUTS/` 必须仍为空。

Helper 会在读取 cache entry 前拒绝路径中出现已知 V1.2/V1.3/V1.4/V1.5 issued-root 名称、`INPUTS`、`OUTBOX`、`.gate1_runtime`、`environment` 或 `custody_records` 的位置。不过，软件不能密码学识别一个被人工改名为任意名称的旧 custody；“所给路径确为原完成外部 V1.2 cache、不是改名 custody”仍是保管人的程序性声明。不得利用改名绕过该边界。

确认第 2 节建立的同一个 venv 仍已激活，然后只运行：

```bash
gate1_v12_source_cache="/absolute/path/to/completed_v1_2_external_source_cache"
/bin/sh -p "$gate1_package_root/SOURCE_RESTORATION/restore_v12_cache.sh" \
  --v12-cache "$gate1_v12_source_cache"
```

Restoration wrapper 会先核验 V1.5 static freeze，再以独立子进程运行签发 no-data preflight；只有两者 PASS 才启动 helper。Helper 随后以只读方式核验 V1.2 cache 的固定 protocol、manifest、exact-six names/sizes/hashes/permissions，并经同文件系统 staging 原子安装六来源。它不读取 V1.4 或任何其他 custody，也不修改 V1.2 cache。只按一行闭合 JSON 操作：

| 结果 | 授权的下一步 |
|---|---|
| exit 0、`status=PASS`、`code=SOURCE_RESTORATION_PASS`、`action=RUN_GATE1_ADVANCE`、`source_count=6` | 确认 exact-six 已原子安装，再执行下方独立机器核验。 |
| exit 2、`status=STOP`、`action=FRESH_V1_5_CUSTODY_REQUIRED` | 立即停止；不修复、不重试、不切换路线 B、不调用 runner。保留 V1.5 custody 和 V1.2 cache 不变，只告知 Bella 闭合 code；后续如获授权也必须另建全新 V1.5 custody root 和 venv。 |
| 其他退出码或输出形状 | 按不可恢复 STOP 处理，与上一行相同。 |

Restoration 没有 HOLD code，也没有在同一 V1.5 custody 中重试的授权。Wrapper 的 preflight 和 restoration 调用都不计入 runner 的两次 `advance`。

### 路线 B（仅无完成 V1.2 cache 时）：全新 V1.5 下载

`gate1_source_cache` 必须指向一个尚不存在的绝对路径，并且位于 issued package root 和 custody root 之外。助手自行创建权限为 `0700` 的 cache，并把 cache 中的普通文件保持为 `0600`。`gate1_package_root/INPUTS/` 必须仍是空目录。不得先尝试路线 A 再在同一 V1.5 custody 中切换路线 B。

确认第 2 节建立的同一个 venv 仍已激活。下面的 cache 路径设置与不存在检查是仅在第一次 helper 调用前执行的一次性 preflight；exit 75 后绝对不要重复这一段，因为可恢复 cache 此时已经存在：

```bash
gate1_source_cache="/absolute/path/to/new_v1_5_external_source_cache"
if test -e "$gate1_source_cache" || test -L "$gate1_source_cache"; then
  printf '%s\n' 'STOP_SOURCE_CACHE_ALREADY_EXISTS'
  exit 2
fi
```

下面才是精确、可重复的签发 helper invocation。第一次调用以及每次获准的 exit 75 续传都只运行这同一条命令，不把上面的一次性 nonexistence preflight 一起重跑，也不要再包一层自写下载脚本：

```bash
/bin/sh -p "$gate1_package_root/SOURCE_ACQUISITION/acquire_sources.sh" \
  --cache-dir "$gate1_source_cache"
```

签发入口会先再次核验 package static freeze，再以独立 `-I -S -B -X pycache_prefix=/dev/null` 子进程要求精确 preflight PASS；任一失败都会在枚举或创建 cache、枚举来源 bytes 或写入 `INPUTS/` 前闭合停止。助手只输出一行闭合 JSON。按退出码和其中的 `status`、`action` 操作：

| 结果 | 授权的下一步 |
|---|---|
| exit 0、`status=PASS`、`code=SOURCE_ACQUISITION_PASS`、`action=RUN_GATE1_ADVANCE` | 确认助手已经一次性安装 exact-six `INPUTS/`，再执行下方独立机器核验；核验通过前不得调用 runner。 |
| exit 75、`status=HOLD`、`action=RETRY_EXACT_COMMAND`，且 code 在下列八项 allowlist 中 | 确认 `INPUTS/` 仍为空；保留同一全新 V1.5 custody 和外部 cache，稍后只原样重输 helper invocation，不重复一次性 cache-nonexistence preflight。Wrapper 会幂等重验签发 numerical preflight。空间不足时只在 package 和 cache 外释放空间，不得改动 package 或 cache。 |
| exit 2、`status=STOP`、`action=FRESH_CUSTODY_AND_CACHE_REQUIRED` | 不修复、不续传、不安装、不调用 runner。保留 custody 与 cache，只告知 Bella 闭合 code；后续必须另建全新 custody、venv 和 cache。 |
| 其他退出码或输出形状 | 按不可恢复失败处理：不调用 runner，保留目录并只告知 Bella 观察到的闭合错误。 |

Exit 75 的 code allowlist 恰好为：

- `HOLD_SOURCE_TRANSFER_INCOMPLETE_LEVEL5_MATRIX`
- `HOLD_SOURCE_TRANSFER_INCOMPLETE_GENE_ANNOTATION`
- `HOLD_SOURCE_TRANSFER_INCOMPLETE_SIGNATURE_METADATA`
- `HOLD_SOURCE_TRANSFER_INCOMPLETE_PERTURBAGEN_METADATA`
- `HOLD_SOURCE_TRANSFER_INCOMPLETE_CELL_METADATA`
- `HOLD_SOURCE_TRANSFER_INCOMPLETE_GR_DATA2`
- `HOLD_SOURCE_CACHE_SPACE_INSUFFICIENT`
- `HOLD_SOURCE_DESTINATION_SPACE_INSUFFICIENT`

获取助手调用及上述 exit 75 后的原命令续传不计入 runner 的两次 `advance`。除这八个明确的 acquisition HOLD 外，任何助手调用都不得在同一 custody 中重跑。cache 只用于机器传输与身份核验：不得人工预览、解压、解码、导入、改名、移动、拼接或编辑，也不得放进 package root、custody records 或 safe return。

若安装阶段失败，即使 cache 中的六文件已经通过 hash，也必须按 exit 2 处理并使用全新 custody、venv 和 cache；不得人工把 cache 文件复制到 `INPUTS/`。

## 安装后的独立机器核验

助手 PASS 后在包根目录执行。以下命令只读取文件字节计算 hash，不显示数据内容。

```bash
cd "$gate1_package_root/INPUTS" || exit 2
gate1_source_verify_status=PASS

printf '%s  %s\n' \
  '9d078903d3d028f37b0bae584c1afe48f5bab0082e61f6e542de471674c78946cff710132b8e95beb997a39dc2dd6442fdda0fbb1cc9b2399ef21cf636975c9f' 'GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz' \
  'b2df105ebf7a69799b23130d03b7da769bfd6ab83fd69cbb419c91c78ae069ae3e5d474e09d36e3ac4271f3b7fc56b24caaf1ac5ece9554ea7738b15535dfefd' 'GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz' \
  '8d16dfc3a8fdfba572797f2519f9bc96b687c3666c78d386b53fc997164dd2a8ab5953c0b323795ec7f62de5de4ddbd0285e79f8be48487156479dc8ee0128c9' 'GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz' \
  'b0df8aaa5653c581bd69a3dddd6eaa64e6296a70f40f50b1b80a2854abbee17a9d66e874dc00657c045be738df521f2e673115c1aae9f5972e820e88f0032ddc' 'GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz' \
  '75b5d4cf9b6f3955bfe888ce22ae85134dd9fd053111c0f0d7b02298640269454267b0bdfcb2dc9ab562e0281b332703eb1d94337e57355945ccc3505b609b4a' 'GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz' \
  | /usr/bin/shasum -a 512 -c - || gate1_source_verify_status=FAIL

printf '%s  %s\n' \
  'b78284478d62029f600d4397334c538d363123110affd2454bf0055bd0678e01' 'GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz' \
  '000171e8ce17cb00a3e80a907d97f0bc4218077eb4cb2ac03f4e0f9f4f2e5493' 'GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz' \
  '88c6ca5ff8bb3cf3af22c2eb8cbe769f9ae8e305a760959b18711877d730d61c' 'GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz' \
  'ac74d5e002f9e8125bc544da09fc487ab8fd0521602f9dcf15bb1b674dc0572e' '41467_2017_1383_MOESM5_ESM.txt' \
  | /usr/bin/shasum -a 256 -c - || gate1_source_verify_status=FAIL

test "$(/usr/bin/stat -f '%z' 'GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz' 2>/dev/null || printf '')" = '1943865' || gate1_source_verify_status=FAIL
test "$(/usr/bin/stat -f '%z' 'GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz' 2>/dev/null || printf '')" = '82376' || gate1_source_verify_status=FAIL
test "$(/usr/bin/stat -f '%z' 'GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz' 2>/dev/null || printf '')" = '2528' || gate1_source_verify_status=FAIL
test "$(/usr/bin/stat -f '%z' '41467_2017_1383_MOESM5_ESM.txt' 2>/dev/null || printf '')" = '867410' || gate1_source_verify_status=FAIL

if test "$gate1_source_verify_status" != 'PASS'; then
  printf '%s\n' 'STOP_SOURCE_VERIFY_FAILED'
  exit 2
fi
```

所有 hash 行必须显示 `OK`，四个冻结 size 检查必须以退出码 0 结束。任一失败都不要改名、重压缩、编辑、重取或重装；不调用 runner，保留整个新 V1.5 custody 与外部 cache，并只告知 Bella `STOP_SOURCE_VERIFY_FAILED`。只有这一步和 README 的 exact-six/权限检查全部通过后，才能准备外部 custody records 并开始第一次 `advance`。
