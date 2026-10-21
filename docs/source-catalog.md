# 已分类原始数据入口

`catalog` 把已经分类、去重的原视频清单存成本机可查询的元数据索引，再按分类导出后续运行清单。视频保留在原位置。导入和导出都不下载、解码视频，也不启动预检或标注。

已有的 PostgreSQL 元数据库可以继续保留。本机 SQLite 是当前项目的工作镜像，完整源 JSONL 和导入批次哈希用于对账。SQLite 放本机磁盘；多机共享原视频可以继续使用 EFS。

## 冻结自己的数据批次

部署时先固定一份已分类、去重的原始视频清单。后续预检、几何标注和 Caption 从同一批次或其显式子集开始，保留原有分类和来源记录。具体数据集、批次 SHA-256 和运行状态属于现场配置，公开仓库不包含这些清单。

- 现场入口及原始清单位置可记录在 `artifacts/source-catalog/active.json`。
- 本机元数据镜像：`artifacts/source-catalog/catalog.sqlite`。
- 整批标注输入：`artifacts/source-catalog/sessions.jsonl`。
- 整批预检输入：`artifacts/source-catalog/precheck.jsonl`。

后续处理沿用已有 `video_id`、分类、去重和 TOS/EFS 来源记录。按分类或时长取子集时，也从这个固定批次导出并记录筛选条件。不要自动混入旧测试目录、历史下载或 benchmark 清单。

清理实验产物时，保留正式索引与清单、现用代码、必要回归，以及已有任务引用的文件。源码清理不代表可以删除其他项目、远端数据、运行中的任务或其依赖；操作前重新核对现场。

## 导入和查看

输入为每行一条记录的 JSONL，需包含已有 `video_id`、`key`、`source_uri`、`source_host`、`source_local_path`、`level1`、`level2`、`size_bytes` 和 `media_metadata.duration_sec`。`source_uri` 使用稳定的 `tos://bucket/key`，本地路径使用视频所在节点的绝对路径。

在项目根目录执行：

```bash
.venv/bin/python -m ego_pipeline catalog import \
  --manifest /absolute/private-data/selected.jsonl \
  --expected-sha256 FULL_JSONL_SHA256
.venv/bin/python -m ego_pipeline catalog summary
```

默认数据库是 `artifacts/source-catalog/catalog.sqlite`，每个子命令都可用 `--db /absolute/local-disk/catalog.sqlite` 指定。私有数据索引和生成清单放在已忽略的 `artifacts/`，不随源码提交。

批次 ID 就是原 JSONL 文件的完整 SHA-256。同一文件重复导入不会增加行数。新文件建立新批次，旧分类和源元数据仍可按批次查询。失败导入整体回滚，不会激活半批数据；默认查询最新成功导入的批次，也可用 `--import-id SHA256` 指定。

## 按分类选数

```bash
.venv/bin/python -m ego_pipeline catalog export \
  --import-id IMPORT_ID \
  --level1 居家 --level2 叠衣物 \
  --min-duration-sec 60 --max-duration-sec 1800 --limit 100 \
  --format sessions --output artifacts/source-catalog/household.sessions.jsonl
```

条件取交集，时长包含边界；按原对象 `key` 稳定排序，再截取数量。未设置条件时保留整批，不重新分类、不再次去重，也不额外排除短视频。

三种格式：

| 格式 | 用途 | 主要字段 |
| --- | --- | --- |
| `sessions` | 几何流水线 `run`，也可供独立 caption 使用 | `session_id=video_id`、`video_path=source_local_path`、原两级分类 `tags` |
| `precheck` | 原视频预检 | `source_id`、`video_path`、来源及分类 `provenance` |
| `raw` | 迁移、复核或再次入库 | 完整原始 JSON 对象 |

每份导出旁边都有 `输出文件名.catalog.json`，绑定批次、筛选条件和导出文件哈希。`sessions` 严格遵循现有 Session 契约，来源证据通过配套索引与数据库回查。已有输出或配套索引不会被覆盖。没有匹配记录时直接报错。

## 在视频所在机器执行

Mac 上导出的是远端路径清单。只有在实际挂载视频的节点核对后，才能确认那台机器可以读取这些文件：

```bash
python -m ego_pipeline catalog export --db /absolute/local-disk/catalog.sqlite \
  --format precheck --limit 10 --verify-local \
  --output /absolute/new-run/input.precheck.jsonl
```

`--verify-local` 检查全部选中文件是普通文件且大小与清单一致；任何一个失败，都不会留下新的运行清单。未启用时，导出结果明确标记 `local_verified=false`。大小核对不等于视频内容哈希校验，也不证明全片可解码。

`sample_fingerprint_sha256` 是少量抽帧的指纹，不能当作整视频 `source_sha256`。原有 CRC64、ETag、分类版本和去重信息均原样保留；正式运行时继续走已有完整源指纹与任务恢复逻辑。

已有分类、去重结论只说明素材选择结果。预检准入和标注质量仍由各自流程检查，目录导入不会自动生成通过结论。
