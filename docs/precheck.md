# 原始视频技术检查与量化

新链路只有“技术检查＋数值观测”。不运行前置手模型或语义模型，不判断有没有手、手小不小、遮挡、动作价值或质量等级。画面数值不决定送标资格；技术可处理性与指标计算状态分开。

## 运行

```bash
python -m pip install -e '.[precheck]'
ego-pipeline precheck --manifest artifacts/source-catalog/precheck.jsonl \
  --config configs/precheck-v2.yaml --output /data/raw-metrics
```

正式来源默认取活动 source catalog 的14,664条原视频或明确导出的子集。沿用 `video_id`、分类、导入批次和来源，抽帧指纹不是整视频SHA-256。

当前配置只接受 `ego.precheck.v2`、`technical_only`。旧内容判断配置已移除，必须迁移，不能作为新运行或新提交凭据。`configs/precheck.yaml` 与 v2示例采用同一新语义。

## 保留的事实

- 全量技术扫描：文件身份、大小、完整解码、真实PTS/time_base、源帧号与持续时间、尺寸及时间缺口。
- 每秒实际采样帧：亮度均值/标准差、暗亮像素占比、拉普拉斯方差、压缩网格边界差。暗亮像素定义为25/245；清晰度最长边640；记录实际计算尺寸与方法。
- 连续帧：最长边160的灰度帧差、时间差和两端源身份，不将小帧差定性成冻结或静止。
- 数值失败/缺测：记录原因和覆盖，不填零，不影响其他可计算项，也不影响技术可处理区间。

抽样值只描述实测帧，不能把两个采样点之间都当作已观察。指标附单位、版本、分母和计算状态，方法参数不等于质量阈值。

## 产物与验真

不可变批次保存源报告、完整frame timeline、量化明细及配置/方法身份。数值用Parquet保存，索引用于定位源帧。技术通过清单只说明输入可处理，不证明画面、姿态或语义正确。

保留整视频SHA-256、检查前后源变化验证、当前快照、用途验真、父子区间边界及提交账本。观测配方与技术策略分别标识；改筛选阈值不会触发视频重解码。

```bash
ego-pipeline precheck-verify --manifest /data/raw-metrics/runs/BATCH/accepted.handpose.jsonl \
  --route handpose --config configs/precheck-v2.yaml
```

`precheck-dispatch` 仍是显式执行命令，使用技术清单及持久化账本防重复；量化查询和导出不会启动标注，不改变派发资格。已有任务账本与正式标注不因清理旧质检而删除。

## 全库持续执行

`scripts/run_catalog_batch.py` 用来边扫描、边送标。默认核对正式导入批次的 14,664 条视频，每个来源各有一份不可变扫描快照，不累计重写或重验此前全部来源。`scripts/run_precheck_batch.py` 仍是固定 20 条的小批入口，不能直接用于全库。

```bash
python scripts/run_catalog_batch.py \
  --manifest artifacts/source-catalog/precheck.jsonl \
  --config /data/configs/precheck-technical-enforce.yaml \
  --geometry-config /data/configs/geometry.json \
  --caption-config /data/configs/caption.json \
  --protected-sources /data/inputs/protected-completed-sources.json \
  --dispatch-output /data/existing-dispatch \
  --output /data/catalog-run --workers 4 --max-annotation-workers 2 \
  --min-free-gb 200 --execute
```

输入、配置和保护证明必须放在本轮输出目录之外。配置使用当前 `technical_only` 和 `mode: enforce`；这里的 enforce 只执行来源、解码和时间轴检查。缺少 `--execute` 时只显示计划，不开始计算或提交。

必须沿用已经核对的本地派发账本。已有运行、完成和真实失败区间继续占位，不能换空账本绕过去重。另一个账本里已经完成的原片，可用附证据文件摘要的保护清单明确保留；新版扫描的整片 SHA 一致后才跳过相应用途，不写虚假的 complete 任务。

`source-ledger.sqlite` 保存逐源进度，`batch-state.json` 保存轻量汇总。磁盘不足时暂停新增扫描、预留和启动；正在完成的扫描仍会保存结果。创建输出目录下的 `STOP` 会停止新增工作并等待在途扫描落盘，不取消已经启动的标注。恢复时用相同清单和配置重新执行，先核验已有来源和提交证据。

两路标注目前各最多运行一个派发进程，几何内部再按 streaming 配置使用 GPU。扫描完成、标注任务完成、整条原视频覆盖和后量化完成分别统计；不能把任务已登记或单个区间成功算成原片全部完成。失败和失效任务保留原因，使用显式 retry 流程处理。

完整 Handpose 提交可由 `scripts/run_catalog_hand_qc.py` 持续消费，调用提交验真器后计算新版 v4 数值。它只读标注，不生成质量等级或训练 mask；用固定预检配置路径和摘要限定消费范围，旧配置不能被重新解释为新版准入。

## 工作台与联合选数

```bash
ego-pipeline precheck-web --run-dir /data/raw-metrics --hand-qc-dir /data/hand-metrics --port 8766
```

打开统一工作台，`/metrics` 为量化条件选数。支持固定初筛/标注后批次、视频汇总与帧级AND条件、显式缺测查询，导出视频及原始帧/连续区间清单。没有默认阈值、质量档或自动mask。

联合查询按导入批次、原视频ID、完整源SHA关联。帧级再核对源帧号和PTS；raw稀疏值不向后填充。来源不匹配拒绝关联，缺测默认不满足数值条件。输出绑定批次、方法、条件与来源摘要，不剪原片。

## 退役与保留

旧手模型、前置语义、内容审核、自动加密、质量阈值评估及其执行入口已删除。旧raw和旧hand-qc结果按用户本轮要求清理，不保留旧报告兼容；已清理链接明确报不存在/已清理，不自动跳到新批次。

原始视频、source catalog、正式手姿/相机/Caption标注、模型环境和必要来源/提交记录保留。清理仅针对当前本地项目，远端部署与任务状态需另行现场核验。
