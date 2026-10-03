# 长视频：公共准备与独立训练片段

这个模式把长视频变成可并行的独立训练片段。原 MP4 保留，每片只记录源帧区间，不批量转码；模型沿用当前本地 GeoCalib、DROID、WiLoR 和字幕服务。默认仍是原来的整视频模式。

## 开启方式

在**已验证的真实模型配置**中加入以下配置；其余模型路径、权重、资源及服务参数沿用原配置：

```yaml
scheduler: streaming
long_video:
  enabled: true
  target_s: 120
  max_s: 300
  hand_chunk_s: 15
  max_split_depth: 2
  source_slots: 2
  motion_precheck:
    enabled: true
```

```bash
python -m ego_pipeline run --manifest original-videos.jsonl --config long-video.yaml --output /path/to/new-run
python -m ego_pipeline report --run-dir /path/to/new-run --output /path/to/report
```

`configs/h20-research.yaml` 是旧占位模板，不是实测生产配方。新模式首版只支持单目、本机多卡，不接跨机会话租约，不修改旧账本。不同镜头配置应在清单中作为独立源视频；每个源对应一个标定组。有已知标定时优先使用，否则原视频估计一次并供片段共享。

## 数据和坐标约定

每个源视频只进行一次内容指纹计算、缓存准备、完整 PTS 索引和标定。源字幕窗口独立推进，每个窗口只算一次，片段仅依赖与自己相交的窗口。GPU 模型在整个运行中持续接片段，不按固定批次反复启动。

片段按源 PTS（视频原始时间戳）切分，默认120秒、最长300秒；变帧率按实际时间选边界，尾帧不丢。手部内部按约15秒切任务，随后在整个训练片段上做时序处理，手任务边界不会重置滤波。

相机模型接收片内从0开始的帧号；解码器使用源偏移定位原文件，输出仍保留源 PTS。每片完整、独立运行 DROID，不改变它必须覆盖完整输入序列的检查。各片的原点、方向和相对尺度独立，**不能跨片相加位移，也不能直接拼成连续世界轨迹**。世界手坐标仍受原有尺度契约约束，没有共同尺度就保持不可用。

产物增加 `clip_id`、`source_id`、`source_frame_indices` 和 `coordinate_scope=independent_clip`；57D布局不变。`provenance.json` 保存源指纹、帧区间、标定组、父子重切关系和切分原因。`source-plans/` 保存各源的切片计划及预检记录。

字幕始终以源时间轴合并，再裁到片段边界；`source_action_ids` 保留来源动作身份，`source_interval_s` 和 `clipped_by_clip` 标明裁切，不能把两片上的同一动作计为两次。细粒度字幕沿用20秒窗口、2秒重叠、2fps。回放页和可选叠加视频支持直接定位原 MP4 中的片段，并标注独立坐标。

## 预检与异常

预检复用索引解码遍历，对每帧做低清灰度变化统计，输出 `keep/static_candidate/uncertain`。连续低运动达到20秒才成为静止候选；局部变化会保留，低纹理等不可靠区间标不确定。它不能证明片段没有训练价值：持握、等待、微小动作都可能有意义。当前所有区间照常处理，原文件不删除，排除时长恒为0。

`droid_buffer_capacity` 会保留原失败尝试，再按源时间二等分，最多两层；子片使用新身份。`droid_insufficient_keyframes` 不继续切小、不反复重试。已派任务自然完成，未派任务停止；其他片段继续推进。最终源状态区分成功、部分成功、失败、未完成和未启动。已被子片取代的失败仍留在账本中，但不重复统计成功视频时长。

截止时未完成的工作不会写成成功。模型进程的硬超时和清理由原有实验监督器负责；本地线程调试不能替代 Linux 进程监督。中断时可能保留缓存供审计，不能在工作进程尚未退出时强删。

## 默认关闭的候选

这些配置加到对应实际模型后端配置中；若使用 `resident_command`，应修改其冻结的模型桥接配置，而不是只改外层命令。

- GeoCalib：`sampled_seek: true`，按原索引定位选中的帧，同一解码环境核验 PTS。短视频可能因反复打开容器变慢。
- DROID：`prepared_frame_cache: true`，另提供已存在的节点本地目录 `prepared_frame_cache_dir`。默认内存256MiB、总载荷上限8GiB，可用 `prepared_frame_cache_memory_bytes/prepared_frame_cache_max_bytes` 调整。只缓存本请求第一次缩放后的 uint8 输入及内参；第二遍重放；成功和异常均清理。达到上限明确报错，不丢帧。
- WiLoR：`crop_identity_candidate: true` 配合 `crop_inplace_candidate: true`，后者复用正半径 Gaussian 输出数组。只在审计通过的依赖版本/编译扩展上可用；两项默认关闭，不能在未通过质量和整链路验证时直接推广。

时序多项式拟合系数按设计矩阵的完整字节缓存，最多1024项；低命中时自动停止缓存，不四舍五入时间，不改窗口或滤波语义。

GPU分析使用独立工具，不进入生产路径：

```bash
python scripts/profile_wilor_gpu.py --request fixed-600-frame-request.json --config hands-model.json --output /path/to/new-profile
```

它输出CPU/CUDA轨迹、显存和命名阶段；模型加载单列。分析器本身影响速度，结果明确不能用于吞吐倍率。

粗字幕也是独立研究工具，默认只准备；显式 `--execute` 才访问已有的本机服务，不启动外部模型：

```bash
python scripts/benchmark_coarse_caption.py --index /path/to/index.json --caption-config caption.json --output /path/to/new-coarse-run
```

粗窗口默认240秒、20秒重叠、0.2fps，最多64张图；输出粗任务最长900秒，不用它代替细动作标签。新增调用和失败时间均单列，尚不默认接入几何调度。

## 实验与验收

```bash
python scripts/benchmark_long_video.py prepare --base verified-config.json --manifest original-videos.jsonl --root /path/to/new-experiment --dry-run
```

去掉 `--dry-run` 才写独立配方。可传 `--candidate` 指定候选配置，以及已有监督器的 `--driver-template`、`--service-template`；不提供候选时ABBA只是基线重复，不能宣布优化获胜。

默认64物理核、balanced-numa、进程THP-off。`--phase-manifests` 可读取一个JSON对象，键为 `baseline/segment_sweep/execution_abba/long_run`，值为该阶段的清单路径；同阶段全部轮次使用同一清单。可以用较短原片诊断、30分钟以上原片长跑，不能跨阶段直接比较倍率。原片只需可读，支持EFS路径；prepare不预复制，运行中的本地缓存准备计入总耗时。

配方分为整片基线、60/120/300秒切片扫描、固定120秒的A1/B1/B2/A2，以及长视频持续验证。切片长度变化属于算法语义变化；只有固定分片、同质量和同工作量的交替实验才能评估工程提速。

每轮时间上限不能保证处理完整长片。超时、部分产出和失败如实保留，不能据此晋级。运行记录单列源指纹/缓存准备、排队、各算子耗时、首片延迟及最后一次片段入队后的拖尾时间；模型加载和细分推理计时沿用后端metrics，未观测项不填成0。峰值内存和整机卡时由监督器资源记录核验，不能把任务资源预约时长当作全部实际成本。

`run --root ... --recipe ...` 显式启动对应一轮；启动前要求 GPU 没有其他计算进程。工具不停止或接管其他任务。第一次预留开始不可重置的4小时总墙钟，阶段预算为30/40/60/90/20分钟，全部等待、失败、启动和清理计入成本。各轮目录和预算不能覆盖。

质量验收先检查源帧/PTS/像素映射、固定内参原始手部数组、57D上游重建、跨片断段和恢复。速度比较要求同片段清单的两个配对都更快、中位总耗时至少降低5%、收益超过基线自身波动且质量通过，否则保持候选关闭。源准备失败、结果缓存、合成输入和提前截止都单独标记，不能当作稳定生产产能。

本页说明接口与复现方式。实际试验数字、失败成本和最新结论只维护 `docs/OPTIMIZATION_LOG.md`。
