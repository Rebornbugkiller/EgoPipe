# 长视频：公共准备与独立训练片段

这个模式把长视频变成可并行的独立训练片段。原 MP4 保留，每片只记录源帧区间，不批量转码；模型沿用当前本地 GeoCalib、DROID 和 WiLoR 服务。默认仍是原来的整视频模式。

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
  source_prepare_ahead: 0
  motion_precheck:
    enabled: true
```

```bash
python -m ego_pipeline run --manifest original-videos.jsonl --config long-video.yaml --output /path/to/new-run
python -m ego_pipeline report --run-dir /path/to/new-run --output /path/to/report
```

现场配置可从 `configs/production-2gpu.json.template` 准备，再按已核验的模型与硬件调整；固定版本的启动方式见[部署说明](../deploy/README.md)。默认路径支持单目、本机多卡，不修改旧账本；实验性整片段跨机租约见下文。不同镜头配置应在清单中作为独立源视频；每个源对应一个标定组。有已知标定时优先使用，否则原视频估计一次并供片段共享。

## 数据和坐标约定

每个源视频只进行一次内容指纹计算、缓存准备、完整 PTS 索引和标定。GPU 模型在整个运行中持续接片段，不按固定批次反复启动。

`source_prepare_ahead` 默认是 `0`，可设为 `1`：在 `source_slots` 个正式源之外，最多提前准备一个源的指纹、本地缓存和索引。预备源不会标定，也不会发布片段；正式源全部片段收口后，按接纳顺序晋升预备源。总在途任务数、CPU 预算和 GPU 槽数仍受原限制，全部槽忙时预备任务也会等待。缓存最多额外保留一个源，适合测试视频切换时的索引空档；开启不代表已经证明提速。

运行记录的 `source_admissions` 区分准备开始与正式接纳时间，`peak_active_sources` 和 `peak_preparing_sources` 分别核对两类上限。提前截止时预备源如实记为未完成；没有在途任务的预备源释放缓存引用，尚在计算指纹的源完成后再释放。其他源仍按原规则保留审计缓存，不能提前删掉仍可能被工作线程使用的文件。

片段按源 PTS（视频原始时间戳）切分，默认120秒、最长300秒；变帧率按实际时间选边界，尾帧不丢。手部内部按约15秒切任务，随后在整个训练片段上做时序处理，手任务边界不会重置滤波。

相机模型接收片内从0开始的帧号；解码器使用源偏移定位原文件，输出仍保留源 PTS。每片完整、独立运行 DROID，不改变它必须覆盖完整输入序列的检查。各片的原点、方向和相对尺度独立，**不能跨片相加位移，也不能直接拼成连续世界轨迹**。世界手坐标仍受原有尺度契约约束，没有共同尺度就保持不可用。

产物增加 `clip_id`、`source_id`、`source_frame_indices` 和 `coordinate_scope=independent_clip`；57D布局不变。`provenance.json` 保存源指纹、帧区间、标定组、父子重切关系和切分原因。`source-plans/` 保存各源的切片计划及预检记录。

回放页和可选叠加视频支持直接定位原 MP4 中的片段，并标注独立坐标。

## 预检与异常

预检复用索引解码遍历，对每帧做低清灰度变化统计，输出 `keep/static_candidate/uncertain`。连续低运动达到20秒才成为静止候选；局部变化会保留，低纹理等不可靠区间标不确定。它不能证明片段没有训练价值：持握、等待、微小动作都可能有意义。当前所有区间照常处理，原文件不删除，排除时长恒为0。

`droid_buffer_capacity` 会保留原失败尝试，再按源时间二等分，最多两层；子片使用新身份。`droid_insufficient_keyframes` 不继续切小、不反复重试。已派任务自然完成，未派任务停止；其他片段继续推进。最终源状态区分成功、部分成功、失败、未完成和未启动。已被子片取代的失败仍留在账本中，但不重复统计成功视频时长。

截止时未完成的工作不会写成成功。模型服务按配置执行超时与子进程清理；本地线程不能强制中断正在进行的文件读取。中断时可能保留缓存供审计，不能在工作进程尚未退出时强删。

## 后端候选与默认项

这些配置加到对应实际模型后端配置中；若使用 `resident_command`，应修改其冻结的模型桥接配置，而不是只改外层命令。

- GeoCalib：`sampled_seek: true`（默认关闭），按原索引定位选中的帧，同一解码环境核验 PTS。短视频可能因反复打开容器变慢。
- DROID：`prepared_frame_cache` **默认开启**，只缓存本请求第一次缩放后的 uint8 输入及内参，第二遍重放，成功和异常均清理。默认落节点本地临时目录（`TMPDIR` 下），可用 `prepared_frame_cache_dir` 指定已有目录；内存预算默认 256MiB，超出部分落到该目录。未显式给 `prepared_frame_cache_max_bytes` 时按本次实际占用自动定容，载荷超过 16GiB 的整条长视频自动退回两遍解码，不让默认值把原本能跑的长视频变成失败；显式给上限时超限仍然明确报错，不丢帧。显式 `false` 可关掉。
- WiLoR：`crop_identity_candidate: true` 配合 `crop_inplace_candidate: true`，后者复用正半径 Gaussian 输出数组。只在审计通过的依赖版本/编译扩展上可用；两项默认关闭，不能在未通过质量和整链路验证时直接推广。另有 `crop_workspace_candidate: true`，要求上述两项同时开启且关闭 cooperative feed；每个裁切线程在单次 Dataset 调用内复用最多 128MiB 的 float64 工作区，超大图回退普通分配，返回结果不得引用工作区。该选项默认关闭，单卡小测收益不等于整批收益。

时序多项式拟合系数按设计矩阵的完整字节缓存，最多1024项；低命中时自动停止缓存，不四舍五入时间，不改窗口或滤波语义。

## 资源配置

### CPU/GPU 在途名额

`streaming.in_flight_cpu` / `streaming.in_flight_geometry` 可分别限制 CPU 和 GPU 在途任务。任意一项指定后启用拆分；另一项未指定则使用 `in_flight` 的值。指纹准备计入 CPU 名额，全部任务仍受 `cpu_budget` 限制。两项都不指定时保持原来的共用总上限。

例如 `in_flight_cpu: 8`、`in_flight_geometry: 8` 允许最多 8 个 CPU 准备/导出任务和 8 个几何任务同时在途。实际并行数还受物理槽数、依赖和 CPU 预算限制。增加 `source_slots` 可让更多源进入正式调度，但也增加缓存和解码竞争，需要整批验证。

### 共享裁剪池和同卡并发

共享裁剪池让一个模型进程内的请求共用裁剪线程，避免每个请求各建一套线程。它不能跨进程共享，所以线程预算必须乘以每节点模型进程数。WiLoR bridge 配置示例：

```json
{
  "crop_workers": 8,
  "crop_pool": {
    "workers": 8,
    "capacity": 64,
    "processes_per_node": 8,
    "cpu_budget": 128,
    "other_cpu_reserve": 64
  }
}
```

此处 8 × 8 + 64 = 128，不把每张卡的进程都开成128线程。调度配置的 hands `resources.cpus` 还需包含本请求的解码等CPU开销；取值要与当前模型进程的实测开销一致。每请求的在途裁剪数仍有自己的上限。池满时等待可用名额，不额外创建私有线程池绕过节点预算；未设置 `crop_pool` 时保留旧行为。

`geometry.tasks_per_gpu` 可显式设1或2，默认null兼容旧 `resident_policy.cooperative_feed`；2只允许hands同卡并发，相机和标定独占。`geometry_slots` 始终是物理卡数。可选 `geometry.shared_crop_cpus` 只用于扣除同一进程内重复预留的CPU，必须与真实共享裁剪线程数一致，不能把独立解码线程也扣除。显存预留按最大并发请求数计算。

这些并发接口不代表已经取得提速。正式配置先保持已验收的资源取值；调整时从固定数据批次选取同一子集，核对质量、完整产物和整批耗时。

## 实验性跨节点整片段租约

长视频现在可通过 `scripts/run_cluster_pipeline.py --sessions 本节点源清单` 接入已有控制器。控制器启动必须提供 `--source-owners`，内容是本批全部 `source_id` 到准备节点的 JSON 映射；两个节点需使用同一候选代码、语义配置和共享 `task_store_root`，输出目录、Ray 和本地缓存仍按节点独立。未配置时保持原单机路径。

准备节点完成源索引和标定后，一次性发布该源全部虚拟片段。消费者领取整片段，核验共享准备产物和原 PTS 分段，再将原视频核验/缓存到本地；camera、hands、去抖、导出仍使用原来的独立片段坐标与手部时间窗口。共享服务运行目录增加节点名，避免两个节点的 slot0 等目录冲突。重复发布相同内容可恢复，冲突发布被拒绝；所有源尚未发布或明确失败前，空队列不表示完成。

提交沿用 epoch、续租、成功提交核验与 quarantine。完整导出必须对应领取的片段、指纹、源索引和标定；同内容的源编号可共享准备缓存，但只能引用指定任务键及一致指纹。运行租约到期不自动重派。准备节点直接崩溃时，未发布源保持 pending，不会伪报成功；需按既有进程退出审计恢复，整批必须配置截止时间。

当前跨机最小版不支持 DROID 容量拒绝后的动态二分：该片段明确失败，不发布无租约子片段；单机二分重试不变。源与产物审计须合并两节点后核对全部源范围及去重片段，不能再假定每台固定18/19片。`sources[].produced_here` 区分原准备节点与借入上下文。整批完成时源级完成时长按全局已完成片段计算，节点 `completed_video_hours` 仍只计本节点实际导出。

控制器注册节点时，`NodeSpec(workload="long_video")` 显式允许128 CPU、8个活动片段和2个预取片段。旧 `workload="session"` 仍保留64 CPU、7个活动会话的限制；长视频CLI会从运行配置填写CPU与活动片段预算，不会把“物理8卡”误写为16卡。
