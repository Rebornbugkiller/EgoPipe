# EgoSmith 对照：哪些值得学，哪些不值得

## 这篇是什么

EgoSteer（北大-灵初联合实验室，arXiv:2607.09701）的 EgoSmith 与本项目解决同一个问题：把野外第一视角视频变成带手部、相机和几何标注的训练数据。它对外声称比 HaWoR 快约 9×。

本项目已经有一条只读导入路径复用它的产物（`src/ego_pipeline/importers/egosmith.py`、`docs/egosmith.md`），但**从没系统对照过它的工程做法**。这篇补上。

对照源码来自 EgoSmith checkout（读取时 HEAD `9548b0a`），下面每条结论都标了行号，可以自己复核。

范围只覆盖**性能/吞吐**和**数据质量**两块。账本、调度轮询、summary 写放大那些工程健壮性问题，另找机会。

## 先纠正一个我自己的错误判断

初看 EgoSmith 的 `detect_track_batched.py` 文件头（第 1-17 行），我得出一个结论："它把检测和身份跟踪拆成了两个阶段，所以批大小可以随便开；本项目把两者耦合了，所以批大就漂。"

**这个结论是错的。**

去扒本项目的 WiLoR 才发现：**本项目根本没有身份跟踪。**`grep -rn "ByteTrack\|track_id\|kalman" src/` 在整个 `src/` 里只命中 `importers/egosmith.py`（那是读对方产物的），自己一行都没有。`wilor.py:323` 有个 `temporal_tracking_applied` 字段，写死 `np.array(False)` —— 预留了位置，从没实现。

所以真实情况是：**本项目是纯逐帧检测，EgoSmith 是"批化检测 + 按需跟踪"。**方向跟我想的相反 —— 不是"拆开就快了"，而是对方**加了一层本项目没有的东西**，那层东西反过来解锁了批处理。

这个纠正很重要，因为它直接改掉了行动建议（见下一节）。

### 那 batch 4/8 的输出差异，到底是什么

既然没有身份，批大小影响输出的机制就不是"框的归属漂移"。真正的线索在 `wilor.py:292-293`：

> 批量检测必须显式固定 `detector_fixed_size`；与同配置的 batch=1 独立验收

这是 YOLO 推理的常见伪影：**数据加载器会把一批帧缩放到同一个尺寸（letterbox 到 `fixed_size`），批内各帧的缩放比例因此互相牵制。**同一帧，在 batch=1 里按自己的尺寸缩放，在 batch=8 里按整批的尺寸缩放，像素对不上，框的小数点后几位自然就飘。

关键推论：**这是预处理伪影，不是模型精度问题。**而预处理伪影是可以修掉的 —— 把缩放后的输入帧缓存下来重用，就像 DROID 已经做的那样（`backends/prepared_frames.py`）。那样既拿到批大小的 GPU 吞吐，又保住 batch=1 的输出字节一致。

## 性能/吞吐

### 1. 手部检测批量化 + IO 线程预取

**对方做法**（`hands/detect_track_batched.py:31-133`）：

- Phase 1 用 `YOLO.predict` 一次吃 `detect_batch_size=128` 帧，配 FP16（`:142`、`:184`）。
- 8 个 IO 线程经 `queue.Queue(maxsize=2)` 预取下一批（`:64`）。文件的注释点了关键：JPEG 解码、`cv2.imdecode`、`os.pread` 在热路径上**会释放 GIL**，所以这里用线程就够，省掉 DataLoader 的进程启动和 IPC 开销。
- 短片**主动不走这套**：`num_frames <= max(detect_batch_size * 2, 256)` 就退回串行（`:41`）—— 起线程池的开销比省下的还多。

**本项目现状**：`detector_batch_size` 只允许 1/4/8 且默认 1（`wilor.py:286-288`）。文档记着"检测 batch4/8 已出现输出差异"所以暂不打开（`docs/feishu-ego-pipeline-architecture-optimization.md:191`）。

**值得学什么**：IO 预取那套（`Queue(maxsize=2)` + 线程 + 短片退回）可以直接搬，风险低。批大小本身不能瞎开 —— 要先按上面的思路**把 `detector_fixed_size` 缩放缓存住**，再验收。这两件事分开做，别混在一起。

手块默认 900 帧，正好落在那条"短片"阈值的上下，值不值得开线程池要实测。

### 2. 槽里预取"下一个任务"

**对方做法**（`batch/worker_pool.py:174-202`）：每个进程 worker 内部起一个 `ThreadPoolExecutor(max_workers=1)`，跑当前视频的同时把**下一个视频的预取提交进去**。还有个防坑设计：父进程先给每个活跃 worker 派一个初始任务，防止"启动快的 worker 一次囤两个、慢的立刻拿到结束信号退出"（`:176-182` 注释）。

**本项目现状**：`async_executor.py:172-179`，槽一旦被占，`_room()` 就返回 0，**零预取**。不对称的是：**DROID 有 `prepared_frame_cache`，WiLoR 没有对应的东西** —— 手部这块是裸的，每个手块重新开容器、seek、重解（`backends/common.py:136-149`）。

**值得学什么**：给手部块加一个跟 DROID 同构的帧缓存。本地已有 `backends/prepared_frames.py` 可复用，不用从零写。

### 3. 帧源抽象：TurboJPEG + shard 直接寻址

**对方做法**（`io/frame_source.py`）：

- TurboJPEG 解码，文件里自称比 `cv2.imread` 快 2-3×（`:102`）。
- WebDataset tar shard **预先算好 byte offset 直接 seek+read**，绕开 tarfile 扫 member index 的开销（`:132-160`）。
- 解码器放线程本地，shard 索引带 LRU(8) 缓存（`:21`、`:81-88`）。

**本项目现状**：PyAV 纯 CPU 解码，靠 `BoundedPrefetch` 预取。

**值得学什么**：如果后续要读 WebDataset 形态的输入，byte-offset 那招（`ShardVideoFrameSource`）比 TurboJPEG 更值 —— 它解决的是"每块重开容器扫索引"的重复开销。TurboJPEG 的 2-3× 是对方自己的注释，没有第三方数据，得实测。

### 3b. 意外发现：索引本身是最大的单点开销（比上面几条都值）

同一个 10 样本实测里，跑 `index_video` **只为了拿时间戳**，付出的代价是：

| 项 | 值 |
|---|---|
| 10 个样本总素材 | 2.72 小时 |
| 索引总耗时 | 10,161 秒 |
| 整体速率 | **0.96x 实时**（比实时还慢） |
| 单样本最慢 | 1970 秒视频用了 1455 秒 |

而 kaiwang 素材是 **1920×1080 @ 59.94 或 100 fps**。100 fps 意味着 20 分钟视频有 **12.3 万帧**，`index_video` 是逐帧 `container.decode()` 全解码的。全库 15,919 个视频（63 TB）按这个速率跑索引，是**几百个 CPU 天的纯解码**。

**关键点：解码出来的像素没有任何人用。** `index.json` 的产物只有 `timestamps_s` / `frame_count` / `width` / `height` / `fps` / `start_s` / `end_s` / `time_base`，下游（`streaming.py:250`、`long_video.py:184`、`video_segments.py`）只读时间轴和这几个元数据。`media.py:33-39` 的全部校验（非空、有限值、严格递增）**都能在 packet 层完成**。

实测对照（同一个 1230 秒视频）：

| 方式 | 耗时 | 说明 |
|---|---:|---|
| `container.demux()` 只解包取 PTS | **0.8 秒** | 拿到 123004 个时间戳 |
| `container.decode()` 全解码（外推） | **828 秒** | 当前 `index_video` 的做法 |
| 倍数 | **~1000×** | |

**并且 PTS 逐点等价已核实**：在 7 个视频（全部 HEVC）上比对 3000–6000 帧，`demux` 与 `decode` 的 PTS `max_abs_diff = 0.0`、零不匹配、两者都单调递增。理论上 `demux` 给解码顺序、`decode` 给显示顺序，有 B 帧时会不同 —— **这批素材上没有出现差异**，但这是需要守住的前提，不能假设所有素材都如此。

`motion_precheck` 是唯一真正需要像素的消费者（它要算灰度和帧间差分），而第 4b 条已证明它在这批素材上恒为 0。

**这是本轮最值得跟进的项**：不依赖任何模型改动，不改变 57D 输出，量级（1000×）远大于其他几条。

### 顺带：per-clip 固定种子

**对方做法**（`worker_pool.py:135`）：`set_determinism(seed_for_clip(Path(video_path).stem))` —— 每个 clip 一个固定种子流。注释解释了动机：种子只在进程启动时设一次的话，**同一个 clip 成不成功会取决于"它前面跑过几个 clip"**（DPVO 的随机性）。

**值得学什么**：本项目是全局 `deterministic` 开关，代价约慢 25%（`docs/streaming-execution.md:44-46`）。对方的折中是**不做全局确定性，但让每个 clip 自己可复现** —— 代价小得多，覆盖了大部分实际需求。值得对照 `docs/determinism.md` 评估，看能不能作为全局开关的廉价替代。

注意：这条跟本项目已知的两个非确定源（GeoCalib 已修、DROID 浮点未修）不能直接划等号，要单独测。

## 数据质量

### 4. pre-filter 真删片段 —— 看名字很值钱，实测不成立

> 结论先说：**这条已实测证伪，见 4b。** 保留这一段是为了记录"为什么看起来该做"以及判据差在哪，避免下次再走一遍。

**对方做法**：光流 ego-motion gate 掉"人在走路"的片段，加 YOLO hand gate 掉"没有目标手"的片段（杂手、遮挡）。位置在**整条链最前面**，所以省掉的是后面 DROID / HaWoR 的 GPU 时间。

**本项目现状**：`media.py:42-134` 有个 `_MotionPrecheck`，在索引解码的同一次遍历里顺带算 stddev 和帧间差分，分了 keep / static / uncertain 三段 —— 但 `report()` 里写死 `"policy": "report_only_no_frame_removal"`（`:133`），**一个片段都不删**，`excluded_video_hours` 恒为 0（`long_video.py:113, 239`）。

而且**没有"手部存在性"闸门**：检测器没框就直接进 `invalid_reason`，帧还是照样走完全流程。

**看起来值钱的理由**：本项目自己的实测数据显示，"检测无框"这道门触发帧数为 **0**（数据来自 `docs/hand-temporal.md`，2026-10-13 那次归因）——也就是说这批素材里手几乎一直在画面内。当时推断：上游若真有"人在走路、手不在画面里"的长视频，`_MotionPrecheck` 已经把时长算出来了，只是没拿去省 GPU 时间。

**这个推断被 4b 的实测否掉了。**

### 4b. 实测结论：不成立，原因是判据量的对象错了

2026-10-14 在 kaiwang 真实素材上抽 **11 个长视频**（覆盖餐饮、零售、仓储、家居、手工等场景，共 3.19 小时）跑 `index_video(motion_precheck={"enabled": True})`：

| 文件 | 时长 | static_candidate | uncertain |
|---|---:|---:|---:|
| 餐饮_厨房_擦拭 | 307 s | **0.00%** | 0.30% |
| 零售类商品分拣 | 1094 s | **0.00%** | 5.24% |
| 家居类收纳整理 | 1053 s | **0.00%** | 1.36% |
| 手工类模型拼装 | 1970 s | **0.00%** | 13.97% |
| 零售类理货上架 | 1689 s | **0.00%** | 0.58% |
| …（共 11 个，篇幅所限只列 5 个） | | **全部 0.00%** | |

**11 个样本里 `static_candidate` 全部为 0。** 一个该剪的片段都没标出来。

原因不是阈值调错了，是**判据量的对象错了**。`media.py:95-106` 用的是逐像素帧间差分：

```python
delta = np.abs(gray - self.previous)
if mean >= motion_mean_absdiff or maximum >= motion_max_absdiff:
    state = 2   # 有变化 → keep
```

而 EgoSmith 的 `gate_b` 配置（`clip/heuristic_clip_config.yaml`）注释写得明确：

> The motion gate judges **CAMERA STABILITY** only... measured as the displacement of a **RANSAC-fitted global similarity model on its inliers** (clean ego-motion, **not contaminated by the moving foreground**)

差别在最后一句：对方先用 RANSAC 拟合全局运动模型，**把前景（正在动的手）当异常值剔掉**，只看相机自身晃不晃。本项目的逐像素差分**被前景污染** —— 而手本来就应该一直在动，所以这道门在最典型的工作画面里永远触发不了。它抓的实际是"镜头对着空墙放着不动"。

**所以这条要从清单划掉。** 要真做这件事得换判据（光流 + RANSAC 去前景），那是重写不是调参。EgoSmith 那边还有配套的 gate_a（YOLO 手部 ROI 门，要求手落在画面中下部且面积占 2%–50%，`min_hands: 2`）和 gate_c（`min_keep_sec: 2.0`、`max_consecutive_invalid: 3` 容忍短暂遮挡），是一整套，不是单一阈值。

### 5. 跨 chunk 重叠拼接（存疑，不建议现在动）

**对方做法**：`any4d_overlap=4`，切 chunk 时留 4 帧重叠做跨批尺度对齐（`batch/config.py:34`、`cli.py:193-197`）。

**本项目现状**：长视频切片段是 `independent_clip`，明确写了不得跨片拼接（`config.py:186-189`），尺度每片独立。

这确实是一处质量差异，但代价是**牺牲片段独立性**（拼接意味着片段之间不再能任意丢弃/重跑）。本项目长视频模式的整个设计就是建立在独立片段上的。**不建议现在动**，列在这里只是让这个取舍有记录。

## 不建议抄的

**`workers_per_gpu > 1`**。EgoSmith 支持一卡多 worker 且按阶段分别配（`slam_workers_per_gpu` 之类）。但本项目已经实测过 `cooperative_feed` 那条路更慢，而且 `geometry_slots` 与卡数硬绑定（`async_executor.py:158-159`）。跟已有实测结论冲突，不抄。

**那个「9×」不要往自己身上套。** 论文自己说提速主要来自"改用显著更快的 tracking"——是把 DROID-SLAM 换成了 DPVO。**那是换模型，不是改工程。**上面几条工程优化能平移，量级得自己测，不能引用对方的数字。

## 建议的行动顺序

按"收益确定度 × 落地风险"排：

1. **索引改成 packet 层取时间戳**（第 3b 条）。实测 ~1000× 差距，且不动模型、不改产物格式。前置条件是守住 PTS 等价性 —— 必须先扩样本验证（含非 HEVC、含 B 帧的素材），不能只凭这 7 个。
2. **修批大小的预处理伪影**。把 `detector_fixed_size` 的缩放缓存住，然后用与 batch=1 的输出逐位比对验收 —— 这是打开批大小的**前置条件**，不是可选项。
3. **手部块加帧缓存**（第 2 条），复用已有 `backends/prepared_frames.py`。
4. **IO 预取线程 + 短片退回**（第 1 条），风险低，可独立验证。
5. **per-clip 种子**，对照 `docs/determinism.md` 单独评估。

**已划掉**：原第 1 条"pre-filter 真删片段"—— 第 4b 条已实测证伪（10 样本 static 全为 0，判据量错了对象）。

每条都要用真实 A/B 验收（对比 57D 输出 + `hand_diagnostics` 归因），不能只看吞吐。参照：`benchmarks/gpu-throughput-20260926`、`docs/streaming-execution.md`。

## 复现方式

本轮验证的探针脚本（只读，未入库）：

- `/tmp/precheck_probe.py` —— 跑 `index_video` 统计 static/uncertain 时长占比
- `/tmp/index_cost_probe.py` —— 对照 `demux` 与 `decode` 的耗时
- `/tmp/pts_equiv_probe.py` —— 核对两者 PTS 是否逐点一致

用法（在 h20-2 上，纯 CPU）：

```bash
export PYTHONPATH=/tmp/ego-src   # 本地 src 同步过去的副本
python /tmp/precheck_probe.py <video.mp4> ...
python /tmp/pts_equiv_probe.py <video.mp4> --limit 3000
```

注意：**对照服务器上的共享项目目录是不带 `.git` 的旧代码快照，没有 `motion_precheck`**（哈希与本地不同）。本轮验证跑的是同步到 `/tmp/ego-src` 的本地代码（`media.py` sha256 `b8f516f2…`）。

## 边界

- 本轮**没有修改任何生产代码**，没动 `configs/production-2gpu.json.template`。
- 没重启任何远端 GPU 任务（探测全程纯 CPU；期间八张卡都在跑别的任务，未受影响），没连 h20-9。
- 耗时数据跑在 `decoder_threads=0`（默认，不干预 FFmpeg）；生产用的是 4（`configs/production-2gpu.json.template:176`），所以**绝对耗时偏悲观，但 `static_candidate` 占比与线程数无关**，主结论不受影响。
- 上面的 EgoSmith 行号对应其 HEAD `9548b0a`。对方自己提示"本地工作区可能有额外修改，HEAD 不能代替代码文件指纹"（`docs/egosmith.md:9`），复核时以实际文件为准。
- 样本量小（10 个视频 / 2.72 小时；PTS 等价性 7 个视频），只对这些素材和源码版本成立，不外推到全库。
