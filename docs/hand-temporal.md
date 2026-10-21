# 手部时序处理：使用与边界

这个 CPU 算子读取已有手预测，把短时间内不合理的跳动压下去。原视频、原始预测、内参和原始 PTS 均保留。它不重新运行 WiLoR，也不降低帧率。

第 0 档是 `local_poly`、120 毫秒总窗口。它是离线短窗二阶拟合，会读取前后帧；窗口内按真实时间拟合，适用于不规则 PTS。实现版本 `ego.hand_temporal.v2`，新增按视线分开处理深度的 `ray` 和整段求腕位置的 `joint_solve`。旧配置仍走原来的 XYZ 算法，几何结果逐位一致；版本和配置元数据会更新。候选效果必须用真值和快动作一起验收，不能只看画面变稳。

## 处理已有预测

从项目根目录执行，输出必须是新目录：

```bash
.venv/bin/python -m ego_pipeline smooth-hands \
  --hands ./input/hands.npz \
  --camera ./input/camera.npz \
  --calibration ./input/calibration.json \
  --config configs/hand-temporal-120ms.json \
  --output artifacts/hand-temporal-example
```

产物包括 `hands_raw.npz` 原文件副本、`hands.npz` 处理结果、`provenance.json` 参数/版本/输入输出 SHA256/耗时。传 `--camera` 时，另存处理结果对应的 `labels.npz` 和 `labels.parquet`；相机内容保持不变，手部57D来自处理版。命令没有 `provenance.json` 成功标志的输出不可当成完整结果。原始 NPZ 必须保留，不能把处理版再次当原预测滤一遍。

`--config` 接受纯时序参数 JSON/YAML；不要把整条管线配置传给这个参数。已有上游预测要用此独立命令，避免代码版本变化导致旧 GPU 任务缓存失效。

`joint_solve` 必须传 `--calibration` 和已有的原始 2D 观测；另外两种算法不依赖内参。传入内参时，其 SHA-256 会写进追溯记录。独立输出必须保留，不能覆盖输入或已有目录。

## 接入流水线

在实际模型管线配置中加入以下片段：

```yaml
stages:
  hand_temporal:
    enabled: true
    backend: temporal
    resources:
      cpus: 1
      gpus: 0
      memory_gb: 2
    parameters:
      method: local_poly
      window_s: 0.12
      polynomial_order: 2
      max_gap_s: 0.1
```

算子默认关闭，旧配置仍按旧流程执行。开启后的顺序是 `hands 原始块 → hand_temporal 完整会话 → export`。成功手块先拼完整时间轴，再做时序处理，避免每个3600帧块分别启动滤波造成边界跳动。任务和导出各保留 raw/filtered，可复用上游任务；同一源码下只改滤波参数会重跑时序和导出，不重跑视觉模型。

目前完整会话一次载入内存，资源声明不是实际内存硬限额。示例2GB只用于小试。本样例解压数组约4844字节/帧，60分钟×60fps的raw与filtered两份就接近2GiB，还未算工作数组/导出。长片小试建议先留4–8GiB/任务、限制并发并实测峰值，随后做带重叠帧的离线分块。不能把一分钟耗时直接当长视频生产容量。

## 算法实际做了什么

- 腕位置：三维平移单独拟合。
- 腕旋转：使用 SciPy 的旋转库，在旋转空间中处理，不平均矩阵元素或欧拉角。
- 手指：转换到腕坐标系，滤骨段方向，再按每一帧原来的20条骨长重建。不是直接滤57D。
- One Euro 也可选：`method: one_euro`，慢时多滤、快时少滤。`translation`、`rotation`、`articulation` 分别有 `min_cutoff` 与 `beta`，单位不同；共同的 `derivative_cutoff` 控制速度估计。不能把一组 beta 套到像素、米和角度。
- 深度过冲保护：局部拟合可能在突变边缘把正深度滤到镜头后。若新增原本可投影点的非正深度，该帧整手几何和旋转回退 raw，用 `hand_temporal_depth_fallback` 标记，保持有效性不变。这会局部恢复原跳动，不伪造平稳结果。

原模型的 MANO pose/shape、检测框等 extras 原样保留，仍代表 **raw**。新增元数据都用 `hand_temporal_` 前缀，不能把 `raw_mano_hand_pose` 当成处理后关节对应的 MANO 姿态。当前只保证逐帧骨长，不保证手指关节角、掌形或完整 MANO 生理约束；没有重新生成 MANO 网格。

## 断段和缺失

每只手独立处理。`local_poly` / `one_euro` 保留原来的断段规则：无效帧、超过 `max_gap_s` 的 PTS 缺口、观测/推断状态改变时断段。`joint_solve` 可连接两侧观测时刻相隔不超过 `bridge_gap_s`（候选 0.2 秒）的短缺口，仅对有效观测求解；缺口帧依然无效、内容不变。所有方法保留 `valid` 和 `inferred`，不新增插值帧。已知剪切或身份切换可写入 `extras['hand_temporal_break_before']`，类型为 `(N,)` 或 `(N,2)` 布尔数组；True 表示从本帧重新开始。joint 也会检查落在缺口里面的显式断点。

它不会自动发现镜头剪切、检测器把左右认错、同侧身份变化，也没有新增“置信度降权”。当前没有三维点可信度标定，不能凭检测分数或动作快就擅自删点。已有遮挡误判仍需模型/跟踪改进。

120毫秒是时间窗口，不是固定帧数。在约60fps内侧一般包含7帧；30fps可能只有3帧，二阶拟合可能几乎不滤。要给30fps选新窗口并单独验收，不能直接沿用本次效果。段首尾平移窗口，最多使用窗口内未来帧；不适合宣称实时零延迟。

## 回放和归因

可用保留的对照工具查看同一源帧的 raw 与处理结果：

```bash
PYTHONPATH=src .venv/bin/python scripts/render_hand_comparison.py \
  --source ./input/source.mp4 \
  --raw ./input/hands.npz \
  --filtered artifacts/hand-temporal-example/hands.npz \
  --calibration ./input/calibration.json \
  --output artifacts/comparison.mp4
```

原视频中途截出的短预览若把 PTS 从零开始，正式 raw/filtered 仍保留原视频绝对 PTS，渲染时加 `--timestamp-map /outside/cache/preview_mapping.npz`。映射必须包含逐位一致的 `source_timestamps_s` 以及真实解码的 `preview_timestamps_s`；相对间隔误差最多 2 微秒，实际预览还会逐帧核对。渲染报告同时保留两条时间轴和映射 SHA-256，不另造归零的正式标签。

需要定位丢标原因时，使用 `scripts/analyze_hand_failures.py` 读取已有产物的逐帧 `invalid_reason`。检测无框、同侧多框、重建无效和投影残差超限分别统计，不凭短样本修改生产判定阈值。

工程回归保留 VFR、缺失/重入画、骨长、快速动作、深度回退、跨块拼接和恢复检查。正式质量验收从现场固定的源数据批次中显式选数，保留原始 PTS、有效性、推断标记和 raw/filtered 对照。抖动代理下降不等于精度提高，仍需检查接触时刻及图像贴合。

## 第 1 档：深度单独处理

单帧平移靠21对2D/3D点求解：横向主要由画面里的位置约束，深度主要由手的投影大小约束，所以深度更容易被单目估计噪声放大。`Z/H` 可以解释量级，但不是噪声归因的独立证明。

本轮从集群只读取回一个历史10.01秒、600帧熨烫样本，未重跑视觉模型，也未混入正式输入。左/右腕的一阶差分 RMS 深度分别约7.27/4.74mm，是各自横向 RMS 的约4.9/3.7倍；`Z/H` 中位约4.8/4.7。深度二阶/一阶 RMS 比约1.64/1.63，仍混有真实动作，不能据此断言纯白噪声。相机的归一化位置差分比和角速度/角加速度也已量测，但产物不带关键帧编号，无法区分关键帧与回填帧归因；相机修法留下一轮。

`configs/hand-temporal-ray.json` 用 `translation_space: ray`。把腕位置变成 `(X/Z, Y/Z, log Z)`，前两项用短窗，深度用 `depth_window_s`，再换回 XYZ。`one_euro` 也支持 ray，深度用独立 `depth.min_cutoff/beta`。log 深度保证腕在镜头前，但不能保证全部指尖都在镜头前，原来的整手回退保护仍然保留。

ray 保持的是腕的视线方向，不是所有 21 个关节的像素位置；移动深度也会改变手在画面里的大小。XYZ 匀速在 log 深度里通常不是多项式，所以 ray 不保证任意 XYZ 匀速运动逐位不变。开发集比较了 0.3/0.45/0.6 秒，最终先固定 0.3 秒再评分保留集；较短窗口用于少削掉快动作峰值。配置和 ray 的深度窗口默认值已统一为 0.3 秒。本轮真值结果只覆盖 `local_poly + ray`；`one_euro + ray` 已做工程回归，尚无对应真值选参结论。

`configs/hand-temporal-joint.json` 用 `method: joint_solve`。先按短窗平滑旋转和骨段方向，再把每帧的 42 个平移方程拼起来，加真实 PTS 下的腕加速度惩罚。稀疏方程内存随帧数线性增长；`joint_acceleration_weight` 控制惩罚，`joint_huber_delta_px` / `joint_irls_iterations` 控制离群观测降权。首尾用梯形积分时间权重，采样率变化不会直接改变正则项的相对强度。这里是“用像素残差调权的代数方程求解”，不能称为精确的像素 Huber 重投影优化。

joint 优先读取 `raw_keypoints_2d_full`，否则用原有 `raw_keypoints_2d_crop`、`crop_center` 和 `crop_size` 还原，左手镜像与 WiLoR 单帧后端共用规则。缺少原始观测时明确失败，不偷偷拿自己投影的点当独立观测。仅在公开真值包缺 2D 时，评测脚本可显式构造并标记这种替代输入。

Huber 能压低不自洽的单关节点离群观测；当前弱正则默认不能保证识别一整帧 21 点一起偏移、且内部仍自洽的坏检测。错误身份和整帧错误仍需要第 2 档检测/轨迹处理，不能用这轮鲁棒求解代替。

最初 joint 权重 `0.0001` 很强，已从候选配置撤下：合成快速深度脉冲测试中，峰值只剩约 8%。开发集比较了 `1e-10` 至 `1e-4`，仅 `1e-10` 同时让两数据集平均 MPJPE 不升，配置和默认值已改用这个弱正则。ray 0.3/0.45/0.6 秒分别约保留 92%/80%/65% 的脉冲峰值，短窗约 100%。这些方法的峰值时刻都可为零延迟，所以“延迟不超过 33 毫秒”必须和峰值幅度、精度同时验收。不能根据最平滑的结果选参数，也不能把候选直接推广生产。

## 第 0 档配置和发布边界

生产模板的 `stages.hand_temporal` 已改为 CPU `local_poly + ray`：横向/手型窗口0.12秒、深度窗口0.3秒；不启用joint。WiLoR 子进程只读取 `--config` 指向的 bridge JSON，stage 层的 `ambiguous_detection` 不会自动传入。新模板 `configs/independent-wilor-temporal.json.template` 对应一份新的独立配置，设置 `highest_confidence`；先用现场原 bridge 文件逐项复制并核对路径/资产，再改这一项，不能覆盖共享旧文件。主模板的 argv 指向部署后的新 `.json`，并把该文件登记为模型资产参与缓存失效。

`highest_confidence` 是最高分框选择，不是身份跟踪，仍可能选到旁人的手。已有产物只能离线补平滑；改变选框策略必须重新跑 WiLoR，并核验 extras 中的 `identity_policy`。授权范围为新release和后续新任务入口，正在运行的配置、环境、批次及已有结果继续保留。实际部署版本以发布记录及新任务产物为准，不能把本地模板准备好当作切换完成。

这次源码版本变化会改变所有阶段的任务键，不能宣称跨release只重跑CPU。新任务使用新输出目录；同一release仅改滤波参数才可复用原GPU阶段。已有raw若只需补滤波，使用独立的 `smooth-hands` 命令，不伪造code_version或复制旧success标记。主进程、worker及三个模型bridge的 `cwd/PYTHONPATH` 都要固定到新release，不能让新任务调用旧共享源码。

## 评测命令与口径

```bash
.venv/bin/python -m pytest tests/test_hand_temporal*.py tests/test_temporal_metrics.py tests/test_temporal_integration.py -q

PYTHONPATH=src .venv/bin/python scripts/measure_geometry_jitter.py \
  --hands /outside/cache/hands_raw.npz --camera /outside/cache/camera.npz \
  --calibration /outside/cache/calibration.json --output /outside/cache/jitter.json

PYTHONPATH=src .venv/bin/python scripts/benchmark_hand_temporal.py \
  --hands /outside/cache/hands_raw.npz --calibration /outside/cache/calibration.json \
  --output /outside/cache/ab

PYTHONPATH=src .venv/bin/python scripts/eval_hand_temporal_gt.py \
  --cache /outside/cache --methods raw,local_poly,ray,joint_solve \
  --split holdout --output /outside/cache/holdout.json
```

抖动量测包含：左右腕 XYZ 的一阶/二阶差分与真实时间导数、21 点投影像素差分、相机按 SLAM 段归一化的位置及世界轴角速度/角加速度。原始相机位移和归一化尺度也保留，避免静止场景把噪声当归一化分母。非均匀 PTS 不输出固定帧差分的白噪声比值。

需修正方案中的一个数：独立白色**位置**噪声的一阶差分方差是 `2σ²`，二阶是 `6σ²`，二阶/一阶 RMS 比值为 `sqrt(3) ≈ 1.732`，不是 `sqrt(2)`。真实动作、遮挡和滤波都会影响这个比值，靠它不能证明噪声独立，也不能单凭 `Z/H` 比值确认根因。

CPU benchmark 输出每分钟视频的 CPU 秒数、墙钟时间、进程 RSS 峰值。默认连续比较时 RSS 是同一进程累计高水位；比较各方法独立峰值要分进程加 `--method` 跑。真实素材没有关节真值时，投影只算代理；仍需并排回放、人工确认快动作和遮挡边界。

benchmark 同时记录相对 raw 的 2D 像素位移（均值/P95/最大值）和对原模型 2D 点的 RMSE。后者是模型自洽残差，不是独立图像真值。平滑可能让这个残差上升，或在快速变化/遮挡边缘移动较多像素；出现这种情况不能宣称“2D 贴合不变差”已通过。公开真值缓存上的平均收益、真实素材像素贴合、真实事件延迟须分开验收，不能互相代替。

A/B 的差分窗口统一由 raw 的时间轴、有效性、推断状态和断点决定，不能让候选新增的 segment ID 减少自己的统计样本。原来可投影的手若变成非有限或跑到镜头后，量测会明确失败，不通过删样本让指标变好。审查前的不同 mask 报告已归档，正式汇总使用修正后的统计。

[StableHand 官方评测](https://github.com/huajian-zeng/stablehand/blob/main/eval/metrics.py) 的 AccErr 用世界坐标 MANO 16 个运动学关节、30fps 及连续 GT-valid 三帧；本项目主输出是相机系 21 点、真实 PTS，两者必须分别列。我们不补帧，所以比较 mask 固定为原提案存在且 GT 有效的交集，另报覆盖率；即使采用官方公式，也不能直接与包含补帧的论文数字横比。相机系 MPJPE、PA-MPJPE、腕 XY/Z 和真实 PTS AccErr 单列。调参按固定 clip ID 哈希拆开发集/保留集，不能在全部评测片段上选最优再称独立验收。

缓存准备分两步：先 `--download-stablehand`（可加 `--include-videos`）通过 hf-mirror 下载固定 revision 并核 SHA-256；再 `--prepare-stablehand --remote <SSH别名> --remote-python <已有模型环境Python> --mano-right <已授权MANO_RIGHT.pkl文件路径>` 转换。两步都带同一 `--cache /outside/cache`。公开文件留在其下 `stablehand-release/`，纯数组在 `arrays/`。转换通过 SSH 的 stdin/stdout 流式传输，远端只读已授权的 MANO_RIGHT，CPU 两线程，不占 GPU、不写远端文件；本次左手模型缺失，不能把右手结果称为双手验收。[公开数据卡](https://huggingface.co/datasets/huajian-zeng/stablehand-data) 限研究用途，原数据和 MANO 各自的条款仍适用。

## 2026-10-21 真值结果

公开缓存包含 HOT3D 244 段、ARCTIC 155 段。固定 Hub revision `48aa5fdc31100fea1155cfef41344fb8fee5b179`，798 个 GT/提案文件加 10 段视频，共 119,118,305 字节，逐文件核对大小和 SHA-256，全部保存在仓库外。399 段已转换为右手纯数组。GT 的 ARCTIC 手旋转带 `cols_v109` 标记，HOT3D 则按行存；必须按源标记解码，相机旋转仍按行。早期混用的转换保留在旧 schema 缓存，不参与评分；新 schema 为 `ego.hand_temporal_gt.v2`，未知旋转标记会拒绝。

按 `sha256(dataset/clip) mod 5` 拆分：319 段开发集，其中 317 段可评分（两段 HOT3D 无右手 GT）；80 段保留集全部可评分（ARCTIC 30、HOT3D 50）。开发集比较了三种 ray 窗口和七种 joint 权重，先固定 ray 0.3 秒、joint `1e-10`，再打开保留集。

下表均为右手、已检出且 GT 有效帧、逐 clip 等权平均；AccErr 是相机系 21 点、真实 PTS 的 `m/s²`，不是论文数字。

| 数据集 | 方法 | MPJPE (mm) | AccErr (m/s²) |
| --- | --- | ---: | ---: |
| ARCTIC | raw | 63.682 | 13.275 |
| ARCTIC | local_poly 120ms | 63.614 | 12.148 |
| ARCTIC | **ray 0.3s** | **63.300** | **7.651** |
| ARCTIC | joint 1e-10 | 63.653 | 11.166 |
| HOT3D | raw | 58.644 | 15.743 |
| HOT3D | local_poly 120ms | 58.640 | 15.188 |
| HOT3D | **ray 0.3s** | **58.271** | **10.748** |
| HOT3D | joint 1e-10 | 58.563 | 14.206 |

ray 相对 raw 的 AccErr 下降 ARCTIC **42.36%**、HOT3D **31.73%**；MPJPE 分别下降 0.381、0.373mm。配对 clip bootstrap（2000 次、种子 20261021）给出 MPJPE 差值的 95% 区间分别为 `[-0.513,-0.272]mm`、`[-0.607,-0.195]mm`，AccErr 差值区间分别为 `[-7.513,-4.374]`、`[-6.182,-3.872]m/s²`。这是按 clip 的不确定性，未建模同人/同源视频相关性；划分也没有隔离同人/同原视频，不能当跨人跨源的泛化证明，更不代表每一帧都更准。joint 改善弱于 ray，ARCTIC 的 MPJPE 差值区间跨零，所以本轮主推 ray。

同一 mask 的右手 GT 覆盖率为 ARCTIC 85.89%、HOT3D 96.48%，所有方法完全一致；无补帧。PA-MPJPE、腕 XY/Z、世界系 16 点固定30fps AccErr 均保存在完整评测 JSON。joint 的 2D 输入在这个公开缓存评测中来自原提案自身投影，只能检验此替代观测下的后处理，不证明真实 2D 观测下的最优参数。

这 80 段约 6.62 分钟视频的右手 CPU 滤波测量：短窗约 `0.074 CPU秒/视频分钟`，ray 约 `0.105`，joint 约 `0.112`；整次评测进程峰值约 73.7MiB，包含评分和加载，不是各方法独立峰值。它们是短片右手缓存结果，不能外推完整一小时双手视频的内存、I/O 或生产吞吐。

## 自家 WiLoR 链路：ray 有收益，joint 未通过

10 段公开 RGB 视频（HOT3D 6、ARCTIC 4，共1500帧）已用本项目 WiLoR 后端实际生成 raw。复用已有授权模型；原结果、内参、实际视频 PTS 和源帧映射独立保存，未改变生产服务。最高分框策略的桥接验证与这组 `reject` 质量基线分开，不把增加检出率混成滤波收益。

HOT3D 公开 RGB 绕光轴存储为 +90°，提案 metadata 中 `native/stored` 内参和官方 renderer 的 rolled 分支共同证明这一点。直接拿原相机系 GT 评分会产生假大误差。按有据的变换使用 `Rz(+90°)`、rolled K，GT 相机点乘 `Rz`、相机到世界旋转右乘 `Rz.T`，世界 GT 保持不变。K 只影响 WiLoR 最后平移求解，所以复用原始局部预测在 CPU 重新恢复相机坐标；原 K 下重建与 GPU 原结果最大差 `6.66e-16m`。原 GPU raw 保留，新 K 下按原来的25px门槛重算有效性，所有候选再使用同一份校准后的 raw mask。

| RGB 数据集 | 方法 | MPJPE (mm) | 相机21点 PTS AccErr (m/s²) |
| --- | --- | ---: | ---: |
| HOT3D | raw | 28.438 | 16.119 |
| HOT3D | ray 0.3s | **26.827** | **6.422** |
| HOT3D | joint 1e-10 | **46.331（恶化）** | 见完整评测记录 |
| ARCTIC | raw | 43.997 | 19.330 |
| ARCTIC | ray 0.3s | **42.708** | **6.818** |

ray 在自家链路的已观测帧上也降低了误差，但覆盖率偏低：HOT3D 178/889 个 GT 有效右手帧（20.02%，6段中5段可算MPJPE，仅4段有连续三帧可算AccErr），ARCTIC 234/600（39%，4段均可评分）。同一指标各方法使用相同clip和mask；这些数不能当作完整标注可用率验收。

**joint 未通过真实 2D 输入的迁移验收。** HOT3D 平均 MPJPE 从28.438升到46.331mm，腕深度误差从23.822升到38.232mm。公开缓存里“用提案自身投影当2D”的好结果不能推广到 WiLoR 独立2D预测。joint 代码和配置保留给研究对照，本轮不推荐生产使用；不能用更低加速度掩盖位置误差上升。

## 正式底库的20段对照：降抖成立，图像与事件仍待验收

从现场固定的分类去重批次中显式选择20条视频，排除 `original_folder` 包含 `_未分类` 的条目；每条取中点约10秒。覆盖10个一级分类，居家3条、家具1条，其余8类各2条。选数按分类和 video_id 确定，不根据滤波效果挑样本；静止、快抓放、遮挡、出入画等动态标签还未逐段人工确认，不能把分类覆盖当动作场景覆盖。

20段均已在隔离目录完成本项目 GeoCalib + WiLoR，失败0段，共11,992帧、约3.329分钟。raw、内参、源帧映射、预览、四方法A/B和并排视频全部保存在仓库外。预览编码从零开始，正式标签仍保留源视频绝对PTS，源/预览相对间隔最大误差约0.333微秒。源索引与候选有效性保持不变。

所有方法用 raw 固定的22,372个有效三帧窗口统计，合并左右腕后得到：

| 方法 | 腕深度二阶差分RMS (mm) | 对原模型2D的RMSE (px) | 相对raw平均/最大像素位移 (px) | CPU秒/视频分钟 |
| --- | ---: | ---: | ---: | ---: |
| raw | 14.180 | 7.973 | 0 / 0 | — |
| local_poly 120ms | 3.688 | 8.405 | 1.521 / 118.827 | 0.414 |
| ray 0.3s | **1.338** | **8.452** | 1.711 / 116.114 | 0.497 |
| joint 1e-10 | 2.160 | 8.706 | 1.845 / 118.809 | 0.635 |

ray 的深度差分RMS下降90.56%，这是降抖代理，不是相对真值的精度。22,600个有效手帧上，模型2D自洽RMSE从7.973升到8.452px，20段均有上升；关节投影最大变化约116px。短窗本身也有约119px的最大变化，不能把全部变化归因于ray深度。已抽出每段最大投影改动帧，并查看了变化最大的三段，能看到手指形状/投影的局部变化；这些静态检查不足以确认动作峰值和事件时刻。

所以本轮把ray列为有真值收益的候选，**不宣称“2D贴合不变差”或“真实事件延迟不超过33毫秒”已通过**。实际部署选择不改变量测边界。仍需要逐段复核并排视频的快动作、接触/松开时刻和遮挡边界；合成脉冲回归不能代替这个验收。joint另有真实2D迁移失败，本轮不推荐。

20个benchmark子进程的ray阶段所见RSS高水位为71.9–75.2MiB，包含加载、其他方法和量测，是各进程累计高水位；不是ray独立内存增量。耗时只含CPU滤波，不含GPU推理、下载和视频编码，也不能外推一小时视频的生产容量。

私有审阅目录保存20段左右对照、最大变化帧和 `aggregate-metrics.json` 合并结果。选数清单另存 `selection.json`，记录源批次、筛选条件及清单SHA-256；这些数据与运行记录不随公开源码分发。

## 工程回归与桥接检查

核心滤波、真值/代理量测、原2D方程、三种调度路径、任务缓存、逐帧渲染和解码清理相关回归共277项通过。覆盖旧XYZ输出逐位一致、左右手单帧恢复一致、VFR、旋转跨±π、短缺口不补帧、raw/有效性保留、Huber单坏点、快速深度脉冲、统一raw量测窗口及绝对PTS预览映射。目标文件ruff和 `git diff --check` 通过。

另用150帧单条公开视频，以新独立bridge JSON实际跑过 `highest_confidence`。产物 `identity_policy` 确认为该值；相对原 `reject` 基线，左右有效手帧从49/52变为50/52，源时间轴逐位一致。这只证明配置生效，不证明身份连续性或旁人手选择正确；不混入上述reject质量基线，也未覆盖共享配置。

试跑还发现GeoCalib采样解码在PyAV线程日志回调与原生解码器析构之间卡住。已给GeoCalib两条采样路径接上 `decoder_flush_on_close`，默认主动清理并记录实际值；独立采样helper的旧默认保持不变。原8个采样帧、像素SHA和模型输入均核对相同，清理失败会明确报错。20段实验先用隔离适配器确认修法，随后在另一个独立源码快照中，用当前checkout的两个新文件直接跑GPU、不经过适配器：8个采样索引相同，`fx/fy/cx/cy` 逐位一致，约8.84秒完成并正常退出。该单条验证不等于已解决所有环境的解码收尾问题。

实验结束后核对过试跑进程已退出、GPU已释放、共享旧WiLoR bridge配置SHA-256未变。具体节点、PID、配置和激活记录属于私有部署证据，不随公开源码分发。

## 固定版本发布与新任务

在目标A800环境上已验证独立release的新任务入口：新源码WiLoR处理原视频10秒600帧，最高分策略生效、源PTS逐位一致；随后使用同一release实际跑ray，raw SHA、PTS、有效/推断状态和原extras全部保留。DROID的两项小型CUDA运算通过，这不等于完整SLAM重新验收。当前源码的本地全量回归为1079项通过、2项跳过，不能把工程测试当作图像贴合或真实事件时刻验收。

公开仓库提供通用模板和固定版本启动脚本，现场入口、节点与运行配置需独立维护。按[部署说明](../deploy/README.md)创建新release，再把生产模板复制到release外的私有配置目录；以下路径均为示例：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash deploy/run_release.sh /srv/egopipe/releases/RELEASE_ID run \
  --manifest /data/input/sessions.jsonl \
  --config /data/configs/pipeline-ray.json --output /data/runs/NEW_RUN_ID
```

现场配置应启用ray深度0.3秒、横向/手型0.12秒及 `highest_confidence`，不启用joint。三个模型bridge的命令、工作目录、`PYTHONPATH` 和配置资产都要固定到同一新release；GeoCalib实际bridge配置显式开启flush。GPU编号、CPU预算、临时目录和内存声明按目标节点填写，调度预算不是操作系统的硬资源限制。

只让后续新任务消费新release与新配置，保留正在运行任务的版本、依赖、环境和结果。使用新的输出目录，不自动回写旧产物；若只需处理已有raw，用独立 `smooth-hands` 命令。版本入口切换应保留原配置、摘要和回滚目标，启动时固定本次解析到的版本，不在旧进程中热改导入路径。私有运行记录与回滚记录留在源码发布目录之外。
