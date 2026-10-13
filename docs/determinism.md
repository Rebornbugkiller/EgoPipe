# 产物可复现性与确定性

同一份输入、同一份配置跑两次，产物应当逐位一致。默认**不是**这样：几何链里有两处非确定来源，需要显式打开开关才会消除。这篇记录它们的位置、实测影响和开启代价。

## 两个来源

| 阶段 | 非确定来源 | 开关 | 状态 |
|---|---|---|---|
| calibration | GeoCalib 的 `NMF2D` 用 `torch.rand` 生成随机初始基 | `seed` | 默认关 |
| camera | DROID-SLAM 稠密 BA 的 CUDA 非确定归约 | `deterministic` | 默认关 |
| index / hands / export | 无（依赖上游，上游确定则确定） | — | — |

### GeoCalib：NMF2D 的随机初始基

`third_party/GeoCalib/geocalib/modules.py` 的 `NMF2D._build_bases` 里：

```python
bases = torch.rand((B * S, D, R)).to(device)
```

它用随机初始基做 7 步非负矩阵分解迭代（`eval_steps`）。没有种子，所以每次前向传播的焦距估计都不同。

实测（同一进程、同一请求连跑三次）：

```
fx = 2022.098145 / 2037.108521 / 2043.923950
```

极差 21.8 px，约占焦距 1.1%。对比三个不同并发的运行，同一视频的 `fx` 差到 25 px。

配置里给 `seed` 后，推理前会设置 `torch.manual_seed` 和 `torch.cuda.manual_seed_all`：

```json
{
  "backend": "geocalib",
  "seed": 12345
}
```

实测三次 `fx` 完全一致。

### DROID-SLAM：CUDA 非确定归约

DROID 后端和上游仓库里都没有显式随机调用，差异来自 CUDA 上的浮点累加顺序（BA 优化里的 atomic 加法、非确定归约）。同一份输入两次的位姿：

```
positions  最大差 0.91263732  非零 10800/10800   （全部元素都变）
rotations  最大差 0.46325177  非零 32400/32400
```

配置里开 `deterministic`，会设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 并调用 `torch.use_deterministic_algorithms(True, warn_only=True)`：

```json
{
  "backend": "droid",
  "deterministic": true
}
```

用 `warn_only=True` 是因为 DROID 的 CUDA 扩展是手写的，未必每个算子都有确定版 kernel；严格模式会直接抛错导致跑不动。

## 为什么这个差异"看得见"

`hands` 阶段有个硬门槛 `max_projection_rmse_px`（默认 25）。内参一抖，投影 RMSE 就在阈值附近浮动，判定随之翻转。hands 阶段依赖帧索引和标定，不依赖 camera 位姿；RMSE 只由原始手部预测与内参计算。

实测一次对比里 8 个差异帧**全部**落在阈值 ±0.5 px 内：

```
base=24.886  res=25.024     ← 前者判通过，后者判不通过
base=25.007  res=24.762     ← 反之
```

所以差异不是精度退化，而是**边界帧的二值翻转**，且双向都有。检测分数本身完全相同（如 0.3335 vs 0.3335），翻转只发生在 RMSE 判定这一步。

这意味着：不开确定性开关时，产物差异**集中在阈值附近的少数帧**，不会扩散到全部数据；但它确实不可复现。

## 开启的代价

同一份数据（3 条视频 / 6 个片段，2×A100 常驻模式）：

| 配置 | 墙钟 | 吞吐（视频小时/墙钟小时） |
|---|---:|---:|
| 不开确定性 | 413 s | 1.53 |
| 开 `seed` + `deterministic` | 510–522 s | ~1.21 |

**慢约 25%。** 换成确定版 kernel 是有开销的。

## 怎么选

- **要可复现**（回归对比、验收、排查"改了哪里导致产物变了"）：打开两个开关。数据管线里这通常比 25% 速度值钱。
- **只跑一次性产出**：可以不开，但要接受哈希每次变化，且别拿两次的产物哈希做对比。

注意 `seed` 和 `deterministic` 都会进入任务键（`Task.key` 把整个 stage 配置混进哈希），所以**打开开关会让已有缓存全部失效**、所有任务重算一次。这是设计如此——配置决定产物，配置变了就该重算——但排期时要算上这笔。

## 验证方法

同一配置跑两次，逐阶段比对产物哈希。注意按**片段 ID 配对**，不要按"哈希去重后的集合"比——后者会把不同片段的文件混在一起，得出假差异。

```
同一配置 → run A / run B
逐阶段比对 artifacts[*].sha256：
  index       9/9 相同
  calibration 3/3 相同
  camera      6/6 相同
  hands      23/23 相同
  export     30/30 相同   （labels / parquet / provenance / quality 全部一致）
```

相关文档：[models.md](models.md)（后端配置）、[streaming-execution.md](streaming-execution.md)（并发与槽位）。
