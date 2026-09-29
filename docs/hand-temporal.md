# 手部时序处理：使用与边界

这个 CPU 算子读取已有手预测，把短时间内不合理的跳动压下去。原视频、原始预测、内参和原始 PTS 均保留。它不重新运行 WiLoR，也不降低帧率。

当前推荐试用 `local_poly`、120 毫秒总窗口。它是离线短窗二阶拟合，会读取前后帧；窗口内按真实时间拟合，适用于不规则 PTS。实现版本 `ego.hand_temporal.v1.1`。原生约60fps真实样例已经实测，30fps/VFR已做工程测试，尚未通过多场景模型质量验收。

## 处理已有预测

从项目根目录执行，输出必须是新目录：

```bash
.venv/bin/python -m ego_pipeline smooth-hands \
  --hands ./input/hands.npz \
  --camera ./input/camera.npz \
  --config configs/hand-temporal-120ms.json \
  --output artifacts/hand-temporal-example
```

产物包括 `hands_raw.npz` 原文件副本、`hands.npz` 处理结果、`provenance.json` 参数/版本/输入输出 SHA256/耗时。传 `--camera` 时，另存处理结果对应的 `labels.npz` 和 `labels.parquet`；相机内容保持不变，手部57D来自处理版。命令没有 `provenance.json` 成功标志的输出不可当成完整结果。原始 NPZ 必须保留，不能把处理版再次当原预测滤一遍。

`--config` 接受纯时序参数 JSON/YAML；不要把整条管线配置传给这个参数。已有上游预测要用此独立命令，避免代码版本变化导致旧 GPU 任务缓存失效。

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

每只手独立处理。无效帧、超过 `max_gap_s` 的 PTS 缺口、观测/推断状态改变时断段，保留 `valid` 和 `inferred`，不新增插值帧。已知剪切或身份切换可写入 `extras['hand_temporal_break_before']`，类型为 `(N,)` 或 `(N,2)` 布尔数组；True 表示从本帧重新开始。

它不会自动发现镜头剪切、检测器把左右认错、同侧身份变化，也没有新增“置信度降权”。当前没有三维点可信度标定，不能凭检测分数或动作快就擅自删点。已有遮挡误判仍需模型/跟踪改进。

120毫秒是时间窗口，不是固定帧数。在约60fps内侧一般包含7帧；30fps可能只有3帧，二阶拟合可能几乎不滤。要给30fps选新窗口并单独验收，不能直接沿用本次效果。段首尾平移窗口，最多使用窗口内未来帧；不适合宣称实时零延迟。

## 验证和复现

```bash
PYTHONPATH=src .venv/bin/python scripts/benchmark_hand_temporal.py \
  --hands ./input/hands.npz \
  --camera ./input/camera.npz \
  --calibration ./input/calibration.json \
  --output artifacts/hand-temporal-grid

PYTHONPATH=src .venv/bin/python scripts/render_hand_comparison.py \
  --source ./input/source.mp4 \
  --raw ./input/hands.npz \
  --filtered artifacts/hand-temporal-example/hands.npz \
  --calibration ./input/calibration.json \
  --output artifacts/comparison.mp4
```

评测比较四种离线窗口和三种 One Euro 截止频率。报告区分腕位置、旋转和腕系指尖的高频代理，还检查低频动作滞后、速度峰值比例、投影改动、骨长、原始元数据及耗时。投影改动只是与 raw 的差，不是图像真值误差。

对照视频左边 raw、右边候选，两个画面来自同一源帧，逐帧重新解码校验输出 PTS。`--start-s/--end-s` 可取局部区间，`--crop x0 y0 x1 y1` 可放大固定区域；不会改变输出时间间隔。

工程测试覆盖恒定/线性运动、旋转跨±π、VFR、缺失/重入画、骨长、快速动作合成脉冲、深度过冲、跨块拼接、缓存和失败恢复。抖动代理下降不等于精度提高，仍需在多场景和接触时刻做人工验收。
