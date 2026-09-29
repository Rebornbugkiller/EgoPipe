# 57D 与坐标约定

57D 是每帧训练数据的导出格式。中间结果仍保存完整 21 个关节、旋转矩阵和模型原始数组。

## 数组含义

`CameraTrack` 使用相机到世界的旋转 `R_world_camera` 和相机中心的世界位置。`HandTrack` 使用相机系 21 个真实关节点，以及腕到相机的旋转 `R_camera_wrist`。相机坐标约定为 OpenCV 右手系：x 向右、y 向下、z 向前；接入其他模型时必须先转换轴方向。

左右手固定为 `[left, right]`，腕为关节 0，指尖依次为 `[4, 8, 12, 16, 20]`（拇指、食指、中指、无名指、小指）。模型接入层负责转到这个关节顺序，不能把其他骨架直接塞进来。

| 维度切片（左闭右开） | 内容 |
| --- | --- |
| `[0:3]` | 相机在该段局部世界中的位置 |
| `[3:9]` | 相机旋转前两列，先整列 0，再整列 1 |
| `[9:24]` | 左手五个指尖在左腕坐标中的 xyz |
| `[24:27]` | 左腕在相机坐标中的真实位置 |
| `[27:33]` | 左腕到相机的旋转 6D |
| `[33:48]` | 右手五个指尖在右腕坐标中的 xyz |
| `[48:51]` | 右腕在相机坐标中的真实位置 |
| `[51:57]` | 右腕到相机的旋转 6D |

指尖变换为 `R_camera_wrist.T @ (tip_camera - wrist_camera)`。腕的位置必须取真实腕关节，不能用 WiLoR 等模型的 `pred_cam_t` 替代。旋转必须是正交且行列式为 +1 的矩阵；对左手做镜像后要恢复正确的旋转，不能直接导出行列式为 -1 的反射矩阵。

## 时间、断段和无效值

相机和手必须使用完全相同的原始时间戳，不自动插值、舍入或改成恒定帧率。轨迹 `segment_ids` 表示失跟踪后恢复形成的独立段，同一个编号不能跨不连续片段复用。

`export_57d` 以每段首个有效相机帧作为局部世界原点，写出 `world_origin_frame_indices`。如果真正首帧无效，它会明确记录后续有效帧的索引。不同段没有保证连续，不能跨段计算位移。

`features_57d` 形状为 `(T,57)`。`valid` 为 `(T,3)`，顺序为相机、左手、右手；`feature_valid` 为 `(T,57)`。无效块统一填 NaN，`hand_inferred` 单独保存补全状态。手部有效时可以保留补全预测，但下游能按标记过滤。有效性不能用零坐标代替。

## 尺度融合

- `metric_calibrated`：存在标定尺度依据，位置单位为米。
- `metric_estimated`：模型估计的米制结果，位置单位为米，不保证测量级准确。
- `relative`：相对单位，不能直接当成米。

`scale_id` 是建立共同尺度后的来源标识。只有双方的非空 `scale_id` 和 `scale_status` 都相同，`fuse_world_hands` 才允许相加；否则抛出 `ScaleMismatchError`。两边独立声称“米”不表示尺度一致。

尺度不一致时仍可导出独立的 57D 块，世界系关节全部为 NaN，`world_valid` 为 false，`world_unit` 为 `unavailable`。共同相对尺度的世界关节使用 `shared_relative_unit`，明确不写成米。

## 读写与评估

```python
from ego_pipeline.geometry import (
    load_camera_track, load_hand_track, export_57d,
    quality_summary, write_57d_parquet,
)

camera = load_camera_track("camera.npz")
hands = load_hand_track("hands.npz")
data = export_57d(camera, hands)
write_57d_parquet("annotations.parquet", data, metadata={"model_version": "记录实际版本"})
report = quality_summary(camera, hands)
```

NPZ 使用 `allow_pickle=False` 读取。`extras` 可保存 MANO 参数、原始关节、内参和版本等数值或字符串数组；对象数组会拒绝保存。Parquet 将多维数组拉成固定长度列表，并在 `ego.geometry` schema 元数据里记录原形状、尺度、布局和调用方传入的模型版本信息。写入尝试目录和最终提交由调度层负责。

`quality_summary` 报告覆盖率、补全比例、速度分位数、加速度均方根和速度异常值。加速度只是抖动线索，也可能来自真实快速动作，不能冒充精度。不会自动删掉异常帧。

`trajectory_errors(predicted, reference, rigid_align=False)` 要求完全相同的时间轴与分段。它报告 ATE（位置绝对误差）和相邻帧 RPE（相对运动误差）。可按段做只含旋转和平移的 SE(3) 对齐；不允许缩放，所以尺度误差会留在报告里。刚体对齐至少需要三个不共线的对应点。米制预测与米制真值可直接比较；相对单位仅在明确使用共同 `scale_id` 时可比。
