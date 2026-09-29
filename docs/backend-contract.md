# 模型适配器契约

模型依赖放在独立环境，核心包不自动下载权重或接受许可证。

`get_backend(name: str, config: dict)` 返回常驻对象，提供 `run(request: dict) -> dict[str, str]`。
结果字典的键为 `calibration` / `camera` / `hands`，值为本次输出目录内的绝对文件路径。

请求包含：`video_path`、可选 `right_video_path` / `imu_path`、`timestamps_s`（本任务的原始时间戳列表）、
`frame_start`（包含）、`frame_end`（不包含）、`calibration`（字典或 null）、`output_dir`。
另有 `full_timestamps_s` 为完整视频时间轴，供 PyAV seek 后按 PTS 精确取帧。
camera 任务总是完整序列；hands 任务为独立连续帧批次。

calibration JSON：`camera` 包含 `width,height,fx,fy,cx,cy,distortion_model,distortion`；
`source` 为 `provided` 或 `estimated`。双目还包含 `right_camera`、`stereo`（`T_left_right` 4×4、
`baseline_m`、`synchronized`、`time_offset_s`）；IMU 包含 `imu`（`T_camera_imu`、`time_offset_s`、
`gyro_unit=rad/s`、`accel_unit=m/s2`、噪声配置）。

几何产物用 `ego_pipeline.geometry` 的 save/load 函数读写 NPZ（不允许 pickle）。
CameraTrack：timestamps_s、positions(T,3)、rotations(T,3,3)、valid(T)、segment_ids(T)、scale_status、scale_id。
HandTrack：timestamps_s、joints_camera(T,2,21,3)、wrist_rotations_camera(T,2,3,3)、valid(T,2)、inferred(T,2)、scale_status、scale_id。
时间轴须精确对应索引；不能悄悄插值或补零。手顺序左、右；关节采用腕0、拇指1–4、食指5–8、
中指9–12、无名指13–16、小指17–20；指尖4/8/12/16/20。旋转为右手系正交旋转。
camera positions/rotations 分别为 t_world_camera / R_world_camera。

scale_status 为 `relative` / `metric_estimated` / `metric_calibrated`。
scale_id 只有尺度经过共同校验/对齐才设置为共享非空值；不能仅凭两个算法都声称输出米就伪造一致。

所有错误必须抛出异常并给出缺少的依赖、输入或权重；禁止在真实模型不可用时生成假预测。
