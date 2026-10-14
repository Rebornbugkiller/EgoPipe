# 真实模型接入与能力边界

这里的适配器会调用真实开源模型。缺依赖、权重或标定时直接失败，不会拿合成结果顶替。仓库中的 CPU 测试验证接口转换、时间轴、左右手和失败处理；真实模型精度、CUDA 编译兼容性和吞吐需要在目标部署环境单独验证。

## 已实现的接口

所有后端都提供 `get_backend(name, config).run(request)`，请求和产物格式见 [backend-contract.md](backend-contract.md)。Torch、上游模型包和 OpenCV 都懒加载，安装核心包不触发模型下载。

| 后端 | 实际调用 | 当前边界 |
|---|---|---|
| `geocalib` | 官方 `GeoCalib(weights=本地路径).calibrate(..., shared_intrinsics=True)` | 均匀采样、共享针孔内参；有标定直接复用；暂不导出鱼眼参数 |
| `wilor` | 官方 YOLO 检测器、`ViTDetDataset`、`WiLoR.load_from_checkpoint` 和 MANO | 跨帧批量重建；左右手还原；保留 MANO 参数；未加入视频时序网络和出画补全 |
| `droid` | 官方 `Droid.track` 和完整序列 `terminate` | 单目相对尺度；完整原始时间轴；未接 Metric3D、HaWoR 动态遮罩或闭环断段判定 |
| `orb_slam3` | 官方 `Examples/Stereo/stereo_euroc` 可执行文件 | 已校正且精确同步的针孔双目；IMU 分支明确报不支持；保留官方最大地图轨迹 |
| `command` | 安全 argv 子进程＋JSON 文件协议 | 便于不同模型使用独立 Python 环境；超时杀进程组；校验路径、schema 和时间轴 |

HaWoR 已完成一次研究性相机系对照，但仍不是本仓库已经集成的后端：它在官方 120 帧样例上能用 infiller 补齐缺口，却没有解决有效帧的手型抖动，且结果对焦距敏感。HaMeR、DPV-SLAM、VGGT-SLAM 和 Metric3D 仍是待实测的对照方案。需要先把对应上游输出转换成统一产物，再用 `command` 接入。单目相机产物保持 `relative`，不会把尺度强写成米；WiLoR 使用 `metric_estimated`，二者默认没有共同 `scale_id`，禁止直接融合到世界坐标。

## 环境和本地模型文件

各模型按官方说明单独安装。记录上游 commit、Python/Torch/CUDA 版本和权重 SHA256；生产任务配置应写入这些版本/指纹，使缓存不会错误复用替换后的权重。不要把 WiLoR、DROID、GeoCalib 的依赖盲目装进同一个环境。

- [GeoCalib 官方源码](https://github.com/cvg/GeoCalib)：本地 checkpoint 必须与官方 extractor 架构兼容。配置 `weights` 必须是文件路径，不能填会触发下载的 `pinhole`/`distorted` 别名。
- [WiLoR 官方源码](https://github.com/rolpotamias/WiLoR)：需要官方 `wilor_final.ckpt`、`model_config.yaml`、`detector.pt`，以及自行取得授权的 MANO 资产和 `mano_mean_params.npz`。检测器类别须为 `0=左手, 1=右手`。默认不启用 FP16、编译或跳层，以免把精度变化混进基线。
- [DROID-SLAM 官方源码](https://github.com/princeton-vl/DROID-SLAM)：需要本地 `droid.pth` 和已编译好的 CUDA/lietorch 扩展；`repo_path` 指向官方仓库根目录。遵守 Ray 的 `CUDA_VISIBLE_DEVICES`，在分配到的设备中使用 `cuda:0`。
- [ORB-SLAM3 官方源码](https://github.com/UZ-SLAMLab/ORB_SLAM3)：先编译官方 `stereo_euroc`，提供词典 `ORBvoc.txt`。官方 demo 开启 viewer 且包含实时等待；无桌面环境可安装 `xvfb-run` 并配置 `launcher`。它是正确性接入基线，吞吐优化要另做基准。

代码、权重、MANO、数据许可分别登记。WiLoR/HaWoR/MANO 研究限制、ORB-SLAM3 GPL 以及模型权重许可不能互相替代。项目不会自动接受许可，也不会自动拉取受限权重。

配置片段（放在流水线对应 stage 的配置中）：

```yaml
calibration:
  backend: geocalib
  repo_path: /opt/models/GeoCalib
  weights: /models/geocalib/pinhole.tar
  device: cuda
  sample_frames: 8
  seed: 12345          # 可选；固定后焦距可复现，见 determinism.md

hands:
  backend: wilor
  repo_path: /opt/models/WiLoR
  weights: /models/wilor/wilor_final.ckpt
  detector_weights: /models/wilor/detector.pt
  model_config: /models/wilor/model_config.yaml
  mano_dir: /models/mano
  mano_mean_params: /models/mano/mano_mean_params.npz
  device: cuda
  batch_size: 32
  detection_threshold: 0.3
  rescale_factor: 2.0
  ambiguous_detection: reject
  max_projection_rmse_px: 25

camera:
  backend: droid
  repo_path: /opt/models/DROID-SLAM
  weights: /models/droid/droid.pth
  buffer: 1024
  target_pixels: 196608
  deterministic: true  # 可选；开了位姿可复现，慢约 25%，见 determinism.md
```

### WiLoR 的坐标处理

官方预测来自翻转后的手部裁切。适配器把左手的 3D 点和 2D 点翻回原图，再利用原始内参的 `fx/fy/cx/cy` 和模型给出的 21 组 2D/3D 对应点求相机平移，不假设主点在画面中央。投影误差超过配置阈值时，保留原预测并把该只手标为无效。

左手腕旋转采用 `S R S`，其中 `S=diag(-1,1,1)`；这样腕部局部坐标也被镜像，旋转仍为右手系。最终腕位置使用实际第 0 关节，不能拿模型的平移量代替腕点。官方 MANO wrapper 已把关节排成腕、拇指、食指、中指、无名指、小指，指尖为 4/8/12/16/20，无需再次重排。

同一帧发现多只同侧手时，默认 `reject`，避免把旁人的手默认为佩戴者。可以显式选 `highest_confidence` 进行覆盖率对照；这种策略不等于身份跟踪。产物保留检测数量、框、分数、原始关节、MANO shape/pose/global orientation 和投影误差，后续可接时序网络而不重跑检测。

### DROID 的连续序列

按官方 demo 的图像面积缩放后，从底部和右侧裁成 8 的倍数，内参按裁切前缩放比例调整。使用全视频原始帧号送入 DROID，避免长视频 timestamp 被其 float32 缓冲区舍入；最终输出恢复准确的原始 PTS。官方 `terminate()` 已把位姿变成相机到世界的 `T_world_camera`，适配器不会再次求逆。

GPU 网络在后端实例中复用，每个视频的地图状态独立重建。第一遍跟踪结束后，按官方方法再次解码完整视频，给所有原始帧回填轨迹。`buffer` 是关键帧容量，不是输入帧数；长视频达到容量时明确失败，必须调整容量和显存预算后重跑，不会把两段独立 SLAM 偷偷拼在一起。

显式开启[长视频模式](long-video.md)后，上述完整序列指一个独立训练片段。容量失败可保留原失败记录后最多二分两层；各子片使用新任务身份和局部坐标，不能拼成连续轨迹。`prepared_frame_cache` 默认开启，复用本后端第一遍缩放后的输入供第二遍重放，实测省约 15% 的 camera 时间。未显式给上限时按本次实际占用自动定容，超过 16GiB 的整条长视频自动退回两遍解码（仍然正确，只是慢）；60fps 的 300 秒片段载荷约 10GiB，在默认范围内。

`valid` 表示输出有有限、合法的位姿，不代表模型已证明厘米级准确。官方入口不返回可靠的逐帧跟踪置信度，文件中记录这一限制。此版本未加入 HaWoR 的动态区域屏蔽，也未接 Metric3D 的尺度恢复。

### ORB 的双目输入

本适配器严格要求：

- `source=provided`，`stereo.rectified=true`、`synchronized=true`、`time_offset_s=0`。
- 左右目相同针孔内参和分辨率、零畸变；这表示已经完成**双目立体校正**，并不是各自单独去畸变。
- `T_left_right` 表示右相机到左相机的变换，旋转为单位阵，平移为 `[baseline_m,0,0]`。
- 原始左右视频 PTS 精确一致；任务不能包含 `imu_path`。

```yaml
camera:
  backend: orb_slam3
  executable: /opt/models/ORB_SLAM3/Examples/Stereo/stereo_euroc
  vocabulary: /models/orb/ORBvoc.txt
  scratch_dir: /local-scratch
  launcher: [xvfb-run, -a]
  timeout_s: 14400
```

运行时生成 EuRoC 布局 PNG 和针孔设置，调用原生程序，再读取 `SaveTrajectoryEuRoC` 的纳秒时间戳和 `T_world_camera`。原生导出只保留最大地图，未导出的帧标无效，不跨地图插值。临时 PNG 在任务完成或普通异常后清理；杀机器等硬故障后需按运维规则清理本地 `ego-orb-*` 残留。全视频双目 PNG 可能很大，须先验证本地盘容量。

IMU 路线还涉及时间偏移、噪声、外参方向以及原生 body 轨迹转 camera 轨迹，当前没有把它伪装为已支持；需要独立校验后的 `command` 实现。适配器不会悄悄丢弃 IMU，降级为纯双目应由输入会话显式移除它。

## 独立 Python 环境桥接

可以在模型环境安装本仓库（`pip install --no-deps -e /opt/ego-data-pipeline`），或明确设置 `PYTHONPATH` 指向源码。模型环境仍需安装核心数据转换用的 numpy、PyAV 等依赖。

把前面的 WiLoR 参数单独写成 `/configs/wilor.json`，再配置：

```yaml
hands:
  backend: command
  argv:
    - /opt/envs/wilor/bin/python
    - -m
    - ego_pipeline.backends.bridge
    - --backend
    - wilor
    - --config
    - /configs/wilor.json
    - --request
    - '{request}'
    - --response
    - '{response}'
  timeout_s: 600
  resources: {cpus: 2, gpus: 1}
```

`request.json` 包含当前任务帧区间和时间轴，子程序输出 `response.json`：

```json
{"hands": "/efs/results/current-attempt/hands.npz"}
```

父进程只接受当前输出目录里的绝对路径，并校验 NPZ 的几何 schema 和逐帧 PTS。argv 不经过 shell，日志写 `backend.log`。超时杀整个进程组，不把孤儿 GPU 子进程留在后台。

直接后端能常驻模型。上面的单次 command/bridge 为环境隔离优先，每个任务启动一次环境并加载权重；不能把它算成常驻推理的吞吐。大规模运行应按模型划分 Ray Worker 环境并使用直接后端，或者另外接入经过验证的常驻模型服务。

## 测试和现场验收

```bash
python -m pytest tests/test_backends.py -q
```

CPU 测试用精简上游替身检查真实接口的数据转换：GeoCalib 共享内参、WiLoR 跨帧批次与左右手/腕点、非居中和非等焦距内参、DROID 缩放与位姿方向、网络复用、外部命令退出/超时、轨迹漏帧及 IMU 能力边界。替身只在测试里存在。

现场先用 10 秒视频确认权重加载、CUDA 扩展和产物回放，再跑带真值样本与长序列。DROID buffer 溢出、最大地图保留比例、WiLoR 多人歧义和投影误差应进入质量报表。100 小时试跑前，不把这些 CPU 测试当作 H20 吞吐或模型精度验证。
