# 本地标注回放

回放页用来对照源视频检查手部投影、标注状态和动作 caption。视频直接通过符号链接读取；页面只携带抽样坐标，不会把视频帧转成图片塞进 HTML。

```python
from ego_pipeline.review import create_review

html_path = create_review(
    video_path="/efs/session/video.mp4",
    camera_path="/efs/results/camera.npz",
    hands_path="/efs/results/hands.npz",
    calibration_path="/efs/results/calibration.json",
    captions_path="/efs/results/captions.json",
    output_dir="/efs/review/session",
    synthetic=False,
)
```

返回 `index.html` 的绝对路径。输出目录包含：

- `index.html`：无 CDN、无外部依赖的播放器。
- `review.json`：不超过 10fps 的可视化坐标、原始时间戳和标注状态。
- `source.mp4`：指向源视频的符号链接，不复制视频。

在能访问源视频的机器上启动：

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory /efs/review/session
```

在浏览器打开 `http://127.0.0.1:8000/`。直接双击 HTML 时浏览器可能拦截 JSON 读取，请使用这个本地 HTTP 服务。服务会跟随视频符号链接；迁移回放目录时，需要保证源视频仍可访问。

## 能检查什么

- 播放、暂停、拖动进度条、前后切换采样帧。
- 绿色左手、蓝色右手；每手 21 个关节和骨架连线。
- 补全结果用虚线；无效手、相机后方的点不画。
- 展示源 PTS、原始帧号、相机和左右手有效性、轨迹段号。
- 展示相机与手的尺度来源、共同尺度标识、是否允许世界系融合。
- 按动作起止时间显示 caption，重叠动作分别显示。

抽样只影响回放。NPZ、Parquet 的原始完整时间轴不变。页面显示最近的抽样帧及其时间偏差；没有 0.11 秒内的邻近标注时隐藏叠加。

`synthetic=True` 时，页面会显著提示“合成工程样例，不是模型预测结果”。真实标注不能设置为合成数据来掩盖缺失模型结果。

## 对齐限制

相机和手的时间轴必须精确一致，而且首帧 PTS 必须和源视频匹配。caption 必须声明 `time_reference=source_pts_seconds`。不会静默接受窗口相对时间。

默认把浏览器播放的 0 秒映射到源首帧 PTS。个别浏览器对带起始偏移或编辑列表的 MP4 处理不同，可以用“显示同步微调”调整预览。它只改显示，不改原始数据。

针孔投影要求 `calibration.camera` 包含 `width,height,fx,fy,cx,cy`，分辨率必须与视频相同。针孔投影不能正确覆盖畸变源图，所以以下情况明确关闭关节叠加，仍允许播放与检查状态：

- 非零畸变、鱼眼或未知投影模型。
- 标定分辨率和视频不同。
- 视频带旋转显示元数据。
- 没有提供内参。

要恢复叠加，请使用显式校正后的视频及对应针孔内参。`calibration_path`、`captions_path` 可以为 `None`，分别表示暂不投影、暂不显示 caption。

字幕只保存在外部 JSON 中，并通过 DOM 的 `textContent` 展示。即使来源文本包含 HTML 标签，也会原样显示为文字，不会执行脚本。JSON 不写入 NaN 或 Infinity；无效点使用 `null`。

该页检查投影和时序，不等于已经验证 3D 精度或米制尺度。浏览器能否播放视频还取决于编码支持；H.264 MP4 通常兼容性较好。

## 可直接播放的标注视频

安装可选依赖 `pip install -e '.[review]'`，在 `ego-pipeline review` 命令后加 `--overlay`。
回放目录会另存 `overlay.mp4`：逐帧叠加左右手 21 点、骨架、有效标记和当前动作字幕。
它使用完整标注帧率，保留原始帧间隔，播放时间从零开始；预览视频不带音轨。
中文字体可通过 `--font /absolute/path/to/font.ttc` 指定。

`overlay.json` 记录帧数、源首帧 PTS 和是否为合成结果。完整几何仍保存在 NPZ/Parquet，
视频只用于人工检查。左右手用绿、蓝两色区分，补全结果用虚线；缺失手不画。
