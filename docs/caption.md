# 视频时间轴与动作 Caption

这两个算子负责读准视频时间，以及给可见动作标出起止时间。真实模型在外部 vLLM 服务中常驻，核心包不下载权重。

## 接口

- `index_video(path) -> dict`：用 PyAV 完整解码，输出 `video_path,width,height,frame_count,timestamps_s,duration_s,start_s,end_s,fps,time_base`。`timestamps_s` 是源 PTS 秒数，严格递增；不自动归零。`duration_s = end_s - start_s`，结束时间包含末帧持续时间。
- `iter_frames(video_path, frame_start=0, frame_end=None, *, timestamps_s=None)`：逐个返回 `(全局展示帧号, 源 PTS 秒数, RGB numpy 数组)`，区间包含 start、不包含 end。传入完整索引时先定位到前一个关键帧，再按 PTS 精确过滤，B 帧和变帧率不会改写帧号。未传索引时从头解码。
- `read_frames(...)`：同样参数，把小批次读成列表。长视频用迭代接口，避免占满内存。
- `caption_windows(index, window_s=20, overlap_s=2, sample_fps=2)`：输出窗口 ID、源起止秒数、全局帧区间和抽样帧号，最后一个窗口截到视频末尾。
- `VLLMCaptioner(config).run(request) -> {"captions": 绝对路径}`：输出本次任务目录中的 `captions.json`。
- `merge_captions(paths, output_path) -> 绝对路径`：合并源 PTS 时间轴上的窗口结果。

请求需要 `video_path`、`full_timestamps_s`（完整视频索引；也可由 `video_index.timestamps_s` 提供）、`window`、`output_dir`。`timestamps_s` 可以保留当前任务的时间轴切片，解码不会把它当完整索引。流水线同时传入 `frame_start/frame_end/video_index` 便于追溯。

## vLLM 配置

```yaml
base_url: http://127.0.0.1:8000/v1
model: Qwen/Qwen3.5-9B
# 可选，只填环境变量名；不把密钥写进配置。
api_key_env: EGO_VLLM_API_KEY
timeout_s: 180
sample_fps: 2
max_image_edge: 768
max_tokens: 2048
review_enabled: true
review_confidence_threshold: 0.5
review_window_s: 6
```

服务须支持该模型的多图输入、JSON 输出和 `chat_template_kwargs.enable_thinking=false`。每张图片前附相对窗口秒数，图片按 JPEG data URL 发送；一次只传当前窗口抽帧。服务器具体版本与显存参数要在 H20 上验证，不能凭 HTTP 测试声称模型已跑通。

模型只允许输出 JSON 对象，`segments` 的字段为 `start_s/end_s/hand/action/object/caption`。时间是窗口相对秒数，适配器检查后转换成源 PTS。`hand` 为 `left/right/both/none`，未知物体用 `unknown`，没有可辨认动作可返回空数组。缺字段、非法时间、NaN、截断输出、服务错误都会使任务失败，交由调度器重试；不会补假文字。

低自评值或边界含糊时，最多对一个不超过 6 秒的局部区域以 8fps 复核一次。复核只覆盖该区域，区域外的原片段保留；跨边界片段会剪开并记 `clipped_by_review`。产物保留原始解析结果、两次抽帧号、复核区域和仍不确定的标记。`confidence` 是模型自评，未经真值校准，不是真实概率，也不是训练集质量分数。

## 合并与限制

只把不同窗口中“同一只手、同动作、同物体”且时间交并比（重叠时长除以合并后时长）至少 0.7 的片段视为重复。时间不重叠的同名动作不会吞掉；来源、窗口及不同文字描述会保留。窗口边缘不确定且不能满足阈值的重复片段仍可能存在，保守保留给质检，不凭文本相似度强行合并。

所有片段时序使用源 PTS。若播放工具把视频首帧归零，界面显示时间需要减去 `index.start_s`。当前局部复核和合并策略属于首版工程基线，真实动作准确率、边界误差、遮挡编造比例和吞吐仍需样本评测。

测试通过本地 HTTP 服务验证真实协议、JPEG 抽帧、失败传播和严格解析；用 FFmpeg 生成带非零 PTS 的变帧率 MP4，验证 seek 后的帧号和像素与完整解码一致。
