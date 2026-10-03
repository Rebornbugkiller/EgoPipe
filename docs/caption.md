# 视频时间轴与动作 Caption

这些算子负责读准视频时间，先划分任务，再给可见动作标出起止时间。真实模型在外部 vLLM 服务中常驻，核心包不下载权重，也不训练权重。

## 启用单目具身双语标注

新版使用固定版本的 Qwen3-VL-8B-Instruct。只有 `stages.caption.mode: embodied_v2` 会启用新版；省略 `mode` 或设置 `legacy` 都保持旧行为。`configs/caption-embodied.json` 是单个 caption 阶段的配方，需要放到完整管线配置的 `stages.caption` 下，不能直接当成完整管线配置。

```yaml
stages:
  caption:
    backend: vllm
    mode: embodied_v2
    base_url: http://127.0.0.1:8000/v1
    model: Qwen3-VL-8B-Instruct
    # 填实际部署权重的不可变版本，不填 main/latest。
    model_revision: 填实际权重快照的提交哈希
    window_s: 20
    overlap_s: 2
    sample_fps: 2
    max_tokens: 4096
    max_images: 64
```

`model` 必须与服务对外的模型名一致，`model_revision` 必须明确提供。几何阶段继续使用原有配置和切片规则。新版首版支持本机 local/Ray 执行；跨机租约入口会提前报错。

处理顺序是 `index → caption_plan → caption → caption_export`。索引完成后，语义规划和几何处理可并行；字幕规划或标注失败不会抹掉已完成的几何结果。

| 阶段 | 默认行为 |
| --- | --- |
| 整源任务规划 | 240 秒窗口、20 秒重叠、0.2fps，每次最多 64 张图；按主要目标变化切任务 |
| 任务接缝复核 | 重叠区有冲突时复核交界附近最多 20 秒，2fps |
| 超长任务 | 超过 900 秒时等分，记录连续片段关系 |
| 任务内动作标注 | 20 秒窗口、2 秒重叠、2fps；窗口不跨任务边界 |
| 动作局部复核 | 低自评、边界不清或窗口接缝冲突时，最多 6 秒、8fps |
| 输出 | 同一次推理输出中英文，共用操作手、时间边界和 skill；默认最多 4096 tokens |

任务上下文只帮助理解，动作仍以当前画面为准。模型按连续、不重叠的时间轴输出，等待和观察也要保留；双手同时操作放在同一段，skill 对应主要动作。重叠窗口按中点划分归属，记录裁切和复核来源。同名但先后发生的两次动作不能只因文字相同就合并。

缺字段、非法 JSON、非法标签、时间空洞或重叠，默认会用相同图片做一次完整重标；`max_response_repairs` 只允许 0 或 1。重标仍不合法就失败，原响应、失败原因和两次调用成本都保留。截断、HTTP 和服务预算错误交给外层有限重试。不能延长已有动作或把解析缺口补成“无交互”。成功的粗窗口单独保存，恢复时只复用身份和内容校验通过的结果；模型版本、提示词、词表及任务上下文参与缓存身份。

任务的 `uncertain` 和 `boundary_ambiguous` 会传到规划、细窗口和导出；复核仍看不清时保留标记，并设置 `needs_review`。它们表示需要人工复查，不能当成已经通过质量验收。

HTTP 错误会保存状态码和最多 64 KiB 的服务错误正文，审计与算子共用同一次读取；读取诊断失败不会遮住原异常。没有服务返回的 token 用量就记未知，不能记成零。

本次 h20-9 的 vLLM 0.11.2 长测暴露出多模态缓存收发失步：请求预处理失败后，重试可能引用接收端没有的图片，导致输入线程退出。已用同版本缓存代码在 CPU 上重放首轮请求顺序复现。`scripts/start_caption_vllm.sh` 默认传入 `--mm-processor-cache-gb 0`，关闭这层缓存，图片仍照常预处理并送入模型。可用 `CAPTION_MM_PROCESSOR_CACHE_GB` 显式设置非负值；脚本始终清除会覆盖该参数的旧变量 `VLLM_MM_INPUT_CACHE_GIB`。关闭缓存的 GPU 稳定性与性能代价尚未复测，不能据此宣称所有 HTTP 500 已消除。

有界实验监督器在服务就绪后仍每 5 秒检查一次健康状态；连续失败至少 30 秒且至少 3 次才重启，避免短暂繁忙触发重启。每代独立扫描有限日志，发现未捕获的输入线程异常会立即关闭请求门并恢复。普通 HTTP 500 不会单独触发重启。最多重启两次，始终沿用原轮次截止时间。耗尽后字幕分支明确失败，几何可继续；旧服务无法确认清理或总预算到期时仍停止整轮。

修复复测工具 `scripts/verify_embodied_repair.py` 默认只核验已有视频与索引的哈希，不推理、不重复解码。显式 `--execute` 必须在带有本轮身份和截止时间的监督器内运行；短片、10 分钟、30 分钟依次只跑候选。长片第二个成功动作窗后会正常退出 worker，再启动新进程，核验成功任务命中缓存且没有新增模型请求。这是提交点恢复检查，不冒充运行中强杀恢复。真实验收与当前限制见[性能总记录](OPTIMIZATION_LOG.md)。

## 双语产物与固定技能词表

`captions.json` 的 `schema_version` 是 `embodied.caption.v2`，`time_reference` 固定为 `source_pts_seconds`。它包含 `task_description_zh/task_description_en`、完整 `tasks` 和 `segments`。另存 `tasks.json`，其版本是 `embodied.tasks.v1`。中间规划产物 `caption-plan.json` 的版本是 `embodied.caption_plan.v1`。

每个 task 包含 `task_id/start_s/end_s/task_zh/task_en`。每个动作段保留旧字段 `start_s/end_s/hand/action/object/caption`，增加 `task_id/skill/caption_zh/caption_en`。`caption` 必须等于 `caption_zh`，旧消费方仍能读中文。英文用动词开头的短句，保留操作手、物体和去向。`hand` 是 `left/right/both/none`。

skill 只接受参考文档的 86 类动作，以及字符串 `"None"`，一共 87 个值。`Other` 已在 86 类中，表示有可确认动作但不在其他标签内；`"None"` 表示没有交互，不是 JSON 的 `null`。词表和版本由 `src/ego_pipeline/skill_vocab.py` 统一维护，提示词、解析和导出使用同一份值，禁止临时造标签。

无法确认动作的区间写在模型原响应的 `unresolved_intervals` 中。它不属于可发布的动作标签；有界重标后仍无法判断，窗口就失败并保留原响应。不能用 `"None"` 或 `Other` 代替未知动作。

全部内部时间都是源 PTS，也就是视频原始时间戳，不会把首帧改成 0。动作区间包含起点、不包含终点，末段要覆盖末帧持续时间。回放才用源时间减去视频首帧时间，得到播放器上的秒数。导出到几何片段时按交集裁切，并保留 `source_action_ids` 和源区间，跨片动作可据此去重。

## 不带几何结果的回放

直接用源视频和字幕生成页面：

```bash
ego-pipeline caption-review --video /绝对路径/source.mp4 \
  --captions /绝对路径/captions.json --output /绝对路径/caption-review --serve
```

打开命令打印的本机地址；`--port` 默认为 8765。页面可以切换中文、英文、双语，显示当前 task、skill 和时间区间。旧字幕没有英文时明确显示“尚无英文标注”。所有模型文字都按纯文本展示，不解释成 HTML。回放目录只用符号链接引用视频，移动目录后要保证源路径仍可访问。

Python 接口为 `create_caption_review(video_path, captions_path, output_dir, *, video_index=None) -> str`，返回 `index.html` 的绝对路径。有已验证的整源索引时可传 `video_index`，回放只核验路径、尺寸、时间边界和实际首帧 PTS，不再重复完整解码。没传时会生成索引。原有 `ego-pipeline review` 也支持新字段与语言切换。

## 基础接口与旧模式

- `index_video(path) -> dict`：用 PyAV 完整解码，输出 `video_path,width,height,frame_count,timestamps_s,duration_s,start_s,end_s,fps,time_base`。`timestamps_s` 是源 PTS 秒数，严格递增；不自动归零。`duration_s = end_s - start_s`，结束时间包含末帧持续时间。
- `iter_frames(video_path, frame_start=0, frame_end=None, *, timestamps_s=None)`：逐个返回 `(全局展示帧号, 源 PTS 秒数, RGB numpy 数组)`，区间包含 start、不包含 end。传入完整索引时先定位到前一个关键帧，再按 PTS 精确过滤，B 帧和变帧率不会改写帧号。未传索引时从头解码。
- `read_frames(...)`：同样参数，把小批次读成列表。长视频用迭代接口，避免占满内存。
- `caption_windows(index, window_s=20, overlap_s=2, sample_fps=2)`：输出窗口 ID、源起止秒数、全局帧区间和抽样帧号，最后一个窗口截到视频末尾。
- `VLLMCaptioner(config).run(request) -> {"captions": 绝对路径}`：输出本次任务目录中的 `captions.json`。
- `merge_captions(paths, output_path) -> 绝对路径`：合并源 PTS 时间轴上的窗口结果。

请求需要 `video_path`、`full_timestamps_s`（完整视频索引；也可由 `video_index.timestamps_s` 提供）、`window`、`output_dir`。`timestamps_s` 可以保留当前任务的时间轴切片，解码不会把它当完整索引。流水线同时传入 `frame_start/frame_end/video_index` 便于追溯。

## 旧模式 vLLM 配置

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

## 旧模式合并与限制

只把不同窗口中“同一只手、同动作、同物体”且时间交并比（重叠时长除以合并后时长）至少 0.7 的片段视为重复。时间不重叠的同名动作不会吞掉；来源、窗口及不同文字描述会保留。窗口边缘不确定且不能满足阈值的重复片段仍可能存在，保守保留给质检，不凭文本相似度强行合并。

所有片段时序使用源 PTS。若播放工具把视频首帧归零，界面显示时间需要减去 `index.start_s`。当前局部复核和合并策略属于首版工程基线，真实动作准确率、边界误差、遮挡编造比例和吞吐仍需样本评测。

测试通过本地 HTTP 服务验证真实协议、JPEG 抽帧、失败传播和严格解析；用 FFmpeg 生成带非零 PTS 的变帧率 MP4，验证 seek 后的帧号和像素与完整解码一致。
