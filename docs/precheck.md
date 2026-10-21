# 原始 Ego 视频独立预检

预检在标注前检查整条原始视频，输出证据和分用途准入清单。它不删除、剪切、转码原文件，不启动 WiLoR、DROID 或付费云标注。普通单目 MP4 不需要 IMU、标定或音频。

## 安装和运行

基础检测使用 ffprobe 和 PyAV 内置的 FFmpeg 解码器。画质与截图使用 NumPy、Pillow；光流使用 OpenCV；可选手部检测使用 MediaPipe CPU。安装可选依赖：

```sh
python -m pip install -e '.[precheck]'
python -m ego_pipeline precheck \
  --input-dir /data/raw \
  --config configs/precheck.yaml \
  --output /data/precheck
```

如果镜像源只列出旧版 MediaPipe、提示找不到 `mediapipe>=0.10.35`，可对本次安装指定 `--index-url https://pypi.org/simple`，不必修改系统的软件源。目标服务器访问官方源较慢时，可先从 [官方 PyPI](https://pypi.org/project/mediapipe/0.10.35/#files) 获取匹配系统的 wheel，按官方 SHA-256 校验后传入独立 `wheelhouse/`，再用 `PIP_FIND_LINKS=/绝对路径/wheelhouse python -m pip install -e '.[precheck]'` 安装；其余依赖仍从原镜像获取。Linux 与 macOS 的 wheel 不能混用。

也支持 `--manifest /data/videos.jsonl`，与 `--input-dir` 二选一。目录递归扫描大小写 `.mp4`；不扫描输出目录。清单每行一个对象，路径相对清单文件解析，保留可选来源信息：

```json
{"source_id":"recording-001","video_path":"raw/a.mp4","provenance":{"recording_id":"session-001","mount":"head"}}
```

`source_id` 可省略，默认使用输入路径摘要；符号链接保留输入别名，并解析实际文件用于读取。已有会话清单的 `session_id` 也可作为来源 ID。清单不要求标注流水线的其他会话字段。来源 ID 重复会拒绝整份清单；文件缺失、读取失败则单独记录，不影响其他文件。首版只接受本地普通文件；挂载盘路径可用，不自动下载 TOS/HTTP 对象。

程序返回批次快照路径，并在标准错误输出逐条进度。退出码 `0` 表示检查批次完成（可以含排除和待复核），`1` 表示至少一个检查执行失败或命令配置失败，`130` 表示中断。默认不会启动服务。

## 模式与模型

`configs/precheck.yaml` 默认 `mode: report`，规则未校准。这个模式生成候选结论和证据，但 `accepted.*.jsonl` 始终为空。

准备本地 [MediaPipe HandLandmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) `.task` 文件，在 `analysis` 中设置 `model_path` 和 `model_sha256`。相对模型路径以配置文件目录为基准。代码不下载权重；部署方需记录模型来源、使用条件和实际 SHA-256。

未配置模型时基础检测仍可运行，HandPose 进入待复核。配置了模型但文件缺失、哈希不符、依赖缺失或检测崩溃，记录 `error`；不能冒充“没有手”，也不能人工直接改为通过。MediaPipe 使用 CPU、IMAGE 模式，最多检测两只手，每张稀疏样本独立检测。无手、单手、双手分别统计，默认不要求双手同时出现。这不识别手是否属于佩戴者，不证明真实手物交互。

配置或运行环境不支持的情况不会静默放行：多视频轨、无法可靠解释的显示矩阵、非直角旋转、HDR、异常时间轴等进入复核。直角旋转和有效像素宽高比在分析前应用，报告保留编码尺寸、显示尺寸及变换顺序。模型输入按最长边缩小；手框映射回显示后的原始像素尺寸，再计算局部质量。

macOS 受限沙箱可能让 MediaPipe 在 CPU 模式下仍因图形服务不可用而退出。程序会记录 worker 失败、退出码和日志路径；应在正常进程／目标服务器验证环境，不能通过改规则绕过。本次工程验证包含 MediaPipe 0.10.35、OpenCV contrib 4.11.0.86 和官方模型的无手合成视频调用链，不代表真实 Ego 视频手部检出率。

2026-10-19 在 A800 主机的独立 CPU 环境完成补验：Python 3.10.12、FFmpeg 4.4.2、PyAV 17.1.0、MediaPipe 0.10.35、OpenCV contrib 4.12.0.88。88 项相关回归（含 4 项本地 HTTP 测试）、11 项命令行测试全部通过。真实模型在无手合成视频和由官方 `thumb_up.jpg` 编成的 2 秒视频上分别得到 0、1 的抽样手部可见率；无手区域质量为 `null`，有手区域质量有实际测量值。这只验证工程调用链，尚未完成 200 条真实 Ego 视频校准、5% 误筛目标或净节省验收。

## 指标如何计算

流程：扫描 → 完整 SHA-256 → ffprobe → 全片严格解码并共享采样 → 手部和运动 → 规则判断。先哈希是为了让同内容的副本复用媒体检测。对新内容，采样和完整解码共用一次解码；本地源在检查前后各读取一次完整哈希以检查变化，不能声称整个预检只读取一次。

- 默认均匀样本每 10 秒一张；每 60 秒额外采一个 2 秒、5 fps 窗口。按原始 PTS（帧展示时间戳）取样，保留非零／负起点及可变帧率。只在同一窗口、真实时间差不超过 0.5 秒的相邻样本间计算运动。
- 所有帧解码至 EOF，检查中间损坏与时间轴。达到样本上限后仍继续解码，但记录 `sample_limit_reached` 并禁止通过。没有完成的检查不算全片通过。
- 画质先在解码像素上计算，随后才保存 JPEG 证据；不会把 JPEG 证据重新压缩引入的问题算到源文件上。全画面模糊在固定最长边尺度计算；块状失真在原始显示分辨率的 8/16 像素网格计算；局部模糊把原始手部区域统一到 96×96。原始小手不会因为放大而变成“大手”。
- 曝光、模糊、低信息量、冻结等底层候选阈值均属于检测配方，必须连同业务规则校准。画质比例是均匀样本比例，不是完整视频时长占比。
- 静止与冻结分别记录；冻结表示相邻抽样图像极少变化，无法单独证明设备故障。场景跳变也是短窗口候选，不覆盖所有剪辑点。
- 相机运动由背景特征拟合，操作候选用手附近相对背景的残差运动。跟踪失败记为不可测，不能算“静止”或“没操作”。缺 OpenCV 时几何风险和操作活跃度不可测，基础画质仍可用。
- 均匀帧与连续窗口分别统计，避免短窗口被重复加权。报告列出实际观测的运动区间，其他间隙保持未知；开头／中间／结尾统计是样本分布，不输出虚假的“连续有效操作秒数”。

| 指标 | 单位／分母 |
| --- | --- |
| `duration_s`、`fps`、`width`、`height` | 实际时间轴秒数、声明平均 fps、显示像素尺寸 |
| `black_ratio`、`overexposed_ratio`、`blur_ratio`、`low_information_ratio` | 均匀样本帧比例 |
| `blockiness_mean` | 均匀样本的原生网格边界灰度差候选均值 |
| `border_ratio_mean` | 均匀样本边缘近黑区域占比均值；不自动裁掉边缘 |
| `hand_visible_ratio`、`hand_usable_ratio`、`single_hand_ratio`、`two_hands_ratio` | 均匀样本帧比例 |
| `hand_small_ratio`、`hand_edge_ratio`、`hand_blur_ratio`、`hand_dark_ratio`、`hand_overexposed_ratio` | 检测到的手实例比例；无实例时 `null` |
| `freeze_ratio`、`static_ratio` | 有效连续样本帧对比例 |
| `operation_active_ratio` | 手附近与背景均可跟踪的帧对比例；不是全片操作时长比例 |
| `tracking_failure_ratio`、`shake_ratio`、`scene_change_ratio` | 对应可测帧对比例；首版仅输出几何风险，不能配置为 HandPose/Caption 拦截规则 |

每项统计的实际分母在 `denominators` 中。底层候选参数可在 `analysis` 中调整，完整默认值和校验见 `ego_pipeline.precheck.settings.DEFAULTS`。任何检测参数、代码、依赖版本或模型哈希变化都会改变检测缓存身份。

## 规则和结果

两种用途独立判断：`handpose` 为手部标注，`caption` 为动作描述（云路线的 Lite 粗切也应使用该用途）。结果为 `pass`、`exclude`、`review`、`error`。仅 `pass` 可进入相应用途；其他都暂缓或排除。排除是调度资格，不是推理失败，不能触发付费重试。

`rules` 包含 `revision`、`calibrated`、`common`、`handpose`、`caption`。每个规则写成 `指标名: {min: 数值, max: 数值}`，可只提供一个边界；公共规则和用途规则同时满足才通过。缺指标、异常值或空规则进入复核，不能按零值处理。未经校准不能自动通过。首版不提供可直接用于生产的默认排除阈值。

在独立验收集上确认规则之后，填写规则版本、设 `calibrated: true`，再显式设 `mode: enforce` 发布通过清单。仅改准入规则时复用已有检测指标；改检测参数需要重检。`--force` 跳过缓存，失败结果默认会重新尝试。

每次运行生成不可变的 `runs/<批次ID>/`，全部文件写完后才原子更新 `latest.json`。中断不发布半成品清单，已经成功的检测缓存下次复用。一个输出目录只允许一个写入进程。

批次目录包含：

- `reports/<来源ID>.json`、`reports.jsonl`：源身份、覆盖、逐项指标、证据时间、原因、版本及成本。
- `summary.json`、`summary.csv`：批次汇总。
- `index.html`：本地浏览证据截图和完整报告，所有用户文本转义。
- `candidates.handpose.jsonl`、`candidates.caption.jsonl`：候选通过记录，不能直接提交。
- `accepted.handpose.jsonl`、`accepted.caption.jsonl`：只在 enforce 模式发布的通过记录。
- `pending.handpose.jsonl`、`pending.caption.jsonl`：自动流程暂缓送标的素材。enforce 下汇集所有非通过项；report 下包含全部素材，候选通过也不送标。保留原始决定、原因和源哈希，`requires_manual_confirmation: false` 表示不强制人工处理。
- `exclude.*.jsonl`、`review.*.jsonl`、`error.*.jsonl`：分用途排除、复核和失败清单。

相同 SHA-256 只检测一次，每种用途选择来源 ID 排序最靠前的合格代表。没有合格代表时不假定其他副本已经通过。报告保留全部来源关系；代表资格随规则或复核重新计算。

### 提交前验证契约

Python 几何流水线可显式开启预检门禁。使用同一检测环境和本批实际配置，把当前快照的手部通过清单交给 `run`：

```sh
python -m ego_pipeline run \
  --manifest /data/precheck/runs/BATCH/accepted.handpose.jsonl \
  --precheck-config /data/precheck-production.yaml \
  --config /data/geometry.json --output /data/new-geometry
```

整份清单核验成功后，才创建会话、索引视频或启动标注。空清单、普通会话、混合批次、待复核、失败、旧快照和源文件变化都会拒绝。输出中的 `precheck-admissions/` 保存每次提交回执，关联原视频哈希、分类来源、质检报告和通过结论。不带 `--precheck-config` 的旧会话入口保持兼容，所以新批次的启动脚本必须显式带上该参数；既有不可变发布包也需确认包含此功能，不能只给旧脚本换一份清单。

独立工具仍提供 `ego_pipeline.precheck.service.verify_admission(entry, route=..., config=...)`，其他消费方需在付费调用或 GPU 任务提交前调用；配置必须为当前生效配置。也可先用命令核对整份通过清单：

```sh
python -m ego_pipeline precheck-verify \
  --manifest /data/precheck/runs/BATCH/accepted.caption.jsonl \
  --route caption --config /data/precheck-production.yaml
```

检查用途、当前批次、规则、检测配方、模型、报告结论，并重算源文件 SHA-256。旧批次清单、report 模式候选、源文件变化、错误用途均拒绝。调用方还应保持输入不可变直至任务读取完成，避免验证后的文件变化。仅生成报告不代表已有生产流水线自动启用了门禁。

新一批从正式目录重新选数时，先保留选数清单、导入批次与筛选条件，再检查完整原视频。流程是自动质检、通过后自动送标、未通过进入 Pending 暂缓打标。检测完整且没有媒体异常的素材，可由 AI 检查画面证据和指标，记录为 `review_kind: ai`；异常或拿不准时保留原因和时间点，不要求逐条人工确认。后续可以自动重检，人工只是可选的处理入口。AI 记录要写清实际查看的时间点、通过理由与抽样范围，不能把抽样观看写成全片逐帧视觉检查。人工表单记录为 `review_kind: human`，旧记录保持人工类型兼容。两类通过都受同一解码与覆盖条件限制，AI 不能绕过媒体异常。

`mode: enforce` 只发布已通过的记录，不会把未校准规则自动变成通过。AI 可保存 `decision: review`，在兼容的内部状态下表示 Pending；这类记录不会进入通过清单。未通过、检测失败和待判断都保留原始决策与原因，自动流程不会把它们送标。AI 通过和人工通过在页面、历史和提交回执里分别标明。同一报告、同一用途已有人工结论时，后续 AI 重检只留历史，不能覆盖人工判断。不要补写不存在的旧质检记录，也不要用旧标注结果反推原片已经合格。

### 把标注产物接回质检工作台

已完整结束的长视频批次，可以从成功提交和提交时的准入回执准备手部质检清单：

```sh
PYTHONPATH=src python scripts/prepare_reviewed_hand_qc.py \
  --run-dir /data/new-geometry \
  --admission-receipt /data/new-geometry/precheck-admissions/ADMISSION_ID.json \
  --output /data/reviewed-hand-qc-input.jsonl
python -m ego_pipeline hand-qc \
  --manifest /data/reviewed-hand-qc-input.jsonl --output /data/hand-qc
```

工具只导入成功的最终片段，校验任务提交、原片、raw/filtered 标签和时间轴，保留原 `video_id`、片段原始 PTS、内参和相机轨迹。清单同时绑定原视频预检报告、AI 或人工结论及回执哈希。失败片段不导入，部分完成状态明确保留。提交时通过只表示原视频具备送标资格，标注结果仍需单独质检。该工具不会改写标签或把结果当真值。

## 视频质检工作台

预检完成后启动页面，`--run-dir` 指向含 `latest.json` 的输出根目录：

```sh
python -m ego_pipeline precheck-web --run-dir /data/precheck --port 8766
```

浏览器打开 `http://127.0.0.1:8766`。页面无需 Node.js、打包或外部前端服务，静态资源随 Python 包安装。服务读取当前批次，点击刷新可加载新预检或复核结果。

手部用途可以直接打开 `http://127.0.0.1:8766/?route=handpose#precheck`，无需每次重新切换用途。

左侧“手部标注质检”在同一个工作台内提供已有 handpose 的自动检查、后台任务、批次复核、效果评估和阈值校准。该模块挂载于同源 `/hand-qc/`，共用 **8766 一个服务**，不依赖额外的 8767 进程。窄屏可通过顶部“手部标注质检”按钮进入。视频预检与标注质检分别保存结果和人工记录，切换模块保留预检页面草稿。

默认手部结果目录为 `<预检目录>/hand-qc`；已有结果可直接指定，无须复制或迁移：

```bash
ego-pipeline precheck-web --run-dir /data/precheck --hand-qc-dir /data/hand-qc --port 8766
```

`hand-qc-web` 兼容命令也启动这个完整工作台，默认端口统一为 8766；只需运行一个服务。只有手部质检数据时，原视频预检模块显示未加载结果。

Mac 与 A800 使用相同的 Python 服务、前端文件和路由，不按操作系统维护两套页面。差异只应在安装依赖、服务启动路径、数据目录和模型路径；远端必须实际同步发布并重启服务才会获得新功能，本地修改不会自动部署。远程访问仍使用下方 SSH 转发方式。手部标注质检使用流程见 [hand-qc.md](hand-qc.md#网页工作台)。

- **按用途筛选**：手部标注和动作描述各自显示通过、排除、待人工复核、检查失败；支持名称、来源和原因搜索、排序、分页。
- **看原视频和证据**：播放器支持拖动进度；点击抽样截图查看对应画面和原始 PTS，并定位原视频。手部框只展示在实际检测过的截图上。浏览器不支持原视频编码时保留证据查看入口，不转码或修改源文件。
- **看分项指标**：全画面质量、手部区域、运动候选、文件信息和开头／中间／结尾的样本分布。保留样本分母；不可测显示“未测”，不转换为零，不推算全片有效时长。
- **保存人工结论**：选择当前用途，填写复核人、通过／排除及判断依据。服务端重算源 SHA-256，核对当前批次、报告和规则后保存，生成新快照，保留历史。检查失败、损坏、覆盖不足、手模型缺失等不能强行改为通过。其他页面或 CLI 已更新批次时拒绝旧提交，刷新后可继续使用本页草稿。
- **导出清单**：批次 CSV 和当前用途的候选／准入、排除、待复核、失败 JSONL。`report` 模式下人工通过仍只进入候选清单，`accepted.*.jsonl` 保持为空。页面不调用标注服务，也不修改生产模式。

服务只绑定本机地址，不含账号系统。远程服务器上的批次可通过 SSH 转发访问，无需开放公网端口：

```sh
# 服务器上
python -m ego_pipeline precheck-web --run-dir /data/precheck --port 8766
# 本机另一个终端，替换为自己的服务器 SSH 别名
ssh -N -L 8766:127.0.0.1:8766 server-alias
```

视频从批次记录的源路径读取，所以服务必须运行在能访问这些路径的机器上。仅复制报告而没有原片时，可以看已有证据，但不能播放或提交复核。复核人字段是操作记录，不是登录身份认证；共享机器上的身份管理需要在正式多用户部署时另外接入。

## 人工复核

准备 JSONL，明确绑定当前报告、源指纹、用途、规则版本，并说明复核人和证据：

```json
{"report_id":"报告中的ID","source_sha256":"报告中的完整SHA-256","route":"caption","rules_revision":"uncalibrated","decision":"pass","reviewer":"张三","evidence":"已核对原片 10–45 秒，动作清楚"}
```

```sh
python -m ego_pipeline precheck-review --run-dir /data/precheck --reviews /data/reviews.jsonl
```

复核只接受 `pass` 或 `exclude`。损坏、检测失败、缺模型的 HandPose、采样覆盖不足、源变化或显示／时间轴异常不能直接人工改成通过，需修复后重检。未校准业务规则可由明确人工复核逐条判断；report 模式仍不发布通过清单。

历史保存在 `reviews.json`，复核会生成新批次快照，使旧清单失效。原报告保留。更换源内容、规则或检测配方后，旧复核不自动套用。

## 校准、误筛和费用验收

至少准备 200 条代表性原视频，调参和验收各约 100 条。同一原始录制及其转码／裁切版本使用同一 `group_id`，完全重复也必须在同一组。头戴／胸戴、室内外、不同长度、手套、遮挡、精细操作、快速运动、长等待分别抽样；先固定划分再调阈值，验收集不参与调参。

人工标签示例（区间以原片开始为 0 的秒数，按起点排序且不重叠）：

```json
{"source_id":"recording-001","source_sha256":"完整SHA-256","split":"eval","group_id":"original-session-001","routes":{"handpose":{"worthwhile":true,"effective_intervals":[[10,25],[40,55]]},"caption":{"worthwhile":true,"effective_intervals":[[10,60]]}}}
```

坏文件无法获得可信时长时，由人工提供 `duration_s`。有效内容必须给有效操作区间；无价值用途写 `worthwhile:false` 和空区间。

```sh
python -m ego_pipeline precheck-evaluate --run-dir /data/precheck \
  --labels /data/labels.jsonl --output /data/precheck-evaluation.json
```

分别输出调参／验收集、两种用途的误筛条数、误筛有效时长、坏数据通过条数，以及暂缓的有效时长。时长按 SHA-256 去重，已经有合格代表的副本不算有效内容损失。目标是验收集误筛有效操作时长不超过 5%；暂缓内容单列，不能藏入复核队列。程序不自动调阈值、不自动切换 enforce，也不把样本点估计当作生产准确率保证。

费用可在每条标签中补充 `cost`。所有金额必须同币种，零费用明确填零；未知费用省略或填 null。示例只说明结构，不代表报价：

```json
{"currency":"CNY","basis":"estimated","overhead":{"compute":0.1,"read":0,"review":0.2,"scheduling":0},"downstream":{"handpose":{"amount":1,"actually_avoided":true,"evidence":"调度账本中明确未派发"},"caption":{"amount":0,"actually_avoided":false},"lite":{"amount":0,"actually_avoided":false}}}
```

`basis` 为 `measured` 或 `estimated`。HandPose、Caption、Lite 的费用互不重复。只有 enforce 下的非通过用途，且有实际避免证据，才计入避免的费用。净节省 = 实际避免的下游费用 − 计算、读取、复核、调度开销。缺费用、缺证据或混合币种时净额为 `null`；混合实测与估算时标为估算。开销需覆盖失败尝试、重跑、人工复核，不能只填最后一次成功检查。

原始运行成本另记在 `attempt-ledger/`：包含失败与成功检查；中断留下 running 记录，不伪造已测 CPU 成本。当前报告 `cost` 是本次尝试，`analysis.cost` 在缓存命中时是历史检测成本，不能重复相加。PyAV 读取字节不等于物理磁盘或网络流量；ffprobe、操作系统缓存及模型读取没有完整 IO 计量，缺测保留 null。

## 能力边界

首版不会可靠分类纯走路、录屏、看电视、第三人称、佩戴者身份或真正手物交互；这些仍需业务样本验证后的分类模型。近似去重、镜头污渍原因分类、重型视频质量模型属于后续实验。不用“画面好不好看”衡量操作数据价值。CPU、低纹理或手检测失败也不能被写成标注精度结论。

参考：[FFmpeg 检测组件](https://ffmpeg.org/ffmpeg-filters.html)、[MediaPipe 手部模型](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)、[OpenCV 光流](https://docs.opencv.org/4.13.0/d4/dee/tutorial_optical_flow.html)。
