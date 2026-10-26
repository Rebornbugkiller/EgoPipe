# 英文动作 Caption 标注

Caption 把视频里的操作写成带起止时间的英文动作句，方便检索、复核和训练。它是一条独立通路，只需要视频，不等待相机或手部几何结果。模型生成的是待复核标注，格式正确不代表内容准确。

## 模型与运行边界

- 默认候选：[Cosmos3-Super](https://huggingface.co/nvidia/Cosmos3-Super)。只加载 `Cosmos3ReasonerForConditionalGeneration`，不加载整套视频生成模型。官方模型卡使用 OpenMDW1.1，并声明支持商业和非商业使用；具体分发仍按固定版本条款登记。
- 对照：[Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct)，Apache-2.0。
- 两者没有在本仓库目标 A800 上完成真实权重加载、质量或吞吐验收。这里不声称已达到第一视角动作 caption 的 SOTA。Flora 等只允许非商业研发的权重不作为生产默认。

模型服务需要独立环境。核心项目不会安装 Torch/vLLM，也不会在加载配置时下载权重。配置固定权重、processor 与模型运行时版本；换模型、提示词、抽帧配方会产生新任务身份。

默认先用 30 秒核心窗和前后各 3 秒上下文，按 4 FPS 初标；跨窗动作和疑难边界按 8 FPS 复核。4/8 FPS 指临时视频的均匀时间网格。源视频及其原始时间戳保留，回填公式为 `source_time = context_start_pts + proxy_time`。逐帧证据保留原帧号、实际 PTS、重复映射和选帧误差；不能去重后重排时间，也不能把 8 FPS 当成已经取得逐帧边界真值。

## 准备独立模型服务

以下路径是示例，替换为现场绝对路径。先确认驱动与 CUDA 12.8 二进制兼容，不自动升级共享机器的驱动。先审阅新 release，再用于新任务；不要改写现有任务正在使用的环境或 release。

官方 [Cosmos Reasoner 说明](https://github.com/NVIDIA/cosmos/blob/main/cookbooks/cosmos3/reasoner/README.md)给出只加载 Reasoner 的后端；本配置采用 vLLM 0.19.1/CUDA 12.8，并固定插件源码 commit。

```bash
uv venv --python 3.13 --seed /opt/envs/ego-caption
uv pip install --python /opt/envs/ego-caption/bin/python --torch-backend cu128 \
  'vllm==0.19.1' 'torch==2.10.0' 'transformers==5.5.1' \
  'vllm-cosmos3 @ git+https://github.com/NVIDIA/cosmos-framework.git@a2a7409efd6b8559193245d142be03eb57f17819#subdirectory=packages/vllm-cosmos3' \
  'transformers-cosmos3 @ git+https://github.com/NVIDIA/cosmos-framework.git@a2a7409efd6b8559193245d142be03eb57f17819#subdirectory=packages/transformers-cosmos3'
```

这是待现场验证的固定依赖组合。安装成功不代表 GPU 可用。`transformers-cosmos3` 不在 PyPI，需要显式安装上面的固定源码子包。启动器核对实际 vLLM、Torch、Transformers、CUDA 版本及两个插件的同一安装 commit，保存 `runtime-manifest.json`；若不匹配配置中的 `runtime_revision` 会拒绝启动。完整安装包版本表不含下载 URL，并计算 `runtime_content_sha256`，进入服务记录和 caption 任务身份。不要为了绕过检查把配置写成 `latest` 或随便改一个字符串。

本配置按 [CUDA 12.8 GA 原生驱动要求](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)检查 Linux 驱动至少为 570.26。550 系列会被拒绝；没有启用尚未验收的兼容模式，也不会修改共享驱动。

2026-10-21 现场检查：`cluster_3` 的 570.211.01 驱动满足要求，`cluster_4` 的 550.144.03 不满足。Caption 使用前者的独立环境，手部几何继续使用后者的原环境。两边共享 EFS 的固定版本权重，不能把缓存下载完成当作模型服务已经可用。

vLLM 0.19.1 在查询显卡时会把 `CUDA_VISIBLE_DEVICES` 解析为整数，直接传 `GPU-…` UUID 会导致启动失败。启动器仍按 UUID 选卡、加锁和复查占用，只向模型进程传数字编号，并固定 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。启动前用同一模型 Python 和 CUDA 环境读取实际可见设备的 UUID，逐卡核对顺序并保存到 `runtime-manifest.json` 的 `cuda_mapping`；映射不一致或探针退出后显卡被占用就拒绝启动，不假设 CUDA 编号一定等于 `nvidia-smi` 编号。

先把样例复制为现场配置，并将 `service_accounting` 改成本轮服务记录的绝对路径。下面两份现场配置分别填写 `/data/caption-services/cosmos/service-accounting.json` 和 `/data/caption-services/qwen/service-accounting.json`。创建临时媒体根目录后，使用核心项目的 Python 只读预检；默认不会创建服务运行目录、启动服务或下载权重。`--gpus` 必须明确指定最多四张 A800 80GB，编号或 UUID 均可。已有占用、重复选择和非本配置硬件会被拒绝。

```bash
mkdir -p /data/caption-configs /data/caption-runs
cp /srv/egopipe/releases/new/configs/caption-cosmos.yaml /data/caption-configs/cosmos.yaml
cp /srv/egopipe/releases/new/configs/caption-qwen.yaml /data/caption-configs/qwen.yaml
```

```bash
PYTHONPATH=/srv/egopipe/releases/new/src /opt/ego-core/bin/python /srv/egopipe/releases/new/scripts/caption_server.py \
  --config /data/caption-configs/cosmos.yaml \
  --python /opt/envs/ego-caption/bin/python \
  --gpus 0,1,2,3 \
  --runtime-dir /data/caption-services/cosmos \
  --media-root /data/caption-runs
```

确认预检输出后，增加 `--execute` 才会以前台监督器方式启动。若权重缓存缺失，vLLM 启动可能下载固定 revision 的权重，需要事先核对模型缓存目录和磁盘空间。服务只绑定本机地址，媒体读取也限定在 `--media-root`；caption 输出目录必须位于这个根目录内。

`server.log` 保留加载和错误日志。`service-state.json` 的进程状态不等于模型已经就绪；需要另外确认 `/v1/models` 返回预期模型，并完成短视频真实推理。停止只针对这个运行目录启动的监督器，仍需显式执行：

```bash
PYTHONPATH=/srv/egopipe/releases/new/src /opt/ego-core/bin/python /srv/egopipe/releases/new/scripts/caption_server.py \
  --runtime-dir /data/caption-services/cosmos --stop --execute
```

监督器持有 GPU 锁，等待自己启动的进程组退出后再释放。它不会停止其他 GPU 进程，也不删除锁文件。`service-accounting.json` 在服务运行时的 `gpu_hours` 为 `null`，退出后才记录整个占用时间乘以卡数，包含加载和空闲时间。被强制杀死留下的 `running` 记录不是完整成本。

生产配置先从 release 样例复制到现场配置目录，例如 `/data/caption-configs/cosmos.yaml`，再填写绝对路径 `service_accounting: /data/caption-services/cosmos/service-accounting.json`，绑定本轮实例；Qwen 使用自己的配置、运行目录和记录。不要修改已有任务使用的 release 配置。启动器与标注命令都传入同一份现场配置。

默认 `allow_unattested_service: false`，真实推理没有绑定运行记录时拒绝运行。标注入口核对服务地址、模型/processor 版本、运行时内容摘要、PID 和进程启动标识，每次请求前后确认实例一致，并将完整摘要纳入任务身份。只有开发用的外部服务才显式设置 `allow_unattested_service: true`；该模式标记为 `unattested`，GPU 成本未知，也不允许跨运行复用缓存。测试替身不等于生产模型验证。

评测可以在服务退出后刷新原实例成本，但服务地址、PID、进程启动标识、启动时间和版本必须与本轮开始时一致；重用目录启动的下一轮服务不能套进上一轮成本。

Cosmos 与 Qwen 顺序使用同一组卡；停止 Cosmos 后，用现场 `qwen.yaml` 和新的运行目录启动 Qwen。不要同时启动两模型，也不要把 HTTP 客户端任务的耗时当成整套 GPU 成本。

## 执行与复核

```bash
PYTHONPATH=/srv/egopipe/releases/new/src /opt/ego-core/bin/python -m ego_pipeline caption \
  --manifest /data/source-catalog/sessions.jsonl \
  --config /data/caption-configs/cosmos.yaml \
  --output /data/caption-runs/cosmos

PYTHONPATH=/srv/egopipe/releases/new/src /opt/ego-core/bin/python -m ego_pipeline precheck-web \
  --caption-dir /data/caption-runs/cosmos
```

普通清单最少含 `session_id` 和 `video_path`，可附加 `start_s/end_s` 指定原始 PTS 区间。预检准入清单需要配置 `precheck_config`，消费时重新核对用途、当前技术扫描、快照和完整原片指纹；报告模式的技术候选不能冒充已获准提交。原始画面数值不参与 Caption 准入。

每个模型结果版本都保留 `captions.json`，记录源指纹、窗口、原始模型响应、取帧证据、质量与版本信息。某些窗口失败时保留部分结果和失败列表，不补写猜测文本，也不把整条视频标成完整成功。工作台可以只加载 caption，定位视频、修改描述和时间、增删拆合动作段并接受或拒绝。页面播放时间是源 PTS 减去视频起点；显示与导出的标注保持源时间。

播放或拖动进度条时，蓝色标记当前动作，并默认在动作列表内自动滚动；绿色框仍表示正在编辑的动作，播放不会改写未保存的编辑。可关闭“跟随播放”，也可选择 1×、1.5×、2× 倍速。

动作列表和编辑区的阅读预览默认把常见英文动作词组加粗标红，例如 `picks up`、`insert`、`closes`；可关闭“动作词标红”。编辑时高亮实时更新，原文、复制文本和导出都保留原样。高亮是词组匹配的阅读辅助，不生成新的动作标注，也不代表语义质量验收。

部署时可用 `EGO_CAPTION_UI_PATH` 指向 release 外的绝对 HTML 资源路径；服务逐请求读取该路径，便于独立更新页面而不打断正在生成的播放缓存。资源保留版本副本和 SHA，切换在 release 外完成；未设置时仍使用 release 内置页面。

页面默认优先使用独立的 720p H.264 无声流畅预览，保留原帧率和帧间时间，目标码率上限约 1.6 Mbps。缓存尚未就绪时先用原画播放，并显示生成或排队状态；就绪后保留当时的播放位置和暂停状态，自动切到预览。“原画”也可手动选择。预览生成失败、状态查询失败或预览媒体播放失败时继续用原画，原画也失败则明确报错。缓存不作为标注输入，不改源视频、源 SHA 或标注时间；生成中的文件不会用于播放。

人工修订写入独立历史，绑定模型 `result_version` 和复核 revision。旧页面或旧模型结果的保存会返回 409，原始模型产物不会被人工编辑覆盖。导出时区分原始模型结果与人工复核版本；未经人工复核的结果保持 `unreviewed`。

## 人工评估

评估样本从现场固定的数据批次中显式导出；使用 `catalog export --import-id` 绑定当前批次并保存筛选条件，方法见[原始数据入口](source-catalog.md)。对照模型使用同一输入和原始时间区间，不用旧试跑样本作为默认输入。

人工真值 JSON 示例：

```json
{
  "schema_version": 1,
  "human_verified": true,
  "sessions": [{
    "session_id": "source-video-example",
    "source_sha256": "完整源视频SHA256",
    "start_s": 10.0,
    "end_s": 40.0,
    "full_video_reviewed": true,
    "events": [{"id": "gold-1", "start_s": 11.0, "end_s": 15.0}],
    "reviews": {
      "对应模型result_version": {
        "complete": true,
        "decisions": [{
          "segment_id": "对应模型片段id",
          "status": "accepted",
          "gold_event_id": "gold-1",
          "errors": []
        }]
      }
    }
  }]
}
```

`events` 必须包含人工检查到的全部动作，包括模型漏掉的动作。每个模型版本单独保存完整 `decisions`，覆盖全部生成片段；`accepted` 表示可直接采用，`edited/rejected` 分别表示需要修改/拒绝。`errors` 可记 `object/hand/hallucination`。`gold_event_id` 由人确认语义对应，评测再检查时间交并比至少为 0.5；不能让模型自己评价自己的正确性。

```bash
PYTHONPATH=/srv/egopipe/releases/new/src /opt/ego-core/bin/python -m ego_pipeline caption-evaluate \
  --prediction /data/caption-runs/cosmos \
  --prediction /data/caption-runs/qwen \
  --gold /data/caption-gold.json --output /data/caption-comparison.json
```

依次比较人工直接采用率、动作召回率、边界误差中位数/P95，最后比较 GPU 小时；同一真值动作被多个重复片段命中只算一次召回。缺完整人工复核、源指纹或结果版本不匹配、窗口部分失败时返回 `unverified`，不选出默认优胜模型。质量相同但成本尚未核验时，也不靠未知成本选出优胜者。模型加载、工程测试、语义质量和成本分别记录。
