# 流式执行与常驻工作槽

`scheduler: streaming` 让一个任务完成后立即推进所属视频。旧的 `barrier` 模式保留，方便用相同源码、质量配置和输入做对照。

下面展示七卡、64 CPU 预算的参数示例；现场按可用硬件调整，两卡模板见后文。

```yaml
executor: ray
scheduler: streaming
streaming:
  active_sessions: 14
  in_flight: 16
  geometry_slots: 7
  cpu_slots: 4
  fingerprint_slots: 2
  cpu_budget: 64
  stop_admission_after_s: 6000
  deadline_after_s: 7200
```

也可用 `admission_deadline_epoch`、`deadline_epoch` 指定绝对 Unix 时间。相对和绝对时间同时配置时取较早截止。Python 本地调试线程不能抢占正在进行的文件读取；生产运行还需结合模型服务的超时及进程退出检查。

## 生产配方：2 卡常驻

`configs/production-2gpu.json.template` 是两卡常驻配置的现场起点。所有 `/REPLACE_WITH_*` 都是占位符，不表示路径已存在；按[模型接入](models.md)准备现场模型配置，再按[部署说明](../deploy/README.md)从固定 release 启动。该模板不代表当前集群上的最佳配方。

关键取值：

| 项 | 值 | 为什么 |
|---|---|---|
| `streaming.geometry_slots` | 2 | 硬约束：必须**严格等于** Ray 可见 GPU 数，否则启动即 `ValueError` |
| `budget.gpu_count` | 2 | 与上面保持一致，报告口径才对得上 |
| `scheduler` | `streaming` | 一个任务完成就推进所属视频，不等整轮 barrier |
| 三阶段 `backend` | `resident_command` | 模型常驻，免掉每任务重新加载权重 |
| `long_video.enabled` | `true` | 需要虚拟片段调度时开启；关闭时按整视频处理 |

`resident_command` 的接法见[常驻模型服务](resident-model-services.md)；每个阶段仍用各自的独立 Python 环境（`.wilor-venv` / `.droid-venv`），环境隔离不变。

### 为什么"多开"卡在卡数上

`geometry_slots` 严格绑定 Ray 可见 GPU 数，而每个几何 Actor 终生持有 `num_gpus=1`。默认**一个槽 = 一张卡 = 同一时刻一个任务**。可见八张卡时将 `geometry_slots` 写成 8。`cooperative_feed` 可在槽内复用模型做并发供料，但收益需要在同一批正式输入上单独验证。

### 现场部署步骤

```bash
# 1. 从已选定源码的模板准备 release 外的私有配置
cp configs/production-2gpu.json.template /absolute/private-config/pipeline.json
# 替换 /REPLACE_WITH_*；模型命令的 cwd/PYTHONPATH 指向同一 release

# 2. 准备各模型的独立环境配置，将模板中的 --config 改成对应绝对路径：
#    independent-geocalib.json  需要 repo_path / weights / model_revision
#    independent-droid.json     再加上 buffer / target_pixels
#    independent-wilor.json     再加上 detector_weights / model_config /
#                                mano_dir / mano_mean_params / batch_size
#    字段含义和取值见 models.md；确定性开关（seed / deterministic）在这里开

# 3. 显式指定卡，卡数必须等于 geometry_slots
CUDA_VISIBLE_DEVICES=0,1 bash /absolute/path/to/deploy/run_release.sh \
  /absolute/project/releases/RELEASE_ID run \
  --manifest /absolute/private-config/sessions.jsonl \
  --config /absolute/private-config/pipeline.json \
  --output /absolute/runs/NEW_RUN_ID
```

第 2 步的三个文件不在仓库里，每个现场按自己的路径和权重指纹准备，保存在 release 外。已有任务正在引用的共享配置继续保留，新任务需要调整时使用独立副本。`model_revision` 必须记录上游 commit 和权重指纹，否则换权重后缓存会被错误复用，详见[模型接入](models.md)。

模板本身不写确定性开关——`seed` 和 `deterministic` 属于各模型自己的配置，放在第 2 步的 `independent-*.json` 里。配置方式和验证边界见[产物可复现性](determinism.md)。注意开关会进入任务键，改动会让已有缓存整体失效。

仓库只跟踪审核过的通用配置和模板；替换好的现场配置留在私有目录，不随源码发布。

## 实际依赖


```text
指纹/本机 MP4 准备 → index → calibration ┬→ camera ────────┐
                                        └→ hands → temporal
                                                          ↓
                                                   当前视频 export
```

手块按原始帧起点拼接。时序处理只在完整、有序手轨迹上执行。导出的任务输入使用白名单，运行状态、完成时间和工作槽不进入任务键。切换同一源码下的 barrier/streaming 或改变并发上限，不会改变已有预测任务的键。

## 资源与失败边界

- 只有一个几何池，Ray Actor（常驻工作进程）数量由 `geometry_slots` 决定。calibration、camera、hands 共用它们，默认每张卡同一时刻只有一个任务。
- 调度器按阶段和会话轮询，优先安排已就绪 export，再安排完整会话 temporal。阶段领取后仅将该阶段移到队尾，保留其余待处理阶段的相对顺序，避免快速索引反复重置几何阶段的轮询。工作槽优先接当前真正存活的模型阶段；显存驱逐、进程死亡会撤销亲和性，缓存命中不算模型已加载。
- CPU 按正在执行任务的 `resources.cpus` 计数，并计入 `fingerprint_slots` 的预留；合计不超过 `cpu_budget`。空闲 Actor 不预留 CPU。
- 本机 Ray 实例只登记本次允许使用的几何卡。双机各自使用本机调度器和独立输出根，不向另一节点分发一个视频的 SLAM。
- 普通算子异常与 Actor 丢失共用本轮 `max_retries + 1` 次尝试额度。Worker 重建后按账本扣掉已经开始的尝试，不再把三次内部重试乘上三次进程恢复。手动重新提交失败任务可获得新的一轮有限额度，旧失败记录保留。恢复前先认 `success.json`，提交后死亡不重算模型，并立即丢弃死掉的 Worker 句柄。
- 整个输出目录持有 `driver.lock`。同目录第二个调度器立即拒绝启动，附 PID 和 Linux start_ticks 身份记录。
- 截止状态分别记为 `succeeded`、`failed`、`incomplete`、`not_started`。只把明确耗尽错误的会话计为失败。
- `cache_dir` 必须为本轮独立数据盘目录。准备线程复制和校验 MP4；整个会话没有在途任务后才释放引用，只清理本对象创建的零引用缓存。

## 审计和测试

`runtime/executor-events.jsonl` 记录工作槽启动/关闭、任务提交/结束、CPU 名额、阶段就绪后的调度等待、提交到 Worker 开始的等待，以及进程故障恢复。常驻服务自己的模型加载、显存、驱逐和进程身份记录在各工作槽子目录。

`tests/test_streaming.py` 覆盖快视频提前导出、乱序完整手轨迹、会话轮询、容量和 CPU 预算、单窗失败隔离、成功产物恢复、提交后死亡、目录独占锁，以及截止未完成分类。它们验证调度语义；GPU 实测收益和数值一致性仍由真实模型对照报告给出。
