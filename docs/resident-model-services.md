# 常驻模型服务

`resident_command` 让独立 Python 环境里的模型加载一次，连续处理多个任务。Torch 环境仍彼此隔离，任务成功提交点仍是 `TaskStore.success.json`。

## 接入配置

阶段的 `backend` 从 `command` 改为 `resident_command`。原桥接参数中成对的 `--request {request} --response {response}` 会自动转换为 `--serve-fd {control_fd}`；也可以直接使用后者。必须保留不可变 `model_revision`。模型/权重、FP32、帧率、检测阈值和去抖参数不受这个开关影响。

顶层 `resident_policy` 不进入任务键，例如：

```yaml
resident_policy:
  reserve_fraction: 0.2
  max_services: 3
```

GPU 工作槽需要恰好一张 `CUDA_VISIBLE_DEVICES`；配置不得覆盖槽已分配的卡。每阶段的 `resources.gpu_memory_gb` 或 `gpu_peak_memory_gb` 必须提供正的峰值估计。一个槽只有一个 `OperatorRunner`，它共享最多三个模型服务，并持锁到推理和写出完成，不能同时执行两个 GPU 任务。

显存准入按当前任务的推理峰值加其他空闲服务的实测保留显存、当前物理空闲显存和 20% 余量检查。空闲服务没有可靠测量时才退回该服务的保守峰值；不会把三个不会同时推理的模型峰值直接相加。不够时按最近使用时间关闭其他空闲服务；没有可回收服务时让当前任务有限重试。它是有审计记录的准入策略，不是 CUDA 分配器的硬隔离。实际峰值高于估计会记录；高于可用预算时保留当前已验证产物并关闭服务，后续不能继续带着未知峰值运行。CPU 模拟测试可显式覆盖 `gpu_total_memory_gb/gpu_free_memory_gb`，真实运行应查询 `nvidia-smi`。

## 生命周期与恢复

控制消息通过继承的本机 socketpair 发送，模型标准输出和错误写入日志。每条请求都有随机 request_id，协议响应和响应文件均须一致。服务重复使用 WiLoR/GeoCalib 实例；DROID 仍使用现有的“复用网络、每视频新建轨迹状态”实现。

服务退出、异常、OOM 或超时之后会关闭本服务，下一次任务尝试才重启。服务内部不重试，沿用任务账本的有限重试，避免两层重试相乘。ValueError 等确定性错误保留为永久失败。重试和调度器重启先查已有成功产物，所以提交成功后进程死亡不会重算成功任务。

关闭时核验 PID/start_ticks，只清理自有会话进程组。Linux 上 leader 提前死亡后，还会按相同进程组和随机 EGO_SERVICE_ID 标记回收残留子进程。服务检测父 Actor 身份消失后也会退出自己的进程组。

## 审计产物

运行目录的 `runtime/slot-*/`（或 `runtime/worker-PID/`）下有：

- `pool.jsonl`：显存准入结果、空闲服务驱逐和任务完成指标。
- 每模型服务目录的 `lifecycle.jsonl`：服务 UUID、PID/start_ticks、启动/就绪/请求/退出、清理残留。
- 每次服务生命周期的 `.log`：模型原始日志，不混入控制协议。
- 各任务账本 metrics：请求耗时、加载次数与加载秒数、进程 CPU 秒数、GPU 峰值/保留显存、重载/驱逐信息，以及模型后端提供的细分计时。

`model_loads` 是当前请求实际加载次数，`model_loads_total` 是当前服务累计值。报告不能把每条任务的累计值相加。冷启动 command 桥接也写 `backend-metrics.json`，用于与常驻服务做相同口径的对照。

## DROID 空闲缓存回收

常驻 DROID 的每个视频执行结束后，桥接先等待 GPU 工作完成，再运行 `gc.collect()` 和 `torch.cuda.empty_cache()`。DROID 的轨迹、关键帧和优化对象已在 `run` 返回前删除；网络仍由 `backend.network` 持有。清理只释放不再引用的对象和 allocator 未使用缓存，不改活跃模型权重，也不改输出数组。

账本单列 `idle_cuda_cache_cleanup_seconds`、回收前后保留显存、释放字节数。推理峰值取清理前整个请求的高水位；下个模型准入只用清理后的 idle footprint。真实测试仍须检查 A/B/A 输出差异，不能仅凭加载次数断言没有状态串片。

## GeoCalib / DROID 的 A/B/A 复现

新增 `scripts/benchmark_resident_aba.py`。它先跑三个独立进程的 A/B/A，再在一个实际常驻桥接服务里跑 A/B/A。只读取服务器上的请求/模型配置，聚合 `SUMMARY.md` 不含原视频路径。详细 `comparison.json` 和请求产物留服务器。

先准备，不查询或启动 GPU：

```sh
.core-venv/bin/python scripts/benchmark_resident_aba.py \
  --backend droid --config /SERVER/droid-config.json \
  --request-a /SERVER/request-a.json --request-b /SERVER/request-b.json \
  --model-python /SERVER/.droid-venv/bin/python \
  --output /SERVER/aba-preparation --peak-gb 64 --prepare-only
```

正式运行使用新输出目录，去掉 `--prepare-only`，通过 `scripts/bounded_gpu_run.py` 启动并在命令环境中显式限定单张 `CUDA_VISIBLE_DEVICES`。脚本内部最多 6600 秒，外层最多两小时。GeoCalib 改用 `--backend geocalib` 和 WiLoR/GeoCalib 环境；实际峰值由已核实记录选择。

DROID 输入必须覆盖各自完整视频，从第 0 帧开始，`timestamps_s` 与 `full_timestamps_s` 完全相同，保留原有固定内参。GeoCalib 的请求必须 `calibration=null`，防止绕过真实模型。脚本不截取、不重采样、不拼接 SLAM。

可选 `--diagnostic-seed N` 只在这个独立测试入口里固定随机源，生产桥接与模型配置不变；模型首次加载和 CUDA 算子仍可能带来数值差异。默认保留原始随机行为，并把冷进程 A 重复差异与常驻 A 重复差异并列。加载次数、服务身份、PTS、有效标记和原始数值分别报告。`status=complete` 只代表测量结束，`output_equivalence_passed` 才表示所有对照逐项完全一致。
