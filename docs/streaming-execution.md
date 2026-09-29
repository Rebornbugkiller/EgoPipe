# 流式执行与常驻工作槽

`scheduler: streaming` 让一个任务完成后立即推进所属视频。旧的 `barrier` 模式保留，方便用相同源码、质量配置和输入做对照。

```yaml
executor: ray
scheduler: streaming
streaming:
  active_sessions: 14
  in_flight: 16
  geometry_slots: 7
  caption_slots: 2
  cpu_slots: 4
  fingerprint_slots: 2
  cpu_budget: 64
  stop_admission_after_s: 6000
  deadline_after_s: 7200
```

也可用 `admission_deadline_epoch`、`deadline_epoch` 指定绝对 Unix 时间。相对和绝对时间同时配置时取较早截止。真实压测仍由独立监督器执行两小时进程硬截止；Python 本地调试线程不能抢占正在进行的文件读取。

## 实际依赖

```text
指纹/本机 MP4 准备 → index ┬→ caption 窗口 ───────────────────┐
                         └→ calibration ┬→ camera ────────┤
                                        └→ hands → temporal
                                                          ↓
                                                   当前视频 export
```

手块按原始帧起点拼接，caption 按窗口原始帧起点排序。时序处理只在完整、有序手轨迹上执行。导出的任务输入使用白名单，运行状态、完成时间和工作槽不进入任务键。切换同一源码下的 barrier/streaming 或改变并发上限，不会改变已有预测任务的键。

## 资源与失败边界

- 只有一个几何池，总共七个 Ray Actor（长驻工作进程）。calibration、camera、hands 共用它们，每张卡同一时刻只有一个任务。
- 调度器按阶段和会话轮询，优先安排已就绪 export，再安排完整会话 temporal。阶段领取后仅将该阶段移到队尾，保留其余待处理阶段的相对顺序，避免快速 caption 或索引反复重置几何阶段的轮询。工作槽优先接当前真正存活的模型阶段；显存驱逐、进程死亡会撤销亲和性，缓存命中不算模型已加载。
- CPU 按正在执行任务的 `resources.cpus` 计数，另固定预留两个指纹线程；合计不超过 64。空闲 Actor 不预留 CPU。
- 本机 Ray 实例必须只登记七张几何卡；GPU7 留给外部 caption 服务。双机各自使用本机调度器和独立输出根，不向另一节点分发一个视频的 SLAM。
- caption 的单窗确定性失败仅阻止所属视频导出；该视频其他已就绪工作仍保留成功提交结果，其他视频继续前进。
- 普通算子异常与 Actor 丢失共用本轮 `max_retries + 1` 次尝试额度。Worker 重建后按账本扣掉已经开始的尝试，不再把三次内部重试乘上三次进程恢复。手动重新提交失败任务可获得新的一轮有限额度，旧失败记录保留。恢复前先认 `success.json`，提交后死亡不重算模型，并立即丢弃死掉的 Worker 句柄。
- 整个输出目录持有 `driver.lock`。同目录第二个调度器立即拒绝启动，附 PID 和 Linux start_ticks 身份记录。
- 截止状态分别记为 `succeeded`、`failed`、`incomplete`、`not_started`。只把明确耗尽错误的会话计为失败。
- `cache_dir` 必须为本轮独立数据盘目录。准备线程复制和校验 MP4；整个会话没有在途任务后才释放引用，只清理本对象创建的零引用缓存。

## 审计和测试

`runtime/executor-events.jsonl` 记录工作槽启动/关闭、任务提交/结束、CPU 名额、阶段就绪后的调度等待、提交到 Worker 开始的等待，以及进程故障恢复。常驻服务自己的模型加载、显存、驱逐和进程身份记录在各工作槽子目录。

`tests/test_streaming.py` 覆盖快视频提前导出、caption/几何重叠、乱序完整手轨迹、会话轮询、容量和 CPU 预算、单窗失败隔离、成功产物恢复、提交后死亡、目录独占锁，以及截止未完成分类。它们验证调度语义；GPU 实测收益和数值一致性仍由真实模型对照报告给出。
