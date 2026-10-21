# EgoPipe

EgoPipe 把第一视角视频处理成逐帧 57D 几何标注、带时间段的英文动作描述、质量报告和可回放页面。几何与 Caption 可以独立运行，已完成任务能复用，失败任务能有限重试。

这是一个可运行的 v0.1 工程基线。真实模型、权重和视频数据需要由部署环境提供，仓库不包含私有数据或模型文件。精度、长视频稳定性和大规模吞吐需要在目标环境单独验收。

正式输入通过 `catalog` 冻结已分类、去重的原始视频清单，再显式导出预检、几何或 Caption 子集。现场数据入口和私有索引放在已忽略的 `artifacts/source-catalog/`，不随公开源码提供，详见[数据约定与操作说明](docs/source-catalog.md)。下面的合成 demo 用于工程自测，不作为正式数据输入。

## 快速开始

需要 Python 3.10+。在仓库根目录运行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m ego_pipeline doctor
.venv/bin/python -m ego_pipeline demo --output ./artifacts/demo-input --seconds 4
.venv/bin/python -m ego_pipeline run --manifest ./artifacts/demo-input/sessions.jsonl --config configs/demo.yaml --output ./artifacts/demo-run
.venv/bin/python -m ego_pipeline report --run-dir ./artifacts/demo-run --output ./artifacts/demo-report
```

再次执行相同的 `run` 命令可验证恢复：成功产物校验通过后会直接复用。完整测试中的真实视频用例还需要 `ffmpeg`：

```bash
.venv/bin/python -m pytest -q
```

## 主要模块

- 输入和 PTS：`ego_pipeline.media` 保留源视频时间轴，不擅自重采样。
- 几何和 57D：`ego_pipeline.geometry` 统一相机、左右手、尺度和有效性约定。
- 双手时序：`smooth-hands` 支持短窗处理，以及横向与深度分开平滑，保留原始预测。
- 英文动作描述：`caption` 独立生成带起止时间的动作标注，可给已有视频补标，在统一工作台人工复核。
- 调度和恢复：流式调度、常驻模型服务、有限重试和原子成功账本。
- 回放和质量：导出 NPZ/Parquet、质量报告和本地回放页。

## 文档

模型接口、几何约定、时序处理、常驻服务和流式调度分别见 `docs/`：

- [模型适配器契约](docs/backend-contract.md)
- [57D 与坐标约定](docs/geometry.md)
- [手部时序处理](docs/hand-temporal.md)
- [英文动作 Caption 标注](docs/caption.md)：独立模型服务、可恢复窗口、原始时间轴、工作台复核与两模型对照。
- [Handpose 标注自动质检与人工复核](docs/hand-qc.md)：`hand-qc` 检查已有标注，统一的 `precheck-web` 工作台内提供“手部标注质检”（任务、进度、复核与评估），`hand-qc-web` 作为兼容命令也打开同一工作台；`hand-qc-evaluate` 支持命令行评估。
- [模型与依赖许可](docs/licenses.md)
- [模型接入](docs/models.md)
- [常驻模型服务](docs/resident-model-services.md)
- [流式执行](docs/streaming-execution.md)
- [长视频虚拟切片与调度](docs/long-video.md)
- [原始视频独立预检与准入清单](docs/precheck.md)
- [已分类原始数据入口](docs/source-catalog.md)：将已有分类和去重清单存成本机索引，按分类、时长导出预检或标注输入。
- [视频质检工作台与人工复核](docs/precheck.md#视频质检工作台)：`ego-pipeline precheck-web --run-dir /data/precheck`，看视频、证据和分用途结论，保存人工判定。
- [本地标注回放](docs/review.md)
- [固定版本部署与启动](deploy/README.md)

GPU 部署需要在目标机器上准备模型权重、第三方依赖和输入数据。机器名、GPU 编号、数据根目录和密钥都应通过现场配置或环境变量传入，不要写死在代码或提交到仓库。
