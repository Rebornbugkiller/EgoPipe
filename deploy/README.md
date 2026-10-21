# 按固定版本部署和运行

release 是一份发布后不再修改的源码目录。每次启动都指定它的绝对路径，方便确认实际运行了哪一版，也避免修改共享目录时影响正在运行的任务。

本页描述部署方法。正式数据入口见[数据约定](../docs/source-catalog.md)，机器地址、模型路径和运行版本以现场配置与当次核验为准；模型接入见 [models.md](../docs/models.md)，资源配置见 [streaming-execution.md](../docs/streaming-execution.md)。

## 目录职责

| 内容 | 放置和维护方式 |
| --- | --- |
| 开发源码 | 在开发 checkout 修改和测试，由 Git 管理 |
| 发布源码 | 每次放到新的 `releases/<release-id>/`，保留文件清单和摘要，发布后不覆盖 |
| 主 Python 环境 | 默认复用共享项目根目录的 `.venv`；需要其他环境时显式设置 `EGO_PYTHON` |
| 模型环境 | 保留 `.wilor-venv`、`.droid-venv` 等独立环境；GeoCalib 与 WiLoR 使用现场核验过的环境 |
| 权重与第三方代码 | 保留已有资产，按模型配置和指纹引用 |
| 现场配置与输入清单 | 留在 release 外的私有目录，使用绝对路径；正在运行任务引用的文件保持不变 |
| 输出、日志与账本 | 每轮使用独立输出目录，保留恢复和审计所需文件 |

共享项目根目录可能还留有旧 `src/` 和 `scripts/`。新任务从明确指定的 release 启动。旧目录、旧环境和已有输出是否可以删除，要先查正在运行的进程及其引用。

## 生成新 release

1. 在开发 checkout 完成修改和相应检查。`.venv/bin/python scripts/package_release.py --output /absolute/path/to/new-release` 从 Git 已跟踪文件和未被忽略的工作区文件生成清单，包含新放行的部署工具；逐项确认所需文件和私有文件排除情况。
2. 打包工具把清单中的文件写入全新的输出目录，并生成 SHA-256 清单和版本元数据。核对实际文件摘要；若包含未提交修改，不能只用 commit 名冒充实际内容。打包本身不向远端同步。
3. 为新任务准备独立的现场配置副本。保留既有 `.venv`、模型环境、权重、原始视频和运行账本；发布源码不附带这些目录。
4. 完成文件摘要、配置和入口核验后，再安排新任务使用该 release。已有任务继续使用启动时指定的版本。

线上已有任务可能仍引用共享根的 `src/`、`configs/independent-geocalib.json`、`configs/independent-droid.json`、`configs/independent-wilor.json` 及 `.venv` 中的路径设置。新增固定版本入口不要求移动这些依赖；没有建立维护窗口和启动约束时，保留原位，不热切 `.venv` 或 `.pth`，也不改写已有 release。

现场配置可能包含私有路径、主机信息或凭据。不要为方便发版而取消整个配置目录的忽略规则，也不要把本地所有文件递归同步到服务器。旧 release 的回收应按明确清单执行，不用整棵目录镜像删除代替核对。

## 固定启动入口

`deploy/run_release.sh` 接收 release 的绝对路径，后面跟 `ego-pipeline` 的子命令和参数：

```text
deploy/run_release.sh <release绝对路径> [ego-pipeline子命令参数...]
```

它把工作目录固定到该 release，并把 `PYTHONPATH` 固定到该 release 的 `src/`。默认使用共享项目根目录的 `.venv/bin/python`，可以用 `EGO_PYTHON` 指定另一条 Python 可执行文件路径。不传子命令时显示 `--help`。

默认环境路径按 `<共享项目根>/releases/<release-id>` 这一层级推导；其他目录布局请显式设置 `EGO_PYTHON`。入口要求 release 内存在 `release-metadata.json` 和管线入口文件，旧版本缺少元数据时先核对版本，不能随手补一个文件绕过检查。

下面的路径都是占位符，先替换成已核验的实际路径。入口脚本可以放在独立的部署工具目录；不要为了补这个脚本去覆盖正在使用的旧 release。

```bash
bash /absolute/path/to/deploy/run_release.sh /absolute/project/releases/RELEASE_ID --help
bash /absolute/path/to/deploy/run_release.sh /absolute/project/releases/RELEASE_ID doctor
EGO_PYTHON=/absolute/path/to/python bash /absolute/path/to/deploy/run_release.sh /absolute/project/releases/RELEASE_ID doctor
```

`doctor` 只检查依赖是否能找到，不证明 CUDA 扩展和真实模型能够运行。

## 现场配置与模型子进程

可以从 `configs/production-2gpu.json.template` 准备两卡配置，再按当前硬件、已核验模型和任务规模调整。该模板保留了某次实验的资源取值，不代表所有服务器上的最佳配方。

- 将配置保存到 release 外。所有 `/REPLACE_WITH_*` 都要替换，输入清单、输出目录及模型桥接配置使用绝对路径。
- 主进程的 release 固定后，仍要逐项检查模型命令的 `argv`、`cwd`、`env.PYTHONPATH` 和 `model_assets`。模型子进程也应导入同一 release 的源码；启动脚本不会改写配置内的路径。
- `.wilor-venv` 和 `.droid-venv` 是模型独立环境，不能按“重复 Python 环境”直接删除。环境升级、CUDA 扩展重编和模型权重更换单独验收。
- `model_revision` 记录上游版本、权重及必要环境信息。不要把历史机器的 CUDA 架构标签照搬到新机器。
- 明确设置允许使用的 GPU，`geometry_slots` 与当前进程可见的 GPU 数保持一致。运行中的任务及其模型环境不在清理范围内。

示例中的两张卡必须先确认可用，现场配置也必须完成核验后才运行：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash /absolute/path/to/deploy/run_release.sh /absolute/project/releases/RELEASE_ID run --manifest /absolute/private-config/sessions.jsonl --config /absolute/private-config/pipeline.json --output /absolute/runs/NEW_RUN_ID
```

## 验证范围与旧记录

源码摘要一致、CPU 测试通过和 `doctor` 通过，分别只能说明对应检查完成。模型加载、GPU 扩展、真实产物和吞吐仍需在允许的资源上验证。共享存储的锁与原子写入行为也要结合当前挂载和跨节点场景核验。

历史机器或试跑数据不作为当前集群性能、依赖兼容性或整批处理时长的保证。本次精简只涉及本地项目；远端已有任务、版本、模型资产及依赖继续保留。

## 独立 Caption 服务

英文动作 caption 使用独立模型环境和新运行目录，入口见 [Caption 部署与验收](../docs/caption.md)。
`scripts/caption_server.py` 默认只读预检，显式 `--execute` 才启动自己的监督器。最多选择同一节点四张空闲 A800 80GB；不升级共享驱动、不停止已有 GPU 进程、不修改现有 release。Cosmos 只加载 Reasoner，Qwen 对照顺序运行。现场真实权重加载、短视频推理及人工质量验收仍需分别完成。
