#!/usr/bin/env bash
# 从固定发布目录启动新任务；不修改已有环境、发布文件或运行进程。
set -euo pipefail
if [[ $# -lt 1 || "$1" != /* ]]; then
  echo '用法: run_release.sh <release绝对路径> [ego-pipeline参数...]' >&2
  exit 2
fi
release="$(cd -- "$1" && pwd -P)"
shift
if [[ ! -f "$release/release-metadata.json" || ! -f "$release/src/ego_pipeline/__main__.py" ]]; then
  echo '目录缺少发布元数据或 ego_pipeline 入口，拒绝启动' >&2
  exit 2
fi
runtime_root="$(cd -- "$release/../.." && pwd -P)"
python_bin="${EGO_PYTHON:-$runtime_root/.venv/bin/python}"
if [[ "$python_bin" != /* || ! -x "$python_bin" ]]; then
  echo '请用 EGO_PYTHON 指定可执行 Python 的绝对路径' >&2
  exit 2
fi
cd -- "$release"
export PYTHONPATH="$release/src"
export PYTHONDONTWRITEBYTECODE=1
if [[ $# -eq 0 ]]; then
  set -- --help
fi
exec "$python_bin" -m ego_pipeline "$@"
