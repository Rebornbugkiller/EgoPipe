"""本地验证 smoke 脚本自身；真实 Linux Ray 必须显式开启。"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest


def load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "smoke_streaming_ray.py"
    name = "ray_streaming_smoke_test_script"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_smoke_harness_locally_without_claiming_ray_validation(tmp_path):
    result = load_script().run_smoke(tmp_path / "local", real_ray=False)
    assert result["status"] == "passed" and not result["real_ray"]
    assert result["synthetic"] and not result["performance_eligible"]
    assert result["gpu_count"] == 0 and all(result["checks"].values())
    assert result["all_successes_reused"] and all(result["outputs_identical"].values())


@pytest.mark.skipif(sys.platform != "linux" or os.environ.get("EGO_RUN_STREAMING_RAY_SMOKE") != "1",
                    reason="仅 Linux core 环境显式 EGO_RUN_STREAMING_RAY_SMOKE=1 时启动专用零 GPU Ray")
def test_real_linux_ray_streaming_smoke(tmp_path):
    # 更推荐直接用命令行脚本；它附带 SIGALRM 上限和源码路径校验。
    result = load_script().run_smoke(tmp_path / "ray", ray_temp_root=tmp_path / "r")
    assert result["real_ray"] and result["status"] == "passed"
