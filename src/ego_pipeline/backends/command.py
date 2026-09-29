"""使用独立 Python 环境运行模型；协议是 request.json -> response.json。"""

from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry import load_camera_track, load_hand_track
from .common import BackendError, camera_parameters, output_path, timeline, write_json


def validate_outputs(result: Any, request: dict[str, Any]) -> dict[str, str]:
    if not isinstance(result, dict) or not result or not set(result) <= {"camera", "hands", "calibration"}:
        raise BackendError("response.json 必须是非空产物路径字典，仅允许 camera/hands/calibration")
    root = Path(request["output_dir"]).resolve()
    times, _, _ = timeline(request)
    paths = {}
    for kind, value in result.items():
        if not isinstance(value, str):
            raise BackendError("产物路径必须为字符串")
        path = Path(value)
        if not path.is_absolute() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise BackendError(f"产物必须是本次输出目录内的绝对文件路径：{value}")
        if kind == "calibration":
            calibration = json.loads(path.read_text(encoding="utf-8"))
            camera_parameters({"calibration": calibration})
            if calibration.get("source") not in {"provided", "estimated"}:
                raise BackendError("calibration.source 必须为 provided/estimated")
        else:
            track = (load_camera_track if kind == "camera" else load_hand_track)(path)
            if not np.array_equal(track.timestamps_s, times):
                raise BackendError("外部模型返回了错误时间轴；不能隐式重采样或对齐")
        paths[kind] = str(path.resolve())
    return paths


class CommandBackend:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        argv = config.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
            raise BackendError("command.argv 必须是字符串数组；不允许 shell 命令字符串")
        if not any("{request}" in x for x in argv) or not any("{response}" in x for x in argv):
            raise BackendError("command.argv 必须包含 {request} 和 {response} 占位符")
        if float(config.get("timeout_s", 7200)) <= 0:
            raise BackendError("timeout_s 必须大于 0")
        self.last_metrics: dict[str, Any] = {}

    def run(self, request: dict[str, Any]) -> dict[str, str]:
        timeline(request)
        request_path = output_path(request, "request.json")
        response_path = output_path(request, "response.json")
        write_json(request_path, request)
        # 重跑同一尝试目录时也不能接受旧 response。
        response_path.unlink(missing_ok=True)
        argv = [
            item.replace("{request}", str(request_path)).replace("{response}", str(response_path))
            for item in self.config["argv"]
        ]
        environment = os.environ.copy()
        environment.update({str(k): str(v) for k, v in self.config.get("env", {}).items()})
        log_path = output_path(request, "backend.log")
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                argv,
                cwd=self.config.get("cwd"),
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=(os.name == "posix"),
                shell=False,
            )
            try:
                code = process.wait(timeout=float(self.config.get("timeout_s", 7200)))
            except subprocess.TimeoutExpired as exc:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
                raise BackendError(f"外部模型超时，进程组已终止；日志：{log_path}") from exc
        if code:
            raise BackendError(f"外部模型退出码 {code}；日志：{log_path}")
        if not response_path.is_file():
            raise BackendError(f"外部模型未生成 response.json；日志：{log_path}")
        try:
            result = json.loads(response_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BackendError(f"response.json 无效：{exc}") from exc
        artifacts = validate_outputs(result, request)
        metrics_path = output_path(request, "backend-metrics.json")
        self.last_metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
        return artifacts
