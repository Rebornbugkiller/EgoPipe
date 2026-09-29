"""把模型文件和外部代码锁定到内容版本，避免相同路径复用旧预测。"""

from __future__ import annotations

import os
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

from .contracts import digest, file_digest

FILE_KEYS = {"weights", "detector_weights", "model_config", "mano_mean_params", "vocabulary", "executable"}


def freeze_model_versions(stages: dict[str, Any]) -> dict[str, Any]:
    file_cache: dict[str, str] = {}

    def freeze(stage: dict[str, Any]) -> dict[str, Any]:
        value = deepcopy(stage)
        revision = value.get("model_revision")
        if revision is not None and (
            not isinstance(revision, str)
            or not revision.strip()
            or revision.lower() in {"main", "master", "latest", "todo", "tbd"}
            or revision.startswith("REPLACE_")
        ):
            raise ValueError("model_revision 必须填写已核实的不可变版本，不能使用分支、latest 或占位符")
        assets: dict[str, str] = {}
        for name, filename in value.get("model_assets", {}).items():
            path = Path(filename).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"模型资产 {name} 不存在：{path}")
            if str(path) not in file_cache:
                file_cache[str(path)] = file_digest(path)
            assets["model_assets/" + name] = file_cache[str(path)]
        for key in FILE_KEYS:
            if not value.get(key):
                continue
            path = Path(value[key]).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"模型配置 {key} 文件不存在：{path}")
            if str(path) not in file_cache:
                file_cache[str(path)] = file_digest(path)
            assets[key] = file_cache[str(path)]
            value[key] = str(path)
        if value.get("mano_dir"):
            directory = Path(value["mano_dir"]).expanduser().resolve()
            files = sorted(directory.rglob("*.pkl")) + sorted(directory.rglob("*.npz"))
            if not files:
                raise FileNotFoundError(f"MANO 目录没有模型资产：{directory}")
            for path in files:
                if str(path) not in file_cache:
                    file_cache[str(path)] = file_digest(path)
                assets["mano/" + str(path.relative_to(directory))] = file_cache[str(path)]
        if value.get("repo_path"):
            repo = Path(value["repo_path"]).expanduser().resolve()
            if not repo.is_dir():
                raise FileNotFoundError(f"模型源码目录不存在：{repo}")
            # 包含未提交的源代码；排除大型模型、缓存及输出，只对可执行源码/config 求摘要。
            excluded = {
                ".git",
                ".venv",
                "__pycache__",
                "outputs",
                "runs",
                "weights",
                "datasets",
                "node_modules",
            }
            suffixes = {".py", ".cpp", ".cu", ".h", ".yaml", ".yml", ".toml"}
            files = []
            for directory, children, names in os.walk(repo, followlinks=False):
                children[:] = [name for name in children if name not in excluded]
                files.extend(Path(directory) / name for name in names if Path(name).suffix in suffixes)
            files.sort()
            assets["source_tree"] = digest({str(p.relative_to(repo)): file_digest(p) for p in files})
            head = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
            )
            if head.returncode == 0:
                assets["git_commit"] = head.stdout.strip()
        if value.get("backend") == "vllm" and not value.get("model_revision"):
            raise ValueError(
                "vLLM 必须配置 model_revision（权重 commit 或本地内容指纹）；模型名称不能代替不可变版本"
            )
        if value.get("backend") in {"command", "resident_command"} and not value.get("model_revision"):
            raise ValueError("command/resident_command 必须配置 model_revision，标识独立环境中的代码、权重和依赖版本")
        if "stereo" in value:
            value["stereo"] = freeze(value["stereo"])
        if assets:
            value["asset_fingerprints"] = assets
        return value

    return {name: freeze(stage) for name, stage in stages.items()}
