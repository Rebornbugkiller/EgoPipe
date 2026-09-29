#!/usr/bin/env python3
"""在服务器冻结模型资产与已核验 wheelhouse；输出不包含视频源清单。"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from rebuild_installed_wheels import sha256, validate_relocation

NATIVE = {".so", ".dylib", ".pyd", ".cubin", ".ptx", ".o", ".a"}


def asset(source: Path, target: str, *, excluded_parts: tuple[str, ...] = (), compiled_cache: bool = False) -> dict:
    paths = sorted(source.rglob("*")) if source.is_dir() else [source]
    rows, excluded, native = [], [], []
    for path in paths:
        if not path.is_file():
            continue
        relative = path.relative_to(source) if source.is_dir() else Path(path.name)
        if any(part in excluded_parts for part in relative.parts) or path.suffix == ".pyc":
            excluded.append(str(relative))
            continue
        if path.is_symlink():
            raise ValueError("资产清单不接受未展开符号链接")
        row = {"path": str(relative), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
        if path.suffix in NATIVE:
            if not compiled_cache:
                raise ValueError("源码目录含未排除原生文件；必须由已核验 wheel 提供")
            validate_relocation(path, source, ("/lib", "/usr/lib", "/usr/local/lib", "/usr/local/cuda/lib64"))
            native.append({"path": str(relative), "sha256": row["sha256"], "abi": "Linux-x86_64-cp310-H20-SM90-CUDA12.8"})
        rows.append(row)
    if not rows:
        raise ValueError("空资产不能建立清单")
    return {"source": str(source), "target": target, "files": rows, "excluded_paths": excluded,
            **({"kind": "compiled-cache", "native_manifest": native,
                "allowed_system_rpaths": ["/lib", "/usr/lib", "/usr/local/lib", "/usr/local/cuda/lib64"]} if compiled_cache else {})}


def mirror_wheels(source: Path, target: Path) -> dict:
    report = json.loads((source / "rebuild-manifest.json").read_text())
    if report.get("status") != "verified":
        raise ValueError("拒绝未核验 wheelhouse")
    target.mkdir(parents=True, exist_ok=False)
    for row in report["packages"]:
        old, new = source / row["filename"], target / row["filename"]
        if old.stat().st_size != row["size_bytes"] or sha256(old) != row["sha256"]:
            raise ValueError("wheelhouse 来源指纹变化")
        shutil.copyfile(old, new)
        if sha256(new) != row["sha256"]:
            raise ValueError("wheelhouse 镜像指纹不匹配")
    for name in ("requirements.lock", "rebuild-manifest.json"):
        shutil.copyfile(source / name, target / name)
    if sha256(target / "requirements.lock") != report["requirements_sha256"]:
        raise ValueError("镜像 requirements 指纹变化")
    return report


def prepare(project: Path, wheelhouses: dict[str, Path], output: Path, version: str) -> dict:
    started = time.time()
    output.mkdir(parents=True, exist_ok=False)
    assets, environments = [], []
    imports = {"core": ["numpy", "scipy", "ray", "av"], "wilor": ["torch", "cv2", "ultralytics", "scipy"],
               "droid": ["torch", "lietorch", "droid_backends"], "caption": ["torch", "vllm", "transformers"]}
    for name, wheelhouse in wheelhouses.items():
        mirror = output / "wheelhouses" / name
        report = mirror_wheels(wheelhouse, mirror)
        assets.append(asset(mirror, "wheelhouses/" + name))
        environments.append({"name": name, "base_python": "/usr/bin/python3.10", "python_version": "3.10.12",
            "requirements_file": str(mirror / "requirements.lock"), "requirements_sha256": report["requirements_sha256"],
            "wheelhouse": "wheelhouses/" + name, "smoke_imports": imports[name]})
    for name in ["WiLoR", "GeoCalib", "DROID-SLAM"]:
        assets.append(asset(project / "third_party" / name, "third_party/" + name,
                            excluded_parts=(".git", "__pycache__", "build")))
    assets.append(asset(project / "weights/wilor", "weights/wilor", excluded_parts=(".download-parts",)))
    assets.append(asset(project / "weights/geocalib-parallel-pinhole.tar", "weights/geocalib-parallel-pinhole.tar"))
    assets.append(asset(project / "checkpoints/droid", "checkpoints/droid"))
    caption = "weights/Qwen3-VL-8B-Instruct/1610d9f98460d59272cd9963efdf92f0cd3c8dc9"
    assets.append(asset(project / caption, caption))
    for name in ["torchinductor", "triton", "vllm", "vllm-config"]:
        source = project / "cache" / ("caption-" + name)
        if source.exists() and any(p.is_file() for p in source.rglob("*")):
            assets.append(asset(source, "cache/" + name, compiled_cache=True))
    manifest = {"schema_version": 1, "version": version, "assets": assets, "environments": environments,
                "started_at": started, "finished_at": time.time(), "wall_seconds": time.time() - started,
                "empty_runtime_caches_created_fresh": ["hf", "torch", "torch-extensions", "cuda", "xdg"]}
    path = output / "asset-manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--wheelhouses", required=True, type=Path, help="环境名称到已核验 wheelhouse 的 JSON")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    started = time.time()
    try:
        result = prepare(args.project, {k: Path(v) for k, v in json.loads(args.wheelhouses.read_text()).items()}, args.output, args.version)
        print(json.dumps({"status": "verified", "assets": len(result["assets"]), "files": sum(len(a["files"]) for a in result["assets"]),
                          "bytes": sum(sum(f["size_bytes"] for f in a["files"]) for a in result["assets"]), "wall_seconds": result["wall_seconds"]}))
    except BaseException as exc:
        if args.output.exists():
            (args.output / "FAILED.json").write_text(json.dumps({"error_type": type(exc).__name__, "error": str(exc), "wall_seconds": time.time() - started}))
        raise


if __name__ == "__main__":
    main()
