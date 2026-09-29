#!/usr/bin/env python3
"""按冻结清单复制资产并离线新建本地 venv；不复制旧环境或未审核原生扩展。"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from rebuild_installed_wheels import validate_relocation, wheel_filename

from ego_pipeline.cluster import require_local_database
from ego_pipeline.store import write_json


def restore_wheel_executables(environment: Path, wheels: Path) -> list[dict[str, Any]]:
    """只恢复冻结wheel声明的执行位，逐字节核对后再改权限。"""
    sites = list(environment.glob("lib/python*/site-packages"))
    if len(sites) != 1:
        raise ValueError("新环境必须有唯一site-packages")
    restored = []
    for wheel in sorted(wheels.glob("*.whl")):
        with zipfile.ZipFile(wheel) as archive:
            for member in archive.infolist():
                mode = member.external_attr >> 16
                if member.is_dir() or not mode & 0o111:
                    continue
                name = relative(member.filename)
                base = sites[0]
                if ".data" in name.parts[0]:
                    if len(name.parts) < 3 or name.parts[1] not in {"purelib", "platlib", "scripts"}:
                        raise ValueError("不能从wheel恢复未经支持的脚本路径")
                    if name.parts[1] == "scripts":
                        base = environment / "bin"
                    name = Path(*name.parts[2:])
                target = base / name
                if target.is_symlink() or not target.is_file() or not target.resolve().is_relative_to(base.resolve()):
                    raise ValueError("wheel声明的可执行文件不存在或越界")
                expected = hashlib.sha256()
                with archive.open(member) as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        expected.update(block)
                content_hash = sha256(target)
                if content_hash != expected.hexdigest():
                    raise ValueError("已安装可执行文件与冻结wheel字节不符")
                before = target.stat().st_mode & 0o777
                after = before | (mode & 0o111)
                if before != after:
                    target.chmod(after)
                    restored.append({"path": str(name), "sha256": content_hash,
                                     "before": oct(before), "after": oct(after)})
    return restored


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def relative(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or not path.parts or ".." in path.parts or path == Path("."):
        raise ValueError("target/path 必须是非空安全相对路径")
    return path


def validate_requirements(path: Path, expected: str) -> list[tuple[str, str]]:
    if sha256(path) != expected:
        raise ValueError("requirements 冻结清单 SHA256 不一致")
    logical = path.read_text().replace("\\\n", " ").splitlines()
    result = []
    for line in logical:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)(\s+--hash=sha256:[0-9a-f]{64})+", line)
        if not match:
            raise ValueError("依赖必须为精确版本及 SHA256；拒绝 editable、URL、本地路径、include 和浮动版本")
        result.append((match[1], match[2]))
    if not result or len({name.lower().replace("_", "-") for name, _ in result}) != len(result):
        raise ValueError("requirements 清单为空或有重复包")
    return result


def _copy_asset(spec: dict[str, Any], root: Path, *, resume: bool = False) -> dict[str, Any]:
    raw_source = Path(spec["source"])
    source, target = raw_source.resolve(), root / relative(spec["target"])
    if not source.exists() or raw_source.is_symlink():
        raise ValueError("资产源不存在或为未经声明的符号链接")
    rows = spec["files"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("资产必须带逐文件内容清单")
    seen, copied, total = set(), 0, 0
    native = {item["path"]: item for item in spec.get("native_manifest", [])}
    if len(native) != len(spec.get("native_manifest", [])):
        raise ValueError("原生缓存清单存在重复文件")
    for item in rows:
        name = relative(item["path"])
        if str(name) in seen:
            raise ValueError("资产清单存在重复文件")
        seen.add(str(name))
        origin = source / name if source.is_dir() else source
        destination = target / name if source.is_dir() else target
        if source.is_dir() and (not origin.resolve().is_relative_to(source) or origin.is_symlink()):
            raise ValueError("资产文件越界或为符号链接")
        if origin.name == "pyvenv.cfg" or "site-packages" in origin.parts or origin.suffix == ".egg-link":
            raise ValueError("不得直接复制旧 venv 或原生扩展；原生包须经过已审核 wheel 安装")
        is_native = origin.suffix in {".so", ".dylib", ".pyd", ".cubin", ".ptx", ".o", ".a"}
        if is_native:
            declaration = native.get(str(name), {})
            if spec.get("kind") != "compiled-cache" or declaration.get("sha256") != item["sha256"] or not declaration.get("abi"):
                raise ValueError("原生扩展仅可来自 wheel；编译缓存须声明原生文件指纹及 ABI")
            validate_relocation(destination if resume and destination.exists() else origin, source,
                                tuple(spec.get("allowed_system_rpaths", [])))
        if destination.exists():
            if not resume:
                raise FileExistsError("本轮资产目标已存在，不覆盖")
            if not destination.is_file() or destination.is_symlink() or sha256(destination) != item["sha256"]:
                raise ValueError("恢复部署时已存在资产指纹不匹配，不覆盖")
            copied += 1
            total += item["size_bytes"]
            continue
        if not origin.is_file() or origin.stat().st_size != item["size_bytes"] or sha256(origin) != item["sha256"]:
            raise ValueError("资产源文件大小或 SHA256 不匹配")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with origin.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        destination.chmod(origin.stat().st_mode & 0o777)
        if sha256(destination) != item["sha256"]:
            raise ValueError("本地资产复制后 SHA256 不匹配")
        copied += 1
        total += item["size_bytes"]
    if set(native) - seen:
        raise ValueError("原生缓存清单引用了未部署文件")
    if source.is_dir():
        excluded = set(spec.get("excluded_paths", []))
        actual = {str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()}
        if actual - seen - excluded:
            raise ValueError("资产目录还有未冻结文件；必须显式 excluded_paths 后才允许部署")
    elif len(rows) != 1:
        raise ValueError("单文件资产清单只能包含一项")
    return {"target": str(target), "file_count": copied, "bytes": total}


def localize(manifest: dict[str, Any], output: Path, *, local_root: Path = Path("/mnt/data"), resume: bool = False,
             runner: Callable[..., Any] = subprocess.run) -> dict[str, Any]:
    started = time.time()
    output, local_root = output.resolve(), local_root.resolve()
    if not output.is_relative_to(local_root) or output == local_root:
        raise ValueError("节点资产必须放明确的本地数据盘子目录")
    require_local_database(output)
    if manifest.get("schema_version") != 1 or not re.fullmatch(r"[A-Za-z0-9_.-]+", manifest.get("version", "")):
        raise ValueError("资产清单版本无效")
    if output.exists() and not resume:
        raise FileExistsError("版本目录已存在，禁止原地覆盖；失败目录保留审计")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.parent / (output.name + ".deploy.lock")
    lock = lock_path.open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise RuntimeError("同一节点版本正在部署") from exc
    attempt_started = False
    try:
        if output.exists() and not resume:
            raise FileExistsError("版本目录已由另一部署创建")
        if resume:
            if not (output / "FAILED.json").is_file() or (output / "deployment.json").exists():
                raise ValueError("仅允许显式恢复未成功的部署")
            if json.loads((output / "source-manifest.json").read_text()) != manifest:
                raise ValueError("恢复部署必须使用完全相同的冻结清单")
            attempt_started = True
            history = output / "attempt-history" / str(time.time_ns())
            history.mkdir(parents=True)
            shutil.copyfile(output / "FAILED.json", history / "FAILED.json")
        else:
            output.mkdir()
            attempt_started = True
            write_json(output / "source-manifest.json", manifest)
        cache = output / "cache"
        env = dict(os.environ)
        env.update(TMPDIR=str(output / "tmp"), PIP_CACHE_DIR=str(cache / "pip"),
                   XDG_CACHE_HOME=str(cache / "xdg"), HF_HOME=str(cache / "hf"),
                   TORCH_HOME=str(cache / "torch"), TORCH_EXTENSIONS_DIR=str(cache / "torch-extensions"),
                   CUDA_CACHE_PATH=str(cache / "cuda"), TRITON_CACHE_DIR=str(cache / "triton"),
                   TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"), PYTHONNOUSERSITE="1",
                   PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
        env.pop("PYTHONPATH", None)
        env.pop("VIRTUAL_ENV", None)
        for key in ("TMPDIR", "PIP_CACHE_DIR", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME", "TORCH_EXTENSIONS_DIR",
                    "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            Path(env[key]).mkdir(parents=True, exist_ok=True)
        assets, environments = [], []
        for spec in manifest.get("assets", []):
            assets.append(_copy_asset(spec, output, resume=resume))
        for spec in manifest.get("environments", []):
            name = spec["name"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
                raise ValueError("环境名称非法")
            environment = output / "envs" / name
            environment.parent.mkdir(exist_ok=True)
            if environment.exists():
                if not resume:
                    raise ValueError("环境名称重复")
                # 保留失败尝试，不沿用半安装环境；重新建立同路径的新 venv。
                archived = output / "attempt-history" / f"environment-{name}-{time.time_ns()}"
                archived.parent.mkdir(exist_ok=True)
                environment.rename(archived)
            requirement_source = Path(spec["requirements_file"]).resolve()
            packages = validate_requirements(requirement_source, spec["requirements_sha256"])
            requirements = output / "locks" / (name + ".txt")
            requirements.parent.mkdir(exist_ok=True)
            shutil.copyfile(requirement_source, requirements)
            if sha256(requirements) != spec["requirements_sha256"]:
                raise ValueError("requirements 在复制过程中变化")
            wheels = output / relative(spec["wheelhouse"])
            if not wheels.is_dir() or not list(wheels.glob("*.whl")):
                raise ValueError("缺少已按逐文件清单复制的离线 wheelhouse")
            if not any(wheels == Path(asset["target"]) or wheels.is_relative_to(Path(asset["target"])) for asset in assets):
                raise ValueError("wheelhouse 不属于本次已核验资产")
            python = Path(spec["base_python"]).resolve()
            if not python.is_file():
                raise ValueError("指定系统 Python 不存在")
            if spec.get("base_python_sha256") and sha256(python) != spec["base_python_sha256"]:
                raise ValueError("系统 Python 内容指纹不匹配")
            require_local_database(python)
            if not spec.get("python_version"):
                raise ValueError("必须声明精确 python_version，避免旧 wheel ABI 被装进另一 Python")
            probe = runner([str(python), "-c", "import platform;print(platform.python_version())"],
                           env=env, check=True, capture_output=True, text=True)
            if probe.stdout.strip() != spec["python_version"]:
                raise ValueError("系统 Python 版本与冻结环境不一致")
            began = time.time()
            # Debian 系统可能没有 ensurepip；新建空环境，再用本次已校验 pip wheel 引导。
            runner([str(python), "-m", "venv", "--without-pip", str(environment)], env=env, check=True)
            pip_wheels = list(wheels.glob("pip-*.whl"))
            if not pip_wheels:
                # core 原环境没有 pip；仅从本轮其他已核验 wheelhouse 借用安装器，不把 pip 加进 runtime。
                pip_wheels = sorted(output.glob("wheelhouses/*/pip-*.whl"))[:1]
            if len(pip_wheels) != 1:
                raise ValueError("离线环境必须可访问本轮已锁定 pip wheel")
            pip_env = dict(env, VIRTUAL_ENV=str(environment))
            pip_command = [str(environment / "bin/python"), "-c",
                    "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')",
                    str(pip_wheels[0])]
            aliases = output / "wheel-aliases" / name
            aliases.mkdir(parents=True, exist_ok=True)
            alias_rows = []
            for wheel in wheels.glob("*.whl"):
                with zipfile.ZipFile(wheel) as archive:
                    metadata_names = [x for x in archive.namelist() if x.count("/") == 1 and x.endswith(".dist-info/METADATA")]
                    wheel_names = [x for x in archive.namelist() if x.count("/") == 1 and x.endswith(".dist-info/WHEEL")]
                    if len(metadata_names) != 1 or len(wheel_names) != 1:
                        raise ValueError("wheel 必须包含唯一 metadata 与 ABI 声明")
                    expected, _, _ = wheel_filename(archive.read(metadata_names[0]).decode(), archive.read(wheel_names[0]).decode())
                if expected != wheel.name:
                    target = aliases / expected
                    if target.exists():
                        if sha256(target) != sha256(wheel):
                            raise ValueError("wheel 标准文件名别名与已核验内容冲突")
                    else:
                        os.link(wheel, target)
                    alias_rows.append({"original": wheel.name, "canonical": expected, "sha256": sha256(wheel)})
            write_json(aliases / "aliases.json", alias_rows)
            runner([*pip_command, "install", "--no-index", "--no-deps",
                    "--require-hashes", "--find-links", str(wheels), "--find-links", str(aliases),
                    "-r", str(requirements)], env=pip_env, check=True)
            permissions = restore_wheel_executables(environment, wheels) if environment.exists() else []
            write_json(environment.parent / (name + "-executable-permissions.json"), permissions)
            runner([*pip_command, "check"], env=pip_env, check=True)
            imports = spec.get("smoke_imports", [])
            if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", item) for item in imports):
                raise ValueError("CPU import 烟测只接受模块名")
            smoke_env = dict(pip_env, CUDA_VISIBLE_DEVICES="")
            code = ("import importlib,json,sys; "
                    "[importlib.import_module(x) for x in json.loads(sys.argv[1])]")
            runner([str(environment / "bin/python"), "-c", code, json.dumps(imports)], env=smoke_env, check=True)
            environments.append({"name": name, "path": str(environment), "packages": len(packages),
                                 "requirements_sha256": spec["requirements_sha256"],
                                 "bootstrap_pip_sha256": sha256(pip_wheels[0]),
                                 "smoke_imports": imports, "wall_seconds": time.time() - began})
        report = {"status": "verified", "version": manifest["version"], "started_at": started,
                  "finished_at": time.time(), "wall_seconds": time.time() - started,
                  "assets": assets, "environments": environments, "cache_root": str(cache), "resumed": resume}
        write_json(output / "deployment.json", report)
        if resume:
            (output / "FAILED.json").unlink()
        return report
    except BaseException as exc:
        if attempt_started and output.is_dir():
            write_json(output / "FAILED.json", {"status": "failed", "error_type": type(exc).__name__,
                       "error": str(exc), "wall_seconds": time.time() - started})
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, default=Path("/mnt/data"))
    parser.add_argument("--resume", action="store_true", help="仅恢复同清单失败部署；重验全部资产并保留失败环境")
    args = parser.parse_args()
    result = localize(json.loads(args.manifest.read_text()), args.output, local_root=args.local_root, resume=args.resume)
    print(json.dumps({"status": result["status"], "version": result["version"],
                      "file_count": sum(item["file_count"] for item in result["assets"]),
                      "environment_count": len(result["environments"]), "wall_seconds": result["wall_seconds"]}))


if __name__ == "__main__":
    main()
