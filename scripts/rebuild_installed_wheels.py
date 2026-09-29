#!/usr/bin/env python3
"""核验已安装 RECORD 后离线重打 wheel，供全新节点本地 venv 安装。

不搬旧 venv、不复用旧脚本、不改变 Python/CUDA ABI。孤立扩展需显式清单。
"""
from __future__ import annotations

import argparse
import base64
import configparser
import csv
import hashlib
import io
import itertools
import json
import os
import re
import stat
import subprocess
import time
import zipfile
from email.parser import Parser
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def relative_path(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("wheel 内路径必须相对且不得含 ..")
    return path


def verify_record(path: Path, encoded: str, size: str) -> None:
    if not path.is_file() or not encoded or not size:
        raise ValueError(f"RECORD 缺文件/hash/size：{path.name}")
    if path.stat().st_size != int(size):
        raise ValueError(f"RECORD size 不一致：{path.name}")
    algorithm, wanted = encoded.split("=", 1)
    if algorithm not in {"sha256", "sha384", "sha512"}:
        raise ValueError("RECORD 必须使用 SHA256 或更强摘要")
    value = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    if base64.urlsafe_b64encode(value.digest()).rstrip(b"=").decode() != wanted:
        raise ValueError(f"RECORD hash 不一致：{path.name}")


def validate_relocation(path: Path, old_prefix: Path, allowed_rpaths: tuple[str, ...]) -> None:
    with path.open("rb") as stream:
        magic = stream.read(4)
    if path.suffix == ".pth" and path.parent.name == "site-packages":
        for line in path.read_text().splitlines():
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            if "__editable__" in value or str(old_prefix) in value or value.startswith("/"):
                raise ValueError("拒绝绝对路径或 editable .pth")
            if not value.startswith(("import ", "import\t")) and ".." in Path(value).parts:
                raise ValueError(".pth 不能越出 site-packages")
    if path.suffix == ".egg-link":
        raise ValueError("拒绝 editable egg-link")
    if path.suffix in {".py", ".cfg", ".ini", ".json", ".txt"} and path.stat().st_size < 4 * 1024 * 1024:
        if str(old_prefix).encode() in path.read_bytes() and path.name != "direct_url.json":
            raise ValueError(f"文件绑定旧环境绝对路径：{path.name}")
    if magic == b"\x7fELF":
        result = subprocess.run(["readelf", "-d", str(path)], capture_output=True, text=True, check=True)
        for raw in re.findall(r"\((?:RUNPATH|RPATH)\).*?\[(.*?)\]", result.stdout):
            for item in raw.split(":"):
                if not item or item.startswith(("$ORIGIN", "${ORIGIN}")):
                    # 保留 NVIDIA 官方 wheel 的空 RUNPATH 项；它不绑定旧环境。
                    continue
                if item and any(item == root or item.startswith(root + "/") for root in allowed_rpaths):
                    continue
                raise ValueError(f"ELF 含无法安全搬迁的 RPATH：{path.name}")
        for needed in re.findall(r"\(NEEDED\).*?\[(.*?)\]", result.stdout):
            if "/" in needed:
                raise ValueError(f"ELF NEEDED 绑定绝对动态库：{path.name}")


def wheel_filename(metadata: str, wheel: str) -> tuple[str, str, str]:
    info, tags = Parser().parsestr(metadata), Parser().parsestr(wheel).get_all("Tag", [])
    name, version = info.get("Name"), info.get("Version")
    if not name or not version or not tags:
        raise ValueError("缺少 wheel 名称、版本或 ABI Tag")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not re.fullmatch(r"[A-Za-z0-9_.+!-]+", version):
        raise ValueError("wheel 名称或版本不合法")
    parts = [tag.split("-") for tag in tags]
    if any(len(part) != 3 for part in parts):
        raise ValueError("无效 wheel ABI Tag")
    axes = [sorted({part[i] for part in parts}) for i in range(3)]
    if set(tags) != {"-".join(part) for part in itertools.product(*axes)}:
        raise ValueError("无法无损压缩 wheel ABI tags")
    normalized = re.sub(r"[-_.]+", "_", name)
    # PEP 440 的隐式 post 写法必须规范化，否则 wheel 文件名会把后半段错当 build tag。
    filename_version = re.sub(r"-(\d+)$", r".post\1", version)
    return f"{normalized}-{filename_version}-{'-'.join('.'.join(axis) for axis in axes)}.whl", name, version


def write_wheel(destination: Path, members: dict[str, Path | bytes], record_path: str) -> None:
    if destination.exists():
        raise FileExistsError("目标 wheel 已存在，不覆盖旧产物")
    temp = destination.with_suffix(".whl.partial")
    records = []
    try:
        with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for name, source in sorted(members.items()):
                relative_path(name)
                value, count = hashlib.sha256(), 0
                info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
                mode = (source.stat().st_mode & 0o777) if isinstance(source, Path) else 0o644
                # pip仅为标记为普通文件的成员恢复可执行位，不能只写0755。
                info.external_attr = (stat.S_IFREG | mode) << 16
                stream = source.open("rb") if isinstance(source, Path) else io.BytesIO(source)
                with stream, archive.open(info, "w", force_zip64=True) as target:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        target.write(block)
                        value.update(block)
                        count += len(block)
                records.append((name, "sha256=" + base64.urlsafe_b64encode(value.digest()).rstrip(b"=").decode(), count))
            record = io.StringIO()
            writer = csv.writer(record, lineterminator="\n")
            writer.writerows([*records, (record_path, "", "")])
            archive.writestr(record_path, record.getvalue())
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def rebuild_distribution(dist_info: Path, old_prefix: Path, output: Path,
                         allowed_rpaths: tuple[str, ...] = ("/lib", "/usr/lib", "/usr/local/cuda/lib64")) -> dict[str, Any]:
    site = dist_info.parent.resolve()
    if dist_info.is_symlink() or not dist_info.is_relative_to(old_prefix):
        raise ValueError("dist-info 必须属于指定旧环境")
    direct = dist_info / "direct_url.json"
    if direct.exists() and json.loads(direct.read_text()).get("dir_info", {}).get("editable"):
        raise ValueError("editable 安装无法可靠离线重打 wheel")
    for link in site.glob("*.egg-link"):
        raise ValueError(f"旧环境包含 editable 安装：{link.name}")
    record_path = dist_info / "RECORD"
    if not record_path.is_file():
        raise ValueError("缺少已安装文件 RECORD")
    metadata, wheel = (dist_info / "METADATA").read_text(), (dist_info / "WHEEL").read_text()
    filename, name, version = wheel_filename(metadata, wheel)
    scripts = set()
    entry = dist_info / "entry_points.txt"
    if entry.exists():
        parser = configparser.ConfigParser()
        parser.read(entry)
        for section in ("console_scripts", "gui_scripts"):
            scripts.update(parser[section] if parser.has_section(section) else ())
    members: dict[str, Path | bytes] = {}
    with record_path.open(newline="") as record_stream:
        rows = list(csv.reader(record_stream))
    for raw, encoded, size in rows:
        original = Path(raw) if Path(raw).is_absolute() else site / raw
        path = original.resolve()
        if not path.is_relative_to(old_prefix):
            raise ValueError(f"RECORD 文件越出指定环境：{Path(raw).name}")
        if path.suffix == ".pyc" or path == record_path.resolve():
            continue
        if path.parent == dist_info and path.name in {"INSTALLER", "REQUESTED", "direct_url.json", "RECORD.jws", "RECORD.p7s"}:
            continue
        verify_record(path, encoded, size)
        if path.is_relative_to(site):
            validate_relocation(path, old_prefix, allowed_rpaths)
            archive_name = str(path.relative_to(site))
            source: Path | bytes = path
        elif path.is_relative_to(old_prefix / "bin"):
            if path.name in scripts or (path.name.endswith(".exe") and path.stem in scripts):
                continue  # pip 从 entry_points.txt 生成新环境脚本。
            archive_name = dist_info.name.removesuffix(".dist-info") + ".data/scripts/" + path.name
            data = path.read_bytes()
            if data.startswith(b"#!") and b"python" in data.split(b"\n", 1)[0]:
                source = b"#!python\n" + data.split(b"\n", 1)[1]
            elif str(old_prefix).encode() in data:
                raise ValueError(f"非标准脚本绑定旧环境：{path.name}")
            else:
                source = path
        else:
            validate_relocation(path, old_prefix, allowed_rpaths)
            archive_name = dist_info.name.removesuffix(".dist-info") + ".data/data/" + str(path.relative_to(old_prefix))
            source = path
        if archive_name in members:
            raise ValueError("wheel 中存在重复路径")
        members[archive_name] = source
    for required in ("METADATA", "WHEEL"):
        if str(dist_info.relative_to(site) / required) not in members:
            raise ValueError(f"RECORD 未核验必要 metadata：{required}")
    destination = output / filename
    write_wheel(destination, members, str(dist_info.relative_to(site) / "RECORD"))
    return {"name": name, "version": version, "filename": filename, "sha256": sha256(destination),
            "size_bytes": destination.stat().st_size, "files": len(members), "source": str(dist_info)}


def rebuild_extension(spec: dict[str, Any], output: Path, old_prefix: Path,
                      allowed_rpaths: tuple[str, ...]) -> dict[str, Any]:
    """孤立原生扩展只有带显式版本、ABI 和逐文件内容指纹时才允许打包。"""
    name, version, tag = spec["name"], spec["version"], spec["tag"]
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    wheel = f"Wheel-Version: 1.0\nGenerator: ego-verified-repack\nRoot-Is-Purelib: false\nTag: {tag}\n"
    filename, name, version = wheel_filename(metadata, wheel)
    normalized = re.sub(r"[-_.]+", "_", name)
    info = f"{normalized}-{version}.dist-info"
    members: dict[str, Path | bytes] = {info + "/METADATA": metadata.encode(), info + "/WHEEL": wheel.encode()}
    for item in spec["files"]:
        path = Path(item["source"]).resolve()
        target = str(relative_path(item["target"]))
        if path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise ValueError("孤立扩展内容指纹不符")
        validate_relocation(path, old_prefix, allowed_rpaths)
        if target in members:
            raise ValueError("孤立扩展目标重复")
        members[target] = path
    destination = output / filename
    write_wheel(destination, members, info + "/RECORD")
    return {"name": name, "version": version, "filename": filename, "sha256": sha256(destination),
            "size_bytes": destination.stat().st_size, "files": len(members), "source": "explicit-extension-manifest"}


def rebuild_environment(prefix: Path, output: Path, extensions: list[dict[str, Any]] | None = None,
                        allowed_rpaths: tuple[str, ...] = ("/lib", "/usr/lib", "/usr/local/cuda/lib64")) -> dict[str, Any]:
    started = time.time()
    prefix, output = prefix.resolve(), output.resolve()
    if not (prefix / "pyvenv.cfg").is_file():
        raise ValueError("源目录不是可识别的 venv")
    infos = sorted(prefix.glob("lib/python*/site-packages/*.dist-info"))
    if not infos:
        raise ValueError("源环境没有 dist-info")
    sites = {item.parent for item in infos}
    explicit_extensions = {Path(row["source"]).resolve() for spec in extensions or [] for row in spec.get("files", [])}
    owned = set()
    for info in infos:
        record = info / "RECORD"
        if not record.is_file():
            raise ValueError("包缺少 RECORD")
        with record.open(newline="") as stream:
            for row in csv.reader(stream):
                if row:
                    owned.add((info.parent / row[0]).resolve())
    for site in sites:
        for path in site.rglob("*"):
            if not path.is_file() or path.suffix == ".pyc" or "__pycache__" in path.parts:
                continue
            if path.resolve() not in owned and path.resolve() not in explicit_extensions:
                raise ValueError(f"site-packages 有不属于任何 RECORD 的文件：{path.name}")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    try:
        for info in infos:
            rows.append(rebuild_distribution(info, prefix, output, allowed_rpaths))
        for spec in extensions or []:
            rows.append(rebuild_extension(spec, output, prefix, allowed_rpaths))
        normalized = [re.sub(r"[-_.]+", "-", row["name"]).lower() for row in rows]
        if len(normalized) != len(set(normalized)):
            raise ValueError("环境包和孤立扩展声明重复名称")
        requirements = "\n".join(f"{row['name']}=={row['version']} --hash=sha256:{row['sha256']}" for row in rows) + "\n"
        (output / "requirements.lock").write_text(requirements)
        report = {"status": "verified", "started_at": started, "finished_at": time.time(),
                  "wall_seconds": time.time() - started, "packages": rows,
                  "requirements_sha256": sha256(output / "requirements.lock")}
        (output / "rebuild-manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        return report
    except BaseException as exc:
        (output / "FAILED.json").write_text(json.dumps({"error_type": type(exc).__name__, "error": str(exc),
            "started_at": started, "wall_seconds": time.time() - started}, ensure_ascii=False, indent=2))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-venv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extension-manifest", type=Path)
    parser.add_argument("--allow-system-rpath", action="append", default=["/lib", "/usr/lib", "/usr/local/cuda/lib64"])
    args = parser.parse_args()
    specs = json.loads(args.extension_manifest.read_text()) if args.extension_manifest else []
    result = rebuild_environment(args.source_venv, args.output, specs, tuple(args.allow_system_rpath))
    print(json.dumps({"status": result["status"], "package_count": len(result["packages"]),
                      "wall_seconds": result["wall_seconds"], "requirements_sha256": result["requirements_sha256"]}))


if __name__ == "__main__":
    main()
