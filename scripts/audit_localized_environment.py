#!/usr/bin/env python3
"""核对本地新环境的代码/原生库与冻结 wheel 的逐文件摘要，全程不用 GPU。"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
import zipfile
from pathlib import Path

from rebuild_installed_wheels import verify_record


def audit(root: Path) -> dict:
    started = time.time()
    deployment = json.loads((root / "deployment.json").read_text())
    if deployment.get("status") != "verified":
        raise ValueError("部署尚未成功，不能做完整环境审计")
    results = []
    for env in deployment["environments"]:
        prefix = root / "envs" / env["name"]
        sites = list(prefix.glob("lib/python*/site-packages"))
        if len(sites) != 1:
            raise ValueError("新环境的 site-packages 不唯一")
        site = sites[0]
        checked, scripts, wheels = 0, 0, 0
        for wheel in sorted((root / "wheelhouses" / env["name"]).glob("*.whl")):
            with zipfile.ZipFile(wheel) as archive:
                records = [p for p in archive.namelist() if p.count("/") == 1 and p.endswith(".dist-info/RECORD")]
                if len(records) != 1:
                    raise ValueError("wheel 顶层 RECORD 不唯一")
                for path, encoded, size in csv.reader(io.StringIO(archive.read(records[0]).decode())):
                    relative = Path(path)
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("wheel RECORD 路径不安全")
                    if path == records[0]:
                        continue
                    if relative.parts[0].endswith(".data"):
                        if relative.parts[1] == "scripts":
                            scripts += 1  # pip 有意按新解释器重写 shebang，单独计数。
                            continue
                        if relative.parts[1] != "data":
                            raise ValueError("尚不支持的 wheel 安装布局")
                        destination = prefix.joinpath(*relative.parts[2:])
                    else:
                        destination = site / relative
                    if not destination.resolve().is_relative_to(prefix):
                        raise ValueError("已安装文件越出新环境")
                    verify_record(destination, encoded, size)
                    checked += 1
            wheels += 1
        results.append({"name": env["name"], "packages": wheels, "verified_files": checked,
                        "relocated_script_files": scripts, "status": "identical"})
    report = {"status": "verified", "environments": results, "gpu_calls": 0, "wall_seconds": time.time() - started}
    (root / "installed-content-audit.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root)))


if __name__ == "__main__":
    main()
