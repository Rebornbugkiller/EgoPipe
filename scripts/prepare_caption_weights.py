#!/usr/bin/env python3
"""从 Qwen 官方 ModelScope 仓库下载固定版本，逐文件验证官方 SHA256。

用于 HF 镜像和官方端点均不可达时。只写指定输出目录，不读取登录凭据。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "1610d9f98460d59272cd9963efdf92f0cd3c8dc9"
API = f"https://modelscope.cn/api/v1/models/{MODEL}"


def read_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=45) as response:
        data = json.load(response)
    if data.get("Code") != 200 or not data.get("Success"):
        raise ValueError("ModelScope 元数据请求失败")
    return data["Data"]


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def download(root: Path, item: dict) -> dict:
    relative = Path(item["Path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("仓库文件路径非法")
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    expected_size, expected_sha = item["Size"], item["Sha256"]
    if path.is_file() and path.stat().st_size == expected_size and sha256(path) == expected_sha:
        print(f"已校验并复用 {relative}", flush=True)
        return {"path": str(relative), "size_bytes": expected_size, "sha256": expected_sha}
    partial = path.with_name(path.name + ".partial")
    url = API + "/repo?" + urllib.parse.urlencode({"Revision": REVISION, "FilePath": str(relative)})
    for attempt in range(4):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= expected_size:
                if offset == expected_size and sha256(partial) == expected_sha:
                    os.replace(partial, path)
                    break
                partial.unlink()
                offset = 0
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            with urllib.request.urlopen(request, timeout=90) as response:
                append = offset > 0 and response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("服务器返回了错误的续传范围")
                received = offset if append else 0
                last_log = time.monotonic()
                with partial.open("ab" if append else "wb") as stream:
                    while True:
                        block = response.read(8 * 1024**2)
                        if not block:
                            break
                        stream.write(block)
                        received += len(block)
                        if received > expected_size:
                            raise ValueError("下载内容大于固定版本声明的文件大小")
                        if time.monotonic() - last_log > 15:
                            print(
                                f"{relative}: {received / 1024**3:.2f}/{expected_size / 1024**3:.2f} GiB",
                                flush=True,
                            )
                            last_log = time.monotonic()
            if partial.stat().st_size != expected_size or sha256(partial) != expected_sha:
                raise ValueError(f"{relative} 大小或 SHA256 不匹配")
            os.replace(partial, path)
            print(f"已下载并校验 {relative} SHA256={expected_sha}", flush=True)
            break
        except Exception as exc:
            print(f"{relative} 第 {attempt + 1} 次失败：{type(exc).__name__}: {exc}", flush=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    return {"path": str(relative), "size_bytes": expected_size, "sha256": expected_sha}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("workers 必须在 1 到 4 之间")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    info = read_json(API)
    if info.get("License", "").lower() != "apache-2.0":
        raise ValueError("官方仓库没有声明预期的 Apache-2.0 许可证")
    metadata = read_json(
        API + "/repo/files?" + urllib.parse.urlencode({"Revision": REVISION, "Recursive": "true"})
    )
    files = [
        item for item in metadata["Files"] if item["Type"] == "blob" and not item["Path"].startswith(".")
    ]
    manifest = {
        "model": MODEL,
        "source": "modelscope.cn/Qwen",
        "revision": REVISION,
        "license": info["License"],
        "model_api_url": API,
        "metadata_retrieved_at": time.time(),
        "status": "downloading",
        "files": files,
    }
    (root / "download-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"固定版本 {REVISION}，{len(files)} 个文件，共 {sum(x['Size'] for x in files) / 1024**3:.2f} GiB",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        verified = list(executor.map(lambda item: download(root, item), files))
    manifest.update(status="verified", verified_at=time.time(), verified_files=verified)
    (root / "download-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"所有文件通过官方 SHA256 校验：{root}", flush=True)


if __name__ == "__main__":
    main()
