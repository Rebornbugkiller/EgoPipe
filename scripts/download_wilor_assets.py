"""下载 WiLoR 作者公开发布的固定版本资产，并核对 Hugging Face LFS SHA256。

不修改模型环境；MANO 仍适用独立许可。运行者需要先确认研究用途和相应许可。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "99fe3d7acff8104ecca1055df7467709506c2fa6"
BASE = f"https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/{REVISION}"
ASSETS = [
    (
        "pretrained_models/detector.pt",
        "detector.pt",
        53582271,
        "5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033",
    ),
    (
        "pretrained_models/wilor_final.ckpt",
        "wilor_final.ckpt",
        2564989533,
        "3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2",
    ),
    (
        "mano_data/mano_mean_params.npz",
        "mano/mano_mean_params.npz",
        1178,
        "efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988",
    ),
]
MANO = (
    "mano_data/mano/MANO_RIGHT.pkl",
    "mano/MANO_RIGHT.pkl",
    3821356,
    "45d60aa3b27ef9107a7afd4e00808f307fd91111e1cfa35afd5c4a62de264767",
)


def checksum(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def download(asset: tuple[str, str, int, str], directory: Path, workers: int) -> dict:
    remote, relative, size, expected = asset
    target = directory / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == size and checksum(target) == expected:
        print(f"已核验并复用：{relative}", flush=True)
    else:
        parts = directory / ".download-parts" / target.name
        parts.mkdir(parents=True, exist_ok=True)
        chunk_size = 64 * 1024 * 1024
        ranges = [
            (i, start, min(size, start + chunk_size) - 1)
            for i, start in enumerate(range(0, size, chunk_size))
        ]

        def fetch(item: tuple[int, int, int]) -> Path:
            index, start, end = item
            path = parts / f"{index:05d}.part"
            if path.exists() and path.stat().st_size == end - start + 1:
                return path
            temporary = path.with_suffix(".partial")
            for attempt in range(4):
                try:
                    request = urllib.request.Request(
                        BASE + "/" + remote + f"?download=true&part={index}",
                        headers={"Range": f"bytes={start}-{end}"},
                    )
                    with urllib.request.urlopen(request, timeout=120) as response:
                        if (
                            response.status != 206
                            or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                        ):
                            raise RuntimeError("服务未按要求返回精确字节区间，拒绝拼接")
                        with temporary.open("wb") as stream:
                            shutil.copyfileobj(response, stream, length=1024 * 1024)
                    if temporary.stat().st_size != end - start + 1:
                        raise RuntimeError("下载分段长度不符")
                    temporary.replace(path)
                    print(f"完成 {relative} 分段 {index + 1}/{len(ranges)}", flush=True)
                    return path
                except Exception:
                    temporary.unlink(missing_ok=True)
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            raise AssertionError("不可达")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            completed = list(pool.map(fetch, ranges))
        partial = target.with_name(target.name + ".partial")
        with partial.open("wb") as stream:
            for path in completed:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, stream, length=8 * 1024 * 1024)
        actual = checksum(partial)
        if partial.stat().st_size != size or actual != expected:
            raise RuntimeError(f"{relative} 官方 SHA256 不匹配，拒绝登记成功")
        partial.replace(target)
        print(f"SHA256 通过：{relative} {actual}", flush=True)
    return {
        "path": str(target.resolve()),
        "source_url": BASE + "/" + remote,
        "revision": REVISION,
        "size_bytes": size,
        "sha256": expected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--include-mano", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("workers 必须在 1 到 16 之间")
    destination = Path(args.output).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    assets = ASSETS + ([MANO] if args.include_mano else [])
    records = [download(asset, destination, args.workers) for asset in assets]
    (destination / "download-manifest.json").write_text(
        json.dumps(
            {
                "official_space": "rolpotamias/WiLoR",
                "revision": REVISION,
                "assets": records,
                "license_note": "WiLoR 模型 CC-BY-NC-ND-4.0；MANO 和 Ultralytics 适用各自许可。",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
