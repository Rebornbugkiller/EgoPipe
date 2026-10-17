"""把 Git 跟踪及白名单放行的工作区文件打包到新的发布目录，不执行远端同步。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOTS = ("src", "scripts", "tests", "docs", "configs", "deploy", "README.md", "pyproject.toml")


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def package(root: Path, output: Path) -> dict:
    root = root.resolve()
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("发布目录必须不存在，禁止覆盖已有发布")
    output = output.resolve(strict=False)
    for name in ROOTS:
        if output == root / name or root / name in output.parents:
            raise ValueError("发布目录不能位于源码或配置目录中")
    names = sorted(set(git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z",
                           "--", *ROOTS).decode().rstrip("\0").split("\0")) - {""})
    names = [name for name in names if (root / name).exists() or (root / name).is_symlink()]
    for name in names:
        path = root / name
        if not path.is_file() or any(p.is_symlink() for p in [path, *path.parents] if p != root and root in p.parents):
            raise ValueError(f"发布清单只接受项目内普通文件：{name}")
    if "src/ego_pipeline/__main__.py" not in names:
        raise ValueError("发布清单缺少管线入口")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".release-", dir=output.parent))
    try:
        digests = {}
        for name in names:
            target = temporary / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, target)
            digests[name] = hashlib.sha256(target.read_bytes()).hexdigest()
        # 复制期间若有人改文件，拒绝交付一个混合版本。
        if any(hashlib.sha256((root / name).read_bytes()).hexdigest() != digest
               for name, digest in digests.items()):
            raise ValueError("打包期间工作区发生变化，请重试")
        metadata = {
            "schema": 1,
            "source_head": git(root, "rev-parse", "HEAD").decode().strip(),
            "worktree_status": git(root, "status", "--porcelain", "--", *ROOTS).decode().splitlines(),
            "included_roots": list(ROOTS),
            "file_count": len(digests),
            "files": digests,
            "selection": "git tracked and non-ignored worktree files; deleted files excluded",
        }
        (temporary / "release-metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        (temporary / "files.sha256").write_text("".join(f"{digest}  {name}\n" for name, digest in digests.items()))
        # mkdir 独占目的地，避免两个发布者互相覆盖。文件完成前不能把目录用于启动。
        output.mkdir()
        try:
            for path in temporary.iterdir():
                if path.name != "release-metadata.json":
                    os.rename(path, output / path.name)
            os.rename(temporary / "release-metadata.json", output / "release-metadata.json")
        except BaseException:
            shutil.rmtree(output)
            raise
        return metadata
    finally:
        shutil.rmtree(temporary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="新的发布目录；不会覆盖旧目录")
    args = parser.parse_args()
    metadata = package(Path(__file__).resolve().parents[1], args.output)
    print(json.dumps({"output": str(args.output.resolve()), "file_count": metadata["file_count"],
                      "source_head": metadata["source_head"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
