#!/usr/bin/env python3
"""在指定目录验证两个独立进程互斥和 rename 可见性，不代表跨节点验收。"""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import tempfile
from pathlib import Path


def contender(path, queue):
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            queue.put("blocked")
        else:
            queue.put("acquired")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    args = parser.parse_args()
    context = mp.get_context("spawn")
    root = Path(args.directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="storage-probe-", dir=root) as temp:
        path = Path(temp) / "exclusive.lock"
        queue = context.Queue()
        with path.open("a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            worker = context.Process(target=contender, args=(str(path), queue))
            worker.start()
            held_result = queue.get(timeout=15)
            worker.join(15)
            if worker.is_alive():
                worker.terminate()
                raise RuntimeError("锁测试进程超时")
        worker = context.Process(target=contender, args=(str(path), queue))
        worker.start()
        released_result = queue.get(timeout=15)
        worker.join(15)
        temporary = Path(temp) / "pending.json"
        with temporary.open("w") as handle:
            handle.write('{"committed":true}')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, Path(temp) / "success.json")
        committed = json.loads((Path(temp) / "success.json").read_text())["committed"]
    report = {
        "directory": str(root),
        "scope": "single_host_independent_processes",
        "lock_while_held": held_result,
        "lock_after_release": released_result,
        "atomic_replace_visible": committed,
        "cross_host_tested": False,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if held_result != "blocked" or released_result != "acquired" or not committed:
        raise RuntimeError("存储互斥或提交检查失败")


if __name__ == "__main__":
    main()
