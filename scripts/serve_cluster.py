#!/usr/bin/env python3
"""启动本地持久控制面；共享镜像可用于迁移恢复，不能将 SQLite 放 EFS。"""

from __future__ import annotations

import argparse
import signal
import threading
from pathlib import Path

from ego_pipeline.cluster import ClusterController
from ego_pipeline.cluster_http import ClusterServer, read_token


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--db", type=Path, required=True)
    value.add_argument("--mirror-dir", type=Path, required=True)
    value.add_argument("--output-root", action="append", required=True, type=Path)
    value.add_argument("--token-file", type=Path, required=True)
    value.add_argument("--host", default="127.0.0.1")
    value.add_argument("--port", default=8765, type=int)
    value.add_argument("--allow-private", action="store_true")
    value.add_argument("--lease-seconds", type=float, default=30)
    return value


def main() -> None:
    args = parser().parse_args()
    token = read_token(args.token_file)
    with ClusterController(args.db, args.mirror_dir, args.output_root, args.lease_seconds) as controller:
        server = ClusterServer((args.host, args.port), controller, token, allow_private=args.allow_private)

        def stop(*unused: object) -> None:
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            server.serve_forever(poll_interval=0.2)
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
