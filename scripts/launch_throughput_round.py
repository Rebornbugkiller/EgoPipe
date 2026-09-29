"""启动一个已准备好的有界轮次；拒绝重复目录和已有 GPU 计算进程。"""
import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--seconds", type=int, default=7200)
    parser.add_argument("--drain-seconds", type=int, default=1200)
    parser.add_argument("--resource-log")
    parser.add_argument("--caption-startup-timeout-s", type=int, default=480,
                        help="每代 caption 健康就绪等待秒数（1–7200），仍受整轮硬截止限制")
    args = parser.parse_args()
    if not 60 <= args.seconds <= 7200:
        raise ValueError("轮次硬预算必须在60至7200秒内")
    if not 1 <= args.caption_startup_timeout_s <= 7200:
        raise ValueError("caption 启动等待必须为 1–7200 秒的整数")
    if not 0 <= args.drain_seconds <= 7200:
        raise ValueError("drain-seconds 必须为 0–7200 秒的整数")
    root = args.run_root.resolve()
    for name in ["command.json", "service-command.json", "pipeline-config.json", "manifest.jsonl"]:
        if not (root / name).is_file():
            raise ValueError(f"未准备必要配置 {name}")
    if (root / "state.json").exists():
        raise FileExistsError("该轮次已经启动过；禁止重复启动")
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                         text=True, capture_output=True, check=True, timeout=10)
    if gpu.stdout.strip():
        raise RuntimeError("GPU仍有计算进程，本轮没有启动；请先按所属轮次核验完成与清理")
    # 在创建子进程前独占登记，两个启动器不能同时跨过检查。
    descriptor = os.open(root / "launch.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w") as record, (root / "supervisor.log").open("wb") as log:
        proc = subprocess.Popen([
            str(args.project / ".core-venv/bin/python"), str(Path(__file__).parent / "bounded_gpu_run.py"),
            "--run-root", str(root), "--command-json", str(root / "command.json"),
            "--service-command-json", str(root / "service-command.json"), "--seconds", str(args.seconds),
            "--caption-startup-timeout-s", str(args.caption_startup_timeout_s),
            "--drain-seconds", str(args.drain_seconds),
            *(["--resource-log", args.resource_log] if args.resource_log else [])],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        fields = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()
        value = {"pid": proc.pid, "start_ticks": int(fields[19]), "seconds": args.seconds,
                 "caption_startup_timeout_s": args.caption_startup_timeout_s,
                 "drain_seconds": args.drain_seconds}
        json.dump(value, record)
        record.flush()
        os.fsync(record.fileno())
    print(json.dumps(value), flush=True)


if __name__ == "__main__":
    main()
