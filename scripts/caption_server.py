#!/usr/bin/env python3
"""只读 GPU 预检及独立 caption 服务监督器；默认只输出计划。"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

from ego_pipeline.caption.settings import load_settings
from ego_pipeline.contracts import digest
from ego_pipeline.store import write_json


def gpu_inventory(run=subprocess.run):
    """不列环境变量或令牌，只查询 GPU 与其占用者。"""
    query = run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,memory.used",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=15)
    cards = []
    for values in csv.reader(io.StringIO(query.stdout)):
        if not values:
            continue
        if len(values) != 6:
            raise ValueError("nvidia-smi GPU 信息格式无效")
        index, uid, name, driver, total, used = (value.strip() for value in values)
        cards.append({"index": index, "uuid": uid, "name": name, "driver_version": driver,
                      "memory_total_mib": int(total), "memory_used_mib": int(used), "processes": []})
    processes = run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                     "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=15)
    by_uuid = {card["uuid"]: card for card in cards}
    for values in csv.reader(io.StringIO(processes.stdout)):
        if not values:
            continue
        if len(values) != 3:
            raise ValueError("nvidia-smi 进程信息格式无效")
        uid, pid_text, memory = (value.strip() for value in values)
        pid = int(pid_text)
        owner = run(["ps", "-o", "user=", "-p", str(pid)], capture_output=True, text=True,
                    check=False, timeout=5).stdout.strip() or "unknown"
        if uid in by_uuid:
            by_uuid[uid]["processes"].append({"pid": pid, "user": owner, "used_memory_mib": memory})
    return cards


def select_gpus(inventory, requested):
    requested = [str(value).strip() for value in requested]
    if len(requested) not in (1, 2, 4) or len(set(requested)) != len(requested):
        raise ValueError("必须明确选择 1、2 或 4 张不同的 A800；最多四张")
    selected = []
    for value in requested:
        matches = [card for card in inventory if value in {card["index"], card["uuid"]}]
        if len(matches) != 1:
            raise ValueError(f"GPU 不存在或标识不唯一：{value}")
        card = matches[0]
        if card["uuid"] in {row["uuid"] for row in selected}:
            raise ValueError("同一张 GPU 不能同时用编号与 UUID 重复选择")
        if "A800" not in card["name"] or card["memory_total_mib"] < 78000:
            raise ValueError("本启动配置要求 A800 80GB；其他硬件需单独验证")
        try:
            driver = tuple(int(part) for part in card["driver_version"].split("."))
        except ValueError as exc:
            raise ValueError("无法确认 NVIDIA 驱动版本") from exc
        if driver < (570, 26):
            raise ValueError("本配置 CUDA 12.8 原生运行要求 Linux 驱动至少 570.26；不启用未验证兼容模式或升级驱动")
        if card["processes"] or card["memory_used_mib"] > 1024:
            raise ValueError(f"GPU {card['index']} 已被占用，请检查进程归属；脚本不会停止已有进程")
        selected.append(card)
    return selected


def command_for(config, python, gpus, media_root):
    model = config["model"]
    endpoint = urlsplit(model["base_url"])
    if endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError("本地启动器仅支持 loopback HTTP 服务")
    if endpoint.path.rstrip("/") != "/v1" or endpoint.username or endpoint.password:
        raise ValueError("base_url 必须为不含凭据的本机 /v1 地址")
    media_root = Path(media_root).expanduser().resolve()
    if media_root == Path("/"):
        raise ValueError("不能将整个文件系统暴露给模型服务")
    command = [str(python), "-m", "vllm.entrypoints.openai.api_server", "--model", model["id"],
               "--revision", model["revision"], "--tokenizer-revision", model["processor_revision"],
               "--served-model-name", model["id"], "--host", "127.0.0.1", "--port", str(endpoint.port or 8001),
               "--dtype", "bfloat16", "--tensor-parallel-size", str(len(gpus)),
               "--max-model-len", "262144", "--max-num-seqs", "1",
               "--allowed-local-media-path", str(media_root),
               "--media-io-kwargs", json.dumps({"video": {"num_frames": -1}}),
               "--limit-mm-per-prompt", json.dumps({"video": 1})]
    if model["id"] == "nvidia/Cosmos3-Super":
        command.extend(["--hf-overrides", json.dumps({"architectures": ["Cosmos3ReasonerForConditionalGeneration"]}),
                        "--mm-encoder-tp-mode", "data", "--async-scheduling"])
    elif model["id"] != "Qwen/Qwen3-VL-32B-Instruct":
        raise ValueError("启动器仅支持本次核验的两个模型")
    return command


def _process_start(pid):
    """Linux 启动时钟标识，用于防止 PID 复用后停止其他进程。"""
    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text()
        return text.rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def _stop_child(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    except ProcessLookupError:
        child.wait()


def inspect_runtime(python, model_id, run=subprocess.run):
    # 只输出白名单包的版本和源码 commit，不输出 pip freeze 中可能含凭据的下载 URL。
    source = '''import importlib.metadata as m, json, sys
import torch
packages = {}
for name in ("vllm", "torch", "transformers", "vllm-cosmos3", "transformers-cosmos3"):
    try:
        packages[name] = m.version(name)
    except m.PackageNotFoundError:
        packages[name] = None
commits = {}
for name in ("vllm-cosmos3", "transformers-cosmos3"):
    try:
        data = m.distribution(name).read_text("direct_url.json")
        commits[name] = json.loads(data or "{}").get("vcs_info", {}).get("commit_id")
    except m.PackageNotFoundError:
        commits[name] = None
installed = {d.metadata["Name"].lower(): d.version for d in m.distributions() if d.metadata["Name"]}
print(json.dumps({"python": sys.version.split()[0], "packages": packages,
                  "torch_cuda": torch.version.cuda, "plugin_commits": commits,
                  "installed_packages": dict(sorted(installed.items()))}))
'''
    value = run([str(python), "-c", source], capture_output=True, text=True, check=True, timeout=30)
    info = json.loads(value.stdout)
    version = info["packages"]["vllm"]
    cuda = info.get("torch_cuda")
    if not version or not cuda:
        raise ValueError("模型环境缺少 vLLM 或 CUDA 版 PyTorch")
    torch_version, transformers = info["packages"].get("torch"), info["packages"].get("transformers")
    if not torch_version or not transformers:
        raise ValueError("模型运行时缺少 Torch/Transformers 的精确版本")
    revision = ("vllm-" + version + "-cu" + cuda.replace(".", "")
                + "-torch-" + torch_version + "-transformers-" + transformers)
    if model_id == "nvidia/Cosmos3-Super":
        commits = info.get("plugin_commits", {})
        commit = commits.get("vllm-cosmos3")
        if not commit or len(commit) != 40 or commits.get("transformers-cosmos3") != commit:
            raise ValueError("无法核验两个 Cosmos3 插件的同一不可变源码 commit")
        revision += "-cosmos3-" + commit
    return {**info, "runtime_revision": revision, "runtime_content_sha256": digest(info)}


def verify_cuda_devices(python, cards, environment, run=subprocess.run):
    """vLLM 0.19.1 需要数字卡号；先在同一 CUDA 环境实查它们对应的 UUID。"""
    source = '''import json, torch
devices = [{"ordinal": i, "uuid": str(torch.cuda.get_device_properties(i).uuid)}
           for i in range(torch.cuda.device_count())]
print(json.dumps({"devices": devices}))
'''
    value = run([str(python), "-c", source], env=environment, capture_output=True,
                text=True, check=True, timeout=60)
    try:
        devices = json.loads(value.stdout)["devices"]
        expected = [str(card["uuid"]).lower().removeprefix("gpu-") for card in cards]
        actual = [str(device["uuid"]).lower().removeprefix("gpu-") for device in devices]
        ordinals = [device["ordinal"] for device in devices]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("无法确认模型环境的 CUDA 卡号与 GPU UUID 对应关系") from exc
    if actual != expected or ordinals != list(range(len(cards))):
        raise ValueError("CUDA 数字卡号对应的 GPU UUID 与所选卡不一致，拒绝启动")
    return {"cuda_device_order": environment["CUDA_DEVICE_ORDER"],
            "cuda_visible_devices": environment["CUDA_VISIBLE_DEVICES"],
            "devices": [{"ordinal": i, "index": card["index"], "uuid": card["uuid"]}
                        for i, card in enumerate(cards)]}


def stop(runtime_dir, execute=False):
    state = json.loads((Path(runtime_dir) / "service-state.json").read_text())
    if state.get("status") != "running":
        raise ValueError("该目录没有运行中的受管服务")
    pid = state["supervisor_pid"]
    if _process_start(pid) != state.get("supervisor_start_ticks") or state.get("supervisor_start_ticks") is None:
        raise ValueError("监督器身份已变化或进程已退出；拒绝发送信号")
    result = {"action": "stop", "supervisor_pid": pid, "execute": execute}
    if execute:
        os.kill(pid, signal.SIGTERM)
    return result


def serve(config, python, requested, runtime_dir, media_root, execute=False, *, inventory=None):
    cards = select_gpus(gpu_inventory() if inventory is None else inventory, requested)
    command = command_for(config, python, cards, media_root)
    runtime_dir = Path(runtime_dir).expanduser().resolve()
    result = {"execute": execute, "command": command, "gpus": cards,
              "runtime_dir": str(runtime_dir), "model": config["model"]["id"],
              "model_revision": config["model"]["revision"],
              "runtime_revision": config["model"]["runtime_revision"],
              "note": "独立环境，不安装依赖、不升级驱动、不停止已有 GPU 进程。"}
    if not execute:
        return result
    interpreter = Path(python).expanduser()
    if not interpreter.is_absolute() or not interpreter.is_file():
        raise ValueError("--python 必须指向已准备好的独立环境绝对路径")
    if not config["model"].get("runtime_revision"):
        raise ValueError("执行前必须填写已核验的模型服务 runtime_revision")
    if not Path("/proc/self/stat").is_file():
        raise ValueError("受管 GPU 启动和安全停止仅支持 Linux /proc")
    if not Path(media_root).is_dir():
        raise ValueError("--media-root 必须为现有 caption 临时媒体目录")
    runtime = inspect_runtime(interpreter, config["model"]["id"])
    if runtime["runtime_revision"] != config["model"]["runtime_revision"]:
        raise ValueError("实际模型环境版本与 runtime_revision 不符，请核对锁定依赖与插件 commit")
    runtime_dir.mkdir(parents=True, exist_ok=True)
    state_path = runtime_dir / "service-state.json"
    # 共享主机上同一 GPU 使用同一个锁命名空间。监督器保持锁直到子进程彻底退出。
    lock_root = Path("/tmp/ego-caption-gpu-locks")
    lock_root.mkdir(mode=0o700, exist_ok=True)
    with ExitStack() as stack:
        for key in ["runtime-" + hashlib.sha256(str(runtime_dir).encode()).hexdigest()] + sorted(
                "gpu-" + card["uuid"] for card in cards):
            stream = stack.enter_context((lock_root / (key + ".lock")).open("a+"))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("该运行目录或 GPU 已由另一个 caption 监督器占用") from exc
        if state_path.is_file():
            previous = json.loads(state_path.read_text())
            if (previous.get("status") == "running"
                    and _process_start(previous.get("supervisor_pid", -1)) == previous.get("supervisor_start_ticks")
                    and previous.get("supervisor_start_ticks") is not None):
                raise ValueError("此目录已有运行中的模型；两模型必须顺序启动")
        # 锁住后重新核对，避免预检后别人抢占 GPU。
        cards = select_gpus(gpu_inventory(), [card["uuid"] for card in cards])
        result["gpus"] = cards
        environment = dict(os.environ)
        # vLLM 0.19.1 用 int() 解析这项，直接传 UUID 会在模型检查阶段退出。
        # PCI 顺序也不能保证与 NVML 编号一致，所以必须实查所选数字卡号的 UUID。
        environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(card["index"] for card in cards)
        cuda_mapping = verify_cuda_devices(interpreter, cards, environment)
        # 探针已退出并释放 CUDA 上下文，再核对一次现场占用与数字编号。
        fresh_cards = select_gpus(gpu_inventory(), [card["uuid"] for card in cards])
        if [card["index"] for card in fresh_cards] != [card["index"] for card in cards]:
            raise ValueError("CUDA 映射核验后 GPU 数字编号发生变化，拒绝启动")
        if config["model"].get("api_key_env"):
            key_name = config["model"]["api_key_env"]
            if not environment.get(key_name):
                raise ValueError("配置的服务 API key 环境变量不存在")
            environment["VLLM_API_KEY"] = environment[key_name]
        log = stack.enter_context((runtime_dir / "server.log").open("ab"))
        started = time.time()
        monotonic_started = time.monotonic()
        child = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        stack.callback(_stop_child, child)
        write_json(runtime_dir / "runtime-manifest.json", {**runtime, "gpus": cards,
                                                         "cuda_mapping": cuda_mapping,
                                                         "model_id": config["model"]["id"],
                                                         "revision": config["model"]["revision"]})
        state = {**result, "status": "running", "started_at": started,
                 "supervisor_pid": os.getpid(), "supervisor_start_ticks": _process_start(os.getpid()),
                 "server_pid": child.pid, "server_start_ticks": _process_start(child.pid)}
        write_json(state_path, state)
        write_json(runtime_dir / "service-accounting.json", {
            "model_id": config["model"]["id"], "revision": config["model"]["revision"],
            "processor_revision": config["model"]["processor_revision"],
            "base_url": config["model"]["base_url"].rstrip("/"),
            "status": "running", "pid": child.pid, "started_at": started,
            "server_start_ticks": state["server_start_ticks"],
            "finished_at": None, "gpu_count": len(cards),
            "runtime_revision": runtime["runtime_revision"],
            "runtime_content_sha256": runtime["runtime_content_sha256"],
            "gpu_uuids": [card["uuid"] for card in cards], "gpu_hours": None,
            "includes_model_loading_and_idle": True})
        stopping = False

        def terminate(*_):
            nonlocal stopping
            stopping = True
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

        handlers = {number: signal.signal(number, terminate) for number in (signal.SIGTERM, signal.SIGINT)}
        try:
            while child.poll() is None:
                if stopping:
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                else:
                    time.sleep(.25)
        finally:
            if child.poll() is None:
                terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            for number, handler in handlers.items():
                signal.signal(number, handler)
            elapsed = time.monotonic() - monotonic_started
            state.update(status="stopped" if stopping else ("exited" if child.returncode == 0 else "failed"),
                         finished_at=time.time(), exit_code=child.returncode,
                         elapsed_s=elapsed, gpu_count=len(cards), gpu_hours=elapsed * len(cards) / 3600)
            write_json(state_path, state)
            write_json(runtime_dir / "service-accounting.json", {
                "model_id": config["model"]["id"], "revision": config["model"]["revision"],
                "processor_revision": config["model"]["processor_revision"],
                "base_url": config["model"]["base_url"].rstrip("/"),
                "status": state["status"], "pid": child.pid,
                "server_start_ticks": state["server_start_ticks"],
                "runtime_revision": runtime["runtime_revision"],
                "runtime_content_sha256": runtime["runtime_content_sha256"],
                "started_at": started, "finished_at": state["finished_at"], "elapsed_s": elapsed,
                "gpu_count": len(cards), "gpu_uuids": [card["uuid"] for card in cards],
                "gpu_hours": state["gpu_hours"], "includes_model_loading_and_idle": True,
                "exit_code": child.returncode})
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--python", help="独立 vLLM 环境的 Python 绝对路径")
    parser.add_argument("--gpus", help="明确 GPU 编号或 UUID，逗号分隔；1、2、4 张")
    parser.add_argument("--runtime-dir", required=True)
    parser.add_argument("--media-root", help="只允许该目录内的临时视频被模型读取")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--stop", action="store_true", help="停止本目录监督器；仍需 --execute 才发送信号")
    args = parser.parse_args(argv)
    try:
        if args.stop:
            result = stop(args.runtime_dir, args.execute)
        else:
            if not all((args.config, args.python, args.gpus, args.media_root)):
                parser.error("启动需 --config、--python、--gpus、--media-root")
            result = serve(load_settings(args.config), args.python, args.gpus.split(","),
                           args.runtime_dir, args.media_root, args.execute)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result.get("status") == "failed" else 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"caption 服务未启动或停止失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
