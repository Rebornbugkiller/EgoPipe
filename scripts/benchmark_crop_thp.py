"""独立 CPU ABBA：只对子进程禁用 THP，不写系统 THP 配置、不调用模型。"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import resource
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

MODES = ("baseline", "candidate", "candidate", "baseline")
PR_SET_THP_DISABLE, PR_GET_THP_DISABLE = 41, 42


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_status(path=Path("/proc/self/status")):
    wanted = {"THP_enabled", "VmRSS", "VmHWM", "Threads"}
    return {key: value.strip() for line in path.read_text().splitlines() if ":" in line
            for key, value in [line.split(":", 1)] if key in wanted}


def usage():
    value = resource.getrusage(resource.RUSAGE_SELF)
    return {"user_seconds": value.ru_utime, "system_seconds": value.ru_stime,
            "minor_faults": value.ru_minflt, "major_faults": value.ru_majflt,
            "maxrss_kib": value.ru_maxrss}


def usage_delta(before, after):
    return {key: after[key] - before[key] for key in before if key != "maxrss_kib"}


def prctl(option, arg=0):
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.prctl(ctypes.c_int(option), ctypes.c_ulong(arg), ctypes.c_ulong(0),
                        ctypes.c_ulong(0), ctypes.c_ulong(0))
    if result == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def apply_thp_mode(mode, *, control=prctl, status_reader=read_status):
    if mode not in {"baseline", "candidate"}:
        raise ValueError("未知THP分支")
    before, proc_before = control(PR_GET_THP_DISABLE), status_reader()
    if before != 0 or proc_before.get("THP_enabled") != "1":
        raise RuntimeError("新子进程初始THP已经禁用或无法核实，不构成有效原版对照")
    if mode == "candidate":
        control(PR_SET_THP_DISABLE, 1)
    after, proc_after = control(PR_GET_THP_DISABLE), status_reader()
    expected = int(mode == "candidate")
    if after != expected or proc_after.get("THP_enabled") != str(1 - expected):
        raise RuntimeError("prctl GET与/proc/self/status未证实预期THP设置")
    return {"get_before": before, "get_after": after, "proc_before": proc_before,
            "proc_after": proc_after, "set_called": mode == "candidate", "scope": "this_process_only"}


def process_identity(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        rest = text[text.rfind(")") + 2:].split()
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        return {"pid": pid, "start_ticks": int(rest[19]), "command": command}
    except (FileNotFoundError, ProcessLookupError):
        return None


def stop_owned(process, identity):
    if process.poll() is not None:
        return True
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not identity or process_identity(process.pid) != identity:
            return False
        os.kill(process.pid, sig)
        try:
            process.wait(timeout=1)
            return True
        except subprocess.TimeoutExpired:
            pass
    return process.poll() is not None


def memory_evidence():
    result = {"proc_status": read_status(), "cpu_affinity": sorted(os.sched_getaffinity(0))}
    for name, path in {
        "global_enabled": "/sys/kernel/mm/transparent_hugepage/enabled",
        "global_defrag": "/sys/kernel/mm/transparent_hugepage/defrag",
        "memory_pressure": "/proc/pressure/memory",
    }.items():
        try:
            result[name] = Path(path).read_text().strip()
        except OSError:
            result[name] = None
    try:
        result["anon_huge_pages"] = next((line.split(":", 1)[1].strip()
            for line in Path("/proc/self/smaps_rollup").read_text().splitlines()
            if line.startswith("AnonHugePages:")), None)
    except OSError:
        result["anon_huge_pages"] = None
    return result


def save_items(items, output):
    import numpy as np

    arrays, schema = {}, {}
    for number, item in enumerate(items):
        if not isinstance(item, dict):
            raise TypeError("官方Dataset产物不是dict")
        for key, value in sorted(item.items()):
            name = f"item{number:06d}/{key}"
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise TypeError("拒绝pickle/object输出")
            arrays[name] = array
            schema[name] = {"type": f"{type(value).__module__}.{type(value).__qualname__}",
                            "dtype": array.dtype.str, "shape": list(array.shape)}
    np.savez_compressed(output / "items.npz", **arrays)
    write_json(output / "items-schema.json", schema)


def compare_saved(first, second):
    import numpy as np

    if json.loads((first / "items-schema.json").read_text()) != json.loads((second / "items-schema.json").read_text()):
        raise ValueError("完整Dataset输出的字段/类型/形状不同")
    with np.load(first / "items.npz", allow_pickle=False) as a, np.load(second / "items.npz", allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError("完整输出数组字段不同")
        for name in a.files:
            x, y = a[name], b[name]
            equal = (np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y))
            if x.dtype != y.dtype or x.shape != y.shape or not equal:
                raise ValueError("严格数组对照失败：" + name)


def child_run(args):
    started, initial_usage = time.monotonic(), usage()
    output = Path(args.output)
    report = {"mode": args.mode, "status": "running", "gpu_model_calls": 0, "result_cache_hits": 0,
              "owner": process_identity(os.getpid()), "phases": {}, "pid": os.getpid()}
    output.mkdir(parents=True, exist_ok=False)

    def phase(name, function):
        before, cpu_before = time.monotonic(), usage()
        value = function()
        report["phases"][name] = {"wall_seconds": time.monotonic() - before,
                                  **usage_delta(cpu_before, usage())}
        write_json(output / "state.json", report)
        return value

    try:
        if sys.platform != "linux" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise ValueError("THP对照只允许Linux、显式CUDA_VISIBLE_DEVICES=，不调用GPU")
        # 此前只有标准库；THP开关先于NumPy/SciPy/Torch和图像大数组导入/分配。
        report["thp"] = apply_thp_mode(args.mode)
        report["memory_before"] = memory_evidence()
        write_json(output / "state.json", report)

        def load():
            from ego_pipeline.backends.common import add_repo, dependency
            from ego_pipeline.backends.crop_memory import readonly_dataset_candidate

            config = json.loads(Path(args.config).read_text())
            add_repo(config)
            original = dependency("wilor.datasets.vitdet_dataset").ViTDetDataset
            _, audit = readonly_dataset_candidate(original)  # 仅核验原版；实际仍用原始Dataset。
            cfg = dependency("wilor.configs").get_config(config["model_config"], update_cachedir=True)
            cfg.defrost()
            if "vit" in cfg.MODEL.BACKBONE.TYPE and "BBOX_SHAPE" not in cfg.MODEL:
                if cfg.MODEL.IMAGE_SIZE != 256:
                    raise ValueError("官方ViT要求IMAGE_SIZE=256")
                cfg.MODEL.BBOX_SHAPE = [192, 256]
            cfg.freeze()
            report["source_audit"] = {key: value for key, value in audit.items() if "sha256" in key}
            return config, original, cfg

        config, original, cfg = phase("import_and_config", load)
        import numpy as np

        def prepare():
            from benchmark_crop_memory import _digest_arrays

            from ego_pipeline.backends.common import iter_video_frames, rectified_frame

            request = json.loads(Path(args.request).read_text())
            if "feed_mode" in request:
                raise ValueError("拒绝请求覆盖供料配置")
            times = np.asarray(request["timestamps_s"], dtype=np.float64)
            with np.load(args.hands, allow_pickle=False) as prior:
                if not np.array_equal(prior["timestamps_s"], times):
                    raise ValueError("既有检测PTS与原请求不符")
                boxes = prior["extra/box_xyxy"].copy()
            if boxes.shape != (len(times), 2, 4):
                raise ValueError("检测框必须为N×2×4")
            available = np.flatnonzero(np.isfinite(boxes).all(axis=(1, 2)))
            if len(available) < args.frames:
                raise ValueError("没有足够双手已检出的原帧")
            selected = available[np.linspace(0, len(available) - 1, args.frames, dtype=int)]
            start = int(request.get("frame_start", 0))
            cases, used_times = [], []
            for index, image in iter_video_frames(request, selected=set((selected + start).tolist()),
                                                 decoder_threads=int(config.get("decoder_threads", 0))):
                if time.time() >= args.deadline_epoch:
                    raise TimeoutError("子进程准备到时")
                image = rectified_frame(image, request["calibration"]["camera"])
                cases.append((image, boxes[index - start].copy(), np.asarray([0, 1])))
                used_times.append(times[index - start])
                if sum(sum(a.nbytes for a in case) for case in cases) * 2 > 256 << 20:
                    raise ValueError("原帧及快照超过256MiB")
            if len(cases) != args.frames:
                raise ValueError("选中帧未全部解码")
            report["input_digest"] = _digest_arrays([np.asarray(used_times)] + [a for case in cases for a in case])
            return cases, [tuple(a.copy() for a in case) for case in cases]

        cases, snapshots = phase("decode_and_prepare", prepare)

        def crop():
            from concurrent.futures import ThreadPoolExecutor

            work = []
            for image, boxes, sides in cases:
                dataset = original(cfg, image, boxes, sides, rescale_factor=float(config.get("rescale_factor", 2.0)), fp16=False)
                work.extend((dataset, index) for index in range(len(dataset)))
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(dataset.__getitem__, index) for dataset, index in work]
                return [future.result(timeout=max(.001, args.deadline_epoch - time.time())) for future in futures]

        items = phase("official_crop4", crop)
        report["frames"], report["crop_items"] = len(cases), len(items)
        report["input_unchanged"] = all(np.array_equal(a, b) for case, old in zip(cases, snapshots) for a, b in zip(case, old))
        if not report["input_unchanged"]:
            raise ValueError("官方裁切修改了原图/检测框")
        phase("write_outputs", lambda: save_items(items, output))
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="incomplete" if isinstance(exc, TimeoutError) else "failed",
                      error_type=type(exc).__name__, error=str(exc))
    finally:
        report.update(wall_seconds=time.monotonic() - started, rusage=usage_delta(initial_usage, usage()),
                      memory_after=memory_evidence(), final_usage=usage())
        write_json(output / "state.json", report)
    return 0 if report["status"] == "complete" else 2


def run(args):
    if sys.platform != "linux" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("仅Linux的显式CPU隔离入口，禁止可见GPU")
    if type(args.frames) is not int or not 1 <= args.frames <= 8 or not 0 < args.budget_seconds <= 120:
        raise ValueError("最多8帧、CPU总预算最多120秒")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started, epoch = time.monotonic(), time.time()
    deadline, cleanup_reserve = started + args.budget_seconds, 4
    report = {"status": "running", "gpu_model_calls": 0, "result_cache_hits": 0, "trials": [],
              "trial_modes": list(MODES), "budget_seconds": args.budget_seconds,
              "started_at": epoch, "scope": "CPU_official_crop_only", "arrays_equal": False,
              "global_thp_modified": False, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "kernel_reference": "https://docs.kernel.org/admin-guide/mm/transhuge.html"}
    process, owner = None, None
    try:
        for number, mode in enumerate(MODES):
            remaining = deadline - time.monotonic() - cleanup_reserve
            if remaining <= 0:
                raise TimeoutError("CPU总预算不足以再启动分支")
            child_output = output / f"trial-{number}-{mode}"
            argv = [sys.executable, str(Path(__file__).resolve()), "--child", "--mode", mode,
                    "--config", str(Path(args.config).resolve()), "--request", str(Path(args.request).resolve()),
                    "--hands", str(Path(args.hands).resolve()), "--output", str(child_output),
                    "--frames", str(args.frames), "--deadline-epoch", str(epoch + args.budget_seconds - cleanup_reserve)]
            launched = time.monotonic()
            with (output / f"trial-{number}.log").open("w") as log:
                process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                owner = process_identity(process.pid)
                row = {"number": number, "mode": mode, "owner": owner, "status": "running"}
                report["trials"].append(row)
                write_json(output / "comparison.json", report)
                try:
                    returncode = process.wait(timeout=remaining)
                except subprocess.TimeoutExpired as exc:
                    row.update(status="incomplete", cleanup_confirmed=stop_owned(process, owner),
                               process_wall_seconds=time.monotonic() - launched)
                    raise TimeoutError("THP分支到共同硬截止，停止后续ABBA") from exc
            row.update(process_wall_seconds=time.monotonic() - launched, returncode=returncode,
                       cleanup_confirmed=process.poll() is not None)
            child = json.loads((child_output / "state.json").read_text())
            row.update(child)
            if returncode or child["status"] != "complete":
                raise RuntimeError("子进程失败，停止后续分支")
            row["startup_and_unclassified_seconds"] = row["process_wall_seconds"] - sum(
                phase["wall_seconds"] for phase in child["phases"].values())
            if number:
                first = report["trials"][0]
                if first["input_digest"] != child["input_digest"] or first["source_audit"] != child["source_audit"]:
                    raise ValueError("输入或官方源码变化，不能比较THP")
                compare_saved(output / "trial-0-baseline", child_output)
            row["arrays_equal_to_first"] = True
            write_json(output / "comparison.json", report)
        old = statistics.median(r["phases"]["official_crop4"]["wall_seconds"] for r in report["trials"] if r["mode"] == "baseline")
        new = statistics.median(r["phases"]["official_crop4"]["wall_seconds"] for r in report["trials"] if r["mode"] == "candidate")
        report.update(status="complete", arrays_equal=True, baseline_crop_median_seconds=old,
                      candidate_crop_median_seconds=new, crop_speedup=old / new)
    except BaseException as exc:
        report.update(status="incomplete" if isinstance(exc, TimeoutError) else "failed",
                      error_type=type(exc).__name__, error=str(exc))
    finally:
        report["owned_process_stopped"] = process is None or stop_owned(process, owner)
        report["wall_seconds"] = time.monotonic() - started
        report["hard_deadline_met"] = report["wall_seconds"] <= args.budget_seconds
        if not report["owned_process_stopped"] or not report["hard_deadline_met"]:
            report["status"] = "incomplete"
        write_json(output / "comparison.json", report)
        lines = ["# THP单进程CPU裁切对照", "", f"状态：{report['status']}；完整ABBA数组一致：{report['arrays_equal']}。",
                 f"总耗时：{report['wall_seconds']:.3f}秒；共同硬截止满足：{report['hard_deadline_met']}。",
                 "只对candidate自有新子进程prctl禁用THP，未修改全局配置；模型/GPU调用为0。", "",
                 "|分支|完整子进程秒|导入配置秒|解码准备秒|裁切秒|裁切user秒|裁切system秒|裁切minor/major缺页|",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in report["trials"]:
            phases = row.get("phases", {})
            crop = phases.get("official_crop4", {})
            lines.append(f"|{row['number']} {row['mode']}|{row.get('process_wall_seconds')}|"
                         f"{phases.get('import_and_config', {}).get('wall_seconds')}|"
                         f"{phases.get('decode_and_prepare', {}).get('wall_seconds')}|{crop.get('wall_seconds')}|"
                         f"{crop.get('user_seconds')}|{crop.get('system_seconds')}|{crop.get('minor_faults')}/{crop.get('major_faults')}|")
        lines += ["", f"裁切中位倍率：{report.get('crop_speedup')}；自有子进程退出：{report['owned_process_stopped']}。",
                  "未清系统页缓存；四分支新进程启动和准备成本单列。不把局部CPU结果当GPU收益、完整吞吐或THP根因证明。",
                  "未修改CPU亲和或NUMA策略；现有亲和逐分支记录。",
                  "[Linux内核THP说明](https://docs.kernel.org/admin-guide/mm/transhuge.html)：prctl只改变调用进程并由fork/exec继承。"]
        (output / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "request", "hands", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--budget-seconds", type=float, default=120)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("baseline", "candidate"), help=argparse.SUPPRESS)
    parser.add_argument("--deadline-epoch", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        raise SystemExit(child_run(args))
    result = run(args)
    print(json.dumps({k: result.get(k) for k in ("status", "wall_seconds", "crop_speedup", "arrays_equal")}, ensure_ascii=False))
    raise SystemExit(0 if result["status"] == "complete" else 2)


if __name__ == "__main__":
    main()
