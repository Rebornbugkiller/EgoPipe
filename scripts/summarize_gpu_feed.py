#!/usr/bin/env python3
"""30分钟GPU快验聚合报告：时间加权采样、跳关、零缓存与有效产出分开。"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

PHASES = ("preload", "micro", "single", "dual", "cleanup")
METRICS = ("model_load_seconds", "load_wall_s", "decode_work_s", "decode_wait_s", "crop_work_sum_s",
           "crop_wait_wall_s", "h2d_enqueue_s", "h2d_cuda_ms", "model_cuda_ms", "detection_wall_s",
           "reconstruction_wall_s", "geometry_wall_s", "write_wall_s", "gpu_queue_wait_s",
           "gpu_execution_lock_wait_s")


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def json_lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        yield value
                except ValueError:
                    continue


def gpu_time_weighted(rows, start, end, *, expected_interval_s=1.0, max_hold_s=2.0, gpu_count=8):
    """左侧样本保持最多2秒；更长缺样保留unknown，不把高利用率延长到缺口末尾。"""
    if not finite(start) or not finite(end) or end <= start:
        raise ValueError("采样共同时间窗口必须有效")
    ordered = sorted((row for row in rows if finite(row.get("timestamp"))), key=lambda row: row["timestamp"])
    unique = {row["timestamp"]: row for row in ordered}
    ordered = list(unique.values())
    duration = end-start
    times = [row["timestamp"] for row in ordered if start <= row["timestamp"] <= end]
    boundaries = [start, *times, end]
    max_gap = max((b-a for a,b in zip(boundaries,boundaries[1:])), default=duration)
    cards = {index: {"covered_seconds":0.0,"utilization_percent_seconds":0.0,
                     "peak_memory_mib":None,"samples":0} for index in range(gpu_count)}
    missing_rows = 0
    for number,row in enumerate(ordered):
        timestamp = row["timestamp"]
        next_time = ordered[number+1]["timestamp"] if number+1<len(ordered) else end
        left, right = max(start,timestamp), min(end,next_time,timestamp+max_hold_s)
        if right <= left:
            continue
        found = set()
        for sample in row.get("gpus", []):
            index, value, memory = sample.get("index"), sample.get("utilization_percent"), sample.get("memory_used_mib")
            if not finite(index) or int(index)!=index or int(index) not in cards or not finite(value) or not 0<=value<=100:
                continue
            index=int(index)
            if index in found:
                continue
            found.add(index)
            card=cards[index]
            card["covered_seconds"] += right-left
            card["utilization_percent_seconds"] += value*(right-left)
            card["samples"] += 1
            if finite(memory):
                card["peak_memory_mib"] = max(memory,card["peak_memory_mib"] or 0)
        missing_rows += len(found)<gpu_count
    for card in cards.values():
        covered=card["covered_seconds"]
        card["time_weighted_utilization_percent"] = card["utilization_percent_seconds"]/covered if covered else None
        card["coverage_fraction"] = covered/duration
        card["unknown_seconds"] = max(0,duration-covered)
    geometry=[card for index,card in cards.items() if index < gpu_count-1]
    geometry_covered=sum(card["covered_seconds"] for card in geometry)
    geometry_capacity=duration*len(geometry)
    geometry_util=sum(card["utilization_percent_seconds"] for card in geometry)/geometry_covered if geometry_covered else None
    geometry_coverage=geometry_covered/geometry_capacity if geometry_capacity else 0
    expected=math.ceil(duration/expected_interval_s)
    return {"window_seconds":duration,
            "geometry_time_weighted_utilization_percent":geometry_util,
            "geometry_coverage_fraction":geometry_coverage,
            "geometry_whole_window_70_percent_target":(geometry_util>=70 if geometry_util is not None and geometry_coverage>=.95 else None),"samples":len(times),"expected_samples":expected,
            "missing_sample_fraction":max(0,1-len(times)/expected),"max_sampling_gap_seconds":max_gap,
            "partial_or_invalid_rows":missing_rows,"gpus":cards,
            "sampling_method":"left sample held for at most 2 seconds; longer gaps remain unknown"}


def task_metrics(output):
    counts=defaultdict(Counter)
    times=defaultdict(lambda:defaultdict(list))
    loads=defaultdict(int)
    feed_cumulative=defaultdict(dict)
    seen=set()
    for path in sorted((Path(output)/"tasks").glob("*/*/attempts/*/state.json")):
        value=json.loads(path.read_text())
        identity=(value.get("task_key"),value.get("attempt_id"))
        if identity in seen:
            continue
        seen.add(identity)
        stage=value.get("task",{}).get("stage","unknown")
        counts[stage][value.get("status","unknown")] += 1
        metrics=value.get("metrics",{})
        for key in METRICS:
            if finite(metrics.get(key)):
                times[stage][key].append(metrics[key])
        # 各请求model_loads可能重叠。按服务生命周期model_loads_total最大值去重。
        service=metrics.get("service_id")
        if service and finite(metrics.get("model_loads_total")):
            loads[service]=max(loads[service],int(metrics["model_loads_total"]))
        if service:
            for key in ("feed_active_no_ready_s","feed_consumer_call_wall_s","feed_peak_queue_bytes"):
                if finite(metrics.get(key)):
                    feed_cumulative[service][key]=max(feed_cumulative[service].get(key,0),metrics[key])
    return {"attempt_counts":{k:dict(v) for k,v in counts.items()},
            "worker_metric_sums":{stage:{key:{"samples":len(v),"sum":sum(v)} for key,v in fields.items()}
                                   for stage,fields in times.items()},
            "model_loads_observed_in_tasks":sum(loads.values()),"service_count_observed_in_tasks":len(loads),
            "feed_runtime_cumulative":{key:sum(item.get(key,0) for item in feed_cumulative.values())
                                       for key in ("feed_active_no_ready_s","feed_consumer_call_wall_s")},
            "feed_no_data_under_ten_percent_verified":None,
            "note":"并行时间与CPU工作量不能相加成墙钟；预加载后未接任务的服务不在task加载计数内。"}


def executor_metrics(paths):
    waits=defaultdict(list)
    counts=Counter()
    seen=set()
    for path in paths:
        for row in json_lines(path):
            identity=(str(path),row.get("time"),row.get("event"),row.get("task_key"))
            if identity in seen:
                continue
            seen.add(identity)
            counts[row.get("event","unknown")]+=1
            if row.get("event")=="submitted" and finite(row.get("scheduler_wait_s")):
                waits[row.get("stage","unknown")].append(row["scheduler_wait_s"])
    return {"events":dict(counts),"queue_wait_seconds":{
        stage:{"count":len(values),"mean":sum(values)/len(values),"maximum":max(values)}
        for stage,values in waits.items()}}


def active_geometry(rows, events, start, end, gpu_count=8):
    """按每卡已接几何任务的区间加权；保留数据准备时间，不挑高利用率时刻。"""
    # json_lines 等输入可能是一次性生成器；每个 GPU/区间都要读取同一份完整采样。
    rows = list(rows)
    intervals = defaultdict(list)
    pending = set()
    for event in events:
        if not str(event.get("slot", "")).startswith("geometry-"):
            continue
        key = event.get("task_key")
        if event.get("event") == "submitted":
            pending.add(key)
        if event.get("event") != "completed":
            continue
        execution = event.get("execution") or {}
        left, right = execution.get("worker_started_at"), execution.get("worker_finished_at")
        ids = execution.get("gpu_ids", [])
        if finite(left) and finite(right) and right > left and len(ids) == 1 and str(ids[0]).isdigit():
            index = int(ids[0])
            if 0 <= index < gpu_count - 1:
                intervals[index].append((max(start, left), min(end, right)))
                pending.discard(key)
    weighted, covered, active = 0., 0., 0.
    for index, values in intervals.items():
        merged = []
        for left, right in sorted(values):
            if right <= left:
                continue
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
            else:
                merged.append((left, right))
        for left, right in merged:
            card = gpu_time_weighted(rows, left, right, gpu_count=gpu_count)["gpus"][index]
            weighted += card["utilization_percent_seconds"]
            covered += card["covered_seconds"]
            active += right - left
    average = weighted / covered if covered else None
    coverage = covered / active if active else 0.
    return {"time_weighted_utilization_percent": average, "active_card_seconds": active,
            "coverage_fraction": coverage, "unaccounted_geometry_tasks": len(pending),
            "seventy_percent_verified": average >= 70 if average is not None and coverage >= .95 and not pending else None,
            "scope": "每卡从几何worker接到任务到完成，含CPU准备等待；尚未调度和收尾空闲另保留于全窗"}


def summarize(root, *, gpu_count=8):
    root=Path(root)
    state=json.loads((root/"state.json").read_text())
    rows={row["name"]:row for row in state.get("phases",[])}
    report={"suite_id":state.get("suite_id"),"status":state.get("status"),
            "wall_seconds":state.get("wall_seconds"),"hard_deadline_met":state.get("hard_deadline_met"),
            "automatic_retry":False,"phases":{},"capacity_extrapolation":None,
            "note":"快验用于供料与扩展验证，不给100小时外推；缺样不补成空闲或满载。"}
    for phase in PHASES:
        row=rows.get(phase)
        if row is None:
            report["phases"][phase]={"status":"not-run"}
            continue
        value={"status":row.get("status"),"wall_seconds":row.get("wall_seconds"),
               "error_type":row.get("error_type"),"node_results":{},"telemetry":{}}
        for node,response in row.get("responses",{}).items():
            metrics=response.get("metrics",{})
            safe={key:metrics.get(key) for key in ("complete_video_seconds","wall_seconds","result_cache_hits",
                "cached_tasks","claimed_sessions","failed","incomplete","model_ready","arrays_equal","median_seconds")
                if key in metrics}
            safe["complete_sessions"]=len(metrics.get("successful_session_ids",[]))
            safe["gates"]=response.get("gates",{})
            value["node_results"][node]=safe
        if phase in {"preload", "micro", "single","dual", "cleanup"} and finite(row.get("finished_at")):
            for path in sorted((root/phase).glob("resources-*.jsonl")):
                value["telemetry"][path.stem.removeprefix("resources-")]=gpu_time_weighted(
                    json_lines(path),row["started_at"],row["finished_at"],gpu_count=gpu_count)
            payload_file=root/phase/"phase-payload.json"
            payload=json.loads(payload_file.read_text()) if payload_file.is_file() else {}
            output=Path(payload.get("output_root",root/phase/"output"))
            if output.is_dir():
                value["tasks"]=task_metrics(output)
                value["executor"]=executor_metrics(output.glob("runtime/**/executor-events*.jsonl"))
                for node in row.get("execution_nodes", list(value["node_results"])):
                    resources = root/phase/f"resources-{node}.jsonl"
                    events = output/"runtime"/node/"executor-events.jsonl"
                    if resources.is_file() and events.is_file():
                        value.setdefault("geometry_active", {})[node] = active_geometry(
                            list(json_lines(resources)), list(json_lines(events)), row["started_at"], row["finished_at"], gpu_count)
            execution_nodes = row.get("execution_nodes", list(value["node_results"]))
            value["execution_nodes"] = execution_nodes
            cards=[card for node, telemetry in value["telemetry"].items() if node in execution_nodes
                   for index,card in telemetry["gpus"].items() if index<gpu_count-1]
            covered=sum(card["covered_seconds"] for card in cards)
            duration=row["finished_at"]-row["started_at"]
            coverage=covered/(duration*len(cards)) if cards and duration>0 else 0
            average=sum(card["utilization_percent_seconds"] for card in cards)/covered if covered else None
            value["geometry_whole_window_utilization_percent"]=average
            value["geometry_sampling_coverage_fraction"]=coverage
            value["geometry_active_window_target_verified"]=None
            value["gpu_supply_goal_note"]="全共同窗口包含启动/尾部；持续有任务区间与缺数据<10%需独立就绪队列证据，未用全窗均值替代。"
            seconds=sum(item.get("complete_video_seconds",0) for item in value["node_results"].values())
            value["complete_video_seconds"]=seconds
            wall=value.get("wall_seconds")
            value["complete_video_seconds_per_wall_second"] = seconds/wall if finite(wall) and wall>0 else None
        if row.get("gate",{}).get("speedup") is not None:
            value["speedup"]=row["gate"]["speedup"]
        report["phases"][phase]=value
    return report


def markdown(report):
    lines=["# GPU持续供料与多机快验报告","",f"状态：{report['status']}；总墙钟：{report.get('wall_seconds')} 秒；"
           f"总截止核验：{report.get('hard_deadline_met')}。", "",report["note"],"",
           "|阶段|结果|墙钟秒|完整视频秒|","|---|---|---:|---:|"]
    for name,phase in report["phases"].items():
        lines.append(f"|{name}|{phase['status']}|{phase.get('wall_seconds','—')}|{phase.get('complete_video_seconds','—')}|")
    for name,phase in report["phases"].items():
        if phase.get("speedup") is not None:
            lines.extend(["",f"双机同成功集合扩展倍率：{phase['speedup']:.3f} 倍。"])
        for node,telemetry in phase.get("telemetry",{}).items():
            lines.extend(["",f"## {name} / {node}","",
                f"缺样比例 {telemetry['missing_sample_fraction']:.2%}；最大采样间隔 {telemetry['max_sampling_gap_seconds']:.3f} 秒。",
                "","|GPU|时间加权利用率|有效采样覆盖|峰值显存MiB|","|---:|---:|---:|---:|"])
            for index,card in telemetry["gpus"].items():
                util=card["time_weighted_utilization_percent"]
                lines.append(f"|{index}|{util:.2f}%|{card['coverage_fraction']:.2%}|{card['peak_memory_mib']}|"
                             if util is not None else f"|{index}|未知|0%|未知|")
    lines.extend(["","采样低于100%覆盖的区间保留未知。成功窗口、未完整导出的几何工作不计完整产出。",
                  "模型加载按服务累计计数去重；CPU准备和GPU调用计时可能重叠，不能直接相加。",
                  "几何卡持续有活时的70%目标及缺数据低于10%未由全窗均值替代；缺少就绪队列区间证据时保留未验证。",""])
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--gpu-count",type=int,default=8)
    args=parser.parse_args()
    report=summarize(args.suite_root,gpu_count=args.gpu_count)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"aggregate.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    (args.output/"SUMMARY.md").write_text(markdown(report),encoding="utf-8")
    print(json.dumps({"status":report["status"],"phase_status":{k:v["status"] for k,v in report["phases"].items()}}))


if __name__=="__main__":
    main()
