"""把实际作业成本和理论算力预算分开，禁止用缓存/合成结果推算生产吞吐。"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .store import TaskStore, write_json


def capacity_budget(
    gpu_count: int = 16, target_video_hours: float = 10000, days: float = 30, reserve_fraction: float = 0.2
) -> dict[str, float]:
    if gpu_count <= 0 or target_video_hours <= 0 or days <= 0 or not 0 <= reserve_fraction < 1:
        raise ValueError("算力预算无效")
    operating_hours = days * 24 * (1 - reserve_fraction)
    available = gpu_count * operating_hours
    return {
        "gross_gpu_hours": gpu_count * days * 24,
        "usable_gpu_hours": available,
        "max_gpu_hours_per_video_hour": available / target_video_hours,
        "required_operating_video_hours_per_hour": target_video_hours / operating_hours,
        "required_calendar_video_hours_per_hour": target_video_hours / (days * 24),
        "frames_at_30fps": target_video_hours * 3600 * 30,
    }


def build_report(root: str | Path) -> dict[str, Any]:
    root = Path(root).resolve()
    run = json.loads((root / "latest-run.json").read_text())
    stages: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in TaskStore(root).records():
        if record.get("started_at", 0) >= run["started_at"]:
            stages[record["task"]["stage"]].append(record)
    costs = {}
    for stage, records in stages.items():
        durations = [r["elapsed_s"] for r in records if "elapsed_s" in r]
        costs[stage] = {
            "attempts": len(records),
            "succeeded": sum(r["status"] == "succeeded" for r in records),
            "failed": sum(r["status"] == "failed" for r in records),
            "running_or_interrupted": sum(r["status"] == "running" for r in records),
            "worker_hours": sum(durations) / 3600,
            "reserved_gpu_hours": sum(
                r.get("elapsed_s", 0) * r["task"]["resources"]["gpus"] / 3600 for r in records
            ),
            "p50_seconds": float(np.percentile(durations, 50)) if durations else None,
            "p95_seconds": float(np.percentile(durations, 95)) if durations else None,
        }
    completed = [r for r in run["sessions"].values() if r["status"] == "succeeded"]
    reasons = []
    if not completed:
        reasons.append("没有完成的视频")
    if any(r.get("synthetic") for r in completed):
        reasons.append("包含合成数据")
    if any(s.get("backend") == "imported" for s in run["config"]["stages"].values()):
        reasons.append("使用了导入预测，未包含完整模型计算成本")
    if run["cached_tasks"]:
        reasons.append("本次复用了缓存，不能代表完整重算成本")
    if run["failed"]:
        reasons.append("存在失败会话，需处理后重新基准测试")
    if run["config"]["executor"] != "ray":
        reasons.append("本次为本地执行，不能作为两机 Ray 集群吞吐")
    if run.get("failed_sources"):
        reasons.append("存在源视频准备失败")
    if run.get("termination_reason", "completed") != "completed":
        reasons.append("本轮提前结束，仍有未完成或未启动工作")
    wall_hours = (run["total_wall_s"] / 3600 if run.get("scheduler") == "long_video"
                  else run.get("wall_hours", 0))
    if wall_hours <= 0:
        reasons.append("没有有效运行时长")
    video_hours = sum(r.get("video_hours", 0) for r in completed)
    minimum_hours = run["config"].get("forecast_min_video_hours", 100)
    if video_hours < minimum_hours:
        reasons.append(f"有效样本不足 {minimum_hours:g} 视频小时，只作短片联调记录")
    external_gpus = run["config"].get("external_gpu_count", 0)
    if run["config"]["stages"]["caption"].get("backend") == "vllm" and external_gpus < 1:
        reasons.append("未声明外部 vLLM 服务实际占用的 GPU 数")
    throughput = video_hours / wall_hours if not reasons and video_hours else None
    budget = run["config"]["budget"]
    days = (
        (budget["target_video_hours"] / throughput / 24 / (1 - budget["reserve_fraction"]))
        if throughput
        else None
    )
    grades: dict[str, int] = defaultdict(int)
    quality = []
    for result in completed:
        data = json.loads(Path(result["artifacts"]["quality"]["path"]).read_text())
        grades[data["scale_grade"]] += 1
        quality.append({"session_id": result["task"]["session_id"], **data})
    return {
        "run_id": run["run_id"],
        "succeeded": run["succeeded"],
        "failed": run["failed"],
        "completed_video_hours": video_hours,
        "wall_hours": wall_hours,
        "cached_tasks": run["cached_tasks"],
        "capacity_budget": capacity_budget(**budget),
        "stages": costs,
        "external_service_reserved_gpu_hours": wall_hours * external_gpus,
        "total_reserved_gpu_hours": sum(stage["reserved_gpu_hours"] for stage in costs.values())
        + wall_hours * external_gpus,
        "scale_grade_session_counts": dict(grades),
        "quality": quality,
        **({"source_status_counts": run["source_status_counts"],
            "first_clip_latency_s": run["first_clip_latency_s"],
            "tail_after_last_admission_s": run.get("tail_after_last_admission_s"),
            "source_preparation": run.get("source_preparation", []),
            "observed_video_hours_per_wall_hour": run["observed_video_hours_per_wall_hour"],
            "contains_cached_work": run["contains_cached_work"],
            "excluded_video_hours": run["excluded_video_hours"]} if run.get("scheduler") == "long_video" else {}),
        "production_forecast": {
            "eligible": not reasons,
            "ineligible_reasons": reasons,
            "video_hours_per_wall_hour": throughput,
            "projected_days_including_reserve": days,
            "meets_target": days <= budget["days"] if days else None,
            "note": "按本次实际部署整体吞吐外推，不保证模型精度。external_gpu_count 按整次运行时长计外部服务保留卡时；服务首次安装、启动及任务外空闲时间需另记。",
        },
    }


def save_report(root: str | Path, output: str | Path) -> tuple[Path, Path]:
    result = build_report(root)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    json_path, markdown_path = output / "report.json", output / "report.md"
    write_json(json_path, result)
    budget, forecast = result["capacity_budget"], result["production_forecast"]
    lines = [
        "# Ego 管线运行报告",
        "",
        f"成功 {result['succeeded']} 条，失败 {result['failed']} 条。",
        f"完成视频 {result['completed_video_hours']:.4f} 小时；运行 {result['wall_hours']:.4f} 小时。",
        f"复用缓存任务：{result['cached_tasks']}。",
        "",
        "## 算力预算",
        "",
        f"每视频小时预算：{budget['max_gpu_hours_per_video_hour']:.4f} GPU 小时。",
        f"正常运行所需吞吐：{budget['required_operating_video_hours_per_hour']:.2f} 视频小时/小时。",
        "",
        "## 实际算子成本",
        "",
        "| 算子 | 尝试 | 失败 | Worker 小时 | GPU 保留卡时 | P95 秒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for stage, data in result["stages"].items():
        p95 = f"{data['p95_seconds']:.3f}" if data["p95_seconds"] is not None else "未知"
        lines.append(
            f"| {stage} | {data['attempts']} | {data['failed']} | {data['worker_hours']:.5f} | {data['reserved_gpu_hours']:.5f} | {p95} |"
        )
    lines.extend(["", "## 月处理能力", ""])
    if forecast["eligible"]:
        lines.extend(
            [
                f"本次吞吐：{forecast['video_hours_per_wall_hour']:.2f} 视频小时/小时。",
                f"含余量的预测处理周期：{forecast['projected_days_including_reserve']:.2f} 天。",
            ]
        )
    else:
        lines.append("本次不生成生产吞吐预测：" + "；".join(forecast["ineligible_reasons"]) + "。")
    lines.extend(
        [
            "",
            forecast["note"],
            "",
            "## 数据分级",
            "",
            "```json",
            json.dumps(result["scale_grade_session_counts"], ensure_ascii=False, indent=2),
            "```",
            "",
            "分级仅说明尺度来源和可融合性，不等于已通过厘米级精度验收。详细逐会话指标见 report.json。",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n")
    return json_path, markdown_path
