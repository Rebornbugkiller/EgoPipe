"""对已发生截断的 caption 窗口做独立预算对照，不重跑或计入几何吞吐。"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from ego_pipeline.config import load_config, source_version
from ego_pipeline.contracts import Task
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.store import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-output", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    config = load_config(args.config)
    selected = {}
    for path in (Path(args.baseline_output) / "tasks").glob("*/*/attempts/*/state.json"):
        row = json.loads(path.read_text())
        if (row.get("status") == "failed" and row.get("task", {}).get("stage") == "caption"
                and "未完整结束：length" in row.get("error", "")):
            selected[row["task_key"]] = row
    if not selected:
        raise ValueError("没有可供对照的截断窗口")
    started = time.time()

    def run(item):
        original_key, record = item
        original = Task.from_dict(record["task"])
        task = replace(original, config={**original.config, "max_tokens": args.max_tokens},
                       code_version=source_version())
        runner = OperatorRunner(str(root / "output"), config)
        try:
            result = runner.run(task.to_dict())
            row = {"original_task_key": original_key, "task_key": task.key,
                   "status": result["status"], "elapsed_s": result.get("elapsed_s"),
                   "cached": result.get("cached"), "error": result.get("error")}
            if result["status"] == "succeeded":
                data = json.loads(Path(result["artifacts"]["captions"]["path"]).read_text())
                row.update(segment_count=len(data["segments"]), review_performed=data["review"]["performed"])
            return row
        finally:
            runner.close()

    with ThreadPoolExecutor(max_workers=min(3, len(selected))) as pool:
        rows = list(pool.map(run, sorted(selected.items())))
    report = {"kind": "caption_truncation_selected_failure_recovery", "started_at": started,
              "finished_at": time.time(), "wall_seconds": time.time() - started,
              "baseline_max_tokens": 2048, "candidate_max_tokens": args.max_tokens,
              "source_version": source_version(), "selected_windows": len(rows),
              "succeeded": sum(row["status"] == "succeeded" for row in rows), "results": rows,
              "note": "只选此前被截断的窗口，不能代表总体成功率，也不计完整视频新增吞吐；提高生成上限单列成本。"}
    write_json(root / "comparison.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
