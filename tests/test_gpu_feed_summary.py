import importlib.util
import json
from pathlib import Path

import pytest

_spec=importlib.util.spec_from_file_location("gpu_feed_summary",Path(__file__).parents[1]/"scripts/summarize_gpu_feed.py")
mod=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def row(t,u):
    return {"timestamp":t,"gpus":[{"index":0,"utilization_percent":u,"memory_used_mib":20}]}


def test_time_weighted_average_does_not_average_samples():
    value=mod.gpu_time_weighted([row(0,100),row(1,0),row(3,100)],0,4,gpu_count=1)
    assert value["gpus"][0]["time_weighted_utilization_percent"]==50
    assert value["gpus"][0]["covered_seconds"]==4


def test_long_sampling_gap_remains_unknown():
    value=mod.gpu_time_weighted([row(0,100),row(9,0)],0,10,gpu_count=1)
    card=value["gpus"][0]
    assert card["covered_seconds"]==3 and card["unknown_seconds"]==7
    assert card["time_weighted_utilization_percent"]==pytest.approx(200/3)
    assert value["missing_sample_fraction"]==.8
    assert value["max_sampling_gap_seconds"]==9


def test_failed_stage_skips_are_not_success_or_failure(tmp_path):
    (tmp_path/"state.json").write_text(json.dumps({"status":"failed","wall_seconds":10,
        "hard_deadline_met":True,"phases":[{"name":"preload","status":"failed","wall_seconds":9},
        {"name":"cleanup","status":"passed","wall_seconds":1}]}))
    report=mod.summarize(tmp_path)
    assert report["phases"]["micro"]["status"]=="not-run"
    assert report["phases"]["dual"]["status"]=="not-run"
    assert report["capacity_extrapolation"] is None
    assert "not-run" in mod.markdown(report)


def test_bad_utilization_does_not_become_zero():
    value=mod.gpu_time_weighted([row(0,999)],0,1,gpu_count=1)
    assert value["gpus"][0]["time_weighted_utilization_percent"] is None
    assert value["gpus"][0]["unknown_seconds"]==1


def test_active_intervals_merge_concurrent_contexts_and_keep_unfinished_unknown():
    events = [
        {"event": "submitted", "slot": "geometry-0", "task_key": "a"},
        {"event": "submitted", "slot": "geometry-0", "task_key": "b"},
        {"event": "completed", "slot": "geometry-0", "task_key": "a", "execution": {
            "worker_started_at": 1., "worker_finished_at": 3., "gpu_ids": ["0"]}},
        {"event": "completed", "slot": "geometry-0", "task_key": "b", "execution": {
            "worker_started_at": 2., "worker_finished_at": 4., "gpu_ids": ["0"]}},
    ]
    result = mod.active_geometry([row(t, 80) for t in range(6)], events, 0, 6, gpu_count=2)
    assert result["active_card_seconds"] == 3
    assert result["time_weighted_utilization_percent"] == 80
    assert result["seventy_percent_verified"] is True
    events.append({"event": "submitted", "slot": "geometry-1", "task_key": "unfinished"})
    result = mod.active_geometry([row(t, 80) for t in range(6)], events, 0, 6, gpu_count=2)
    assert result["seventy_percent_verified"] is None


@pytest.mark.parametrize("iterator_kind", ["generator", "json_lines"])
def test_active_geometry_list_and_generator_match_for_multiple_gpus_and_intervals(tmp_path, iterator_kind):
    rows = [{"timestamp": t, "gpus": [
        {"index": 0, "utilization_percent": 10 * t, "memory_used_mib": 20},
        {"index": 1, "utilization_percent": 100 - 5 * t, "memory_used_mib": 40},
        {"index": 2, "utilization_percent": 0, "memory_used_mib": 0},
    ]} for t in range(10)]
    events = []
    for key, gpu, start, end in [("a", 0, 1, 2.5), ("b", 0, 2, 3), ("c", 0, 5, 7),
                                  ("d", 1, 2, 4), ("e", 1, 6, 9)]:
        events.extend([
            {"event": "submitted", "slot": f"geometry-{gpu}", "task_key": key},
            {"event": "completed", "slot": f"geometry-{gpu}", "task_key": key, "execution": {
                "worker_started_at": start, "worker_finished_at": end, "gpu_ids": [str(gpu)]}},
        ])
    baseline = mod.active_geometry(rows, events, 0, 10, gpu_count=3)
    if iterator_kind == "json_lines":
        source = tmp_path / "resources.jsonl"
        source.write_text("\n".join(json.dumps(item) for item in rows) + "\n")
        iterator = mod.json_lines(source)
    else:
        iterator = (item for item in rows)
    actual = mod.active_geometry(iterator, events, 0, 10, gpu_count=3)
    assert actual == baseline
    assert actual["active_card_seconds"] == 9
    assert actual["coverage_fraction"] == 1
    assert actual["time_weighted_utilization_percent"] == pytest.approx(510 / 9)
    assert actual["unaccounted_geometry_tasks"] == 0
    assert list(iterator) == []
