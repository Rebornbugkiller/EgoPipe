import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ego_pipeline.config import load_config

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import benchmark_long_video as mod  # noqa: E402


def fixture(tmp_path):
    base = tmp_path / "base.json"
    cfg = load_config()
    cfg["scheduler"] = "streaming"
    base.write_text(json.dumps(cfg))
    manifest = tmp_path / "source.jsonl"
    (tmp_path / "source.mp4").write_bytes(b"fixture video; no decoding required")
    manifest.write_text(json.dumps({"session_id": "source", "video_path": "source.mp4"}) + "\n")
    candidate = tmp_path / "candidate.json"
    cfg["index_decoder_threads"] = 4
    candidate.write_text(json.dumps(cfg))
    return base, manifest, tmp_path / "experiment", candidate


def read(path):
    return json.loads(path.read_text())


def write_state(root, recipe, **updates):
    state = {"started_at": 100, "finished_at": 120, "returncode": 0,
             "owned_processes_stopped": True, **updates}
    mod._write(root / "runs" / recipe / "supervisor" / "state.json", state)


def test_prepare_only_writes_independent_recipes_and_dry_run_is_read_only(tmp_path, monkeypatch):
    base, manifest, root, candidate = fixture(tmp_path)
    before = base.read_bytes(), candidate.read_bytes(), manifest.read_bytes()
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("prepare must not launch"))
    plan = mod.prepare(base, manifest, root, candidate=candidate, dry_run=True)
    assert not root.exists()
    assert plan["gpu_calls"] == 0
    assert sum(plan["stage_budget_s"].values()) == 4 * 60 * 60
    plan = mod.prepare(base, manifest, root, candidate=candidate)
    assert before == (base.read_bytes(), candidate.read_bytes(), manifest.read_bytes())
    assert read(root / "budget.json")["started_at"] is None
    assert json.loads((root / "manifest.jsonl").read_text())["video_path"] == str(tmp_path / "source.mp4")
    for length in (60, 120, 300):
        cfg = load_config(root / "runs" / f"segment_{length}" / "pipeline-config.json")
        assert cfg["long_video"]["target_s"] == length
        assert cfg["long_video"]["max_s"] == 300
        assert cfg["long_video"]["hand_chunk_s"] == 15
    assert load_config(root / "runs/baseline/pipeline-config.json")["long_video"]["enabled"] is False
    ids = {plan["recipes"][name]["partition_id"] for name in mod.ABBA}
    assert len(ids) == 1
    assert plan["recipes"]["segment_60"]["partition_id"] not in ids
    assert plan["recipes"]["abba_A1"]["max_run_s"] == 900
    assert all(not (Path(row["run_root"]) / "output").exists() for row in plan["recipes"].values())
    with pytest.raises(FileExistsError):
        mod.prepare(base, manifest, root)


def test_busy_node_does_not_start_budget_or_launch_anything(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    mod.prepare(base, manifest, root)

    def busy():
        raise RuntimeError("busy")

    with pytest.raises(RuntimeError, match="busy"):
        mod.reserve(root, "baseline", clock=lambda: 100, idle_check=busy)
    assert read(root / "budget.json")["started_at"] is None
    assert read(root / "budget.json")["attempts"] == []


def test_budget_persists_failures_and_absolute_deadline_cannot_reset(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    mod.prepare(base, manifest, root)
    first = mod.reserve(root, "baseline", clock=lambda: 100, idle_check=lambda: None)
    assert first["absolute_suite_deadline"] == 14500
    assert first["deadline"] == 1900
    with pytest.raises(RuntimeError, match="未收口"):
        mod.reserve(root, "segment_60", clock=lambda: 120, idle_check=lambda: None)
    failed = mod.record(root, "baseline", clock=lambda: 130, startup_error="startup failed")
    assert failed["elapsed_s"] == 30 and failed["status"] == "failed"
    second = mod.reserve(root, "segment_60", clock=lambda: 200, idle_check=lambda: None)
    assert second["absolute_suite_deadline"] == 14500
    assert second["deadline"] == 1000
    mod.record(root, "segment_60", clock=lambda: 300, startup_error="failed")
    with pytest.raises(ValueError, match="已经执行"):
        mod.reserve(root, "baseline", clock=lambda: 400, idle_check=lambda: None)
    with pytest.raises(RuntimeError, match="预算"):
        mod.reserve(root, "segment_120", clock=lambda: 14500, idle_check=lambda: None)
    assert read(root / "budget.json")["started_at"] == 100


def test_abba_order_frozen_files_and_cleanup_are_enforced(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    mod.prepare(base, manifest, root)
    with pytest.raises(ValueError, match="顺序"):
        mod.reserve(root, "abba_B1", idle_check=lambda: None)
    mod.reserve(root, "abba_A1", clock=lambda: 100, idle_check=lambda: None)
    write_state(root, "abba_A1", owned_processes_stopped=False)
    with pytest.raises(RuntimeError, match="未确认退出"):
        mod.record(root, "abba_A1", clock=lambda: 150)
    assert read(root / "budget.json")["active"] == "abba_A1"
    write_state(root, "abba_A1")
    assert mod.record(root, "abba_A1", clock=lambda: 160)["elapsed_s"] == 60
    (root / "manifest.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="冻结"):
        mod.reserve(root, "abba_B1", idle_check=lambda: None)


def test_explicit_run_reuses_bounded_supervisor_and_charges_wait_and_startup(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    mod.prepare(base, manifest, root)
    now = [100.0]
    checks = []
    mod.reserve(root, "baseline", clock=lambda: now[0], idle_check=lambda: checks.append(1))
    now[0] = 110.0

    def supervise(args):
        assert args.seconds == 1760
        assert args.cpu_budget == 64
        assert args.cpu_placement == "balanced-numa"
        assert args.disable_thp is True
        assert args.drain_seconds == 60
        assert args.run_root == str(root / "runs/baseline/supervisor")
        now[0] = 140
        write_state(root, "baseline", started_at=110, finished_at=140)
        return 0

    assert mod.run(root, "baseline", clock=lambda: now[0], idle_check=lambda: checks.append(1),
                   supervisor=supervise) == 0
    attempt = read(root / "budget.json")["attempts"][0]
    assert attempt["elapsed_s"] == 40
    assert attempt["status"] == "completed"
    assert len(checks) == 2


def test_explicit_run_rechecks_busy_and_records_failed_start(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    mod.prepare(base, manifest, root)
    mod.reserve(root, "baseline", clock=lambda: 100, idle_check=lambda: None)

    def busy():
        raise RuntimeError("now busy")

    with pytest.raises(RuntimeError, match="now busy"):
        mod.run(root, "baseline", clock=lambda: 150, idle_check=busy,
                supervisor=lambda args: pytest.fail("must not launch"))
    attempt = read(root / "budget.json")["attempts"][0]
    assert attempt["status"] == "failed" and attempt["elapsed_s"] == 50


def metrics(rates=(1.0, 1.1, 1.11, 1.01)):
    return [{"recipe": name, "source_set_id": "same-source", "partition_id": "same-actual-partition",
             "complete": True, "quality_passed": True, "all_costs_included": True,
             "completed_video_seconds": 100, "total_wall_seconds": 100 / rate}
            for name, rate in zip(mod.ABBA, rates)]


def test_promotion_requires_median_five_percent_both_pairs_and_above_repeat_spread():
    assert mod.evaluate_abba(metrics())["promote"] is True
    low = mod.evaluate_abba(metrics((1.0, 1.04, 1.04, 1.0)))
    assert not low["promote"] and "median_wall_reduction_below_5_percent" in low["reasons"]
    opposite = mod.evaluate_abba(metrics((1.0, 1.2, .99, 1.0)))
    assert "paired_wall_reductions_not_both_positive" in opposite["reasons"]
    noisy = mod.evaluate_abba(metrics((1.0, 1.1, 1.31, 1.2)))
    assert "reduction_not_above_a_wall_repeat_spread" in noisy["reasons"]


def test_four_point_nine_percent_wall_reduction_cannot_pass_throughput_threshold():
    rows = metrics((1.0, 1.0, 1.0, 1.0))
    rows[1]["total_wall_seconds"] = rows[2]["total_wall_seconds"] = 95.1
    result = mod.evaluate_abba(rows)
    assert result["throughput_video_hours_per_wall_hour"][1] > 1.05
    assert result["median_wall_time_reduction"] == pytest.approx(.049)
    assert not result["promote"]
    rows[1]["total_wall_seconds"] = rows[2]["total_wall_seconds"] = 95.0
    assert mod.evaluate_abba(rows)["promote"] is True


def test_unequal_completed_video_seconds_is_not_same_workload():
    rows = metrics()
    rows[1]["completed_video_seconds"] += 1
    result = mod.evaluate_abba(rows)
    assert not result["promote"] and result["reasons"] == ["completed_workload_mismatch"]


@pytest.mark.parametrize("change", [{"partition_id": "changed-length"}, {"quality_passed": False},
                                    {"all_costs_included": False}, {"complete": False},
                                    {"total_wall_seconds": 0}, {"candidate_is_control": True}])
def test_incomparable_or_incomplete_results_never_promote(change):
    rows = metrics()
    rows[1].update(change)
    assert mod.evaluate_abba(rows)["promote"] is False


def test_evaluation_uses_persistent_total_cost_not_success_only_timing(tmp_path):
    base, manifest, root, candidate = fixture(tmp_path)
    mod.prepare(base, manifest, root, candidate=candidate)
    now = 100
    for name in mod.ABBA:
        mod.reserve(root, name, clock=lambda: now, idle_check=lambda: None)
        write_state(root, name)
        now += 200
        mod.record(root, name, clock=lambda: now)
    rows = metrics()
    report = mod.evaluate_experiment(root, rows)
    assert report["all_attempt_seconds"] == 800
    assert all(r["total_wall_seconds"] == 200 for r in report["costed_rows"])
    assert rows[0]["total_wall_seconds"] == 100
    budget = read(root / "budget.json")
    budget["attempts"][1]["status"] = "failed"
    mod._write(root / "budget.json", budget)
    failed = mod.evaluate_experiment(root, rows)
    assert not failed["promote"]
    assert failed["failed_attempt_seconds"] == 200


def test_gpu_gate_rejects_any_compute_pid_and_command_errors(monkeypatch):
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="1234\n"))
    with pytest.raises(RuntimeError, match="compute"):
        mod.gpu_is_idle()
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=""))
    mod.gpu_is_idle()


def test_prepare_rejects_malformed_template_before_writing(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    template = tmp_path / "command.json"
    template.write_text(json.dumps({"argv": ["python", "run.py", "--config", "x"]}))
    with pytest.raises(ValueError, match="--manifest"):
        mod.prepare(base, manifest, root, driver_template=template)
    assert not root.exists()


def test_templates_and_bridges_use_frozen_code_and_separate_model_files(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    code = tmp_path / "frozen-code"
    (code / "src/ego_pipeline").mkdir(parents=True)
    (code / "src/ego_pipeline/__init__.py").write_text("# frozen\n")
    (code / "scripts").mkdir()
    for name in ("bounded_gpu_run.py", "overnight_benchmark.py", "run_throughput_pipeline.py",
                 "start_caption_vllm.sh", "benchmark_long_video.py"):
        (code / "scripts" / name).write_text("# frozen entry\n")
    old_bridge = tmp_path / "old-bridge.json"
    old_bridge.write_text(json.dumps({"dtype": "float32", "load_gate_dir": "/old/gates"}))
    cfg = read(base)
    cfg["stages"]["hands"].update(backend="resident_command", model_assets={"bridge_config": str(old_bridge)},
        argv=["/assets/wilor/bin/python", "-m", "ego_pipeline.backends.bridge", "--config", str(old_bridge),
              "--request", "{request}", "--response", "{response}"],
        env={"PYTHONPATH": "/old/src", "OTHER": "preserved"})
    base.write_text(json.dumps(cfg))
    driver, service = tmp_path / "driver.json", tmp_path / "service.json"
    driver.write_text(json.dumps({"argv": ["/assets/core/bin/python", "/old/scripts/run_throughput_pipeline.py",
        "--config", "/old/config", "--manifest", "/old/manifest", "--output", "/old/output"],
        "cwd": "/old", "env": {"PYTHONPATH": "/old/src", "OTHER": "preserved"}}))
    service.write_text(json.dumps({"argv": ["bash", "/old/scripts/start_caption_vllm.sh"], "cwd": "/old",
                                  "env": {"CAPTION_LOCAL_ONLY": "1", "CAPTION_LOCAL_ROOT": "/mnt/data",
                                          "CAPTION_ENV": "/assets/caption", "MPLCONFIGDIR": "/old/mpl",
                                          "YOLO_CONFIG_DIR": "/old/yolo", "EGO_MODEL_LOAD_GATE_DIR": "/old/gates"}}))
    plan = mod.prepare(base, manifest, root, code_root=code, driver_template=driver, service_template=service)
    command = read(root / "runs/abba_A1/command.json")
    assert command["argv"][:2] == ["/assets/core/bin/python", str(code / "scripts/run_throughput_pipeline.py")]
    assert command["cwd"] == str(code)
    assert command["env"]["PYTHONPATH"] == str(code / "src")
    assert command["env"]["OTHER"] == "preserved"
    stage = read(root / "runs/abba_A1/pipeline-config.json")["stages"]["hands"]
    assert stage["argv"][0] == "/assets/wilor/bin/python"
    assert stage["env"] == {"PYTHONPATH": str(code / "src"), "OTHER": "preserved"}
    assert stage["argv"][stage["argv"].index("--config") + 1] == stage["model_assets"]["bridge_config"]
    assert Path(stage["model_assets"]["bridge_config"]).is_relative_to(root)
    assert read(old_bridge)["load_gate_dir"] == "/old/gates"
    caption = read(root / "runs/abba_A1/service-command.json")
    assert caption["argv"] == ["bash", str(code / "scripts/start_caption_vllm.sh")]
    assert caption["env"]["CAPTION_ENV"] == "/assets/caption"
    assert caption["env"]["CAPTION_TMPDIR"].startswith("/mnt/data/elvc-")
    assert caption["env"]["MPLCONFIGDIR"] == str(root / "runs/abba_A1/mpl")
    assert caption["env"]["YOLO_CONFIG_DIR"] == str(root / "runs/abba_A1/yolo")
    assert caption["env"]["EGO_MODEL_LOAD_GATE_DIR"] == str(root / "runs/abba_A1/load-gates")
    assert plan["cpu_budget"] == 64 and plan["cpu_placement"] == "balanced-numa" and plan["disable_thp"]
    (code / "src/ego_pipeline/new.py").write_text("# modified tree\n")
    with pytest.raises(ValueError, match="冻结源码"):
        mod.reserve(root, "baseline", idle_check=lambda: None)
    assert read(root / "budget.json")["started_at"] is None


def test_changed_video_stat_is_rejected_without_starting_budget(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    mod.prepare(base, manifest, root)
    (tmp_path / "source.mp4").write_bytes(b"changed")
    with pytest.raises(ValueError, match="源文件"):
        mod.reserve(root, "baseline", idle_check=lambda: None)
    assert read(root / "budget.json")["started_at"] is None


def test_this_round_rejects_128_cpu_budget(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="固定为 64"):
        mod.prepare(base, manifest, root, cpu_budget=128)
    assert not root.exists()


def test_phase_manifests_allow_small_comparisons_without_changing_abba_workload(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    short = tmp_path / "short.jsonl"
    (tmp_path / "short.mp4").write_bytes(b"existing short sample")
    short.write_text(json.dumps({"session_id": "short", "video_path": "short.mp4"}) + "\n")
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"baseline": "short.jsonl", "execution_abba": "short.jsonl"}))
    plan = mod.prepare(base, manifest, root, phase_manifests=selection)
    baseline = plan["recipes"]["baseline"]
    assert baseline["max_run_s"] == 1800
    assert baseline["source_set_id"] == plan["recipes"]["abba_A1"]["source_set_id"]
    assert baseline["source_set_id"] != plan["recipes"]["long_run_120"]["source_set_id"]
    assert len({plan["recipes"][name]["source_set_id"] for name in mod.ABBA}) == 1
    assert len({plan["recipes"][name]["manifest"] for name in mod.ABBA}) == 1
    command = read(root / "runs/abba_B2/command.json")
    assert command["argv"][command["argv"].index("--manifest") + 1] == str(root / "manifests/execution_abba.jsonl")
    assert set(plan["source_files"]) == {str(tmp_path / "source.mp4"), str(tmp_path / "short.mp4")}
    assert "不要求预先复制" in plan["automation_limit"]
    assert "不预拷贝" in plan["input_policy"]
    assert "不保证整清单完成" in plan["completion_policy"]
    assert "manifests/execution_abba.jsonl" in plan["frozen_files"]
    assert not (root / "runs/abba_A1/video-cache").exists()


def test_phase_manifest_cannot_override_an_individual_abba_round(tmp_path):
    base, manifest, root, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="phase_manifests"):
        mod.prepare(base, manifest, root, phase_manifests={"abba_B1": str(manifest)})
    assert not root.exists()
