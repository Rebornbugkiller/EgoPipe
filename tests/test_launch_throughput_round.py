import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/launch_throughput_round.py"
    spec = importlib.util.spec_from_file_location("launch_throughput_round", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("configured, expected", [(None, 480), ("1800", 1800), ("7200", 7200)])
def test_launcher_forwards_and_records_caption_startup_timeout(tmp_path, monkeypatch, capsys,
                                                             configured, expected):
    mod = module()
    root = tmp_path / "round"
    root.mkdir()
    for name in ("command.json", "service-command.json", "pipeline-config.json", "manifest.jsonl"):
        (root / name).write_text("{}")
    argv = ["launch_throughput_round.py", "--project", str(tmp_path), "--run-root", str(root),
            "--seconds", "600"]
    if configured is not None:
        argv += ["--caption-startup-timeout-s", configured]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(mod.subprocess, "run", lambda *_, **__: SimpleNamespace(stdout=""))
    launches = []

    def popen(command, **kwargs):
        launches.append(command)
        return SimpleNamespace(pid=321)

    original_read_text = Path.read_text

    def read_text(path, *args, **kwargs):
        if str(path) == "/proc/321/stat":
            return "321 (fake) " + " ".join(["S", *(["0"] * 18), "456"])
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    monkeypatch.setattr(Path, "read_text", read_text)
    mod.main()
    assert len(launches) == 1
    command = launches[0]
    assert command[command.index("--caption-startup-timeout-s") + 1] == str(expected)
    assert command[command.index("--seconds") + 1] == "600"
    state = json.loads((root / "launch.json").read_text())
    assert state == {"pid": 321, "start_ticks": 456, "seconds": 600,
                     "caption_startup_timeout_s": expected, "drain_seconds": 1200}
    assert json.loads(capsys.readouterr().out) == state


@pytest.mark.parametrize("value, error", [("0", ValueError), ("-1", ValueError),
                                         ("7201", ValueError), ("1.5", SystemExit),
                                         ("inf", SystemExit)])
def test_launcher_rejects_invalid_startup_timeout_before_launch(tmp_path, monkeypatch, value, error):
    mod = module()
    monkeypatch.setattr(sys, "argv", ["launch_throughput_round.py", "--project", str(tmp_path),
                                     "--run-root", str(tmp_path / "unprepared"),
                                     "--caption-startup-timeout-s", value])
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *_, **__: pytest.fail("不应启动子进程"))
    with pytest.raises(error):
        mod.main()
    assert not (tmp_path / "unprepared").exists()
