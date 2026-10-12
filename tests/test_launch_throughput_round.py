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


@pytest.mark.parametrize("seconds, drain", [("600", 1200), ("3600", 60)])
def test_launcher_forwards_and_records_bounded_round(tmp_path, monkeypatch, capsys, seconds, drain):
    mod = module()
    root = tmp_path / "round"
    root.mkdir()
    for name in ("command.json", "pipeline-config.json", "manifest.jsonl"):
        (root / name).write_text("{}")
    monkeypatch.setattr(sys, "argv", [
        "launch_throughput_round.py", "--project", str(tmp_path), "--run-root", str(root),
        "--seconds", seconds, "--drain-seconds", str(drain)])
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
    assert command[command.index("--seconds") + 1] == seconds
    assert command[command.index("--drain-seconds") + 1] == str(drain)
    state = json.loads((root / "launch.json").read_text())
    assert state == {"pid": 321, "start_ticks": 456, "seconds": int(seconds),
                     "drain_seconds": drain}
    assert json.loads(capsys.readouterr().out) == state


def test_launcher_requires_prepared_files_and_refuses_gpu_busy(tmp_path, monkeypatch):
    mod = module()
    root = tmp_path / "round"
    root.mkdir()
    (root / "command.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["launch_throughput_round.py", "--project", str(tmp_path),
                                     "--run-root", str(root), "--seconds", "600"])
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *_, **__: pytest.fail("未准备完整时不应启动"))
    with pytest.raises(ValueError, match="未准备必要配置"):
        mod.main()
    for name in ("pipeline-config.json", "manifest.jsonl"):
        (root / name).write_text("{}")
    monkeypatch.setattr(mod.subprocess, "run",
                        lambda *_, **__: SimpleNamespace(stdout="1234\n"))
    with pytest.raises(RuntimeError, match="GPU仍有计算进程"):
        mod.main()
    assert not (root / "launch.json").exists()
