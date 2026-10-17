import importlib.util
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("feed_heartbeat", SCRIPTS / "feed_heartbeat.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Clock:
    now = 100.

    def monotonic(self):
        return self.now

    def time(self):
        return self.now + 1000


def test_http_heartbeat_ignores_stale_efs_timestamp_and_records_disconnect(tmp_path):
    clock = Clock()
    server = mod.HeartbeatServer(tmp_path, "one", "127.0.0.1", 9999)
    try:
        monitor = mod.HeartbeatMonitor(tmp_path, "one", lambda: False, clock=clock)
        assert monitor.alive()
        assert monitor.evidence["mode"] == "http"
    finally:
        server.close()
    clock.now += 2
    assert monitor.alive()  # 单次网络读失败保留15秒缓冲，不能立刻杀模型。
    assert monitor.evidence["consecutive_failures"] == 1
    clock.now += 16
    assert not monitor.alive()
    assert monitor.evidence["last_error"] is not None


def test_wrong_suite_channel_is_rejected(tmp_path):
    (tmp_path / "suite-heartbeat-channel.json").write_text(json.dumps({"suite_id": "old"}))
    monitor = mod.HeartbeatMonitor(tmp_path, "new", lambda: True)
    assert not monitor.alive()
    assert monitor.evidence["last_error"] == "wrong_suite"


def test_initial_token_read_failure_recovers_within_grace(tmp_path, monkeypatch):
    clock = Clock()
    original_read_token = mod.read_token
    attempts = []

    def read_token(path):
        attempts.append(path)
        if len(attempts) == 1:
            raise OSError("temporary shared token read failure")
        return original_read_token(path)

    monkeypatch.setattr(mod, "read_token", read_token)
    server = mod.HeartbeatServer(tmp_path, "one", "127.0.0.1", 9999)
    try:
        monitor = mod.HeartbeatMonitor(tmp_path, "one", lambda: False, clock=clock)
        assert monitor.alive()  # 尚在15秒宽限内，暂时读不到token不能直接停机。
        assert monitor.evidence["consecutive_failures"] == 1
        assert monitor.channel is None
        assert monitor.token is None
        clock.now += 2
        assert monitor.alive()
        assert len(attempts) == 2
        assert monitor.evidence["mode"] == "http"
        assert monitor.evidence["consecutive_failures"] == 0
        assert monitor.evidence["last_error"] is None
        assert monitor.evidence["last_success_epoch"] == clock.time()
    finally:
        server.close()
