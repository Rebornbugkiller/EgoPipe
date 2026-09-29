from ego_pipeline import pipeline
from ego_pipeline.config import load_config


def test_wall_clock_includes_executor_startup(tmp_path, monkeypatch):
    now = [1000.0]

    class EmptyExecutor:
        def close(self):
            pass

    def slow_start(root, config):
        now[0] += 30
        return EmptyExecutor()

    monkeypatch.setattr(pipeline.time, "time", lambda: now[0])
    monkeypatch.setattr(pipeline, "make_executor", slow_start)
    result = pipeline.run_pipeline([], load_config(), tmp_path)
    assert result["initialization_seconds"] == 30
    assert result["wall_hours"] == 30 / 3600
