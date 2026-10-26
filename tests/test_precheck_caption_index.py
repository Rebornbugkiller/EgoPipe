"""Caption 索引使用真实只读 SQLite，结果核验委托现有 DispatchView。"""

import json
import sqlite3
from contextlib import closing

import pytest

from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.precheck.caption_index import render_caption_index
from ego_pipeline.precheck.dispatch_view import DispatchView


@pytest.fixture
def ledger(tmp_path):
    root = tmp_path / "dispatch"
    root.mkdir()
    with closing(sqlite3.connect(root / "dispatch.sqlite")) as db:
        db.execute(
            "CREATE TABLE jobs(job_key TEXT PRIMARY KEY, source_sha TEXT, route TEXT, start_s REAL, "
            "end_s REAL, recipe TEXT, state TEXT, payload TEXT, updated REAL)"
        )
        db.commit()
    return root


def insert_job(root, *, source="source-one", sha="a" * 64, start=10.0, end=20.0,
               updated=1.0, state="complete", route="caption", key=None):
    recipe = "caption-index-test"
    key = key or digest([sha, route, start, end, recipe])
    entry = {
        "source_sha256": sha, "source_id": source, "source_session_id": source,
        "start_s": start, "end_s": end, "route": route,
    }
    payload = {"entry": entry, "output": str(root / "jobs" / key / "annotations")}
    with closing(sqlite3.connect(root / "dispatch.sqlite")) as db:
        db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)",
                   (key, sha, route, start, end, recipe, state, json.dumps(payload), updated))
        db.commit()
    return key


def mock_caption(monkeypatch, view, failures=None):
    calls = []

    def caption(job):
        calls.append(job["job_key"])
        if job["job_key"] in (failures or {}):
            raise ValueError(failures[job["job_key"]])
        return {"status": "succeeded"}, {}

    monkeypatch.setattr(view, "caption", caption)
    return calls


def files(root):
    return {
        str(path.relative_to(root)): (file_digest(path), path.stat().st_mtime_ns)
        for path in root.rglob("*") if path.is_file()
    }


def test_completed_caption_is_verified_and_linked_without_any_writes(ledger, monkeypatch):
    key = insert_job(ledger)
    view = DispatchView(ledger)
    calls = mock_caption(monkeypatch, view)
    before = files(ledger)
    html = render_caption_index(view)
    assert calls == [key]
    assert f'href="/dispatch/jobs/{key}/caption/"' in html
    assert 'id="verified-count">1<' in html
    assert 'id="source-count">1<' in html
    assert 'id="duration-seconds">10.000 秒<' in html
    assert "10.000 – 20.000 秒" in html
    assert "只读" in html and "不代表标注后质量合格" in html
    assert "<script" not in html and "<form" not in html
    assert files(ledger) == before
    with closing(view._connect()) as db:
        assert db.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            db.execute("DELETE FROM jobs")


def test_same_source_intervals_stay_separate_but_duration_uses_union(ledger, monkeypatch):
    older = insert_job(ledger, start=10.0, end=30.0, updated=1.0)
    newer = insert_job(ledger, start=20.0, end=40.0, updated=3.0)
    other = insert_job(ledger, source="source-two", sha="b" * 64, start=0.0, end=5.0, updated=2.0)
    view = DispatchView(ledger)
    calls = mock_caption(monkeypatch, view)
    html = render_caption_index(view)
    assert calls == [newer, other, older]
    assert html.index(newer) < html.index(other) < html.index(older)
    assert html.count("查看 Caption</a>") == 3
    assert 'id="verified-count">3<' in html
    assert 'id="source-count">2<' in html
    assert 'id="duration-seconds">35.000 秒<' in html
    assert "同源重叠区间只计一次" in html


def test_empty_ledger_and_incomplete_or_other_routes_are_not_completed_results(ledger, monkeypatch):
    view = DispatchView(ledger)
    calls = mock_caption(monkeypatch, view)
    for state in ("prepared", "running", "failed"):
        insert_job(ledger, end=20.0 + len(state), state=state)
    insert_job(ledger, route="handpose")
    html = render_caption_index(view)
    assert not calls
    assert "还没有已完成的 Caption 结果" in html
    assert "尚未配置" not in html and "--caption-dir" not in html
    assert 'id="verified-count">0<' in html


def test_invalid_receipt_is_reported_separately_and_not_counted(ledger, monkeypatch):
    good = insert_job(ledger)
    bad = insert_job(ledger, sha="b" * 64, end=21.0)
    view = DispatchView(ledger)
    mock_caption(monkeypatch, view, {bad: '回执摘要不符 <script>alert("bad")</script>'})
    html = render_caption_index(view)
    assert f'href="/dispatch/jobs/{good}/caption/"' in html
    assert f'href="/dispatch/jobs/{bad}/caption/"' not in html
    assert "结果核验失败（1）" in html and "回执摘要不符" in html
    assert '&lt;script&gt;alert(&quot;bad&quot;)&lt;/script&gt;' in html
    assert 'id="verified-count">1<' in html
    assert 'id="duration-seconds">10.000 秒<' in html
    assert "还没有已完成" not in html


def test_all_invalid_results_are_not_presented_as_empty(ledger, monkeypatch):
    bad = insert_job(ledger)
    view = DispatchView(ledger)
    mock_caption(monkeypatch, view, {bad: "登记的结果文件缺失"})
    html = render_caption_index(view)
    assert "有登记为已完成的 Caption 任务" in html
    assert "登记的结果文件缺失" in html
    assert "还没有已完成" not in html


def test_source_text_and_invalid_job_keys_are_escaped(ledger, monkeypatch):
    key = insert_job(ledger, source='<img src=x onerror="alert(1)">&来源')
    invalid_key = '../<script>alert("key")</script>'
    insert_job(ledger, sha="b" * 64, key=invalid_key)
    view = DispatchView(ledger)
    calls = mock_caption(monkeypatch, view)
    html = render_caption_index(view)
    assert calls == [key]
    assert '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&amp;来源' in html
    assert "<img" not in html and "<script" not in html
    assert '&lt;script&gt;alert(&quot;key&quot;)&lt;/script&gt;' in html
    assert "账本中的作业编号无效" in html
    assert f'href="/dispatch/jobs/{invalid_key}/caption/"' not in html


def test_job_identity_and_output_path_are_verified_before_caption(ledger, monkeypatch, tmp_path):
    key = insert_job(ledger)
    with closing(sqlite3.connect(ledger / "dispatch.sqlite")) as db:
        payload = json.loads(db.execute("SELECT payload FROM jobs WHERE job_key=?", (key,)).fetchone()[0])
        payload["output"] = str(tmp_path / "outside")
        db.execute("UPDATE jobs SET payload=? WHERE job_key=?", (json.dumps(payload), key))
        db.commit()
    view = DispatchView(ledger)
    calls = mock_caption(monkeypatch, view)
    before = files(ledger)
    html = render_caption_index(view)
    assert not calls
    assert "登记的结果路径越过作业目录" in html
    assert f'href="/dispatch/jobs/{key}/caption/"' not in html
    assert files(ledger) == before


def test_missing_ledger_reports_read_failure_without_creating_database(tmp_path):
    root = tmp_path / "missing"
    html = render_caption_index(DispatchView(root))
    assert "派发账本读取失败" in html
    assert "还没有已完成" not in html
    assert not root.exists()
