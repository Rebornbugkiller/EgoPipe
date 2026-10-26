"""量化选数：真实 Parquet、稀疏观测、固定快照与 HTTP 边界。"""
from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ego_pipeline.contracts import file_digest
from ego_pipeline.hand_qc.storage import init_db, write_frames
from ego_pipeline.metric_selection import MetricSelectionStore, handle_metrics, identity, normalize_query

SOURCE_SHA = "a" * 64
ANNOTATION_SHA = "b" * 64


def make_data(tmp_path, *, stamps=(7.0, 7.1, 7.2, 7.3), segments=(0, 0, 0, 0), right_values=None):
    raw_root, post_root = tmp_path / "raw", tmp_path / "post"
    raw_run = raw_root / "runs" / "raw-v1"
    post_run = post_root / "hand-qc-runs" / "post-v4"
    raw_run.mkdir(parents=True)
    post_run.mkdir(parents=True)
    video = tmp_path / "original.mp4"
    video.write_bytes(b"untouched source media fixture")
    provenance = {"catalog_import_id": "kaiwang-curated-1015", "metadata": {"video_id": "video-1"}}
    raw_rows = [{"frame_index": i, "source_frame_index": i, "timestamp_s": stamp, "duration_s": 0.1,
                 "sampled": i % 2 == 0, "brightness_mean": float(10 + i) if i % 2 == 0 else None,
                 "laplacian_variance": float(i) if i % 2 == 0 else None,
                 "brightness_mean_reason": None if i % 2 == 0 else "not_sampled"}
                for i, stamp in enumerate(stamps)]
    pq.write_table(pa.Table.from_pylist(raw_rows), raw_run / "metrics.parquet", row_group_size=2)
    raw_report = {"source": {"source_id": "raw-source", "sha256": SOURCE_SHA, "provenance": provenance},
                  "analysis_dir": str(raw_run), "analysis": {"measurement_schema": "ego.raw_metrics.v1",
                  "metrics_path": "metrics.parquet", "metric_definitions": {"brightness_mean":
                  {"unit": "intensity_0_255", "scope": "frame", "method": "pixel_mean"}}}}
    (raw_run / "reports.jsonl").write_text(json.dumps(raw_report) + "\n")
    init_db(post_run / "frames.sqlite")
    frames = []
    for i, stamp in enumerate(stamps):
        hands = []
        for side in ("left", "right"):
            values = [float(i + 1), float(9 - i)] + [None] * 18
            if side == "right":
                values = [float(right_values[i]) if right_values else 10.0, 1.0] + [None] * 18
            hands.append({"side": side, "valid": True, "inferred": i == 1, "segment_id": segments[i],
                          "metrics": {"bone_change": {"values": values, "valid": [x is not None for x in values],
                                      "reasons": [None if x is not None else "missing" for x in values]}}})
        frames.append({"frame_index": i, "source_frame_index": i, "timestamp_s": stamp,
                       "end_s": stamps[i + 1] if i + 1 < len(stamps) else stamp + 0.1,
                       "source_duration_s": 0.1, "source_end_s": stamp + 0.1,
                       "hands": hands, "geometry": {"valid": [True, True], "inferred": [False, False],
                       "camera": {"valid": True, "segment_id": segments[i], "speed": float(i),
                                  "acceleration": float(i * 2), "break_before": i == 0}}})
    relative = write_frames(post_run, "post-source", frames, row_group_size=2, annotation_sha256=ANNOTATION_SHA)
    post_report = {"source_id": "post-source", "run_id": post_run.name, "schema_version": "ego.hand_qc.v4",
                   "source": {"id": "post-source", "provenance": provenance,
                              "clip": {"coordinate_scope": "independent-clip-0"}},
                   "source_fingerprints": {"video_path": {"sha256": SOURCE_SHA},
                                           "hands_path": {"sha256": ANNOTATION_SHA}},
                   "metrics_path": relative, "scale_status": "relative", "scale_id": "clip-0"}
    (post_run / "reports.json").write_text(json.dumps([post_report]))
    store = MetricSelectionStore(raw_root, post_root)
    return store, raw_run, post_run, raw_report, post_report, video


@pytest.fixture
def dataset(tmp_path):
    data = make_data(tmp_path)
    yield data
    data[0].close()


def execute(store, **query):
    state = store.submit(query)
    future = store.futures.get(state["id"])
    if future is not None:
        future.result(timeout=15)
    return store.get(state["id"])


def frame_condition(**extra):
    return {"stage": "post", "level": "frame", "metric": "bone_change", "side": "left",
            "elements": [1], "op": "gte", "value": 1, **extra}


def test_official_catalog_identity_and_multijoint_values(dataset):
    store, _, _, raw, post, video = dataset
    before = file_digest(video)
    assert identity(raw, "raw") == identity(post, "post") == {
        "import_id": "kaiwang-curated-1015", "video_id": "video-1", "source_sha256": SOURCE_SHA}
    state = execute(store, raw_run_id="raw-v1", post_run_id="post-v4", target="frame",
                    conditions=[frame_condition(elements=[1, 2], reducer="any", value=5)])
    assert state["status"] == "succeeded", state["error"]
    rows = store.rows(state["id"])["rows"]
    assert len(rows) == 4
    assert [v["value"] for v in rows[0]["measurements"][0]["values"]] == [1.0, 9.0]
    assert rows[1]["source_frame_index"] == 1  # inferred 不会被偷偷排除
    parquet = pq.read_table(store.export_path(state["id"], "details")).to_pylist()
    assert len(parquet) == 8
    assert {x["element_id"] for x in parquet} == {1, 2}
    assert file_digest(video) == before


def test_raw_sparse_is_not_filled_to_annotation_frames(dataset):
    store = dataset[0]
    state = execute(store, raw_run_id="raw-v1", post_run_id="post-v4", target="frame", conditions=[
        {"stage": "raw", "metric": "brightness_mean", "op": "gt", "value": 0}, frame_condition()])
    assert state["status"] == "succeeded", state["error"]
    assert [r["source_frame_index"] for r in store.rows(state["id"])["rows"]] == [0, 2]
    missing = execute(store, raw_run_id="raw-v1", post_run_id="post-v4", target="frame", conditions=[
        {"stage": "raw", "metric": "brightness_mean", "op": "is_missing"}])
    assert [r["source_frame_index"] for r in store.rows(missing["id"])["rows"]] == [1, 3]
    assert missing["snapshot"]["counts"]["intervals"] == 2  # 未观测处不桥接
    zero = execute(store, raw_run_id="raw-v1", target="frame", conditions=[
        {"stage": "raw", "metric": "laplacian_variance", "op": "eq", "value": 0}])
    assert [r["source_frame_index"] for r in store.rows(zero["id"])["rows"]] == [0]


@pytest.mark.parametrize("mismatch", ["sha", "import", "pts"])
def test_mismatched_source_or_pts_rejected(dataset, mismatch):
    store, _, post_run, _, report, _ = dataset
    if mismatch == "sha":
        report["source_fingerprints"]["video_path"]["sha256"] = "c" * 64
    elif mismatch == "import":
        report["source"]["provenance"]["catalog_import_id"] = "other-import"
    else:
        source = next((post_run / "metrics").rglob("frames.parquet"))
        table = pq.read_table(source)
        stamp = [value + 1 for value in table["timestamp_s"].to_pylist()]
        table = table.set_column(table.schema.get_field_index("timestamp_s"), "timestamp_s", pa.array(stamp))
        pq.write_table(table, source, row_group_size=2)
    (post_run / "reports.json").write_text(json.dumps([report]))
    state = execute(store, raw_run_id="raw-v1", post_run_id="post-v4", target="frame", conditions=[])
    assert state["status"] == "failed"
    assert state["error"]
    with pytest.raises(ValueError, match="未完整提交"):
        store.rows(state["id"])


def test_and_scopes_and_video_summary_are_explicit(tmp_path):
    data = make_data(tmp_path, right_values=(10, 0, 10, 0))
    store = data[0]
    try:
        state = execute(store, post_run_id="post-v4", target="frame", conditions=[
            frame_condition(value=2), frame_condition(side="right", value=10)])
        assert state["status"] == "succeeded", state["error"]
        assert [r["source_frame_index"] for r in store.rows(state["id"])["rows"]] == [2]
        summary = execute(store, post_run_id="post-v4", target="video", conditions=[
            frame_condition(level="video", aggregate="mean", op="eq", value=2.5)])
        assert summary["status"] == "succeeded", summary["error"]
        assert summary["snapshot"]["counts"] == {"videos": 1, "frames": 0, "intervals": 0, "metric_values": 0}
        assert store.rows(summary["id"])["rows"][0]["summaries"][0]["value"] == 2.5
        assert store.rows(summary["id"])["rows"][0]["selected_frames"] is None
    finally:
        store.close()


def test_intervals_do_not_bridge_pts_gaps_or_coordinate_segments(tmp_path):
    data = make_data(tmp_path, stamps=(5.0, 5.1, 7.0, 7.1), segments=(0, 1, 1, 1))
    store = data[0]
    try:
        state = execute(store, post_run_id="post-v4", target="interval", conditions=[frame_condition()])
        assert state["status"] == "succeeded", state["error"]
        rows = store.rows(state["id"])["rows"]
        assert [r["source_frame_range"] for r in rows] == [[0, 1], [1, 2], [2, 4]]
        assert rows[1]["end_s"] == pytest.approx(5.2)
        assert all("_merge_key" not in r for r in rows)
        assert "_merge_key" not in store.export_path(state["id"], "intervals").read_text()
    finally:
        store.close()


def test_snapshot_repeats_and_changes_when_quantitative_input_changes(dataset):
    store, raw_run, _, _, _, _ = dataset
    query = {"raw_run_id": "raw-v1", "target": "frame", "conditions": []}
    first = execute(store, **query)
    second = execute(store, **query)
    assert first["id"] == second["id"]
    before = first["snapshot"]["artifacts"]["frames.jsonl"]["sha256"]
    assert file_digest(store.export_path(first["id"], "frames")) == before
    path = raw_run / "metrics.parquet"
    table = pq.read_table(path)
    table = table.set_column(table.schema.get_field_index("brightness_mean"), "brightness_mean",
                             pa.array([99.0, None, 12.0, None]))
    pq.write_table(table, path, row_group_size=2)
    third = execute(store, **query)
    assert third["status"] == "succeeded", third["error"]
    assert third["id"] != first["id"]
    assert file_digest(store.export_path(first["id"], "frames")) == before


def test_unsupported_scopes_and_metrics_cannot_silently_match_missing(dataset):
    store = dataset[0]
    with pytest.raises(ValueError, match="未知量化指标"):
        store.submit({"raw_run_id": "raw-v1", "conditions": [
            {"stage": "raw", "metric": "made_up", "op": "is_missing"}]})
    with pytest.raises(ValueError, match="多个元素"):
        normalize_query({"post_run_id": "post-v4", "conditions": [frame_condition(elements=[1, 2])]})
    with pytest.raises(ValueError, match="没有左右手"):
        store.submit({"raw_run_id": "raw-v1", "conditions": [
            {"stage": "raw", "metric": "brightness_mean", "side": "left", "op": "is_missing"}]})
    with pytest.raises(ValueError, match="未知选数参数"):
        normalize_query({"raw_run_id": "raw-v1", "sql": "SELECT * FROM secrets"})
    with pytest.raises(ValueError, match="不合法"):
        normalize_query({"raw_run_id": "../../outside"})


def test_http_ui_async_pagination_export_and_security(dataset):
    store = dataset[0]
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not handle_metrics(self, store):
                self.send_error(404)
        def do_POST(self):
            if not handle_metrics(self, store):
                self.send_error(404)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def call(method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=15)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        payload = response.read()
        result = response.status, response.headers, payload
        connection.close()
        return result
    try:
        status, headers, page = call("GET", "/metrics")
        assert status == 200 and "量化条件选数" in page.decode()
        assert "script-src 'self'" in headers["Content-Security-Policy"]
        assert call("GET", "/metrics-ui.js")[0] == 200
        status, _, payload = call("GET", "/api/metrics/catalog")
        catalog = json.loads(payload)
        assert status == 200 and len(catalog["runs"]) == 2
        assert call("GET", "/api/metrics/catalog", headers={"Host": "evil.example"})[0] == 403
        assert call("GET", "/api/metrics/catalog", headers={"Origin": "http://evil.example"})[0] == 403
        body = json.dumps({"raw_run_id": "raw-v1", "target": "frame", "conditions": []})
        assert call("POST", "/api/metrics/selections", body, {"Content-Type": "application/json"})[0] == 403
        headers = {"Content-Type": "application/json", "X-Metrics-CSRF": catalog["csrf_token"]}
        status, _, payload = call("POST", "/api/metrics/selections", body, headers)
        assert status == 202
        sid = json.loads(payload)["id"]
        store.futures[sid].result(timeout=15)
        status, _, payload = call("GET", f"/api/metrics/selections/{sid}/rows?offset=1&limit=2")
        rows = json.loads(payload)
        assert status == 200 and [r["source_frame_index"] for r in rows["rows"]] == [1, 2]
        assert rows["next_offset"] == 3
        assert call("GET", f"/api/metrics/selections/{sid}/rows?limit=1001")[0] == 400
        status, _, payload = call("GET", f"/api/metrics/selections/{sid}/export?kind=manifest")
        assert status == 200 and json.loads(payload)["selection_id"] == sid
        assert call("GET", f"/api/metrics/selections/{sid}/export?kind=../../outside")[0] == 400
        assert call("GET", "/api/metrics/selections/../../outside")[0] == 404
        assert call("POST", "/api/metrics/selections", '{"value": NaN}', headers)[0] == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_full_selected_frame_details_and_missing_reasons(dataset):
    store = dataset[0]
    state = execute(store, raw_run_id="raw-v1", post_run_id="post-v4", target="frame", details_scope="all",
                    conditions=[frame_condition(op="eq", value=2)])
    assert state["status"] == "succeeded", state["error"]
    rows = pq.read_table(store.export_path(state["id"], "details")).to_pylist()
    assert {r["metric"] for r in rows} >= {"bone_change", "bone_length", "brightness_mean", "camera_speed"}
    assert len([r for r in rows if r["metric"] == "bone_change" and r["side"] == "left"]) == 20
    raw = next(r for r in rows if r["metric"] == "brightness_mean")
    assert raw["value"] is None and raw["reason"] == "not_sampled"
    assert state["snapshot"]["counts"]["metric_values"] == len(rows)
    assert state["snapshot"]["semantics"]["details_scope"] == "all"
    assert state["snapshot"]["input_artifacts"]


def test_intervals_follow_matching_entity_not_just_frame(dataset):
    store = dataset[0]
    state = execute(store, post_run_id="post-v4", target="interval", conditions=[
        frame_condition(elements=[1, 2], reducer="any", value=3)])
    assert state["status"] == "succeeded", state["error"]
    rows = store.rows(state["id"])["rows"]
    assert [r["source_frame_range"] for r in rows] == [[0, 2], [2, 4]]
    assert rows[0]["entities"][0][2] == [["left", 2]]
    assert rows[1]["entities"][0][2] == [["left", 1], ["left", 2]]


def test_input_change_while_queued_is_never_committed_as_success(dataset):
    store, raw_run, *_ = dataset
    release = threading.Event()
    barrier = store.executor.submit(release.wait)
    state = store.submit({"raw_run_id": "raw-v1", "target": "frame", "conditions": []})
    path = raw_run / "metrics.parquet"
    table = pq.read_table(path)
    pq.write_table(table, path, row_group_size=1)
    release.set()
    barrier.result(timeout=5)
    store.futures[state["id"]].result(timeout=15)
    assert store.get(state["id"])["status"] == "failed"
    with pytest.raises(ValueError, match="未完整提交"):
        store.export_path(state["id"], "frames")


def test_report_and_metric_symlinks_cannot_escape_bound_root(dataset, tmp_path):
    store, raw_run, *_ = dataset
    outside = tmp_path / "external.parquet"
    path = raw_run / "metrics.parquet"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="越出配置目录"):
        store.submit({"raw_run_id": "raw-v1", "conditions": []})


def test_mixed_coordinate_scale_summaries_are_rejected():
    from ego_pipeline.metric_selection import aggregate_values
    with pytest.raises(ValueError, match="尺度身份不能混合"):
        aggregate_values([{"value": 1, "unit": "relative_unit", "scale_group": "clip-0"},
                          {"value": 2, "unit": "relative_unit", "scale_group": "clip-1"}], "mean")


@pytest.mark.parametrize("target", ["video", "frame"])
def test_overlapping_annotation_records_fail_for_frame_and_video_queries(dataset, target):
    store, _, post_run, _, report, _ = dataset
    (post_run / "reports.json").write_text(json.dumps([report, report]))
    state = execute(store, post_run_id="post-v4", target=target,
                    conditions=[frame_condition(level="video", aggregate="mean")])
    assert state["status"] == "failed"
    assert "重叠" in state["error"]


def test_conflicting_sha_within_one_stage_cannot_be_hidden_by_intersection(dataset):
    store, raw_run, _, report, _, _ = dataset
    different = json.loads(json.dumps(report))
    different["source"]["sha256"] = "c" * 64
    (raw_run / "reports.jsonl").write_text(json.dumps(different) + "\n" + json.dumps(report) + "\n")
    state = execute(store, raw_run_id="raw-v1", post_run_id="post-v4", target="video", conditions=[])
    assert state["status"] == "failed"
    assert "多个源 SHA" in state["error"]


def test_exact_quantile_across_bounded_buffers(tmp_path):
    from ego_pipeline.metric_selection import _StreamingAggregate
    values = list(range(10001))
    aggregate = _StreamingAggregate(tmp_path, "p95")
    try:
        for value in reversed(values):
            aggregate.add({"value": value, "unit": "ratio"})
            assert len(aggregate.buffer) < 4096
        assert aggregate.finish() == pytest.approx(9500)
        assert aggregate.count == aggregate.observed == 10001
    finally:
        aggregate.close()


def test_raw_unit_and_scale_filters_cannot_be_ignored(dataset):
    store = dataset[0]
    from ego_pipeline.metric_selection import metric_values
    condition = {"stage": "raw", "metric": "brightness_mean", "unit": "m", "op": "gt", "value": 100}
    assert metric_values({"brightness_mean": 200.0}, condition) == []
    with pytest.raises(ValueError, match="限定单位"):
        store.submit({"raw_run_id": "raw-v1", "conditions": [condition]})
    with pytest.raises(ValueError, match="没有尺度编号"):
        store.submit({"raw_run_id": "raw-v1", "conditions": [{**condition, "unit": "gray_0_255", "scale_id": "x"}]})


def test_raw_declared_timestamp_gap_breaks_interval_even_when_duration_meets_next_pts(dataset):
    store, raw_run, _, report, _, _ = dataset
    path = raw_run / "metrics.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["duration_s"] = 3.0
    for i, row in enumerate(rows[1:]):
        row["timestamp_s"] = 10.0 + i * 0.1
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
    report["analysis"]["continuous_intervals"] = [{"reason": "timestamp_gap", "frame_start": 0, "frame_end": 1}]
    (raw_run / "reports.jsonl").write_text(json.dumps(report) + "\n")
    state = execute(store, raw_run_id="raw-v1", target="interval", conditions=[])
    assert state["status"] == "succeeded", state["error"]
    assert [row["source_frame_range"] for row in store.rows(state["id"])["rows"]] == [[0, 1], [1, 4]]


def test_raw_track_condition_export_retains_variant_identity(dataset):
    store = dataset[0]
    state = execute(store, post_run_id="post-v4", target="frame", conditions=[
        {"stage": "post", "metric": "wrist_speed", "side": "left", "variant": "raw", "op": "is_missing"}])
    assert state["status"] == "succeeded", state["error"]
    rows = pq.read_table(store.export_path(state["id"], "details")).to_pylist()
    assert rows and {r["variant"] for r in rows} == {"raw"}
    assert state["snapshot"]["semantics"]["details_variants"] == ["raw"]


def test_relative_scale_identity_is_checked_in_real_parquet_summary(dataset):
    store, _, post_run, _, report, _ = dataset
    from ego_pipeline.hand_qc.storage import iter_frames
    rows = list(iter_frames(post_run, "post-source"))
    for row in rows:
        for hand in row["hands"]:
            hand["metrics"]["bone_length"] = {"values": [1.0] * 20, "valid": [True] * 20, "reasons": [None] * 20}
    # Replace the fixture source through the same real writer, preserving disjoint source ranges.
    import sqlite3
    with sqlite3.connect(post_run / "frames.sqlite") as db:
        db.execute("DELETE FROM frames")
        db.execute("DELETE FROM row_groups")
        db.execute("DELETE FROM metric_summaries")
    report["metrics_path"] = write_frames(post_run, "post-source", rows, row_group_size=2,
                                         annotation_sha256=ANNOTATION_SHA)
    second = json.loads(json.dumps(report))
    second["source_id"] = "other-clip"
    second["scale_id"] = "independent-clip-1"
    second["source"]["clip"]["coordinate_scope"] = "independent-clip-1"
    extra = json.loads(json.dumps(rows[:2]))
    for i, row in enumerate(extra):
        row["frame_index"] = i
        row["source_frame_index"] = 4 + i
        row["timestamp_s"] = 7.4 + i * 0.1
        row["end_s"] = row["timestamp_s"] + 0.1
    second["metrics_path"] = write_frames(post_run, "other-clip", extra, row_group_size=2,
                                          annotation_sha256="d" * 64)
    (post_run / "reports.json").write_text(json.dumps([report, second]))
    condition = {"stage": "post", "level": "video", "metric": "bone_length", "side": "left",
                 "elements": [1], "aggregate": "mean", "op": "gt", "value": 0}
    state = execute(store, post_run_id="post-v4", target="video", conditions=[condition])
    assert state["status"] == "failed"
    assert "尺度身份不能混合" in state["error"]
    scoped = execute(store, post_run_id="post-v4", target="video", conditions=[{**condition, "scale_id": "clip-0"}])
    assert scoped["status"] == "succeeded", scoped["error"]
    assert store.rows(scoped["id"])["rows"][0]["summaries"][0]["value"] == 1.0
