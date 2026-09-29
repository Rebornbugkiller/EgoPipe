from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.error
from contextlib import contextmanager
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ego_pipeline.caption import VLLMCaptioner, merge_captions, parse_caption_response
from ego_pipeline.media import (
    VideoError,
    caption_windows,
    index_video,
    iter_frames,
    read_frames,
    read_index,
    write_index,
)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("真实视频测试需要 FFmpeg")
    path = tmp_path_factory.mktemp("media") / "vfr.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=10:duration=2",
            "-vf",
            "select='not(eq(n,3)+eq(n,7))',setpts=PTS+3/TB",
            "-vsync",
            "vfr",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def test_real_vfr_pts_and_exact_seek(video, tmp_path):
    index = index_video(video)
    assert index["frame_count"] == 18
    assert index["timestamps_s"][0] == pytest.approx(3.0)
    assert len(set(np.round(np.diff(index["timestamps_s"]), 8))) == 2
    assert index["end_s"] == pytest.approx(5.0)
    assert index["duration_s"] == pytest.approx(2.0)
    decoded_all = list(iter_frames(video))
    decoded_seek = read_frames(video, 4, 13, timestamps_s=index["timestamps_s"])
    assert [frame[0] for frame in decoded_seek] == list(range(4, 13))
    for actual, reference in zip(decoded_seek, decoded_all[4:13]):
        assert actual[:2] == reference[:2]
        np.testing.assert_array_equal(actual[2], reference[2])
    path = write_index(index, tmp_path / "index.json")
    assert read_index(path) == index


def test_selected_rgb_matches_full_decode_with_vfr_nonzero_pts_and_b_frames(video):
    import av

    with av.open(str(video)) as container:
        assert container.streams.video[0].codec_context.has_b_frames
    index = index_video(video)
    selected = {4, 8, 12}
    reference = [row for row in iter_frames(video) if row[0] in selected]
    actual = list(
        iter_frames(video, 4, 13, timestamps_s=index["timestamps_s"], selected_indices=selected)
    )
    assert len(actual) == len(reference) == len(selected)
    for picked, original in zip(actual, reference):
        assert picked[:2] == original[:2]
        np.testing.assert_array_equal(picked[2], original[2])


@pytest.mark.parametrize("selected", [{-1}, {3}, {1.5}, {True}, {"1"}, [1, True], [1, 1.0]])
def test_selected_indices_reject_invalid_type_or_requested_range(video, selected):
    with pytest.raises(ValueError, match="selected_indices"):
        list(iter_frames(video, 0, 3, selected_indices=selected))


def test_selected_indices_reject_before_start_and_after_eof(video):
    index = index_video(video)
    with pytest.raises(ValueError, match="selected_indices"):
        list(iter_frames(video, 4, 13, timestamps_s=index["timestamps_s"], selected_indices={3}))
    with pytest.raises(ValueError, match="selected_indices"):
        list(iter_frames(video, timestamps_s=index["timestamps_s"], selected_indices={18}))
    with pytest.raises(VideoError, match="选取帧超出实际视频范围"):
        list(iter_frames(video, selected_indices={18}))


def mock_video_frames(monkeypatch, points):
    from ego_pipeline import media

    converted = []
    stream = SimpleNamespace(time_base=Fraction(1, 10))

    def pixels(number):
        def convert(format):
            assert format == "rgb24"
            converted.append(number)
            return np.full((2, 2, 3), number, dtype=np.uint8)

        return convert

    frames = [
        SimpleNamespace(pts=pts, time_base=Fraction(1, 10), to_ndarray=pixels(number))
        for number, pts in enumerate(points)
    ]

    class Container:
        streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def decode(self, stream):
            return iter(frames)

    monkeypatch.setattr(media.av, "open", lambda *args, **kwargs: Container())
    return converted


@pytest.mark.parametrize("selected", [None, {0, 2}, set()])
def test_only_selected_frames_convert_to_rgb(monkeypatch, selected):
    converted = mock_video_frames(monkeypatch, [0, 1, 2, 3])
    rows = list(iter_frames("unused.mp4", 0, 4, selected_indices=selected))
    expected = list(range(4)) if selected is None else sorted(selected)
    assert converted == expected
    assert [row[0] for row in rows] == expected


@pytest.mark.parametrize(
    "points,error",
    [
        ([0, None, 2], "没有 PTS"),
        ([0, 0, 2], "严格递增"),
        ([0, 3, 2], "PTS 与索引不一致"),
        ([0, 2], "解码漏帧"),
        ([0, 1], "提前结束"),
    ],
)
def test_unselected_frames_still_validate_pts_and_continuity(monkeypatch, points, error):
    converted = mock_video_frames(monkeypatch, points)
    with pytest.raises(VideoError, match=error):
        list(
            iter_frames(
                "unused.mp4", 0, 3, timestamps_s=[0.0, 0.1, 0.2], selected_indices={0}
            )
        )
    assert converted == [0]


def test_windows_nonzero_pts_and_no_extra_tail(video):
    index = index_video(video)
    windows = caption_windows(index, window_s=1.2, overlap_s=0.2, sample_fps=2)
    assert len(windows) == 2
    assert windows[0]["start_s"] == pytest.approx(3)
    assert windows[0]["end_s"] == pytest.approx(4.2)
    assert windows[1]["start_s"] == pytest.approx(4)
    assert windows[1]["end_s"] == pytest.approx(5)
    for window in windows:
        assert len(window["frame_indices"]) == len(set(window["frame_indices"]))
        assert all(
            window["start_s"] <= index["timestamps_s"][i] < window["end_s"] for i in window["frame_indices"]
        )
    exact = {"timestamps_s": list(range(5, 25)), "duration_s": 20}
    assert len(caption_windows(exact)) == 1
    assert caption_windows(exact)[0]["end_s"] == 25


def test_invalid_video_and_frame_range(tmp_path, video):
    broken = tmp_path / "bad.mp4"
    broken.write_bytes(b"this is not a video")
    with pytest.raises(VideoError, match="无法解析视频"):
        index_video(broken)
    with pytest.raises(VideoError, match="提前结束"):
        read_frames(video, 16, 30)
    index = index_video(video)
    with pytest.raises(VideoError, match="超出视频索引"):
        read_frames(video, 0, 999, timestamps_s=index["timestamps_s"])


@pytest.mark.parametrize("points,error", [([0, 0], "严格递增"), ([0, None], "没有 PTS")])
def test_index_rejects_untrustworthy_pts(monkeypatch, points, error):
    from ego_pipeline import media

    stream = SimpleNamespace(
        time_base=Fraction(1, 10), average_rate=10, codec_context=SimpleNamespace(width=4, height=4)
    )
    frames = [
        SimpleNamespace(pts=pts, time_base=Fraction(1, 10), duration=1, width=4, height=4) for pts in points
    ]

    class Container:
        streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def decode(self, stream):
            return iter(frames)

    monkeypatch.setattr(media.av, "open", lambda *args, **kwargs: Container())
    with pytest.raises(VideoError, match=error):
        index_video("unused.mp4")


def segment(start=0, end=1, **kwargs):
    return {
        "start_s": start,
        "end_s": end,
        "hand": "right",
        "action": "拿起",
        "object": "杯子",
        "caption": "右手拿起杯子",
        **kwargs,
    }


@contextmanager
def server(responses):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(
                {
                    "path": self.path,
                    "headers": self.headers,
                    "body": json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                }
            )
            index = min(len(received) - 1, len(responses) - 1)
            response = responses[index]
            if isinstance(response, int):
                self.send_response(response)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

        def log_message(self, format, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/v1", received
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3)


def completion(segments=None, *, boundary_ambiguous=False, finish_reason="stop", text=None):
    content = (
        text
        if text is not None
        else json.dumps(
            {
                "segments": segments if segments is not None else [segment()],
                "boundary_ambiguous": boundary_ambiguous,
            }
        )
    )
    return {"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}


def request(video, output_dir):
    index = index_video(video)
    window = caption_windows(index)[0]
    return {
        "video_path": str(video),
        "timestamps_s": index["timestamps_s"],
        "full_timestamps_s": index["timestamps_s"],
        "video_index": index,
        "window": window,
        "frame_start": 0,
        "frame_end": index["frame_count"],
        "output_dir": str(output_dir),
    }


def test_vllm_real_http_images_and_absolute_pts(video, tmp_path, monkeypatch):
    monkeypatch.setenv("EGO_TEST_KEY", "unit-test-secret")
    with server([completion()]) as (base_url, received):
        output = VLLMCaptioner(
            {"base_url": base_url, "model": "fixture-qwen", "api_key_env": "EGO_TEST_KEY"}
        ).run(request(video, tmp_path))
    data = json.loads(Path(output["captions"]).read_text())
    assert data["segments"][0]["start_s"] == pytest.approx(3)
    assert data["segments"][0]["end_s"] == pytest.approx(4)
    assert not data["review"]["performed"]
    body = received[0]["body"]
    assert received[0]["path"] == "/v1/chat/completions"
    assert received[0]["headers"]["Authorization"] == "Bearer unit-test-secret"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    images = [x for x in body["messages"][0]["content"] if x["type"] == "image_url"]
    assert len(images) == 4
    assert all(image["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/") for image in images)
    assert "unit-test-secret" not in Path(output["captions"]).read_text()


@pytest.mark.parametrize("review", [False, True])
def test_caption_selected_rgb_keeps_complete_http_payload_identical(video, tmp_path, monkeypatch, review):
    from ego_pipeline import caption

    response = completion([segment(confidence=0.2 if review else 0.9)])
    with server([response]) as (base_url, received):
        captioner = VLLMCaptioner({"base_url": base_url, "model": "fixture-qwen"})
        captioner.run(request(video, tmp_path / "selected"))
        request_count = len(received)

        def old_rgb_path(*args, selected_indices=None, **kwargs):
            for row in iter_frames(*args, **kwargs):
                if selected_indices is None or row[0] in selected_indices:
                    yield row

        monkeypatch.setattr(caption, "iter_frames", old_rgb_path)
        captioner.run(request(video, tmp_path / "all-rgb"))
    assert request_count == (2 if review else 1)
    assert len(received) == request_count * 2
    for optimized, old in zip(received[:request_count], received[request_count:]):
        assert optimized["path"] == old["path"]
        assert optimized["body"] == old["body"]


def test_low_self_reported_confidence_reviews_once_at_8fps(video, tmp_path):
    responses = [completion([segment(confidence=0.2)]), completion([segment(confidence=0.3)])]
    with server(responses) as (base_url, received):
        output = VLLMCaptioner({"base_url": base_url}).run(request(video, tmp_path))
    data = json.loads(Path(output["captions"]).read_text())
    assert len(received) == 2
    assert data["review"]["performed"]
    assert data["review"]["sample_fps"] == 8
    assert data["review"]["remaining_uncertain"]
    assert data["review"]["confidence_is_model_self_report"]
    assert len(data["review"]["frame_indices"]) > len(data["sampled_frame_indices"])
    assert data["segments"][0]["locally_reviewed"]


@pytest.mark.parametrize(
    "invalid",
    [
        "```json\n{}\n```",
        '{"segments": "wrong"}',
        '{"segments":[{"start_s":NaN}]}',
        json.dumps({"segments": [segment(start=-1)]}),
        json.dumps({"segments": [segment(end=100)]}),
        json.dumps({"segments": [segment(hand="maybe")]}),
        json.dumps({"segments": [segment(confidence=2)]}),
        json.dumps({"segments": [segment(start=True)]}),
    ],
)
def test_strict_caption_parser(invalid):
    with pytest.raises((ValueError, TypeError)):
        parse_caption_response(invalid, 3, 5)


@pytest.mark.parametrize("response", [503, completion(text="not JSON"), completion(finish_reason="length")])
def test_http_or_response_failure_never_produces_fake_captions(video, tmp_path, response):
    with server([response]) as (base_url, received), pytest.raises((ValueError, urllib.error.HTTPError)):
        VLLMCaptioner({"base_url": base_url}).run(request(video, tmp_path))
    assert len(received) == 1
    assert not (tmp_path / "captions.json").exists()


def test_merge_only_cross_window_temporally_matching_actions(tmp_path):
    files = []
    for number, rows in enumerate(
        [
            [segment(18, 19.5), segment(19.6, 20)],
            [segment(18.1, 19.4), segment(20, 21), segment(18, 19.5, hand="left")],
        ]
    ):
        path = tmp_path / f"window{number}.json"
        path.write_text(
            json.dumps(
                {
                    "time_reference": "source_pts_seconds",
                    "window": {"window_id": str(number), "start_s": 18, "end_s": 22},
                    "segments": rows,
                }
            )
        )
        files.append(path)
    result = json.loads(Path(merge_captions(files, tmp_path / "merged.json")).read_text())
    assert len(result["segments"]) == 4
    first = next(row for row in result["segments"] if row["hand"] == "right" and row["start_s"] == 18)
    assert len(first["sources"]) == 2
    assert first["end_s"] == 19.5
    assert any(row["start_s"] == 19.6 for row in result["segments"])
    assert any(row["start_s"] == 20 for row in result["segments"])


def test_merge_rejects_unspecified_time_reference(tmp_path):
    path = tmp_path / "unknown.json"
    path.write_text(json.dumps({"segments": [segment()]}))
    with pytest.raises(ValueError, match="source_pts_seconds"):
        merge_captions([path], tmp_path / "merged.json")


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("start,end", [(0, 18), (4, 13), (14, 18)])
def test_caption_decoder4_preserves_rgb_pts_with_bframes_vfr_seek_and_tail(video, indexed, start, end):
    import av

    with av.open(str(video)) as container:
        assert container.streams.video[0].codec_context.has_b_frames
    index = index_video(video)
    assert index["timestamps_s"][0] != 0
    options = {"timestamps_s": index["timestamps_s"]} if indexed else {}
    selected = [start, end - 1]
    baseline = list(iter_frames(video, start, end, selected_indices=selected, **options))
    candidate = list(iter_frames(video, start, end, selected_indices=selected, decoder_threads=4, **options))
    assert len(candidate) == len(baseline) == len(selected)
    for actual, expected in zip(candidate, baseline):
        assert actual[:2] == expected[:2]
        np.testing.assert_array_equal(actual[2], expected[2])


@pytest.mark.parametrize("invalid", [True, -1, 5, 4.0, "4", None])
def test_caption_decoder_threads_rejected_before_io(invalid):
    with pytest.raises(ValueError, match="decoder_threads"):
        VLLMCaptioner({"decoder_threads": invalid})
    with pytest.raises(ValueError, match="decoder_threads"):
        list(iter_frames("not-opened.mp4", decoder_threads=invalid))


@pytest.mark.parametrize("review", [False, True])
def test_caption_decoder4_preserves_entire_http_request_bytes_and_ignores_request_override(
    video, tmp_path, monkeypatch, review
):
    from ego_pipeline import caption

    response = json.dumps(completion([segment(confidence=0.2 if review else 0.9)])).encode()
    captured, decode_options = [], []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return response

    def intercept(http_request, **kwargs):
        captured.append(http_request.data)
        return Response()

    def capture_frames(*args, **kwargs):
        decode_options.append(dict(kwargs))
        yield from iter_frames(*args, **kwargs)

    monkeypatch.setattr(caption.urllib.request, "urlopen", intercept)
    monkeypatch.setattr(caption, "iter_frames", capture_frames)
    old_request = {**request(video, tmp_path / "baseline"), "decoder_threads": 4}
    VLLMCaptioner({"model": "fixture-qwen", "max_tokens": 2048}).run(old_request)
    old_count = len(captured)
    new_request = {**request(video, tmp_path / "candidate"), "decoder_threads": 0}
    VLLMCaptioner({"model": "fixture-qwen", "max_tokens": 2048, "decoder_threads": 4}).run(new_request)
    assert old_count == (2 if review else 1)
    assert len(captured) == old_count * 2
    assert captured[:old_count] == captured[old_count:]
    assert all("decoder_threads" not in kwargs for kwargs in decode_options[:old_count])
    assert all(kwargs["decoder_threads"] == 4 for kwargs in decode_options[old_count:])
    for body in captured:
        decoded = json.loads(body)
        assert decoded["max_tokens"] == 2048
        images = [row for row in decoded["messages"][0]["content"] if row["type"] == "image_url"]
        assert images and all(row["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/") for row in images)


@pytest.mark.parametrize(
    "points,error",
    [([0, None, 2], "没有 PTS"), ([0, 0, 2], "严格递增"), ([0, 3, 2], "PTS 与索引不一致"),
     ([0, 2], "解码漏帧"), ([0, 1], "提前结束")],
)
def test_caption_decoder4_keeps_unselected_frame_pts_validation(monkeypatch, points, error):
    from ego_pipeline import media

    converted = mock_video_frames(monkeypatch, points)
    original_open = media.av.open

    def prepared_open(*args, **kwargs):
        container = original_open(*args, **kwargs)
        container.streams.video[0].codec_context = SimpleNamespace(thread_count=0)
        container.streams.video[0].thread_type = "SLICE"
        return container

    monkeypatch.setattr(media.av, "open", prepared_open)
    with pytest.raises(VideoError, match=error):
        list(iter_frames("unused.mp4", 0, 3, timestamps_s=[0.0, 0.1, 0.2],
                         selected_indices={0}, decoder_threads=4))
    assert converted == [0]
