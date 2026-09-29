"""回放页用真实小视频验证，坐标与 caption 是显式合成的工程测试数据。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from ego_pipeline.geometry import CameraTrack, GeometryError, HandTrack, save_camera_track, save_hand_track
from ego_pipeline.media import index_video
from ego_pipeline.review import _sample_indices, create_review


@pytest.fixture
def inputs(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("回放集成测试需要 FFmpeg")
    video = tmp_path / "source-with-space 测试.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:size=64x48:rate=30:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
        capture_output=True,
    )
    index = index_video(video)
    timestamps = np.asarray(index["timestamps_s"])
    n = len(timestamps)
    camera = CameraTrack(
        timestamps,
        np.zeros((n, 3)),
        np.tile(np.eye(3), (n, 1, 1)),
        np.ones(n, dtype=bool),
        np.zeros(n, dtype=int),
        "relative",
        None,
    )
    joints = np.zeros((n, 2, 21, 3))
    joints[..., 2] = 2
    joints[:, 0, :, 0] = 0.1
    joints[:, 1, :, 0] = -0.1
    hands = HandTrack(
        timestamps,
        joints,
        np.tile(np.eye(3), (n, 2, 1, 1)),
        np.ones((n, 2), dtype=bool),
        np.zeros((n, 2), dtype=bool),
    )
    camera.valid[3] = False
    camera.positions[3] = np.nan
    hands.valid[6, 0] = False
    hands.joints_camera[6, 0] = np.nan
    hands.inferred[9, 1] = True
    hands.joints_camera[0, 1, 4, 2] = -1  # 相机后方不能投影。
    camera_path = save_camera_track(tmp_path / "camera.npz", camera)
    hands_path = save_hand_track(tmp_path / "hands.npz", hands)
    calibration = {
        "source": "provided",
        "camera": {
            "width": 64,
            "height": 48,
            "fx": 50,
            "fy": 50,
            "cx": 32,
            "cy": 24,
            "distortion_model": "none",
            "distortion": [],
        },
    }
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps(calibration), encoding="utf-8")
    captions_path = tmp_path / "captions.json"
    caption = "</script><img src=x onerror=alert('bad')> 右手拿起杯子"
    captions_path.write_text(
        json.dumps(
            {
                "time_reference": "source_pts_seconds",
                "segments": [{"start_s": 0, "end_s": 0.6, "caption": caption, "hand": "right"}],
            }
        ),
        encoding="utf-8",
    )
    return {
        "video_path": video,
        "camera_path": camera_path,
        "hands_path": hands_path,
        "calibration_path": calibration_path,
        "captions_path": captions_path,
        "output_dir": tmp_path / "review",
        "synthetic": True,
    }


def read_review(inputs):
    path = Path(create_review(**inputs))
    return path, json.loads((path.parent / "review.json").read_text(encoding="utf-8"))


def test_overlay_preserves_frames_and_timestamps(inputs):
    pytest.importorskip("PIL")
    from ego_pipeline.overlay import render_overlay

    args = {key: value for key, value in inputs.items() if key != "output_dir"}
    args["destination"] = inputs["output_dir"] / "overlay.mp4"
    output = Path(render_overlay(**args))
    original = index_video(inputs["video_path"])
    rendered = index_video(output)
    assert len(rendered["timestamps_s"]) == len(original["timestamps_s"]) == 30
    np.testing.assert_allclose(rendered["timestamps_s"], original["timestamps_s"], atol=1e-9)
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert metadata["synthetic"] is True
    assert metadata["frame_count"] == 30


def test_review_projection_sampling_and_nulls(inputs):
    path, data = read_review(inputs)
    assert path.is_absolute() and path.name == "index.html"
    assert (path.parent / "source.mp4").is_symlink()
    assert (path.parent / "source.mp4").resolve() == inputs["video_path"].resolve()
    assert data["synthetic"] is True
    assert data["original_frame_count"] == 30
    assert len(data["frames"]) == 10
    assert data["projection"]["enabled"]
    assert data["frames"][0]["projected_joints"][0][0] == [34.5, 24]
    assert data["frames"][0]["projected_joints"][1][4] is None
    assert data["frames"][1]["camera_position"] is None
    assert data["frames"][2]["projected_joints"][0] == [None] * 21
    assert data["frames"][3]["hand_inferred"] == [False, True]
    assert not data["world_fusion_allowed"]
    text = (path.parent / "review.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    # 再次生成可以复用指向同一输入的符号链接。
    assert create_review(**inputs) == str(path)


def test_review_untrusted_caption_is_data_not_executable_html(inputs):
    path, data = read_review(inputs)
    html = path.read_text(encoding="utf-8")
    assert "<img src=x" not in html
    assert "<img src=x" in data["captions"][0]["caption"]
    assert "innerHTML" not in html
    assert "$('caption').textContent" in html
    assert "合成工程样例" in html and "不是模型预测结果" in html
    assert not re.search(r"(?:src|href)=[\"']https?://", html)


@pytest.mark.parametrize(
    "change,notice",
    [
        ({"distortion_model": "opencv", "distortion": [0.1, 0, 0, 0, 0]}, "畸变"),
        ({"distortion_model": "fisheye", "distortion": [0, 0, 0, 0]}, "畸变"),
        ({"width": 128}, "分辨率"),
    ],
)
def test_review_disables_inaccurate_projection(inputs, change, notice):
    path = inputs["calibration_path"]
    calibration = json.loads(path.read_text())
    calibration["camera"].update(change)
    path.write_text(json.dumps(calibration))
    _, data = read_review(inputs)
    assert not data["projection"]["enabled"]
    assert notice in data["projection"]["notice"]
    assert data["frames"][0]["projected_joints"] == [[None] * 21] * 2


def test_review_without_optional_calibration_or_caption(inputs):
    inputs.update(calibration_path=None, captions_path=None)
    _, data = read_review(inputs)
    assert not data["projection"]["enabled"]
    assert data["captions"] == []


def test_review_rejects_source_pts_and_caption_axis_mismatch(inputs):
    from ego_pipeline.geometry import load_camera_track

    cam = load_camera_track(inputs["camera_path"])
    cam.timestamps_s += 1
    save_camera_track(inputs["camera_path"], cam)
    with pytest.raises(GeometryError, match="时间轴"):
        create_review(**inputs)
    cam.timestamps_s -= 1
    # 精确恢复原始值，避免人为加减浮点造成尾数变化。
    cam.timestamps_s = np.array(index_video(inputs["video_path"])["timestamps_s"])
    save_camera_track(inputs["camera_path"], cam)
    captions = json.loads(inputs["captions_path"].read_text())
    captions["time_reference"] = "window_relative_seconds"
    inputs["captions_path"].write_text(json.dumps(captions))
    with pytest.raises(ValueError, match="source_pts_seconds"):
        create_review(**inputs)


def test_review_wont_overwrite_real_video_in_output(inputs):
    inputs["output_dir"].mkdir()
    source = inputs["output_dir"] / "source.mp4"
    source.write_bytes(b"existing user video")
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        create_review(**inputs)
    assert source.read_bytes() == b"existing user video"


def test_sampled_pts_never_exceed_ten_fps():
    times = np.array([3, 3.033, 3.066, 3.1, 3.13, 3.25, 3.31, 3.35])
    selected = _sample_indices(times)
    assert selected == [0, 3, 5, 7]
    assert np.all(np.diff(times[selected]) >= 0.1 - 1e-9)


def test_review_assets_work_with_standard_http_server(inputs):
    html, _ = read_review(inputs)
    handler = partial(SimpleHTTPRequestHandler, directory=str(html.parent))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        root = f"http://127.0.0.1:{server.server_port}/"
        with urllib.request.urlopen(root) as response:
            assert response.status == 200
            assert "Ego 标注回放" in response.read().decode()
        with urllib.request.urlopen(root + "review.json") as response:
            assert len(json.load(response)["frames"]) == 10
        with urllib.request.urlopen(root + "source.mp4") as response:
            assert response.headers.get_content_type() == "video/mp4"
            assert response.read() == inputs["video_path"].read_bytes()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_review_javascript_syntax_and_text_rendering(inputs, tmp_path):
    if shutil.which("node") is None:
        pytest.skip("JavaScript 验证需要 Node.js")
    html, _ = read_review(inputs)
    script = html.read_text().split("<script>", 1)[1].split("</script>", 1)[0]
    source = tmp_path / "review.js"
    source.write_text(script)
    subprocess.run(["node", "--check", str(source)], check=True, capture_output=True)
    # 使用最小 DOM 执行页面脚本，检查 caption 只通过 textContent 显示。
    harness = r"""
const fs=require('fs'),vm=require('vm');
const elements = {};
const context = {clearRect(){},setLineDash(){},beginPath(){},moveTo(){},lineTo(){},stroke(){},arc(){},fill(){}};
for(const id of ['video','overlay','offset','show','seek','time','status','caption','play','previous','next','name','synthetic','notice','sampling','scales']){
  elements[id]={currentTime:0,duration:1,paused:true,checked:true,value:'0',textContent:'',addEventListener(){},getContext(){return context;}};
}
const payload=JSON.parse(fs.readFileSync(process.argv[3]));
const sandbox={document:{getElementById(id){return elements[id];}},requestAnimationFrame(){},fetch(){return Promise.resolve({ok:true,json(){return Promise.resolve(payload);}});}};
vm.runInNewContext(fs.readFileSync(process.argv[2],'utf8'),sandbox);
setImmediate(()=>{
  if(!elements.caption.textContent.includes('<img src=x')) throw Error('caption 没有按纯文本保留');
  if(elements.synthetic.hidden!==false) throw Error('合成标记未显示');
  if(!elements.status.textContent.includes('相机：有效')) throw Error('状态未同步');
  if(!elements.sampling.textContent.includes('30')) throw Error('原始帧数未保留');
  console.log('回放脚本状态与纯文本渲染通过');
});
"""
    harness_path = tmp_path / "harness.js"
    harness_path.write_text(harness)
    completed = subprocess.run(
        ["node", str(harness_path), str(source), str(html.parent / "review.json")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "通过" in completed.stdout
