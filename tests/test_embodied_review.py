"""双语回放使用真实非零 PTS、变帧率视频，并在最小 DOM 中执行页面。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ego_pipeline.cli import main
from ego_pipeline.media import index_video
from ego_pipeline.review import _captions, create_caption_review


@pytest.fixture(scope="module")
def source_video(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("回放集成测试需要 FFmpeg")
    path = tmp_path_factory.mktemp("embodied-review") / "非零时间戳.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
         "testsrc2=size=64x48:rate=10:duration=2", "-vf",
         "select='not(eq(n,3)+eq(n,7))',setpts=PTS+3/TB", "-vsync", "vfr",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True, capture_output=True,
    )
    return path, index_video(path)


@pytest.fixture
def caption_file(tmp_path):
    path = tmp_path / "captions.json"
    attack = "</script><img src=x onerror=alert('bad')>"
    payload = {
        "schema_version": "ego.captions.v2",
        "time_reference": "source_pts_seconds",
        "task_description_zh": "整理杯子" + attack,
        "task_description_en": "Arrange the cup" + attack,
        "tasks": [{"task_id": "task_0000", "start_s": 3.0, "end_s": 5.0,
                   "task_zh": "整理桌面" + attack, "task_en": "Arrange the desk" + attack,
                   "uncertain": True}],
        "segments": [
            {"start_s": 3.0, "end_s": 3.5, "caption": "观察桌面", "caption_zh": "观察桌面",
             "caption_en": "Observe the desk", "task_id": "task_0000", "skill": "None",
             "hand": "none", "action": "observe", "object": "desk"},
            {"start_s": 3.5, "end_s": 5.0, "caption": "双手拿起杯子" + attack,
             "caption_zh": "双手拿起杯子" + attack, "caption_en": "Pick up the cup with both hands" + attack,
             "task_id": "task_0000", "skill": "Pick", "hand": "both", "action": "pick", "object": "cup",
             "source_action_ids": ["action_1"], "source_start_s": 3.4, "source_end_s": 5.1,
             "clipped_by_ownership": True},
        ],
        "provenance": {"model": "Qwen3-VL-8B-Instruct", "prompt_version": "fixture"},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False))
    return path, payload


def test_caption_review_preserves_fields_without_geometry(source_video, caption_file, tmp_path, monkeypatch):
    video, index = source_video
    captions, original = caption_file

    def unexpected(*args, **kwargs):
        raise AssertionError("纯字幕回放不应读取几何或重新扫描视频")

    monkeypatch.setattr("ego_pipeline.review.load_camera_track", unexpected)
    monkeypatch.setattr("ego_pipeline.review.load_hand_track", unexpected)
    monkeypatch.setattr("ego_pipeline.media.index_video", unexpected)
    html = Path(create_caption_review(video, captions, tmp_path / "review", video_index=index))
    data = json.loads((html.parent / "review.json").read_text())
    assert data["caption_only"] and data["frames"] == []
    assert data["video_start_s"] == data["source_start_s"] == 3.0
    assert data["source_end_s"] == 5.0
    assert data["original_frame_count"] == 18
    assert data["captions"] == original["segments"]
    assert data["tasks"] == original["tasks"]
    assert data["caption_metadata"]["provenance"] == original["provenance"]
    assert data["task_description_en"] == original["task_description_en"]
    assert (html.parent / "source.mp4").resolve() == video
    assert "<img src=x" not in html.read_text()
    assert "innerHTML" not in html.read_text()


@pytest.mark.parametrize("change", [
    {"video_path": "/wrong-video.mp4"}, {"start_s": 0}, {"end_s": 4.0},
    {"end_s": float("nan")}, {"width": 999}, {"frame_count": 999},
    {"timestamps_s": [3.0, 3.0]},
])
def test_caption_review_rejects_wrong_cached_index(source_video, caption_file, tmp_path, change):
    video, index = source_video
    with pytest.raises(ValueError, match="索引"):
        create_caption_review(video, caption_file[0], tmp_path / "review", video_index={**index, **change})
    assert not (tmp_path / "review").exists()


def test_caption_review_rejects_mismatched_chinese_caption(caption_file):
    path, data = caption_file
    data["segments"][0]["caption_zh"] = "错误的另一句话"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="caption_zh"):
        _captions(path)


def test_caption_review_legacy_import_preserves_additional_fields(caption_file):
    path, data = caption_file
    legacy = {"time_reference": "source_pts_seconds", "segments": [
        {"start_s": 3, "end_s": 5, "caption": "拿起杯子", "sources": ["window_0"]},
    ]}
    path.write_text(json.dumps(legacy))
    assert _captions(path) == legacy["segments"]


def test_caption_review_cli(source_video, caption_file, tmp_path, capsys):
    assert main(["caption-review", "--video", str(source_video[0]),
                 "--captions", str(caption_file[0]), "--output", str(tmp_path / "cli-review")]) == 0
    assert (tmp_path / "cli-review" / "index.html").exists()
    assert "index.html" in capsys.readouterr().out


def test_bilingual_html_executes_language_switch_and_pts_offset(source_video, caption_file, tmp_path):
    if shutil.which("node") is None:
        pytest.skip("JavaScript 行为验证需要 Node.js")
    html = Path(create_caption_review(source_video[0], caption_file[0], tmp_path / "review",
                                      video_index=source_video[1]))
    harness = tmp_path / "harness.js"
    harness.write_text(r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[2],'utf8');
const elements={};
for(const match of html.matchAll(/id="([^\"]+)"/g)) {
  elements[match[1]]={currentTime:0,duration:2,paused:true,checked:true,value:'0',textContent:'',
    handlers:{},addEventListener(event,handler){this.handlers[event]=handler;},
    getContext(){return {clearRect(){}};}};
}
elements.language.value='zh';
const payload=JSON.parse(fs.readFileSync(process.argv[3]));
const sandbox={document:{getElementById(id){return elements[id];}},requestAnimationFrame(){},
 fetch(){return Promise.resolve({ok:true,json(){return Promise.resolve(payload);}});}};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],sandbox);
setImmediate(()=>{
 const check=(ok,message)=>{if(!ok)throw Error(message);};
 check(elements.caption.textContent.includes('观察桌面'),'静止开头没有保留');
 check(elements.caption.textContent.includes('技能：None'),'None 技能未展示');
 check(elements.seek.min==='0' && elements.seek.max==='2','播放器没有减去源 PTS 起点');
 check(elements.time.textContent.includes('源 PTS 3.000000'),'源时间未保持');
 check(elements.task.textContent.includes('task_0000 · 0.000–2.000 秒'),'任务时间或 ID 错误');
 check(elements.task.textContent.includes('<img src=x'),'任务文本没有安全保留');
 check(elements['geometry-info'].hidden,'纯字幕回放仍要求几何面板');
 elements.video.currentTime=0.6;
 elements.language.value='en'; elements.language.handlers.change();
 check(elements.caption.textContent.includes('Pick up the cup with both hands'),'英文 caption 错误');
 check(!elements.caption.textContent.includes('双手拿起'),'英文模式没有切换');
 check(elements.caption.textContent.includes('0.500–2.000 秒'),'caption 播放时间错误');
 check(elements.summary.textContent.includes('Arrange the cup'),'摘要语言未切换');
 check(elements.task.textContent.includes('Arrange the desk'),'任务语言未切换');
 check(elements.caption.textContent.includes('<img src=x'),'未按纯文本渲染');
 elements.language.value='both'; elements.language.handlers.change();
 check(elements.caption.textContent.includes('双手拿起') && elements.caption.textContent.includes('Pick up'),
       '双语模式没有同时显示');
 check(elements.caption.textContent.includes('技能：Pick'),'技能未显示');
 elements.video.currentTime=2; elements.video.handlers.timeupdate();
 check(elements.caption.textContent==='当前没有动作 caption。','结束边界没有按半开区间处理');
 console.log('语言、时间戳、安全文本和尾帧区间通过');
});
""")
    result = subprocess.run(["node", str(harness), str(html), str(html.parent / "review.json")],
                            check=True, capture_output=True, text=True)
    assert "通过" in result.stdout
