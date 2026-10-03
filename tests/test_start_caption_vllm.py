"""只用微型权重清单和假服务验证启动参数，不调用模型或 GPU。"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "start_caption_vllm.sh"


@pytest.fixture
def launch_env(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    payload = b"stub model file"
    (weights / "stub.bin").write_bytes(payload)
    (weights / "download-manifest.json").write_text(json.dumps({
        "status": "verified", "revision": "1610d9f98460d59272cd9963efdf92f0cd3c8dc9",
        "verified_files": [{"path": "stub.bin", "size_bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest()}],
    }))
    bin_dir = tmp_path / "env" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").symlink_to(sys.executable)
    launcher = bin_dir / "vllm"
    launcher.write_text(f"#!{sys.executable}\nimport json,os,sys\n"
                        "print(json.dumps({'args': sys.argv[1:], 'gpu': os.environ['CUDA_VISIBLE_DEVICES'], "
                        "'old_cache': os.environ.get('VLLM_MM_INPUT_CACHE_GIB')}))\n")
    launcher.chmod(0o755)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("CAPTION_")}
    env.update(CAPTION_GPU="7", CAPTION_ENV=str(bin_dir.parent), CAPTION_WEIGHTS=str(weights),
               CAPTION_CACHE_ROOT=str(tmp_path / "cache"), CAPTION_TMPDIR=str(tmp_path / "tmp"),
               VLLM_MM_INPUT_CACHE_GIB="4")
    return env


@pytest.mark.parametrize("setting,expected", [(None, "0"), ("0", "0"), ("0.0", "0.0"), ("4.5", "4.5")])
def test_cache_disabled_by_default_and_explicit_value_wins(launch_env, setting, expected):
    if setting is not None:
        launch_env["CAPTION_MM_PROCESSOR_CACHE_GB"] = setting
    result = subprocess.run(["bash", str(SCRIPT)], env=launch_env, text=True, capture_output=True, check=True)
    data = json.loads(result.stdout)
    args = data["args"]
    assert args[args.index("--mm-processor-cache-gb") + 1] == expected
    assert data["old_cache"] is None
    assert data["gpu"] == "7"
    assert args[args.index("--limit-mm-per-prompt") + 1] == '{"image":64,"video":0}'
    assert args[args.index("--dtype") + 1] == "bfloat16"


@pytest.mark.parametrize("setting", ["", "-1", "nan", "inf", "4;echo unsafe"])
def test_invalid_cache_size_fails_before_weights_or_service(launch_env, setting):
    launch_env["CAPTION_MM_PROCESSOR_CACHE_GB"] = setting
    launch_env["CAPTION_WEIGHTS"] = "/unavailable/weights"
    result = subprocess.run(["bash", str(SCRIPT)], env=launch_env, text=True, capture_output=True)
    assert result.returncode == 2
    assert "CAPTION_MM_PROCESSOR_CACHE_GB" in result.stderr
    assert not result.stdout
