from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
SPEC = importlib.util.spec_from_file_location("prepare_assets", Path(__file__).parents[1] / "scripts/prepare_node_asset_manifest.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_native_cache_manifest_is_explicit_and_repository_builds_are_excluded(tmp_path):
    source = tmp_path / "source"
    (source / "build").mkdir(parents=True)
    (source / "build/extension.so").write_bytes(b"old unused build")
    (source / "model.py").write_text("unchanged source")
    spec = module.asset(source, "repo", excluded_parts=("build",))
    assert [f["path"] for f in spec["files"]] == ["model.py"]
    assert spec["excluded_paths"] == ["build/extension.so"]
    (source / "kernel.cubin").write_bytes(b"compiled kernel")
    with pytest.raises(ValueError, match="原生"):
        module.asset(source, "repo", excluded_parts=("build",))
    spec = module.asset(source, "cache", excluded_parts=("build",), compiled_cache=True)
    assert len(spec["native_manifest"]) == 1
    assert spec["native_manifest"][0]["abi"] == "Linux-x86_64-cp310-H20-SM90-CUDA12.8"


def test_wheelhouse_mirror_preserves_content_and_rejects_tampering(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    wheel = source / "demo-1-py3-none-any.whl"
    wheel.write_bytes(b"verified wheel")
    (source / "requirements.lock").write_text("demo==1 --hash=sha256:" + module.sha256(wheel))
    report = {"status": "verified", "packages": [{"filename": wheel.name, "size_bytes": wheel.stat().st_size,
              "sha256": module.sha256(wheel)}], "requirements_sha256": module.sha256(source / "requirements.lock")}
    (source / "rebuild-manifest.json").write_text(json.dumps(report))
    result = module.mirror_wheels(source, tmp_path / "mirror")
    assert result == report and (tmp_path / "mirror" / wheel.name).read_bytes() == wheel.read_bytes()
    wheel.write_bytes(b"tampered bytes")
    with pytest.raises(ValueError, match="指纹"):
        module.mirror_wheels(source, tmp_path / "bad")
