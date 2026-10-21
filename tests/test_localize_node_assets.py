from __future__ import annotations

import hashlib
import importlib.util
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
SPEC = importlib.util.spec_from_file_location("localize_assets", Path(__file__).parents[1] / "scripts/localize_node_assets.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def asset(path: Path, target: str):
    paths = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    return {"source": str(path), "target": target, "files": [
        {"path": str(p.relative_to(path)) if path.is_dir() else p.name, "size_bytes": p.stat().st_size,
         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]}


def test_copy_is_content_verified_and_versions_never_overwrite(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "weights.bin").write_bytes(b"locked weights")
    manifest = {"schema_version": 1, "version": "v1", "assets": [asset(source, "weights")]}
    output = tmp_path / "local/v1"
    result = module.localize(manifest, output, local_root=tmp_path / "local")
    assert result["status"] == "verified"
    assert (output / "weights/weights.bin").read_bytes() == b"locked weights"
    assert result["assets"][0]["file_count"] == 1
    with pytest.raises(FileExistsError):
        module.localize(manifest, output, local_root=tmp_path / "local")


@pytest.mark.parametrize("name", ["bridge.so", "bridge.dylib", "pyvenv.cfg", "thing.egg-link"])
def test_direct_native_extension_or_venv_copy_rejected(tmp_path, name):
    source = tmp_path / name
    source.write_bytes(b"not a wheel")
    manifest = {"schema_version": 1, "version": "v1", "assets": [asset(source, "assets/" + name)]}
    with pytest.raises(ValueError, match="venv|原生"):
        module.localize(manifest, tmp_path / "local/v1", local_root=tmp_path / "local")
    assert (tmp_path / "local/v1/FAILED.json").exists()


def test_source_changed_after_manifest_rejects(tmp_path):
    source = tmp_path / "data"
    source.write_bytes(b"old")
    spec = asset(source, "data")
    source.write_bytes(b"new")
    with pytest.raises(ValueError, match="SHA256"):
        module.localize({"schema_version": 1, "version": "v1", "assets": [spec]},
                        tmp_path / "local/v1", local_root=tmp_path / "local")


def test_unmanifested_directory_file_is_not_silently_skipped(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "one").write_text("one")
    spec = asset(source, "assets")
    (source / "two").write_text("two")
    with pytest.raises(ValueError, match="未冻结"):
        module.localize({"schema_version": 1, "version": "v1", "assets": [spec]},
                        tmp_path / "local/v1", local_root=tmp_path / "local")


def test_rebuild_new_venv_installs_only_locked_local_wheels_and_cpu_smoke(tmp_path):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    for name, version in [("tiny", "1"), ("pip", "25")]:
        with zipfile.ZipFile(wheels / f"{name}-{version}-py3-none-any.whl", "w") as archive:
            archive.writestr(f"{name}-{version}.dist-info/METADATA", f"Name: {name}\nVersion: {version}\n")
            archive.writestr(f"{name}-{version}.dist-info/WHEEL", "Tag: py3-none-any\n")
            archive.writestr("vendored/demo-9.dist-info/METADATA", "Name: unrelated-vendored\nVersion: 9\n")
            archive.writestr("vendored/demo-9.dist-info/WHEEL", "Tag: py3-none-any\n")
    requirements = tmp_path / "requirements.lock"
    requirements.write_text("tiny==1 --hash=sha256:" + "a" * 64 + "\npip==25 --hash=sha256:" + "b" * 64 + "\n")
    python = tmp_path / "python"
    python.write_bytes(b"python")
    manifest = {"schema_version": 1, "version": "v1", "assets": [asset(wheels, "wheelhouse")],
                "environments": [{"name": "core", "base_python": str(python), "python_version": "3.10.12",
                  "requirements_file": str(requirements), "requirements_sha256": module.sha256(requirements),
                  "wheelhouse": "wheelhouse", "smoke_imports": ["tiny"]}]}
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if command[1:3] == ["-m", "venv"]:
            (Path(command[-1]) / "lib/python3.10/site-packages").mkdir(parents=True)
        return SimpleNamespace(stdout="3.10.12\n")

    result = module.localize(manifest, tmp_path / "local/v1", local_root=tmp_path / "local", runner=run)
    assert result["environments"][0]["packages"] == 2
    assert calls[1][0][1:4] == ["-m", "venv", "--without-pip"]
    assert "--no-index" in calls[2][0] and "--require-hashes" in calls[2][0] and "--no-deps" in calls[2][0]
    assert calls[3][0][-1] == "check" and "pip-25-py3-none-any.whl" in calls[3][0][-2]
    assert calls[-1][1]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert all(call[1]["env"]["TMPDIR"].startswith(str(tmp_path / "local")) for call in calls)
    assert all("PYTHONPATH" not in call[1]["env"] for call in calls)


@pytest.mark.parametrize("line", ["-e ./repo", "thing @ file:///old/thing", "thing>=1", "-r other.txt", "thing==1"])
def test_nonfrozen_or_editable_requirements_rejected(tmp_path, line):
    path = tmp_path / "requirements.txt"
    path.write_text(line)
    with pytest.raises(ValueError):
        module.validate_requirements(path, module.sha256(path))


def test_root_disk_output_and_symlink_escape_rejected(tmp_path):
    with pytest.raises(ValueError, match="本地数据盘"):
        module.localize({"schema_version": 1, "version": "x"}, tmp_path / "wrong", local_root=tmp_path / "local")


def test_compiled_cache_requires_explicit_fingerprint_and_abi(tmp_path):
    source = tmp_path / "cache"
    source.mkdir()
    (source / "kernel.cubin").write_bytes(b"frozen CUDA instruction bytes")
    spec = asset(source, "cache/triton")
    manifest = {"schema_version": 1, "version": "v1", "assets": [spec]}
    with pytest.raises(ValueError, match="ABI"):
        module.localize(manifest, tmp_path / "local/failed", local_root=tmp_path / "local")
    spec["kind"] = "compiled-cache"
    spec["native_manifest"] = [{"path": "kernel.cubin", "sha256": spec["files"][0]["sha256"], "abi": "SM90-CUDA12.8"}]
    result = module.localize(manifest, tmp_path / "local/verified", local_root=tmp_path / "local")
    assert result["status"] == "verified"
    assert (tmp_path / "local/verified/cache/triton/kernel.cubin").read_bytes() == b"frozen CUDA instruction bytes"


def test_resume_only_reuses_identical_frozen_assets_and_keeps_failure_history(tmp_path):
    source = tmp_path / "weights"
    source.write_bytes(b"frozen")
    spec = asset(source, "weights")
    output = tmp_path / "local/v1"
    output.mkdir(parents=True)
    (output / "weights").write_bytes(b"frozen")
    row = module._copy_asset(spec, output, resume=True)
    assert row["file_count"] == 1
    (output / "weights").write_bytes(b"changed")
    with pytest.raises(ValueError, match="已存在资产指纹"):
        module._copy_asset(spec, output, resume=True)
    (output / "weights").write_bytes(b"frozen")
    manifest = {"schema_version": 1, "version": "v1", "assets": [spec]}
    module.write_json(output / "source-manifest.json", manifest)
    module.write_json(output / "FAILED.json", {"error": "interrupted before environments"})
    result = module.localize(manifest, output, local_root=tmp_path / "local", resume=True)
    assert result["status"] == "verified" and result["resumed"]
    assert len(list((output / "attempt-history").glob("*/FAILED.json"))) == 1
    assert not (output / "FAILED.json").exists()
    with pytest.raises(ValueError, match="未成功"):
        module.localize(manifest, output, local_root=tmp_path / "local", resume=True)

    assert not (output / "FAILED.json").exists()
