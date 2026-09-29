from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location("rebuild_wheels", Path(__file__).parents[1] / "scripts/rebuild_installed_wheels.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def fake_env(tmp_path, extra=None):
    prefix = tmp_path / "old"
    site = prefix / "lib/python3.10/site-packages"
    info = site / "demo_pkg-1.0.dist-info"
    info.mkdir(parents=True)
    (prefix / "pyvenv.cfg").write_text("home = /usr/bin\n")
    files = {"demo_pkg.py": b"def main():\n    print('demo')\n",
             "demo_pkg-1.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: demo-pkg\nVersion: 1.0\n",
             "demo_pkg-1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
             "demo_pkg-1.0.dist-info/entry_points.txt": b"[console_scripts]\ndemo = demo_pkg:main\n"}
    files.update(extra or {})
    rows = []
    for name, data in files.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        rows.append((name, "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(), len(data)))
    record = io.StringIO()
    csv.writer(record, lineterminator="\n").writerows([*rows, ("demo_pkg-1.0.dist-info/RECORD", "", "")])
    (info / "RECORD").write_text(record.getvalue())
    return prefix, site, info


def test_repack_verifies_files_and_recreates_record(tmp_path):
    prefix, _, _ = fake_env(tmp_path)
    output = tmp_path / "wheels"
    result = module.rebuild_environment(prefix, output)
    assert result["status"] == "verified" and len(result["packages"]) == 1
    wheel = output / result["packages"][0]["filename"]
    assert wheel.name == "demo_pkg-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as archive:
        for name, encoded, size in csv.reader(io.StringIO(archive.read("demo_pkg-1.0.dist-info/RECORD").decode())):
            if name.endswith("/RECORD"):
                continue
            data = archive.read(name)
            assert len(data) == int(size)
            assert encoded == "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    assert "demo-pkg==1.0 --hash=sha256:" in (output / "requirements.lock").read_text()


def test_real_pip_installs_rebuilt_wheel_and_generates_new_entrypoint(tmp_path):
    prefix, site, _ = fake_env(tmp_path, {"demo_pkg/bin/engine": b"#!/bin/sh\necho engine\n"})
    (site / "demo_pkg/bin/engine").chmod(0o755)
    output = tmp_path / "wheels"
    module.rebuild_environment(prefix, output)
    destination = tmp_path / "new"
    subprocess.run([sys.executable, "-m", "venv", str(destination)], check=True, capture_output=True)
    subprocess.run([str(destination / "bin/python"), "-m", "pip", "install", "--no-index", "--require-hashes", "--no-deps",
                    "--find-links", str(output), "-r", str(output / "requirements.lock")], check=True, capture_output=True)
    entry = destination / "bin/demo"
    assert str(destination) in entry.read_text().splitlines()[0]
    assert str(prefix) not in entry.read_text()
    result = subprocess.run([str(entry)], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "demo"
    installed = next(destination.glob("lib/python*/site-packages/demo_pkg/bin/engine"))
    assert subprocess.check_output([str(installed)], text=True).strip() == "engine"


def test_changed_source_is_not_repackaged(tmp_path):
    prefix, site, _ = fake_env(tmp_path)
    (site / "demo_pkg.py").write_text("bad")
    with pytest.raises(ValueError, match="RECORD"):
        module.rebuild_environment(prefix, tmp_path / "wheels")
    assert (tmp_path / "wheels/FAILED.json").exists()


@pytest.mark.parametrize("extra", [{"absolute.pth": b"/old/site-packages\n"},
    {"demo_pkg-1.0.dist-info/direct_url.json": json.dumps({"url": "file:///source", "dir_info": {"editable": True}}).encode()},
    {"editable.egg-link": b"../source"}])
def test_editable_and_absolute_pth_fail_closed(tmp_path, extra):
    prefix, _, _ = fake_env(tmp_path, extra)
    with pytest.raises(ValueError, match="editable|绝对"):
        module.rebuild_environment(prefix, tmp_path / "wheels")


def test_elf_runpath_uses_origin_or_explicit_system_only(tmp_path, monkeypatch):
    path = tmp_path / "extension.so"
    path.write_bytes(b"\x7fELF" + b"data")
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="(RUNPATH) Library runpath: [$ORIGIN/../nvidia:/usr/lib]"))
    module.validate_relocation(path, tmp_path / "old", ("/usr/lib",))
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="(RPATH) Library rpath: [/srv/shared/old/lib]"))
    with pytest.raises(ValueError, match="RPATH"):
        module.validate_relocation(path, tmp_path / "old", ("/usr/lib",))


def test_explicit_extension_requires_hash_and_abi(tmp_path, monkeypatch):
    extension = tmp_path / "extension.so"
    extension.write_bytes(b"fake native extension")
    output = tmp_path / "wheels"
    output.mkdir()
    spec = {"name": "native-extension", "version": "1.0", "tag": "cp310-cp310-linux_x86_64", "files": [
        {"source": str(extension), "target": "native_extension.so", "size_bytes": extension.stat().st_size,
         "sha256": module.sha256(extension)}]}
    row = module.rebuild_extension(spec, output, tmp_path / "old", ())
    assert row["filename"].endswith("cp310-cp310-linux_x86_64.whl")
    spec["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="指纹"):
        module.rebuild_extension(spec, output, tmp_path / "old", ())


def test_unowned_site_package_files_fail_instead_of_silent_omission(tmp_path):
    prefix, site, _ = fake_env(tmp_path)
    (site / "unregistered_cuda.so").write_bytes(b"native")
    with pytest.raises(ValueError, match="不属于任何"):
        module.rebuild_environment(prefix, tmp_path / "wheels")


def test_old_console_script_is_omitted_and_regenerated(tmp_path):
    prefix, site, info = fake_env(tmp_path)
    script = prefix / "bin/demo"
    script.parent.mkdir()
    content = ("#!" + str(prefix / "bin/python") + "\nfrom demo_pkg import main\nmain()\n").encode()
    script.write_bytes(content)
    with (info / "RECORD").open("a", newline="") as stream:
        csv.writer(stream).writerow(("../../../bin/demo", "sha256=" +
            base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode(), len(content)))
    result = module.rebuild_environment(prefix, tmp_path / "wheels")
    with zipfile.ZipFile(tmp_path / "wheels" / result["packages"][0]["filename"]) as archive:
        assert not any(name.endswith("scripts/demo") for name in archive.namelist())
        assert "demo_pkg-1.0.dist-info/entry_points.txt" in archive.namelist()


def test_explicit_manifest_can_package_unregistered_extension(tmp_path):
    prefix, site, _ = fake_env(tmp_path)
    extension = site / "native_extension.so"
    extension.write_bytes(b"synthetic no GPU extension")
    spec = {"name": "native-extension", "version": "1.0", "tag": "cp310-cp310-linux_x86_64", "files": [
        {"source": str(extension), "target": "native_extension.so", "size_bytes": extension.stat().st_size,
         "sha256": module.sha256(extension)}]}
    result = module.rebuild_environment(prefix, tmp_path / "wheels", [spec])
    assert len(result["packages"]) == 2
    assert result["packages"][1]["source"] == "explicit-extension-manifest"


def test_official_empty_runpath_entry_keeps_native_bytes(tmp_path, monkeypatch):
    path = tmp_path / "extension.so"
    original = b"\x7fELF" + b"unchanged official CUDA library"
    path.write_bytes(original)
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="(RUNPATH) Library runpath: [$ORIGIN:]"))
    module.validate_relocation(path, tmp_path / "old", ())
    assert path.read_bytes() == original


def test_binary_model_pth_inside_package_is_not_a_site_path_hook(tmp_path):
    prefix, _, _ = fake_env(tmp_path, {"demo_pkg/fixtures/model.pth": b"\x80\x02binary model fixture"})
    result = module.rebuild_environment(prefix, tmp_path / "wheels")
    assert result["status"] == "verified"


def test_implicit_post_version_uses_pep440_filename_but_preserves_metadata_version():
    filename, name, version = module.wheel_filename("Name: thop\nVersion: 0.1.1-2209072238\n", "Tag: py3-none-any\n")
    assert filename == "thop-0.1.1.post2209072238-py3-none-any.whl"
    assert name == "thop" and version == "0.1.1-2209072238"


def test_real_pip_resolves_implicit_post_requirement_without_changing_package_version(tmp_path):
    prefix, _, _ = fake_env(tmp_path, {"demo_pkg-1.0.dist-info/METADATA":
        b"Metadata-Version: 2.1\nName: demo-pkg\nVersion: 1.0-2209072238\n"})
    output = tmp_path / "wheels"
    module.rebuild_environment(prefix, output)
    destination = tmp_path / "new"
    subprocess.run([sys.executable, "-m", "venv", str(destination)], check=True, capture_output=True)
    subprocess.run([str(destination / "bin/python"), "-m", "pip", "install", "--no-index", "--require-hashes", "--no-deps",
                    "--find-links", str(output), "-r", str(output / "requirements.lock")], check=True, capture_output=True)
    result = subprocess.run([str(destination / "bin/python"), "-c",
                             "import importlib.metadata;print(importlib.metadata.version('demo-pkg'))"],
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "1.0-2209072238"
