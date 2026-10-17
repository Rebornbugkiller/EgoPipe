"""发布必须排除私有文件，固定入口不得被调用者的旧 PYTHONPATH 带偏。"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("package_release", ROOT / "scripts/package_release.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def make_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    package = source / "src/ego_pipeline"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "__main__.py").write_text(
        "import json, os\nprint(json.dumps({'file': __file__, 'cwd': os.getcwd()}))\n"
    )
    (source / ".gitignore").write_text("scripts/private.py\n")
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(["git", "-C", str(source), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "test: 初始化发布用例"], check=True)
    (source / "scripts").mkdir()
    (source / "scripts/private.py").write_text("private = True\n")
    (source / "scripts/public.py").write_text("public = True\n")
    return source


def test_release_excludes_ignored_files_and_refuses_overwrite(tmp_path):
    source = make_source(tmp_path)
    output = tmp_path / "releases/first"
    metadata = MODULE.package(source, output)
    assert "scripts/public.py" in metadata["files"]
    assert "scripts/private.py" not in metadata["files"]
    assert not (output / "scripts/private.py").exists()
    before = (output / "release-metadata.json").read_bytes()
    with pytest.raises(ValueError, match="禁止覆盖"):
        MODULE.package(source, output)
    assert (output / "release-metadata.json").read_bytes() == before


def test_release_rejects_symlink_to_external_file(tmp_path):
    source = make_source(tmp_path)
    external = tmp_path / "private.py"
    external.write_text("private = True\n")
    (source / "scripts/public.py").unlink()
    (source / "scripts/public.py").symlink_to(external)
    output = tmp_path / "releases/first"
    with pytest.raises(ValueError, match="普通文件"):
        MODULE.package(source, output)
    assert not output.exists()


@pytest.mark.parametrize("alias", ["parent_traversal", "symlink_parent"])
def test_release_cannot_write_into_source_through_path_alias(tmp_path, alias):
    source = make_source(tmp_path)
    if alias == "parent_traversal":
        (source / "releases").mkdir()
        output = source / "releases/../src/nested-release"
    else:
        link = tmp_path / "source-alias"
        link.symlink_to(source / "src", target_is_directory=True)
        output = link / "nested-release"
    with pytest.raises(ValueError, match="不能位于源码"):
        MODULE.package(source, output)
    assert not (source / "src/nested-release").exists()


def test_launcher_ignores_callers_old_source_path(tmp_path):
    source = make_source(tmp_path)
    output = tmp_path / "releases/first"
    MODULE.package(source, output)
    env = {**os.environ, "PYTHONPATH": str(source / "src"), "EGO_PYTHON": sys.executable}
    result = subprocess.run(["bash", str(ROOT / "deploy/run_release.sh"), str(output)],
                            cwd=source, env=env, text=True, capture_output=True, check=True)
    actual = json.loads(result.stdout)
    assert Path(actual["file"]).resolve() == output / "src/ego_pipeline/__main__.py"
    assert Path(actual["cwd"]).resolve() == output
