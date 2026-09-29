from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from rebuild_installed_wheels import write_wheel  # noqa: E402

SPEC = importlib.util.spec_from_file_location("audit_localized_env", Path(__file__).parents[1] / "scripts/audit_localized_environment.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_installed_content_matches_frozen_wheel_and_tampering_fails(tmp_path):
    root = tmp_path / "assets"
    wheelhouse = root / "wheelhouses/core"
    wheelhouse.mkdir(parents=True)
    site = root / "envs/core/lib/python3.10/site-packages"
    site.mkdir(parents=True)
    files = {"demo.py": b"answer = 42\n", "demo_native.so": b"immutable native bytes"}
    for name, content in files.items():
        (site / name).write_bytes(content)
    write_wheel(wheelhouse / "demo-1-py3-none-any.whl", files, "demo-1.dist-info/RECORD")
    (root / "deployment.json").write_text(json.dumps({"status": "verified", "environments": [{"name": "core"}]}))
    result = module.audit(root)
    assert result["status"] == "verified" and result["gpu_calls"] == 0
    assert result["environments"][0]["verified_files"] == 2
    (site / "demo.py").write_bytes(b"answer = 41\n")
    with pytest.raises(ValueError, match="hash"):
        module.audit(root)
