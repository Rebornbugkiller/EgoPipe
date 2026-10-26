"""Ray 启动前检查 socket 路径；不导入或启动 Ray。"""
import json

import pytest

from ego_pipeline.config import load_config


def settings(tmp_path, **overrides):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"executor": "ray", **overrides}))
    return path


def test_long_ray_root_is_rejected_before_any_runtime_directory_is_created(tmp_path):
    directory = tmp_path / "nested" / ("a" * 80)
    with pytest.raises(ValueError, match="ray_temp_dir.*107"):
        load_config(settings(tmp_path, ray_temp_dir=str(directory)))
    assert not directory.exists()


def test_explicit_short_ray_root_is_kept_without_silent_rewrite(tmp_path):
    directory = "/mnt/data1/egoqc-v2-ray"
    assert load_config(settings(tmp_path, ray_temp_dir=directory))["ray_temp_dir"] == directory


def test_socket_budget_counts_utf8_bytes(tmp_path):
    with pytest.raises(ValueError, match="107"):
        load_config(settings(tmp_path, ray_temp_dir="/tmp/" + "路" * 20))


@pytest.mark.parametrize("directory", ["relative/ray", "", 123])
def test_local_ray_requires_explicit_absolute_temp_path(tmp_path, directory):
    with pytest.raises(ValueError, match="ray_temp_dir"):
        load_config(settings(tmp_path, ray_temp_dir=directory))


def test_existing_remote_ray_does_not_validate_unused_local_temp_root(tmp_path):
    config = load_config(settings(tmp_path, ray_address="auto", ray_temp_dir="/" + "a" * 200))
    assert config["ray_address"] == "auto"
