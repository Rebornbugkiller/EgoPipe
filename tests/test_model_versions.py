import pytest

from ego_pipeline.model_versions import freeze_model_versions


def test_weights_and_uncommitted_upstream_code_change_version(tmp_path):
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"first-checkpoint")
    repo = tmp_path / "model"
    repo.mkdir()
    source = repo / "inference.py"
    source.write_text("VALUE = 1\n")
    ignored = repo / "runs"
    ignored.mkdir()
    (ignored / "output.py").write_text("unrelated")
    config = {"hands": {"backend": "wilor", "weights": str(weights), "repo_path": str(repo)}}
    first = freeze_model_versions(config)
    weights.write_bytes(b"second-checkpoint")
    second = freeze_model_versions(config)
    assert first["hands"]["asset_fingerprints"]["weights"] != second["hands"]["asset_fingerprints"]["weights"]
    source.write_text("VALUE = 2\n")
    third = freeze_model_versions(config)
    assert (
        second["hands"]["asset_fingerprints"]["source_tree"]
        != third["hands"]["asset_fingerprints"]["source_tree"]
    )
    (ignored / "output.py").write_text("changed but still unrelated")
    assert freeze_model_versions(config) == third
    assert "asset_fingerprints" not in config["hands"]


@pytest.mark.parametrize("backend", ["vllm", "command"])
def test_external_models_require_immutable_revision(backend):
    with pytest.raises(ValueError, match="model_revision"):
        freeze_model_versions({"caption": {"backend": backend}})
