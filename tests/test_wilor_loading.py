"""保护真实上游模型加载路径及失败后重新加载行为。"""

from types import SimpleNamespace

import pytest

from ego_pipeline.backends import wilor
from ego_pipeline.backends.common import BackendError


class Node(dict):
    def __getattr__(self, key):
        return self[key]

    def __setattr__(self, key, value):
        self[key] = value


def setup_backend(tmp_path, monkeypatch, *, detector_failures=0):
    paths = {name: tmp_path / name for name in ("weights", "detector_weights", "model_config")}
    for path in paths.values():
        path.write_bytes(b"test-only")
    mano = tmp_path / "mano-data"
    (mano / "nested").mkdir(parents=True)
    (mano / "nested" / "MANO_RIGHT.pkl").write_bytes(b"test-only")
    (mano / "mano_mean_params.npz").write_bytes(b"test-only")
    cfg = SimpleNamespace(
        MODEL=Node(BACKBONE=Node(TYPE="vit", PRETRAINED_WEIGHTS="must-not-load"), IMAGE_SIZE=256),
        MANO=Node(),
        defrost=lambda: None,
        freeze=lambda: None,
    )
    counts = {"model": 0, "detector": 0}

    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    def load(*args, **kwargs):
        counts["model"] += 1
        assert kwargs["init_renderer"] is False
        return Model()

    def detector(*args):
        counts["detector"] += 1
        if counts["detector"] <= detector_failures:
            raise RuntimeError("模拟检测器加载失败")
        return Model()

    modules = {
        "wilor.configs": SimpleNamespace(get_config=lambda *args, **kwargs: cfg),
        "wilor.models": SimpleNamespace(WiLoR=SimpleNamespace(load_from_checkpoint=load)),
        "ultralytics": SimpleNamespace(YOLO=detector),
    }
    monkeypatch.setattr(wilor, "dependency", modules.__getitem__)
    backend = wilor.WiLoRBackend({**{key: str(value) for key, value in paths.items()}, "mano_dir": str(mano)})
    return backend, cfg, counts, mano


def test_wilor_model_path_points_to_actual_nested_mano_file(tmp_path, monkeypatch):
    backend, cfg, counts, mano = setup_backend(tmp_path, monkeypatch)
    backend._load()
    assert cfg.MANO.MODEL_PATH == str(mano / "nested")
    assert "PRETRAINED_WEIGHTS" not in cfg.MODEL.BACKBONE
    assert cfg.MODEL.BBOX_SHAPE == [192, 256]
    backend._load()
    assert counts == {"model": 1, "detector": 1}


def test_wilor_failed_detector_does_not_leave_partial_resident_model(tmp_path, monkeypatch):
    backend, _, counts, _ = setup_backend(tmp_path, monkeypatch, detector_failures=1)
    with pytest.raises(RuntimeError, match="检测器"):
        backend._load()
    assert backend.model is None and backend.detector is None and backend.model_config is None
    backend._load()
    assert backend.model is not None and backend.detector is not None
    assert counts == {"model": 2, "detector": 2}


def test_wilor_rejects_ambiguous_mano_assets(tmp_path, monkeypatch):
    backend, _, counts, mano = setup_backend(tmp_path, monkeypatch)
    (mano / "MANO_RIGHT.pkl").write_bytes(b"different-test-asset")
    with pytest.raises(BackendError, match="多个"):
        backend._load()
    assert counts == {"model": 0, "detector": 0}
