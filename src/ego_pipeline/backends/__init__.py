"""模型适配器工厂。导入核心包不会导入 Torch、模型代码或下载权重。"""

from __future__ import annotations

from typing import Any


def get_backend(name: str, config: dict[str, Any] | None = None):
    config = dict(config or {})
    if name == "command":
        from .command import CommandBackend

        return CommandBackend(config)
    if name == "resident_command":
        from .resident import ResidentCommandBackend

        return ResidentCommandBackend(config)
    if name == "geocalib":
        from .geocalib import GeoCalibBackend

        return GeoCalibBackend(config)
    if name in {"droid", "droid_slam"}:
        from .droid import DroidBackend

        return DroidBackend(config)
    if name == "wilor":
        from .wilor import WiLoRBackend

        return WiLoRBackend(config)
    if name == "orb_slam3":
        from .orb import OrbSlam3Backend

        return OrbSlam3Backend(config)
    raise ValueError(f"未知模型后端：{name}；可选 geocalib、droid、wilor、orb_slam3、command、resident_command")


__all__ = ["get_backend"]
