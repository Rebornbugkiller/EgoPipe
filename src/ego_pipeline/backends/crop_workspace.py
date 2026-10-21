"""每个裁切线程独占的有界 float64 工作区；只在完整 getitem 内复用。"""
from __future__ import annotations

import threading

import numpy as np

from .crop_memory import CropMemoryAuditError


class CropWorkspace:
    def __init__(self, statistics, max_bytes=128 * 1024**2):
        self.local = threading.local()
        self.statistics = statistics
        self.max_bytes = max_bytes

    def cast(self, image):
        if not getattr(self.local, "active", False) or getattr(self.local, "used", False):
            raise CropMemoryAuditError("裁切工作区必须在 getitem 内独占使用一次")
        self.local.used = True
        if (type(image) is not np.ndarray or image.dtype != np.uint8
                or not image.flags.c_contiguous):
            raise CropMemoryAuditError("裁切工作区只接受连续 uint8 图像")
        if image.size * 8 > self.max_bytes:
            self.local.buffer = None
            self.statistics.record(workspace_fallback_calls=1)
            return image.astype(np.float64, copy=True)
        out = getattr(self.local, "buffer", None)
        allocate = out is None or out.shape != image.shape
        if allocate:
            self.local.buffer = out = np.empty(image.shape, dtype=np.float64)
        np.copyto(out, image, casting="safe")
        self.statistics.record(workspace_allocations=int(allocate), workspace_reuses=int(not allocate))
        return out

    def wrap(self, dataset_class):
        original = dataset_class.__getitem__
        owner = self

        def leased(dataset, index):
            if getattr(owner.local, "active", False):
                raise CropMemoryAuditError("裁切工作区不支持递归租约")
            owner.local.active = True
            owner.local.used = False
            try:
                item = original(dataset, index)
                buffer = getattr(owner.local, "buffer", None)

                def check(value):
                    if isinstance(value, dict):
                        for member in value.values():
                            check(member)
                    elif isinstance(value, (list, tuple)):
                        for member in value:
                            check(member)
                    elif (isinstance(value, np.ndarray) and buffer is not None
                          and np.shares_memory(value, buffer)):
                        raise CropMemoryAuditError("Dataset 结果引用裁切工作区，拒绝复用")

                check(item)
                return item
            finally:
                owner.local.active = False

        return type("LeasedWorkspaceDataset", (dataset_class,),
                    {"__getitem__": leased, "__module__": __name__})
