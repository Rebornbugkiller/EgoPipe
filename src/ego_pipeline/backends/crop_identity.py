"""独立 WiLoR 裁切候选：零半径恒等转换与可选正半径输出数组复用。"""

from __future__ import annotations

import ast
import importlib.metadata
import inspect
import math
import threading
import time
from collections import Counter

import numpy as np

from .crop_memory import (
    OFFICIAL_GETITEM_AST_SHA256,
    CropMemoryAuditError,
    _function_tree,
    function_ast_sha256,
    readonly_dataset_candidate,
)
from .crop_roi import audit_filters, file_hash

# 来自 2026-09-30 已完成 CPU/GPU 逐字节关卡的节点环境，不能由配置放宽。
AUDITED_INPLACE_RUNTIME = {
    "skimage_version": "0.24.0", "scipy_version": "1.13.1", "numpy_version": "1.23.5",
    "gaussian_signature": "(image, sigma=1, output=<DEPRECATED>, mode='nearest', cval=0, "
                          "preserve_range=False, truncate=4.0, *, channel_axis=None, out=None)",
    "nd_image_extension_sha256": "3d75f11c8adb99e92333682a70377830b1bbb0d15b44eff36e869f479ed7893b",
    "ni_support_module_sha256": "acee6286e1310b2374a3998552a535724837a69ad33e98fc6b51197c821dc2a6",
    "filters_module_sha256": "66ac2d51c9a4d9454b9d077bd60770403f176cb1d85d462429044d9748852572",
    "distribution_versions": {"scikit-image": "0.24.0", "scipy": "1.13.1", "numpy": "1.23.5"},
}


def inplace_runtime_sources(gaussian):
    import scipy
    import scipy.ndimage._nd_image as nd_image
    import skimage
    from scipy.ndimage import _filters, _ni_support

    return {
        "skimage_version": skimage.__version__, "scipy_version": scipy.__version__,
        "numpy_version": np.__version__, "gaussian_signature": str(inspect.signature(gaussian)),
        "nd_image_extension_sha256": file_hash(nd_image.__file__),
        "ni_support_module_sha256": file_hash(_ni_support.__file__),
        "filters_module_sha256": file_hash(_filters.__file__),
        "distribution_versions": {name: importlib.metadata.version(name)
                                  for name in ("scikit-image", "scipy", "numpy")},
    }


def audit_inplace_runtime(gaussian):
    actual = inplace_runtime_sources(gaussian)
    if actual != AUDITED_INPLACE_RUNTIME:
        raise CropMemoryAuditError("正半径数组复用的 NumPy/SciPy 编译扩展或运行环境未通过审核")
    return actual


class IdentityStatistics:
    def __init__(self):
        self._lock = threading.Lock()
        self._values = Counter({
            "calls": 0,
            "identity_calls": 0,
            "inplace_calls": 0,
            "gaussian_calls": 0,
            "fallback_calls": 0,
            "identity_conversion_seconds": 0.0,
            "positive_conversion_seconds": 0.0,
            "positive_filter_seconds": 0.0,
            "gaussian_seconds": 0.0,
            "warp_seconds": 0.0,
            "tensor_seconds": 0.0,
            "wall_seconds": 0.0,
        })

    def record(self, **values):
        with self._lock:
            self._values.update(values)

    def snapshot(self):
        with self._lock:
            return dict(self._values)


def identity_gaussian(image, *, sigma, channel_axis, preserve_range, gaussian, statistics, inplace=False, workspace=None):
    """仅对审核过的输入做 uint8 -> float64 恒等转换，其他情况走原函数。"""
    started = time.perf_counter()
    valid_input = (type(image) is np.ndarray and image.dtype == np.uint8
                   and image.ndim == 3 and image.shape[2] == 3
                   and image.flags.c_contiguous and channel_axis == 2
                   and preserve_range is True)
    valid_sigma = isinstance(sigma, (float, np.floating)) and math.isfinite(float(sigma))
    scaled_radius = 4.0 * float(sigma) + 0.5 if valid_sigma and sigma >= 0 else math.inf
    radius = int(scaled_radius) if math.isfinite(scaled_radius) else None
    if valid_input and radius == 0:
        conversion_started = time.perf_counter()
        result = workspace.cast(image) if workspace else image.astype(np.float64, copy=True)
        conversion_seconds = time.perf_counter() - conversion_started
        statistics.record(calls=1, identity_calls=1,
                          identity_conversion_seconds=conversion_seconds,
                          wall_seconds=time.perf_counter() - started)
        return result

    if inplace and valid_input and radius is not None and radius > 0:
        conversion_started = time.perf_counter()
        working = workspace.cast(image) if workspace else image.astype(np.float64, copy=True)
        conversion_seconds = time.perf_counter() - conversion_started
        gaussian_started = time.perf_counter()
        try:
            result = gaussian(working, out=working, sigma=sigma, channel_axis=channel_axis,
                              preserve_range=preserve_range)
            if result is not working:
                raise CropMemoryAuditError("原 Gaussian 未返回传入的 out 数组，拒绝正半径复用候选")
            return result
        finally:
            filter_seconds = time.perf_counter() - gaussian_started
            statistics.record(calls=1, inplace_calls=1, gaussian_calls=1,
                              positive_conversion_seconds=conversion_seconds,
                              positive_filter_seconds=filter_seconds,
                              gaussian_seconds=conversion_seconds + filter_seconds,
                              wall_seconds=time.perf_counter() - started)

    gaussian_started = time.perf_counter()
    try:
        return gaussian(image, sigma=sigma, channel_axis=channel_axis, preserve_range=preserve_range)
    finally:
        statistics.record(calls=1, gaussian_calls=1, fallback_calls=int(not valid_input or radius is None),
                          gaussian_seconds=time.perf_counter() - gaussian_started,
                          wall_seconds=time.perf_counter() - started)


def identity_dataset_candidate(dataset_class: type, expected_filter_sources: dict, *, inplace=False, workspace=False):
    """克隆已锁定的官方 getitem，只替换其中唯一的 Gaussian 调用。"""
    _, original_audit = readonly_dataset_candidate(dataset_class)
    original = dataset_class.__getitem__
    if function_ast_sha256(original) != OFFICIAL_GETITEM_AST_SHA256:
        raise CropMemoryAuditError("官方 getitem AST 不匹配")
    namespace = dict(original.__globals__)
    gaussian, cv2 = namespace["gaussian"], namespace["cv2"]
    filter_audit = audit_filters(gaussian, cv2, expected_filter_sources)
    if type(inplace) is not bool:
        raise CropMemoryAuditError("inplace 必须为布尔值")
    inplace_audit = audit_inplace_runtime(gaussian) if inplace else None
    if type(workspace) is not bool or (workspace and not inplace):
        raise CropMemoryAuditError("工作区复用需要启用正半径数组复用，且开关必须是布尔值")
    statistics = IdentityStatistics()
    pool = None
    if workspace:
        from .crop_workspace import CropWorkspace
        pool = CropWorkspace(statistics)
    original_warp = namespace["generate_image_patch_cv2"]
    original_tensor = namespace["convert_cvimg_to_tensor"]

    def filtered(image, *, sigma, channel_axis, preserve_range):
        return identity_gaussian(image, sigma=sigma, channel_axis=channel_axis,
                                 preserve_range=preserve_range, gaussian=gaussian,
                                 statistics=statistics, inplace=inplace, workspace=pool)

    def timed_warp(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original_warp(*args, **kwargs)
        finally:
            statistics.record(warp_seconds=time.perf_counter() - started)

    def timed_tensor(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original_tensor(*args, **kwargs)
        finally:
            statistics.record(tensor_seconds=time.perf_counter() - started)

    tree = _function_tree(original)
    expected_call = ast.parse(
        "gaussian(cvimg, sigma=(downsampling_factor-1)/2, channel_axis=2, preserve_range=True)",
        mode="eval",
    ).body
    replacements = Counter()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and ast.dump(node, include_attributes=False)
                == ast.dump(expected_call, include_attributes=False)):
            node.func = ast.Name(id="_ego_identity_gaussian", ctx=ast.Load())
            replacements["gaussian"] += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "generate_image_patch_cv2":
                node.func.id = "_ego_timed_warp"
                replacements["warp"] += 1
            elif node.func.id == "convert_cvimg_to_tensor":
                node.func.id = "_ego_timed_tensor"
                replacements["tensor"] += 1
    if any(replacements[name] != 1 for name in ("gaussian", "warp", "tensor")):
        raise CropMemoryAuditError("官方 Gaussian/warp/转张量调用不是各恰好一处")
    ast.fix_missing_locations(tree)
    namespace["_ego_identity_gaussian"] = filtered
    namespace["_ego_timed_warp"] = timed_warp
    namespace["_ego_timed_tensor"] = timed_tensor
    exec(compile(tree, "<crop_identity:official_getitem>", "exec"), namespace)
    candidate = namespace[original.__name__]
    candidate.__defaults__, candidate.__kwdefaults__ = original.__defaults__, original.__kwdefaults__
    new_class = type("CertifiedIdentityViTDetDataset", (dataset_class,),
                     {"__getitem__": candidate, "__module__": __name__})
    source_only = {key: value for key, value in original_audit.items() if "sha256" in key}
    audit = {
        "candidate": "certified-gaussian-identity-v1",
        "default_enabled": False,
        "official_source": source_only,
        "filter_sources": filter_audit,
        "radius_zero_fastpath": "uint8_to_float64_identity",
        "fallback_is_reported": True,
        "unchanged": ["full-frame copy", "nonzero-radius Gaussian", "sigma", "warp",
                      "coordinates", "flip", "normalization", "batch/model"],
    }
    if inplace:
        audit.update(candidate="certified-gaussian-inplace-v1", inplace_runtime=inplace_audit,
                     positive_radius_fastpath="float64_working_array_as_out",
                     gaussian_timing_includes_positive_conversion=True)
        audit["unchanged"] = [item for item in audit["unchanged"] if item != "nonzero-radius Gaussian"]
    if pool is not None:
        new_class = pool.wrap(new_class)
        audit.update(workspace_reuse=True, workspace_max_bytes_per_thread=pool.max_bytes,
                     workspace_scope="one getitem lease per thread; result alias rejected")
    return new_class, audit, statistics
