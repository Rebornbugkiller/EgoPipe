"""独立 CPU 候选：只滤波 warp 支持域及严格 halo；默认后端不会导入它。

矩形估计不作为精确性证明。每只手先用同尺寸 float64 的 0/1 支持域图，
调用原官方 warp，验证矩形外没有非零双线性权重；失败则明确计数并回退全幅。
正式裁切仍使用原图尺寸、原坐标、原矩阵、原 flip 与 BORDER_CONSTANT。
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import math
import threading
import time
from collections import Counter
from pathlib import Path
from types import FunctionType

import numpy as np

from .crop_memory import (
    OFFICIAL_GETITEM_AST_SHA256,
    CropMemoryAuditError,
    _function_tree,
    function_ast_sha256,
    readonly_dataset_candidate,
)

# 此模块与审核过的冻结上游源码保持一致；改动前需要重新核对实现。
AUDITED_FILTER_SOURCES = {
    "gaussian_wrapper_file_sha256": "d5df63af9b2ffc58e27e02698eba41d0568a5205a9adcfa15a34959339cf9d94",
    "gaussian_unwrapped_file_sha256": "48e555937c931b1a2894232664636f3edfc3b4201be138c5e607db6f9aa83add",
    "scipy_filters_file_sha256": "66ac2d51c9a4d9454b9d077bd60770403f176cb1d85d462429044d9748852572",
    "cv2_version": "4.11.0", "skimage_version": "0.24.0", "scipy_version": "1.13.1",
}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def filter_sources(gaussian, cv2):
    import scipy
    import skimage
    from scipy.ndimage import _filters

    return {
        "gaussian_wrapper_file_sha256": file_hash(inspect.getsourcefile(gaussian)),
        "gaussian_unwrapped_file_sha256": file_hash(inspect.getsourcefile(inspect.unwrap(gaussian))),
        "scipy_filters_file_sha256": file_hash(inspect.getsourcefile(_filters.gaussian_filter1d)),
        "cv2_version": cv2.__version__,
        "skimage_version": skimage.__version__, "scipy_version": scipy.__version__,
    }


def normalized_filter_audit(value):
    """接受节点只读函数审计导出，或同等的紧凑摘要；不能借配置允许未知版本。"""
    if "skimage_gaussian" in value:
        value = {"gaussian_wrapper_file_sha256": value["skimage_gaussian"]["sha256"],
                 # 原节点导出只记 wrapper 文件；真正 filters.py 由第二次只读审核单独锁定。
                 # 不能用随运行变化的哈希补值；下面还会核验实际 unwrap 文件等于此常量。
                 "gaussian_unwrapped_file_sha256": value.get("skimage_gaussian_unwrapped", {}).get(
                     "sha256", AUDITED_FILTER_SOURCES["gaussian_unwrapped_file_sha256"]),
                 "scipy_filters_file_sha256": value["scipy_gaussian_filter1d"]["sha256"],
                 "cv2_version": value["opencv_version"], "skimage_version": value["skimage_version"],
                 "scipy_version": value["scipy_version"]}
    if value != AUDITED_FILTER_SOURCES:
        raise CropMemoryAuditError("传入滤波源版本尚未审核，不能由运行配置放宽源码锁定")
    return dict(value)


def audit_filters(gaussian, cv2, expected):
    from scipy.ndimage import _filters

    expected = normalized_filter_audit(expected)
    actual = filter_sources(gaussian, cv2)
    if set(expected) != set(actual) or actual != expected:
        raise CropMemoryAuditError("Gaussian/SciPy/OpenCV 审核版本不匹配；拒绝 ROI 候选")
    signature = inspect.signature(gaussian)
    if (signature.parameters["mode"].default != "nearest"
            or signature.parameters["truncate"].default != 4.0):
        raise CropMemoryAuditError("官方 Gaussian 默认边界或 truncate 不符合已审核条件")
    source = ast.parse(inspect.getsource(_filters.gaussian_filter1d))
    for expected_line in ("sd = float(sigma)", "lw = int(truncate * sd + 0.5)"):
        target = ast.dump(ast.parse(expected_line).body[0], include_attributes=False)
        if not any(ast.dump(node, include_attributes=False) == target for node in ast.walk(source)):
            raise CropMemoryAuditError("SciPy 的实际 Gaussian radius 计算未通过结构核验")
    if cv2.INTER_LINEAR != 1 or cv2.BORDER_CONSTANT != 0:
        raise CropMemoryAuditError("OpenCV 插值/边界常量不符合预期")
    return actual


class RoiStatistics:
    def __init__(self):
        self.lock = threading.Lock()
        self.values = Counter()

    def record(self, **values):
        with self.lock:
            self.values.update(values)

    def snapshot(self):
        with self.lock:
            return dict(self.values)


def proposed_rectangle(inverse, width, height, patch_width, patch_height, flip):
    """逆映射角点给出待验证范围；两像素外扩不是精确性依据，必须通过后续 mask。"""
    corners = np.array([[0., 0., 1.], [patch_width - 1., 0., 1.],
                        [0., patch_height - 1., 1.], [patch_width - 1., patch_height - 1., 1.]])
    positions = corners @ np.asarray(inverse, dtype=np.float64).T
    if positions.shape != (4, 2) or not np.isfinite(positions).all():
        raise CropMemoryAuditError("ROI 逆变换无效")
    x0, y0 = [math.floor(value) - 2 for value in positions.min(axis=0)]
    x1, y1 = [math.ceil(value) + 3 for value in positions.max(axis=0)]
    if flip:
        x0, x1 = width - x1, width - x0
    return (max(0, min(width, x0)), max(0, min(height, y0)),
            max(0, min(width, x1)), max(0, min(height, y1)))


def gaussian_for_patch(image, *, sigma, channel_axis, preserve_range, center_x, center_y,
                       bbox_size, patch_width, patch_height, flip,
                       gaussian, patcher, transform, cv2, statistics):
    started = time.perf_counter()
    if (type(image) is not np.ndarray or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or not image.flags.c_contiguous
            or channel_axis != 2 or preserve_range is not True):
        raise CropMemoryAuditError("ROI 候选只接受连续三通道 uint8、channel_axis=2、preserve_range=True")
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0:
        raise CropMemoryAuditError("ROI Gaussian sigma 必须是正有限数")
    # 已在构造时核验 SciPy 源码；不能用 Python round() 的偶数舍入代替该式。
    radius = int(4.0 * sigma + 0.5)
    height, width = image.shape[:2]
    if not 1 <= patch_width == patch_height <= 512 or max(width, height) >= 32767:
        raise CropMemoryAuditError("ROI 候选只审核了不超过512的方形输出及小于32767的原图")
    args = (center_x, center_y, bbox_size, bbox_size, patch_width, patch_height, flip, 1.0, 0)
    matrix = transform(width - center_x - 1 if flip else center_x, center_y,
                       bbox_size, bbox_size, patch_width, patch_height, 1.0, 0)
    inverse = cv2.invertAffineTransform(matrix)
    rectangle = proposed_rectangle(inverse, width, height, patch_width, patch_height, flip)
    x0, y0, x1, y1 = rectangle
    statistics.record(calls=1, full_frame_pixels=height * width, gaussian_radius_sum=radius)

    # 半径为 0 时 SciPy 的核只有一个权重 1，Gaussian 的结果就是
    # skimage 先做的 uint8 -> float64 转换。此时不需要支持域 mask，
    # 也不需要再进一次 SciPy；后面的正式 warp 仍使用原图坐标和原矩阵。
    if radius == 0:
        result = image.astype(np.float64, copy=True)
        statistics.record(
            identity_calls=1,
            identity_conversion_pixels=height * width,
            wall_seconds=time.perf_counter() - started,
        )
        return result

    def fallback(reason):
        statistics.record(fallback_calls=1, **{f"fallback_{reason}": 1})
        result = gaussian(image, sigma=sigma, channel_axis=channel_axis, preserve_range=preserve_range)
        statistics.record(wall_seconds=time.perf_counter() - started, filtered_pixels=height * width)
        return result

    # 同通道/同dtype/同矩阵、同flip、同border，避免uint8把微小外部权重舍入为0。
    output = np.ones(image.shape, dtype=np.float64)
    output[y0:y1, x0:x1] = 0
    mask_started = time.perf_counter()
    support, observed_matrix = patcher(output, *args, border_mode=cv2.BORDER_CONSTANT)
    statistics.record(support_check_seconds=time.perf_counter() - mask_started)
    if (support.dtype != np.float64 or support.shape != (int(patch_height), int(patch_width), 3)
            or not np.isfinite(support).all() or not np.array_equal(observed_matrix, matrix)):
        return fallback("unsupported_warp")
    if np.any(support != 0):
        return fallback("outside_support")
    # 支持域之外全部初始化为0，绝不让未初始化内存参与正式warp。
    output.fill(0)
    if x0 < x1 and y0 < y1:
        hx0, hy0, hx1, hy1 = max(0, x0 - radius), max(0, y0 - radius), min(width, x1 + radius), min(height, y1 + radius)
        local = gaussian(image[hy0:hy1, hx0:hx1], sigma=sigma, channel_axis=channel_axis,
                         preserve_range=preserve_range)
        if local.dtype != np.float64 or local.shape != (hy1 - hy0, hx1 - hx0, 3):
            raise CropMemoryAuditError("ROI Gaussian 输出类型/形状改变，拒绝候选")
        output[y0:y1, x0:x1] = local[y0 - hy0:y1 - hy0, x0 - hx0:x1 - hx0]
        statistics.record(filtered_pixels=(hy1 - hy0) * (hx1 - hx0))
    statistics.record(roi_calls=1, support_pixels=max(0, y1 - y0) * max(0, x1 - x0),
                      wall_seconds=time.perf_counter() - started)
    return output


def roi_dataset_candidate(dataset_class: type, expected_filter_sources: dict):
    """只克隆已锁定 getitem 中 Gaussian 调用；不移除copy、不改正式warp或官方全局。"""
    _, original_audit = readonly_dataset_candidate(dataset_class)
    original = dataset_class.__getitem__
    if function_ast_sha256(original) != OFFICIAL_GETITEM_AST_SHA256:
        raise CropMemoryAuditError("官方 getitem AST 不匹配")
    namespace = dict(original.__globals__)
    gaussian, patcher, cv2 = namespace["gaussian"], namespace["generate_image_patch_cv2"], namespace["cv2"]
    transform = patcher.__globals__.get("gen_trans_from_patch_cv")
    if not isinstance(transform, FunctionType) or file_hash(inspect.getsourcefile(transform)) != original_audit["utils_sha256"]:
        raise CropMemoryAuditError("官方仿射矩阵函数来源不匹配")
    filter_audit = audit_filters(gaussian, cv2, expected_filter_sources)
    statistics = RoiStatistics()

    def filtered(image, **kwargs):
        return gaussian_for_patch(image, **kwargs, gaussian=gaussian, patcher=patcher, transform=transform,
                                  cv2=cv2, statistics=statistics)

    tree = _function_tree(original)
    expected_call = ast.parse("gaussian(cvimg, sigma=(downsampling_factor-1)/2, channel_axis=2, preserve_range=True)", mode="eval").body
    replacements = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.dump(node, include_attributes=False) == ast.dump(expected_call, include_attributes=False):
            node.func = ast.Name(id="_ego_roi_gaussian", ctx=ast.Load())
            for name in ("center_x", "center_y", "bbox_size", "patch_width", "patch_height", "flip"):
                node.keywords.append(ast.keyword(arg=name, value=ast.Name(id=name, ctx=ast.Load())))
            replacements += 1
    if replacements != 1:
        raise CropMemoryAuditError("官方 Gaussian 调用不是恰好一处")
    ast.fix_missing_locations(tree)
    namespace["_ego_roi_gaussian"] = filtered
    exec(compile(tree, "<crop_roi:official_getitem>", "exec"), namespace)
    candidate = namespace[original.__name__]
    candidate.__defaults__, candidate.__kwdefaults__ = original.__defaults__, original.__kwdefaults__
    new_class = type("CertifiedRoiViTDetDataset", (dataset_class,), {"__getitem__": candidate, "__module__": __name__})
    source_only = {key: value for key, value in original_audit.items() if "sha256" in key}
    return new_class, {"candidate": "certified-gaussian-roi-v2", "default_enabled": False,
                       "official_source": source_only, "filter_sources": filter_audit,
                       "mask_dtype": "float64", "fallback_is_reported": True,
                       "radius_zero_fastpath": "uint8_to_float64_identity",
                       "unchanged": ["copy", "sigma", "truncate=4", "nearest", "float64", "original warp matrix",
                                     "full frame coordinates", "flip", "normalization", "batch/model"]}, statistics
