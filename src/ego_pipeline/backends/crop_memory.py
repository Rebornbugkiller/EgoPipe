"""独立 WiLoR 裁切内存候选；不自动替换任何官方模块或默认后端。

仅为已审核的官方函数移除一处全幅复制。原图以只读视图传入，滤波、
插值、左右翻转及标准化顺序保持。真实节点 CPU/GPU 对照通过前不可推广。
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap
from pathlib import Path
from types import FunctionType
from typing import Any

import numpy as np


class CropMemoryAuditError(ValueError):
    """上游源码或预期复制点不匹配，拒绝猜测式替换。"""


def readonly_view(image: np.ndarray) -> np.ndarray:
    """只创建数组头，不改原图 writeable 标志，也不复制像素。"""
    if (type(image) is not np.ndarray or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not image.flags.c_contiguous):
        raise CropMemoryAuditError("裁切候选只接受连续三通道 uint8 普通 NumPy 图像")
    view = image.view()
    view.flags.writeable = False
    return view


def _function_tree(function: FunctionType) -> ast.Module:
    if not isinstance(function, FunctionType) or function.__closure__:
        raise CropMemoryAuditError("裁切候选只支持无闭包的官方普通函数")
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise CropMemoryAuditError("官方函数源码结构不支持")
    if tree.body[0].decorator_list:
        raise CropMemoryAuditError("官方函数带装饰器，拒绝隐式重放")
    return tree


def _portable_ast(node):
    if isinstance(node, ast.AST):
        return [type(node).__name__, [[name, _portable_ast(value)] for name, value in ast.iter_fields(node)
                                     if not (name == "type_params" and value == [])]]
    if isinstance(node, list):
        return [_portable_ast(value) for value in node]
    return node


def function_ast_sha256(function: FunctionType) -> str:
    """只忽略源码排版/注释，语句、常量和参数都进入审核标识。"""
    # Python 3.12 为所有 FunctionDef 加了空 type_params；3.10/3.11 无此字段。
    # 只忽略这个空字段；非空泛型参数仍必须进入摘要。
    canonical = json.dumps(_portable_ast(_function_tree(function)), separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _clone_without_copy(
    function: FunctionType, *, expected_ast_sha256: str, target: str,
    source_expression: str, replacement_globals: dict[str, Any] | None = None,
) -> FunctionType:
    """仅改已锁定 AST 中的一条赋值，绝不改写第三方文件或全局函数。"""
    if function_ast_sha256(function) != expected_ast_sha256:
        raise CropMemoryAuditError(f"官方函数 {function.__name__} 与审核的 AST 不一致")
    tree = _function_tree(function)
    expected = ast.parse(f"{target} = {source_expression}.copy()").body[0]
    replacements = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and ast.dump(node, include_attributes=False) == ast.dump(
            expected, include_attributes=False
        ):
            node.value = ast.Call(func=ast.Name(id="_ego_readonly_view", ctx=ast.Load()),
                                  args=[ast.parse(source_expression, mode="eval").body], keywords=[])
            replacements += 1
    if replacements != 1:
        raise CropMemoryAuditError(f"官方函数 {function.__name__} 的预期复制点不是恰好一处")
    ast.fix_missing_locations(tree)
    namespace = dict(function.__globals__)
    namespace.update(replacement_globals or {})
    namespace["_ego_readonly_view"] = readonly_view
    exec(compile(tree, filename=f"<crop_memory:{function.__name__}>", mode="exec"), namespace)
    result = namespace[function.__name__]
    result.__defaults__ = function.__defaults__
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def _file_sha256(function: FunctionType) -> str:
    filename = inspect.getsourcefile(function)
    if filename is None:
        raise CropMemoryAuditError("官方函数没有可核验源码文件")
    return hashlib.sha256(Path(filename).read_bytes()).hexdigest()


def compare_crop_items(left: Any, right: Any, path: str = "item") -> list[str]:
    """递归检查完整 Dataset 输出；形状、类型和每个值必须相同。"""
    differences: list[str] = []
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            differences.append(path + ": keys")
        for key in sorted(set(left) & set(right)):
            differences.extend(compare_crop_items(left[key], right[key], f"{path}.{key}"))
        return differences
    if type(left) is not type(right):
        return [path + ": type"]
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            differences.append(path + ": length")
        for index, (first, second) in enumerate(zip(left, right)):
            differences.extend(compare_crop_items(first, second, f"{path}[{index}]"))
        return differences
    first, second = np.asarray(left), np.asarray(right)
    if first.shape != second.shape or first.dtype != second.dtype:
        return [path + ": shape/dtype"]
    equal = (np.array_equal(first, second, equal_nan=True) if first.dtype.kind in "fc"
             else np.array_equal(first, second))
    return [] if equal else [path + ": values"]


# 已与审核过的冻结 WiLoR 上游实现逐项核对；不接受近似匹配。
OFFICIAL_DATASET_SHA256 = "e525c2dde01c90180eafab4fcfad6bc1bcc94b64597385f1776fc460e4af40f3"
OFFICIAL_UTILS_SHA256 = "24229bd14758b5f73a3531ceb73f4c93f3955278df21800f5a34115221e534fd"
OFFICIAL_GETITEM_AST_SHA256 = "8b5528f3955ba0c5aa13c243ae93182a81c91f9e9094ff25fd974bce1c8e543d"


def readonly_dataset_candidate(dataset_class: type) -> tuple[type, dict[str, Any]]:
    """返回独立 Dataset 子类，仅删除 getitem 中一处 uint8 全幅复制。

    已审核的 generate_image_patch_cv2 本来就没有复制，不改该函数。
    gaussian 输出仍是官方 float64；裁切之后的小幅 copy/float32 转换也保留。
    """
    original = dataset_class.__getitem__
    dataset_hash = _file_sha256(original)
    if dataset_hash != OFFICIAL_DATASET_SHA256:
        raise CropMemoryAuditError("ViTDetDataset 源码 SHA256 不匹配，拒绝候选")
    helpers = {}
    for name in ("generate_image_patch_cv2", "convert_cvimg_to_tensor", "expand_to_aspect_ratio"):
        helper = original.__globals__.get(name)
        if not isinstance(helper, FunctionType) or _file_sha256(helper) != OFFICIAL_UTILS_SHA256:
            raise CropMemoryAuditError(f"官方裁切依赖 {name} 源码 SHA256 不匹配")
        helpers[name] = function_ast_sha256(helper)
    candidate = _clone_without_copy(original, expected_ast_sha256=OFFICIAL_GETITEM_AST_SHA256,
                                   target="cvimg", source_expression="self.img_cv2")
    new_class = type("ReadOnlyInputViTDetDataset", (dataset_class,),
                     {"__getitem__": candidate, "__module__": __name__})
    return new_class, {
        "candidate": "readonly-full-frame-v1", "default_enabled": False,
        "dataset_sha256": dataset_hash, "utils_sha256": OFFICIAL_UTILS_SHA256,
        "getitem_ast_sha256": OFFICIAL_GETITEM_AST_SHA256, "helper_ast_sha256": helpers,
        "removed_full_frame_copies_per_hand": 1,
        "change": "cvimg = self.img_cv2.copy() -> cvimg = readonly_view(self.img_cv2)",
        "unchanged": ["float64 gaussian", "sigma", "aspect ratio", "flip", "warp",
                      "border", "crop copy", "normalization", "fp32 model input"],
    }
