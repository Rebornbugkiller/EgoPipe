from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ego_pipeline.backends.crop_memory import (
    CropMemoryAuditError,
    _clone_without_copy,
    compare_crop_items,
    function_ast_sha256,
    readonly_view,
)


def _copy_then_compute(img):
    image = img.copy()
    return {"image": image[:, :, ::-1].astype(np.float32) / 255.0,
            "size": np.asarray(image.shape[:2], dtype=np.int64)}


def _mutation(img):
    image = img.copy()
    image[0, 0, 0] = 255
    return image


def _two_copies(img):
    image = img.copy()
    image = img.copy()
    return image


def test_readonly_view_preserves_owner_and_is_shared():
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    view = readonly_view(image)
    assert np.shares_memory(image, view)
    assert image.flags.writeable
    assert not view.flags.writeable
    with pytest.raises(ValueError):
        view[0] = 0
    assert np.array_equal(image, np.arange(18).reshape(2, 3, 3))


@pytest.mark.parametrize("image", [np.ones((2, 3)), np.ones((2, 3, 4)), [1, 2, 3],
                                   np.ones((2, 3, 3), dtype=np.float64),
                                   np.ones((2, 3, 3), dtype=np.uint8)[:, ::-1]])
def test_readonly_view_rejects_unsupported_images(image):
    with pytest.raises(CropMemoryAuditError):
        readonly_view(image)


def test_clone_only_changes_copy_no_global_patch_and_output_equal():
    candidate = _clone_without_copy(_copy_then_compute,
                                   expected_ast_sha256=function_ast_sha256(_copy_then_compute),
                                   target="image", source_expression="img")
    image = np.arange(240, dtype=np.uint8).reshape(8, 10, 3)
    snapshot = image.copy()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(candidate, [image] * 8))
    expected = _copy_then_compute(image)
    for result in results:
        assert compare_crop_items(expected, result) == []
        assert not np.shares_memory(result["image"], image)
    assert np.array_equal(image, snapshot)
    assert "_ego_readonly_view" not in _copy_then_compute.__globals__


def test_clone_rejects_mutation_through_reused_image():
    candidate = _clone_without_copy(_mutation, expected_ast_sha256=function_ast_sha256(_mutation),
                                   target="image", source_expression="img")
    original = np.zeros((2, 3, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        candidate(original)
    assert not original.any()


def test_clone_rejects_unknown_ast_or_different_copy_location():
    with pytest.raises(CropMemoryAuditError, match="AST"):
        _clone_without_copy(_copy_then_compute, expected_ast_sha256="0" * 64,
                            target="image", source_expression="img")
    with pytest.raises(CropMemoryAuditError, match="恰好一处"):
        _clone_without_copy(_copy_then_compute,
                            expected_ast_sha256=function_ast_sha256(_copy_then_compute),
                            target="different", source_expression="img")
    with pytest.raises(CropMemoryAuditError, match="恰好一处"):
        _clone_without_copy(_two_copies, expected_ast_sha256=function_ast_sha256(_two_copies),
                            target="image", source_expression="img")


def test_crop_compare_checks_all_fields_types_and_nan():
    item = {"img": np.array([1.0, float("nan")], dtype=np.float32), "meta": [1, True], "right": 0.0}
    assert compare_crop_items(item, item) == []
    assert compare_crop_items(item, {**item, "img": item["img"].astype(np.float64)}) == ["item.img: shape/dtype"]
    assert compare_crop_items(item, {**item, "right": 1.0}) == ["item.right: values"]
    assert compare_crop_items(item, {**item, "meta": [1, 1]}) == ["item.meta[1]: type"]
    assert compare_crop_items(item, {"img": item["img"]}) == ["item: keys"]


def test_unknown_official_dataset_rejected_before_change():
    from ego_pipeline.backends.crop_memory import readonly_dataset_candidate

    class UnknownDataset:
        __getitem__ = _copy_then_compute

    with pytest.raises(CropMemoryAuditError, match="SHA256"):
        readonly_dataset_candidate(UnknownDataset)


def test_ast_digest_ignores_only_python312_empty_type_params():
    import ast

    from ego_pipeline.backends.crop_memory import _portable_ast

    node = ast.parse("def f(x):\n    return x\n").body[0]
    before = _portable_ast(node)
    # 模拟 3.10/3.11 节点增加 3.12 的字段；非空值不能被忽略。
    if "type_params" not in node._fields:
        node._fields = (*node._fields, "type_params")
    node.type_params = []
    assert _portable_ast(node) == before
    node.type_params = [ast.Name(id="T", ctx=ast.Load())]
    assert _portable_ast(node) != before
