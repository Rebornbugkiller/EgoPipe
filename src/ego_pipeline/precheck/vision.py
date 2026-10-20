"""在解码像素上计算候选指标；截图编码发生在检测之后。"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def gray(rgb):
    return np.asarray(Image.fromarray(rgb).convert("L"))


def resize(image, max_side):
    h, w = image.shape[:2]
    scale = min(1., max_side / max(h, w))
    return np.asarray(Image.fromarray(image).resize((max(1, round(w * scale)), max(1, round(h * scale)))))


def blur_variance(image):
    f = image.astype(np.float32)
    if min(f.shape) < 3:
        return 0.
    return float(np.var(4 * f[1:-1, 1:-1] - f[:-2, 1:-1] - f[2:, 1:-1]
                        - f[1:-1, :-2] - f[1:-1, 2:]))


def blockiness(image):
    """原始分辨率 8/16 像素网格边界差；是候选值，不是压缩错误证明。"""
    scores = []
    for axis in (0, 1):
        differences = np.abs(np.diff(image.astype(np.float32), axis=axis))
        for period in (8, 16):
            mask = (np.arange(differences.shape[axis]) + 1) % period == 0
            if mask.any() and (~mask).any():
                edge = np.take(differences, np.flatnonzero(mask), axis=axis).mean()
                interior = np.take(differences, np.flatnonzero(~mask), axis=axis).mean()
                scores.append(max(0., float(edge - interior)))
    return max(scores, default=0.)


def border_ratio(image, threshold):
    rows = np.mean(image <= threshold, axis=1) >= .98
    columns = np.mean(image <= threshold, axis=0) >= .98

    def ends(mask):
        valid = np.flatnonzero(~mask)
        return (int(valid[0]), int(valid[-1]) + 1) if len(valid) else (0, 0)

    top, bottom = ends(rows)
    left, right = ends(columns)
    return 1 - (bottom - top) * (right - left) / image.size


def quality(rgb, cfg):
    native = gray(rgb)
    scaled = resize(native, cfg["max_side"])
    variance = blur_variance(scaled)
    dark = float(np.mean(native <= cfg["dark_threshold"]))
    bright = float(np.mean(native >= cfg["bright_threshold"]))
    return {"black": dark >= .98, "overexposed": bright >= cfg["exposure_ratio"],
            "blur": variance < cfg["blur_variance"], "low_information": float(native.std()) < 2.,
            "dark_pixel_ratio": dark, "bright_pixel_ratio": bright, "blur_variance": variance,
            "blockiness": blockiness(native), "border_ratio": border_ratio(native, cfg["dark_threshold"]),
            "quality_size": [scaled.shape[1], scaled.shape[0]], "blockiness_size": [rgb.shape[1], rgb.shape[0]]}


def hand_regions(rgb, landmarks, cfg):
    native = gray(rgb)
    h, w = native.shape
    results = []
    for points in landmarks:
        if len(points) != 21 or any(not math.isfinite(p.x) or not math.isfinite(p.y) for p in points):
            raise ValueError("手部检测器返回无效关键点")
        xs, ys = [p.x for p in points], [p.y for p in points]
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        x0, y0 = max(0, min(w - 1, math.floor(left * w))), max(0, min(h - 1, math.floor(top * h)))
        x1, y1 = max(x0 + 1, min(w, math.ceil(right * w))), max(y0 + 1, min(h, math.ceil(bottom * h)))
        area = (x1 - x0) * (y1 - y0) / (w * h)
        px, py = round((x1 - x0) * .15), round((y1 - y0) * .15)
        padded = [max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)]
        patch = native[padded[1]:padded[3], padded[0]:padded[2]]
        normalized = np.asarray(Image.fromarray(patch).resize((96, 96)))
        margin = cfg["edge_margin_ratio"]
        hand = {"box": [x0, y0, x1, y1], "padded_box": padded, "native_size_px": [x1 - x0, y1 - y0],
                "area_ratio": area, "blur_variance": blur_variance(normalized),
                "dark_pixel_ratio": float(np.mean(patch <= cfg["dark_threshold"])),
                "bright_pixel_ratio": float(np.mean(patch >= cfg["bright_threshold"])),
                "small": area < cfg["min_hand_area_ratio"] or min(x1 - x0, y1 - y0) < cfg["min_hand_side_px"],
                "edge": left <= margin or top <= margin or right >= 1 - margin or bottom >= 1 - margin}
        hand.update(blur=hand["blur_variance"] < cfg["blur_variance"],
                    dark=hand["dark_pixel_ratio"] >= cfg["exposure_ratio"],
                    overexposed=hand["bright_pixel_ratio"] >= cfg["exposure_ratio"])
        hand["usable"] = not any(hand[k] for k in ("small", "edge", "blur", "dark", "overexposed"))
        results.append(hand)
    return results


class HandDetector:
    def __init__(self, cfg):
        from ..contracts import file_digest

        if file_digest(cfg["model_path"]) != cfg["model_sha256"]:
            raise ValueError("model_hash_mismatch")
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=cfg["model_path"],
                                           delegate=python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=cfg["detection_confidence"],
            min_hand_presence_confidence=cfg["detection_confidence"]))

    def detect(self, rgb):
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                    data=np.ascontiguousarray(rgb)))
        if result.hand_landmarks is None:
            raise ValueError("detector_invalid_result")
        return result.hand_landmarks

    def close(self):
        self.detector.close()


def tracks(cv2, a, b, mask):
    points = cv2.goodFeaturesToTrack(a, maxCorners=250, qualityLevel=.01, minDistance=5, mask=mask)
    empty = np.empty((0, 2))
    if points is None:
        return empty, empty, 0
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    if nxt is None:
        return empty, empty, len(points)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None)
    if back is None:
        return empty, empty, len(points)
    start, end = points.reshape(-1, 2), nxt.reshape(-1, 2)
    good = (ok.ravel() == 1) & (back_ok.ravel() == 1)
    good &= np.isfinite(end).all(axis=1) & (np.linalg.norm(start - back.reshape(-1, 2), axis=1) <= 1.5)
    good &= (end[:, 0] >= 0) & (end[:, 0] < a.shape[1]) & (end[:, 1] >= 0) & (end[:, 1] < a.shape[0])
    return start[good], end[good], len(points)


def motion(a, b, old_hands, hands, native_size, delta, cfg, cv2):
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    ha = np.histogram(a, bins=32, range=(0, 256))[0] / a.size
    hb = np.histogram(b, bins=32, range=(0, 256))[0] / b.size
    result = {"freeze": bool(diff.mean() <= .5 and diff.max() <= 4), "static": bool(diff.mean() < 2),
              "scene_change": bool(np.abs(ha - hb).sum() > 1 and diff.mean() > 30),
              "tracking_failure": None, "shake": None, "operation_active": None}
    if cv2 is None:
        return result
    background = np.full(a.shape, 255, dtype=np.uint8)
    hand_mask = np.zeros(a.shape, dtype=np.uint8)
    for hand in old_hands + hands:
        for key, mask, fill in (("padded_box", background, 0), ("box", hand_mask, 255)):
            x0, y0, x1, y1 = hand[key]
            x0, x1 = int(x0 * a.shape[1] / native_size[0]), math.ceil(x1 * a.shape[1] / native_size[0])
            y0, y1 = int(y0 * a.shape[0] / native_size[1]), math.ceil(y1 * a.shape[0] / native_size[1])
            mask[y0:y1, x0:x1] = fill
    start, end, count = tracks(cv2, a, b, background)
    result["tracking_failure"] = True
    if len(start) < 12 or len(start) / max(1, count) < .5:
        return result
    transform, inliers = cv2.estimateAffinePartial2D(start, end, method=cv2.RANSAC, ransacReprojThreshold=2.)
    if transform is None or inliers is None or not np.isfinite(transform).all() or inliers.mean() < .5:
        return result
    result["tracking_failure"] = False
    center = np.asarray([a.shape[1] / 2, a.shape[0] / 2, 1.])
    diagonal = math.hypot(*a.shape)
    speed = float(np.linalg.norm(transform @ center - center[:2]) / diagonal / delta)
    rotation = abs(math.degrees(math.atan2(transform[1, 0], transform[0, 0])) / delta)
    result.update(background_speed=speed, shake=speed >= cfg["shake_speed"] or rotation >= cfg["shake_rotation_deg_s"])
    if old_hands and hands:
        start, end, count = tracks(cv2, a, b, hand_mask)
        if len(start) >= 5 and len(start) / max(1, count) >= .5:
            predicted = start @ transform[:, :2].T + transform[:, 2]
            speed = float(np.median(np.linalg.norm(end - predicted, axis=1)) / diagonal / delta)
            result.update(hand_relative_speed=speed, operation_active=speed >= cfg["operation_speed"])
    return result
