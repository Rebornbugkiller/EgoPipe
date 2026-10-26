"""公开的像素测量；数值不直接代表好坏。"""

from __future__ import annotations

import numpy as np
from PIL import Image


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def gray(rgb):
    return np.asarray(Image.fromarray(rgb).convert("L"))


def resize(image, max_side):
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    return np.asarray(Image.fromarray(image).resize((max(1, round(w * scale)), max(1, round(h * scale)))))


def blur_variance(image):
    f = image.astype(np.float32)
    if min(f.shape) < 3:
        return None
    return float(np.var(4 * f[1:-1, 1:-1] - f[:-2, 1:-1] - f[2:, 1:-1] - f[1:-1, :-2] - f[1:-1, 2:]))


def blockiness(image):
    scores = []
    for axis in (0, 1):
        difference = np.abs(np.diff(image.astype(np.float32), axis=axis))
        for period in (8, 16):
            boundary = (np.arange(difference.shape[axis]) + 1) % period == 0
            if boundary.any() and (~boundary).any():
                a = np.take(difference, np.flatnonzero(boundary), axis=axis).mean()
                b = np.take(difference, np.flatnonzero(~boundary), axis=axis).mean()
                scores.append(max(0.0, float(a - b)))
    return max(scores) if scores else None


def quality(rgb, cfg):
    native = gray(rgb)
    scaled = resize(native, cfg["max_side"])
    return {
        "brightness_mean": float(native.mean()),
        "brightness_std": float(native.std()),
        "dark_pixel_ratio": float(np.mean(native <= cfg["dark_threshold"])),
        "bright_pixel_ratio": float(np.mean(native >= cfg["bright_threshold"])),
        "laplacian_variance": blur_variance(scaled),
        "blockiness": blockiness(native),
        "measurement_size": [scaled.shape[1], scaled.shape[0]],
        "native_size": [rgb.shape[1], rgb.shape[0]],
    }
