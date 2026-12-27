"""Paper-specified output processing: patch grid to pixel map, and scoring.

The official implementation upsamples the patch grid bilinearly, then calls
cv2.GaussianBlur with ksize=(3, 3) and sigma=4.0. A 3x3 kernel truncates a
sigma of 4 to almost a box filter, so the smoothing is far weaker than the
paper's "sigma = 4" suggests. Both are offered; `faithful=True` reproduces the
published code.
"""

from __future__ import annotations

import cv2
import numpy as np


def topk_mean(array: np.ndarray, top_percent: float) -> float:
    """Mean of the top `top_percent` percent of values (tail value-at-risk)."""
    flat = np.asarray(array, dtype=np.float64).ravel()
    k = max(1, int(round(flat.size * top_percent / 100.0)))
    return float(np.mean(np.sort(flat)[-k:]))


def upsample_map(patch_scores: np.ndarray, res: int) -> np.ndarray:
    """Bilinear upsample of the patch score grid to res x res."""
    return cv2.resize(
        patch_scores.astype(np.float32), (res, res), interpolation=cv2.INTER_LINEAR
    )


def smooth_map(pixel_map: np.ndarray, sigma: float, faithful: bool = True) -> np.ndarray:
    """Gaussian smoothing. `faithful` keeps the official ksize=3."""
    if sigma <= 0:
        return pixel_map
    ksize = 3 if faithful else max(3, int(2 * round(3 * sigma) + 1))
    return cv2.GaussianBlur(pixel_map, (ksize, ksize), sigma)


def pixel_map(
    patch_scores: np.ndarray, res: int, sigma: float, faithful: bool = True
) -> np.ndarray:
    """The full patch-grid-to-pixel-map path, unnormalised."""
    return smooth_map(upsample_map(patch_scores, res), sigma, faithful=faithful)


def normalize_for_view(pixel_map_arr: np.ndarray) -> np.ndarray:
    """Min-max to [0, 1]. For figures only; metrics use raw scores."""
    lo, hi = float(np.min(pixel_map_arr)), float(np.max(pixel_map_arr))
    if hi - lo < 1e-12:
        return np.zeros_like(pixel_map_arr)
    return (pixel_map_arr - lo) / (hi - lo)
