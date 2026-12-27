"""Deterministic generator for a synthetic brushed-metal inspection set.

Everything this produces is generated from a seed, so the images are not
committed; `demo.py` and `benchmark.py` regenerate them on every run.

Surface model: a horizontal brush texture, a smooth lighting falloff, and
sensor noise. Three defect families are painted on, each with a ground-truth
mask: a scratch, a dent, and a contamination speckle cluster.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

DEFECT_KINDS = ("scratch", "dent", "contamination")


def _lighting(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth multiplicative illumination falloff with a random centre."""
    cy = rng.uniform(0.3, 0.7) * h
    cx = rng.uniform(0.3, 0.7) * w
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((yy - cy) / h) ** 2 + ((xx - cx) / w) ** 2
    return 1.0 - 0.35 * r2 / (r2.max() + 1e-9)


def _brush_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Directional streaks, as produced by a brushing or grinding step."""
    streaks = rng.normal(0.0, 1.0, size=(h, 1)).astype(np.float32)
    streaks = np.convolve(streaks[:, 0], np.ones(3) / 3.0, mode="same")[:, None]
    base = np.repeat(streaks, w, axis=1) * 0.045
    jitter = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    kernel = np.ones((1, 9), dtype=np.float32) / 9.0
    smooth = np.apply_along_axis(
        lambda row: np.convolve(row, kernel[0], mode="same"), 1, jitter
    )
    return base + smooth * 0.03


def make_normal(res: int = 448, seed: int = 0) -> Image.Image:
    """One defect-free surface image."""
    rng = np.random.default_rng(seed)
    plate = 0.62 + _brush_texture(res, res, rng)
    plate *= _lighting(res, res, rng)
    plate += rng.normal(0.0, 0.006, size=(res, res)).astype(np.float32)
    gray = np.clip(plate, 0.0, 1.0)
    rgb = np.stack([gray * 1.0, gray * 0.99, gray * 0.96], axis=-1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


def _paint_scratch(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    res = gray.shape[0]
    mask = np.zeros_like(gray, dtype=np.uint8)
    y = rng.integers(res // 5, 4 * res // 5)
    x0 = rng.integers(res // 8, res // 3)
    length = rng.integers(res // 4, res // 2)
    slope = rng.uniform(-0.45, 0.45)
    thick = int(rng.integers(1, 3))
    for t in range(length):
        xx = x0 + t
        yy = int(y + slope * t + rng.normal(0, 0.6))
        if 0 <= yy < res - thick and 0 <= xx < res:
            gray[yy : yy + thick, xx] = np.clip(gray[yy : yy + thick, xx] - 0.30, 0, 1)
            mask[yy : yy + thick, xx] = 1
            if yy + thick + 1 < res:
                gray[yy + thick : yy + thick + 1, xx] = np.clip(
                    gray[yy + thick : yy + thick + 1, xx] + 0.16, 0, 1
                )
                mask[yy + thick : yy + thick + 1, xx] = 1
    return mask


def _paint_dent(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    res = gray.shape[0]
    mask = np.zeros_like(gray, dtype=np.uint8)
    cy = rng.integers(res // 5, 4 * res // 5)
    cx = rng.integers(res // 5, 4 * res // 5)
    rad = rng.integers(max(4, res // 40), max(6, res // 18))
    yy, xx = np.mgrid[0:res, 0:res]
    d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    body = d < rad
    gray[body] = np.clip(gray[body] - 0.22 * (1 - d[body] / rad), 0, 1)
    rim = (d >= rad * 0.75) & (d < rad * 1.05) & (yy < cy)
    gray[rim] = np.clip(gray[rim] + 0.17, 0, 1)
    mask[body | rim] = 1
    return mask


def _paint_contamination(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    res = gray.shape[0]
    mask = np.zeros_like(gray, dtype=np.uint8)
    cy = rng.integers(res // 5, 4 * res // 5)
    cx = rng.integers(res // 5, 4 * res // 5)
    spread = max(5, res // 28)
    for _ in range(int(rng.integers(16, 34))):
        yy = int(np.clip(cy + rng.normal(0, spread), 0, res - 2))
        xx = int(np.clip(cx + rng.normal(0, spread), 0, res - 2))
        s = int(rng.integers(1, 3))
        gray[yy : yy + s, xx : xx + s] = np.clip(
            gray[yy : yy + s, xx : xx + s] + rng.uniform(-0.28, 0.28), 0, 1
        )
        mask[yy : yy + s, xx : xx + s] = 1
    return mask


_PAINTERS = {
    "scratch": _paint_scratch,
    "dent": _paint_dent,
    "contamination": _paint_contamination,
}


def make_defective(
    kind: str, res: int = 448, seed: int = 0
) -> tuple[Image.Image, np.ndarray]:
    """One defective surface image and its ground-truth mask."""
    if kind not in _PAINTERS:
        raise ValueError(f"unknown defect kind {kind!r}; expected one of {DEFECT_KINDS}")
    rng = np.random.default_rng(seed)
    base = np.asarray(make_normal(res=res, seed=seed), dtype=np.float32) / 255.0
    gray = base[..., 0].copy()
    mask = _PAINTERS[kind](gray, rng)
    rgb = np.stack([gray * 1.0, gray * 0.99, gray * 0.96], axis=-1)
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)), mask


def build_split(
    res: int = 448,
    n_normal_train: int = 8,
    n_normal_test: int = 12,
    n_per_defect: int = 6,
    seed: int = 0,
) -> dict:
    """A whole synthetic category: train-good, test-good, and defective tests."""
    train = [make_normal(res=res, seed=seed + i) for i in range(n_normal_train)]
    test_good = [
        make_normal(res=res, seed=seed + 1000 + i) for i in range(n_normal_test)
    ]
    defects: dict[str, list] = {}
    for di, kind in enumerate(DEFECT_KINDS):
        defects[kind] = [
            make_defective(kind, res=res, seed=seed + 2000 + 100 * di + i)
            for i in range(n_per_defect)
        ]
    return {"train_good": train, "test_good": test_good, "defects": defects}


def export_mvtec_layout(split: dict, root: str, category: str = "metal_plate") -> str:
    """Write a split to the MVTec-AD folder layout.

    Used to feed the official SubspaceAD implementation, whose dataset handler
    expects train/good, test/<kind> and ground_truth/<kind>/<stem>_mask.png.
    """
    import os

    base = os.path.join(root, category)
    os.makedirs(os.path.join(base, "train", "good"), exist_ok=True)
    os.makedirs(os.path.join(base, "test", "good"), exist_ok=True)
    for i, img in enumerate(split["train_good"]):
        img.save(os.path.join(base, "train", "good", f"{i:03d}.png"))
    for i, img in enumerate(split["test_good"]):
        img.save(os.path.join(base, "test", "good", f"{i:03d}.png"))
    for kind, items in split["defects"].items():
        os.makedirs(os.path.join(base, "test", kind), exist_ok=True)
        os.makedirs(os.path.join(base, "ground_truth", kind), exist_ok=True)
        for i, (img, mask) in enumerate(items):
            img.save(os.path.join(base, "test", kind, f"{i:03d}.png"))
            Image.fromarray((mask > 0).astype(np.uint8) * 255).save(
                os.path.join(base, "ground_truth", kind, f"{i:03d}_mask.png")
            )
    return base
