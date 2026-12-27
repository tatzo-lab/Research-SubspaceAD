"""Input acquisition: reading images from disk or bytes, and label masks.

Everything here is generic image handling — nothing that requires reading the
paper. Paper-specified input preparation lives in model/preprocess.py.
"""

from __future__ import annotations

import glob
import io
import json
import os

import numpy as np
from PIL import Image


def decode_image(data: bytes) -> Image.Image:
    """Decode uploaded bytes into an RGB PIL image."""
    return Image.open(io.BytesIO(data)).convert("RGB")


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def list_images(directory: str, limit: int | None = None) -> list[str]:
    """Sorted image paths under a directory."""
    paths: list[str] = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        paths.extend(glob.glob(os.path.join(directory, ext)))
    paths = sorted(paths)
    return paths[:limit] if limit else paths


def to_gray_array(image: Image.Image) -> np.ndarray:
    """Float32 grayscale view in [0, 1], for figures and masks."""
    return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def resize_mask(mask: np.ndarray, res: int) -> np.ndarray:
    """Nearest-neighbour resize of a binary mask to res x res."""
    img = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    img = img.resize((res, res), Image.Resampling.NEAREST)
    return (np.asarray(img) > 0).astype(np.uint8)


def labelme_polygons_to_mask(json_path: str, label: str | None = None) -> np.ndarray:
    """Rasterise labelme polygon annotations into a binary mask.

    Used for the ball screw drive dataset (BSData), whose defect regions ship as
    polygon vertices rather than mask images.
    """
    with open(json_path, "r", encoding="utf-8") as fh:
        ann = json.load(fh)
    h, w = int(ann["imageHeight"]), int(ann["imageWidth"])
    mask = Image.new("L", (w, h), 0)
    from PIL import ImageDraw

    draw = ImageDraw.Draw(mask)
    for shape in ann.get("shapes", []):
        if label is not None and shape.get("label") != label:
            continue
        pts = [(float(x), float(y)) for x, y in shape["points"]]
        if len(pts) >= 3:
            draw.polygon(pts, fill=1)
    return np.asarray(mask, dtype=np.uint8)


def load_bsdata(
    root: str, label: str = "Pitting", n_ok: int | None = None, n_ng: int | None = None
) -> dict:
    """Split the BSData ball screw dataset into OK and NG records.

    An image is NG when a polygon annotation of `label` exists for it, OK when
    no annotation file exists. Returns paths and rasterised masks, not images,
    so the caller decides what to load.
    """
    data_dir = os.path.join(root, "data")
    label_dir = os.path.join(root, "label")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"BSData 'data' directory not found under {root}")

    all_paths = list_images(data_dir)
    ng, ok = [], []
    for p in all_paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        jp = os.path.join(label_dir, stem + ".json")
        (ng if os.path.exists(jp) else ok).append((p, jp if os.path.exists(jp) else None))

    if n_ok is not None:
        ok = ok[:n_ok]
    if n_ng is not None:
        ng = ng[:n_ng]
    return {
        "ok_paths": [p for p, _ in ok],
        "ng_paths": [p for p, _ in ng],
        "ng_masks": [labelme_polygons_to_mask(j, label=label) for _, j in ng],
        "n_ok_total": len(all_paths) - len([1 for p in all_paths if os.path.exists(os.path.join(label_dir, os.path.splitext(os.path.basename(p))[0] + ".json"))]),
        "n_ng_total": len([1 for p in all_paths if os.path.exists(os.path.join(label_dir, os.path.splitext(os.path.basename(p))[0] + ".json"))]),
    }
