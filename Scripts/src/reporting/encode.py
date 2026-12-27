"""Turning arrays into bytes. No dependency on any other layer."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def array_to_png(array: np.ndarray) -> bytes:
    """Encode a uint8 HxW or HxWx3 array as PNG bytes."""
    return image_to_png(Image.fromarray(array))


def image_to_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def heatmap_to_png(normalized_map: np.ndarray) -> bytes:
    """Encode a [0, 1] map with the inferno colormap."""
    import matplotlib

    matplotlib.use("Agg")

    # matplotlib 3.9 removed cm.get_cmap; colormaps[] is the current spelling.
    cmap = matplotlib.colormaps["inferno"]
    rgba = cmap(np.clip(normalized_map, 0.0, 1.0))
    return array_to_png((rgba[..., :3] * 255).astype(np.uint8))
