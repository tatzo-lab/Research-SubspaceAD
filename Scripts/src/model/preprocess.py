"""Paper-specified input preparation.

SubspaceAD enlarges a k-shot support set with random rotations before fitting
the subspace. The official implementation uses torchvision
RandomRotation(degrees=(0, 345)) with its defaults, so the rotation is nearest
neighbour, the frame is not expanded, and the corners are filled with black.
That black fill becomes part of the normal distribution, so it is reproduced
here rather than "fixed".
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..schemas.common import InferParams


def rotation_angles(n_images: int, params: InferParams) -> np.ndarray:
    """Deterministic rotation angles, `aug_count` per input image."""
    rng = np.random.default_rng(params.seed)
    return rng.uniform(0.0, 345.0, size=(n_images, params.aug_count))


def rotation_bank(images: list, params: InferParams) -> list:
    """The originals followed by `aug_count` rotations of each."""
    if params.aug_count <= 0:
        return list(images)
    angles = rotation_angles(len(images), params)
    out = list(images)
    for i, img in enumerate(images):
        for angle in angles[i]:
            out.append(
                img.rotate(float(angle), resample=Image.Resampling.NEAREST, expand=False)
            )
    return out
