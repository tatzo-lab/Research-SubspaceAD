"""Types and protocols shared by every layer. Depends on nothing else in src."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field


class InferParams(BaseModel):
    """Everything that defines one SubspaceAD inference setting.

    Used by the experiment scripts (inside RunConfig.params) and by the API as
    query parameters, so the setting is declared once.
    """

    backbone: str = Field(
        default="facebook/dinov2-with-registers-base",
        description="HuggingFace checkpoint of the frozen DINOv2 backbone.",
    )
    image_res: int = Field(default=224, ge=28, description="Square input resolution in pixels.")
    layer_lo: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Start of the relative depth band whose blocks are mean-pooled.",
    )
    layer_hi: float = Field(
        default=0.72,
        ge=0.0,
        le=1.0,
        description="End of the relative depth band whose blocks are mean-pooled.",
    )
    pca_ev: float = Field(default=0.99, gt=0.0, le=1.0, description="Explained variance kept by PCA.")
    aug_count: int = Field(default=30, ge=0, description="Random rotations added per normal image.")
    top_percent: float = Field(
        default=1.0, gt=0.0, le=100.0, description="Top-x% of patch scores averaged into the image score."
    )
    blur_sigma: float = Field(default=4.0, ge=0.0, description="Gaussian sigma applied to the upsampled map.")
    seed: int = Field(default=42, description="Seed for the rotation augmentation.")


@runtime_checkable
class AnomalyPipeline(Protocol):
    """The minimum an anomaly detector must expose.

    evaluation/ and api/routers/ depend on this protocol only, never on the
    concrete pipeline, so the model can be swapped without touching them.
    """

    @property
    def params(self) -> InferParams: ...

    @property
    def is_fitted(self) -> bool: ...

    def fit(self, normal_images: list) -> None:
        """Build the normal subspace from a few PIL images of good parts."""
        ...

    def score(self, image) -> tuple[float, np.ndarray]:
        """Return (image-level anomaly score, patch-level score grid)."""
        ...
