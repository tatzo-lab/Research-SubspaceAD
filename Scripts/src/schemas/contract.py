"""External API contract. Changing anything here changes what callers see."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    backbone: str
    image_res: int
    n_components: int | None = None
    torch_threads: int


class InferResponse(BaseModel):
    """Image-level OK/NG verdict plus the numbers behind it."""

    image_score: float = Field(description="Mean of the top-x% patch residuals.")
    verdict: str = Field(description="'OK' or 'NG'.")
    threshold: float = Field(description="Threshold the verdict used.")
    grid_h: int
    grid_w: int
    patch_score_max: float
    patch_score_mean: float
    elapsed_ms: float


class PreprocessResponse(BaseModel):
    """Shape report for the paper-specified input preparation."""

    n_images: int = Field(description="1 original + aug_count rotations.")
    image_res: int
    aug_count: int


class FitResponse(BaseModel):
    n_normal_images: int
    n_augmented: int
    n_patches: int
    feature_dim: int
    n_components: int
    elapsed_ms: float
