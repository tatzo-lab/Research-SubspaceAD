"""Endpoints that need the fitted model."""

from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, Response, UploadFile

from ...dataset.loader import decode_image
from ...model.postprocess import normalize_for_view
from ...reporting.encode import heatmap_to_png
from ...schemas.contract import FitResponse, InferResponse
from .. import deps

router = APIRouter()


@router.post("/fit", response_model=FitResponse)
async def fit(files: list[UploadFile] = File(...)) -> FitResponse:
    """Build the normal subspace from uploaded images of good parts."""
    pipeline = deps.get_pipeline()
    images = [decode_image(await f.read()) for f in files]
    if not images:
        raise HTTPException(status_code=422, detail="at least one normal image required")
    pipeline.fit(images)
    stats = pipeline.fit_stats
    return FitResponse(
        n_normal_images=int(stats["n_normal_images"]),
        n_augmented=int(stats["n_augmented"]),
        n_patches=int(stats["n_patches"]),
        feature_dim=int(stats["feature_dim"]),
        n_components=int(stats["n_components"]),
        elapsed_ms=stats["elapsed_ms"],
    )


@router.post("/infer", response_model=InferResponse)
async def infer(
    file: UploadFile = File(...), threshold: float | None = Query(default=None)
) -> InferResponse:
    """OK/NG verdict for one image."""
    pipeline = deps.get_pipeline()
    if not pipeline.is_fitted:
        raise HTTPException(status_code=409, detail="model not fitted; POST /fit first")
    image = decode_image(await file.read())
    t0 = time.perf_counter()
    score, grid = pipeline.score(image)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    thr = deps.get_threshold() if threshold is None else float(threshold)
    return InferResponse(
        image_score=float(score),
        verdict="NG" if score >= thr else "OK",
        threshold=thr,
        grid_h=int(grid.shape[0]),
        grid_w=int(grid.shape[1]),
        patch_score_max=float(np.max(grid)),
        patch_score_mean=float(np.mean(grid)),
        elapsed_ms=elapsed_ms,
    )


@router.post("/visualize")
async def visualize(file: UploadFile = File(...)) -> Response:
    """The anomaly map as a PNG, ready to drop into an <img> tag."""
    pipeline = deps.get_pipeline()
    if not pipeline.is_fitted:
        raise HTTPException(status_code=409, detail="model not fitted; POST /fit first")
    image = decode_image(await file.read())
    _, grid = pipeline.score(image)
    pixel_map = pipeline.pixel_map(grid)
    png = heatmap_to_png(normalize_for_view(pixel_map))
    return Response(
        content=png,
        media_type="image/png",
        headers={
            "X-Width": str(pixel_map.shape[1]),
            "X-Height": str(pixel_map.shape[0]),
        },
    )
