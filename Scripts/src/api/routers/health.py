from __future__ import annotations

import torch
from fastapi import APIRouter

from ...schemas.contract import HealthResponse
from .. import deps

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    pipeline = deps.peek_pipeline()
    params = pipeline.params if pipeline else deps.params_from_env()
    return HealthResponse(
        status="ok",
        model_loaded=pipeline is not None,
        backbone=params.backbone,
        image_res=params.image_res,
        n_components=getattr(pipeline, "n_components", None) if pipeline else None,
        torch_threads=torch.get_num_threads(),
    )
