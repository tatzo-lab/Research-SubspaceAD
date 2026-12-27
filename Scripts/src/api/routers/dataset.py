"""Endpoints that need no model: decoding and the paper's input preparation."""

from __future__ import annotations

from fastapi import APIRouter, File, Query, Response, UploadFile

from ...dataset.loader import decode_image
from ...model.preprocess import rotation_bank
from ...reporting.encode import image_to_png
from ...schemas.common import InferParams
from ...schemas.contract import PreprocessResponse
from .. import deps

router = APIRouter()


@router.post("/normalize")
async def normalize(
    file: UploadFile = File(...), image_res: int | None = Query(default=None)
) -> Response:
    """Decode an upload and resize it to the square the backbone expects."""
    params = deps.params_from_env()
    res = image_res or params.image_res
    image = decode_image(await file.read()).resize((res, res))
    png = image_to_png(image)
    return Response(
        content=png,
        media_type="image/png",
        headers={"X-Width": str(res), "X-Height": str(res)},
    )


@router.post("/preprocess", response_model=PreprocessResponse)
async def preprocess(
    file: UploadFile = File(...), aug_count: int = Query(default=4, ge=0, le=64)
) -> PreprocessResponse:
    """Report the support-set expansion the paper applies before fitting."""
    base = deps.params_from_env()
    params = InferParams(
        backbone=base.backbone, image_res=base.image_res, aug_count=aug_count
    )
    image = decode_image(await file.read())
    bank = rotation_bank([image], params)
    return PreprocessResponse(
        n_images=len(bank), image_res=params.image_res, aug_count=aug_count
    )
