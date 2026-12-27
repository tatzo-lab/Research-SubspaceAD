"""The only place that knows which concrete pipeline the API serves."""

from __future__ import annotations

import os
import threading

from ..schemas.common import AnomalyPipeline, InferParams

_lock = threading.Lock()
_pipeline: AnomalyPipeline | None = None
_threshold: float = float(os.environ.get("SUBSPACEAD_THRESHOLD", "20.0"))


def params_from_env() -> InferParams:
    return InferParams(
        backbone=os.environ.get("SUBSPACEAD_BACKBONE", InferParams().backbone),
        image_res=int(os.environ.get("SUBSPACEAD_RES", InferParams().image_res)),
        aug_count=int(os.environ.get("SUBSPACEAD_AUG", InferParams().aug_count)),
    )


def set_pipeline(pipeline: AnomalyPipeline | None) -> None:
    """Inject a pipeline. Tests use this to avoid loading weights twice."""
    global _pipeline
    with _lock:
        _pipeline = pipeline


def get_pipeline() -> AnomalyPipeline:
    global _pipeline
    with _lock:
        if _pipeline is None:
            from ..model.pipeline import build_pipeline  # deferred: keeps deps one-way

            _pipeline = build_pipeline(params_from_env())
        return _pipeline


def peek_pipeline() -> AnomalyPipeline | None:
    return _pipeline


def get_threshold() -> float:
    return _threshold


def set_threshold(value: float) -> None:
    global _threshold
    _threshold = float(value)
