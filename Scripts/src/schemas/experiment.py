"""Configuration and result types for one experiment run."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .common import InferParams


@dataclass
class RunConfig:
    """One experiment: a name, the inference setting, and where things live."""

    name: str
    params: InferParams
    normal_dir: str | None = None
    test_dirs: dict[str, str] = field(default_factory=dict)
    k_shot: int = 1
    out_dir: str = "exp"
    repeats: int = 3
    warmup: int = 1


@dataclass
class RunResult:
    """Raw output of a run. Holds arrays, so it stays internal to the scripts.

    Deliberately NOT merged with schemas/contract.py: the API contract must not
    move when this is refactored.
    """

    name: str
    image_scores: np.ndarray
    image_labels: np.ndarray
    patch_maps: list[np.ndarray] = field(default_factory=list)
    pixel_maps: list[np.ndarray] = field(default_factory=list)
    gt_masks: list[np.ndarray] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    n_components: int = 0
    feature_dim: int = 0
    timings_s: dict[str, float] = field(default_factory=dict)
    peak_rss_mb: float = 0.0
