"""Tests for the experiment scripts' own helpers."""

import importlib.util
import os
import sys

import numpy as np
from PIL import Image

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _load(name: str):
    path = os.path.join(_ROOT, f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_tile_boxes_cover_the_strip_and_stay_square():
    real_data = _load("real_data")
    boxes = real_data.tile_boxes(1130, 460, 3)
    assert len(boxes) == 3
    assert boxes[0][0] == 0
    assert boxes[-1][2] == 1130
    for x0, y0, x1, y1 in boxes:
        assert (x1 - x0) == (y1 - y0) == 460


def test_tile_boxes_degrade_to_one_crop_for_a_square_image():
    real_data = _load("real_data")
    assert len(real_data.tile_boxes(460, 460, 3)) == 1
    assert len(real_data.tile_boxes(1130, 460, 1)) == 1


def test_tiles_of_returns_pil_crops():
    real_data = _load("real_data")
    img = Image.new("RGB", (1130, 460), (10, 20, 30))
    tiles = real_data.tiles_of(img, 3)
    assert [t.size for t in tiles] == [(460, 460)] * 3


def test_mask_for_tile_picks_the_right_slice():
    real_data = _load("real_data")
    img = Image.new("RGB", (1130, 460))
    mask = np.zeros((460, 1130), dtype=np.uint8)
    mask[200:210, 1100:1110] = 1  # only inside the last tile
    assert real_data.mask_for_tile(mask, img, 2, 3, 64).sum() > 0
    assert real_data.mask_for_tile(mask, img, 0, 3, 64).sum() == 0


def test_negative_layer_spec_matches_the_official_default_for_dinov2_giant():
    diagnose = _load("diagnose")
    n_layers, lo, hi = 40, 0.55, 0.72
    from src.model.network import resolve_layer_indices

    idx = resolve_layer_indices(n_layers, lo, hi)
    spec = ",".join(str(i - (n_layers + 1)) for i in idx)
    assert spec == "-18,-17,-16,-15,-14,-13,-12"


def test_benchmark_environment_reports_the_host():
    benchmark = _load("benchmark")
    env = benchmark.environment()
    assert env["cores"] and env["torch"] and env["python"]
    assert env["cuda_available"] is False
