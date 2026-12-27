"""Unit tests for input handling and the synthetic generator."""

import io
import json
import os

import numpy as np
import pytest
from PIL import Image

from src.dataset.loader import (
    decode_image,
    labelme_polygons_to_mask,
    list_images,
    load_bsdata,
    resize_mask,
)
from src.dataset.synthetic import (
    DEFECT_KINDS,
    build_split,
    export_mvtec_layout,
    make_defective,
    make_normal,
)


def test_synthetic_normal_is_deterministic_per_seed():
    a = np.asarray(make_normal(res=64, seed=3))
    b = np.asarray(make_normal(res=64, seed=3))
    c = np.asarray(make_normal(res=64, seed=4))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("kind", DEFECT_KINDS)
def test_every_defect_kind_marks_a_small_region(kind):
    img, mask = make_defective(kind, res=128, seed=11)
    assert img.size == (128, 128)
    assert mask.shape == (128, 128)
    assert 0 < mask.sum() < 0.2 * mask.size, "a defect should be a small minority"


def test_unknown_defect_kind_is_rejected():
    with pytest.raises(ValueError):
        make_defective("rust", res=32, seed=0)


def test_build_split_has_the_requested_counts():
    split = build_split(res=64, n_normal_train=3, n_normal_test=2, n_per_defect=2)
    assert len(split["train_good"]) == 3
    assert len(split["test_good"]) == 2
    assert all(len(v) == 2 for v in split["defects"].values())


def test_export_writes_the_mvtec_layout(tmp_path):
    split = build_split(res=64, n_normal_train=1, n_normal_test=1, n_per_defect=1)
    base = export_mvtec_layout(split, str(tmp_path))
    assert os.path.isfile(os.path.join(base, "train", "good", "000.png"))
    for kind in DEFECT_KINDS:
        assert os.path.isfile(os.path.join(base, "test", kind, "000.png"))
        assert os.path.isfile(os.path.join(base, "ground_truth", kind, "000_mask.png"))
    assert len(list_images(os.path.join(base, "train", "good"))) == 1


def test_decode_image_round_trips_png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6), (1, 2, 3)).save(buf, format="PNG")
    img = decode_image(buf.getvalue())
    assert img.size == (8, 6) and img.mode == "RGB"


def test_resize_mask_keeps_it_binary():
    mask = np.zeros((20, 40), dtype=np.uint8)
    mask[5:9, 10:14] = 1
    out = resize_mask(mask, 16)
    assert out.shape == (16, 16)
    assert set(np.unique(out)).issubset({0, 1})
    assert out.sum() > 0


def test_labelme_polygon_is_rasterised(tmp_path):
    ann = {
        "imageHeight": 20,
        "imageWidth": 30,
        "shapes": [
            {"label": "Pitting", "points": [[2, 2], [10, 2], [10, 9], [2, 9]]},
            {"label": "Other", "points": [[20, 2], [28, 2], [28, 9]]},
        ],
    }
    path = tmp_path / "a.json"
    path.write_text(json.dumps(ann), encoding="utf-8")
    mask = labelme_polygons_to_mask(str(path), label="Pitting")
    assert mask.shape == (20, 30)
    assert mask[5, 5] == 1
    assert mask[5, 25] == 0, "a different label must not be drawn"


def test_load_bsdata_reports_a_missing_root():
    with pytest.raises(FileNotFoundError):
        load_bsdata("/nonexistent/bsdata")


def test_kind_labels_cover_every_kind():
    from src.reporting.tables import KIND_LABELS

    assert set(KIND_LABELS) == {"good", *DEFECT_KINDS}
