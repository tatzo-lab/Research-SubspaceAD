"""Unit tests for the pieces that define the method."""

import numpy as np
import pytest

from src.model.network import resolve_layer_indices
from src.model.pipeline import fit_subspace
from src.model.postprocess import pixel_map, smooth_map, topk_mean, upsample_map
from src.model.preprocess import rotation_angles, rotation_bank
from src.schemas.common import InferParams


def test_layer_band_reproduces_the_paper_on_dinov2_giant():
    # 40 blocks: the paper mean-pools blocks 22-28, i.e. hidden_states 23-29.
    assert resolve_layer_indices(40, 0.55, 0.72) == [23, 24, 25, 26, 27, 28, 29]


@pytest.mark.parametrize("n_layers", [12, 24, 40])
def test_layer_band_stays_inside_the_backbone(n_layers):
    idx = resolve_layer_indices(n_layers, 0.55, 0.72)
    assert idx, "band must not be empty"
    assert min(idx) >= 1 and max(idx) <= n_layers


def test_layer_band_rejects_reversed_bounds():
    with pytest.raises(ValueError):
        resolve_layer_indices(12, 0.8, 0.2)


def test_subspace_residual_is_zero_inside_the_span_and_positive_outside():
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.normal(size=(8, 3)))[0]
    latent = rng.normal(size=(200, 3))
    train = latent @ basis.T
    model = fit_subspace(train, pca_ev=0.999)
    assert model.k <= 3
    assert np.allclose(model.residual(train), 0.0, atol=1e-8)

    off = train[:5] + 5.0 * np.linalg.qr(rng.normal(size=(8, 8)))[0][:, -1]
    assert np.all(model.residual(off) > 1.0)


def test_retained_variance_controls_the_component_count():
    rng = np.random.default_rng(1)
    scale = np.array([10.0, 5.0, 1.0, 0.05, 0.01])
    x = rng.normal(size=(500, 5)) * scale
    loose = fit_subspace(x, pca_ev=0.90)
    tight = fit_subspace(x, pca_ev=0.9999)
    assert loose.k < tight.k <= 5


def test_topk_mean_averages_only_the_tail():
    values = np.concatenate([np.zeros(99), np.array([100.0])])
    assert topk_mean(values, top_percent=1.0) == pytest.approx(100.0)
    assert topk_mean(values, top_percent=100.0) == pytest.approx(1.0)


def test_upsample_and_smooth_preserve_shape_and_peak_location():
    grid = np.zeros((8, 8), dtype=np.float32)
    grid[2, 5] = 1.0
    up = upsample_map(grid, 112)
    assert up.shape == (112, 112)
    out = smooth_map(up, sigma=4.0)
    peak = np.unravel_index(int(np.argmax(out)), out.shape)
    assert abs(peak[0] - 2 * 14) < 14 and abs(peak[1] - 5 * 14) < 14
    assert pixel_map(grid, 112, 4.0).shape == (112, 112)


def test_rotation_bank_is_deterministic_and_sized_as_specified():
    from PIL import Image

    params = InferParams(aug_count=5, seed=7)
    img = Image.new("RGB", (32, 32), (120, 120, 120))
    first = rotation_bank([img], params)
    assert len(first) == 6
    assert np.allclose(rotation_angles(1, params), rotation_angles(1, params))
    assert not np.allclose(
        rotation_angles(1, params), rotation_angles(1, InferParams(aug_count=5, seed=8))
    )


def test_rotation_bank_without_augmentation_returns_the_originals():
    from PIL import Image

    img = Image.new("RGB", (16, 16))
    assert len(rotation_bank([img], InferParams(aug_count=0))) == 1
