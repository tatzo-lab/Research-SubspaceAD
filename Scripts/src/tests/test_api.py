"""API tests. A stub pipeline keeps them free of backbone weights."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import deps
from src.api.app import create_app
from src.schemas.common import AnomalyPipeline, InferParams


class StubPipeline:
    """Scores an image by how far its mean brightness is from mid grey."""

    def __init__(self, params: InferParams):
        self._params = params
        self._fitted = False
        self.fit_stats: dict[str, float] = {}

    @property
    def params(self) -> InferParams:
        return self._params

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def n_components(self):
        return 7 if self._fitted else None

    def fit(self, normal_images):
        self._fitted = True
        self.fit_stats = {
            "n_normal_images": float(len(normal_images)),
            "n_augmented": float(len(normal_images) * (1 + self._params.aug_count)),
            "n_patches": 64.0, "feature_dim": 8.0, "n_components": 7.0,
            "elapsed_ms": 1.0,
        }

    def score(self, image):
        arr = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
        grid = np.abs(
            np.asarray(image.convert("L").resize((8, 8)), dtype=np.float64) / 255.0 - 0.5
        ) * 100.0
        return float(np.abs(arr.mean() - 0.5) * 100.0), grid

    def pixel_map(self, grid, faithful=True):
        return np.repeat(np.repeat(grid, 4, axis=0), 4, axis=1)


def png_bytes(color=(128, 128, 128), size=(32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client():
    stub = StubPipeline(InferParams(image_res=32, aug_count=3))
    deps.set_pipeline(stub)
    deps.set_threshold(20.0)
    with TestClient(create_app()) as c:
        yield c
    deps.set_pipeline(None)


def test_stub_satisfies_the_pipeline_protocol():
    assert isinstance(StubPipeline(InferParams()), AnomalyPipeline)


def test_health_reports_the_injected_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["image_res"] == 32
    assert body["torch_threads"] >= 1


def test_lifespan_keeps_the_injected_pipeline(client):
    assert isinstance(deps.peek_pipeline(), StubPipeline)


def test_infer_before_fit_is_rejected(client):
    r = client.post("/infer", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 409


def test_fit_then_infer_returns_a_verdict(client):
    r = client.post("/fit", files=[("files", ("a.png", png_bytes(), "image/png"))])
    assert r.status_code == 200
    fit = r.json()
    assert fit["n_normal_images"] == 1
    assert fit["n_augmented"] == 4
    assert fit["n_components"] == 7

    ok = client.post("/infer", files={"file": ("a.png", png_bytes((128, 128, 128)), "image/png")})
    assert ok.status_code == 200 and ok.json()["verdict"] == "OK"

    ng = client.post("/infer", files={"file": ("b.png", png_bytes((255, 255, 255)), "image/png")})
    assert ng.json()["verdict"] == "NG"
    assert ng.json()["image_score"] > ok.json()["image_score"]
    assert ng.json()["grid_h"] == 8 and ng.json()["grid_w"] == 8


def test_infer_threshold_can_be_overridden(client):
    client.post("/fit", files=[("files", ("a.png", png_bytes(), "image/png"))])
    r = client.post(
        "/infer", params={"threshold": 0.0},
        files={"file": ("a.png", png_bytes((128, 128, 128)), "image/png")},
    )
    assert r.json()["verdict"] == "NG" and r.json()["threshold"] == 0.0


def test_fit_without_files_is_rejected(client):
    assert client.post("/fit").status_code == 422


def test_normalize_returns_a_png_of_the_requested_size(client):
    r = client.post(
        "/normalize", params={"image_res": 64},
        files={"file": ("a.png", png_bytes(size=(80, 20)), "image/png")},
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.headers["X-Width"] == "64" and r.headers["X-Height"] == "64"
    assert Image.open(io.BytesIO(r.content)).size == (64, 64)


def test_preprocess_counts_the_rotation_bank(client):
    r = client.post(
        "/preprocess", params={"aug_count": 5},
        files={"file": ("a.png", png_bytes(), "image/png")},
    )
    assert r.json()["n_images"] == 6 and r.json()["aug_count"] == 5


def test_visualize_returns_a_png_sized_from_the_map(client):
    client.post("/fit", files=[("files", ("a.png", png_bytes(), "image/png"))])
    r = client.post("/visualize", files={"file": ("a.png", png_bytes((200, 40, 40)), "image/png")})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.headers["X-Width"] == "32" and r.headers["X-Height"] == "32"
    assert Image.open(io.BytesIO(r.content)).size == (32, 32)


def test_visualize_before_fit_is_rejected(client):
    assert client.post(
        "/visualize", files={"file": ("a.png", png_bytes(), "image/png")}
    ).status_code == 409
