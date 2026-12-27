"""The SubspaceAD pipeline: fit a PCA subspace on normal patches, score the
squared residual of every test patch against it.

Reimplementation of the method of Lendering et al., CVPR 2026, following the
official Apache-2.0 implementation at https://github.com/CLendering/SubspaceAD
(mean-pooled mid-block DINOv2 tokens, PCA to a retained-variance threshold,
reconstruction-residual scoring, top-1% image aggregation).
"""

from __future__ import annotations

import time

import numpy as np
import torch

from ..schemas.common import InferParams
from . import postprocess as pp
from .network import Backbone
from .preprocess import rotation_bank


class SubspaceModel:
    """Mean, basis and retained-component count of the normal subspace."""

    def __init__(self, mu: np.ndarray, components: np.ndarray, eigvals: np.ndarray):
        self.mu = mu
        self.components = components
        self.eigvals = eigvals

    @property
    def k(self) -> int:
        return int(self.components.shape[1])

    @property
    def feature_dim(self) -> int:
        return int(self.mu.shape[0])

    def residual(self, features: np.ndarray) -> np.ndarray:
        """Squared distance from each row to its projection on the subspace."""
        centered = features.astype(np.float64) - self.mu
        latent = centered @ self.components
        recon = latent @ self.components.T
        return np.sum((centered - recon) ** 2, axis=1)


def fit_subspace(features: np.ndarray, pca_ev: float) -> SubspaceModel:
    """Deterministic PCA keeping the fewest components reaching `pca_ev`."""
    x = np.asarray(features, dtype=np.float64)
    mu = x.mean(axis=0)
    centered = x - mu
    cov = (centered.T @ centered) / max(1, centered.shape[0] - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    evals = np.clip(evals, 0.0, None)
    total = evals.sum()
    if total <= 0:
        k = 1
    else:
        cumulative = np.cumsum(evals) / total
        k = int(np.searchsorted(cumulative, pca_ev) + 1)
        k = min(k, evals.shape[0])
    return SubspaceModel(mu=mu, components=evecs[:, :k], eigvals=evals[:k])


class SubspaceADPipeline:
    """Satisfies schemas.common.AnomalyPipeline."""

    def __init__(self, params: InferParams, device: str = "cpu"):
        self._params = params
        self.backbone = Backbone(params, device=device)
        self.subspace: SubspaceModel | None = None
        self.fit_stats: dict[str, float] = {}

    @property
    def params(self) -> InferParams:
        return self._params

    @property
    def is_fitted(self) -> bool:
        return self.subspace is not None

    @property
    def n_components(self) -> int | None:
        return self.subspace.k if self.subspace else None

    def prepare(self, normal_images: list) -> list:
        """Paper-specified support-set expansion, exposed for the API."""
        return rotation_bank(normal_images, self._params)

    def fit(self, normal_images: list) -> None:
        start = time.perf_counter()
        bank = self.prepare(normal_images)
        feats = []
        for img in bank:
            grid = self.backbone.patch_features([img])[0]
            feats.append(grid.reshape(-1, grid.shape[-1]).numpy())
        stacked = np.concatenate(feats, axis=0)
        self.subspace = fit_subspace(stacked, self._params.pca_ev)
        self.fit_stats = {
            "n_normal_images": float(len(normal_images)),
            "n_augmented": float(len(bank)),
            "n_patches": float(stacked.shape[0]),
            "feature_dim": float(stacked.shape[1]),
            "n_components": float(self.subspace.k),
            "elapsed_ms": (time.perf_counter() - start) * 1000.0,
        }

    def extract(self, image) -> np.ndarray:
        """Patch features of one image as [H_p, W_p, C], before any scoring.

        Exposed so a sweep over subspaces can reuse one feature pass instead of
        re-running the backbone for every setting.
        """
        return self.backbone.patch_features([image])[0].numpy()

    def set_subspace(self, subspace: SubspaceModel) -> None:
        self.subspace = subspace

    def score_features(self, features: np.ndarray) -> tuple[float, np.ndarray]:
        """Score pre-extracted patch features against the current subspace."""
        if self.subspace is None:
            raise RuntimeError("pipeline is not fitted; call fit() first")
        h_p, w_p, c = features.shape
        grid = self.subspace.residual(features.reshape(-1, c)).reshape(h_p, w_p)
        return pp.topk_mean(grid, self._params.top_percent), grid

    def patch_scores(self, image) -> np.ndarray:
        """Patch-level squared residuals on the backbone grid."""
        if self.subspace is None:
            raise RuntimeError("pipeline is not fitted; call fit() first")
        grid = self.backbone.patch_features([image])[0]
        h_p, w_p, c = grid.shape
        res = self.subspace.residual(grid.reshape(-1, c).numpy())
        return res.reshape(h_p, w_p)

    def score(self, image) -> tuple[float, np.ndarray]:
        """Image-level score and the patch grid behind it."""
        grid_scores = self.patch_scores(image)
        return pp.topk_mean(grid_scores, self._params.top_percent), grid_scores

    def pixel_map(self, grid_scores: np.ndarray, faithful: bool = True) -> np.ndarray:
        return pp.pixel_map(
            grid_scores, self._params.image_res, self._params.blur_sigma, faithful=faithful
        )


def build_pipeline(params: InferParams, device: str = "cpu") -> SubspaceADPipeline:
    """The single place that decides which concrete model is used."""
    torch.set_grad_enabled(False)
    return SubspaceADPipeline(params, device=device)
