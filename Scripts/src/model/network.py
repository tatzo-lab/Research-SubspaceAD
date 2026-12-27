"""Backbone construction and the choice of which blocks to read.

The paper mean-pools the DINOv2-G tokens of blocks 22-28 out of 40. That band is
stored here as a relative depth so the same setting maps onto the smaller
backbones a CPU can afford.
"""

from __future__ import annotations

import torch
from transformers import AutoImageProcessor, AutoModel

from ..schemas.common import InferParams


def resolve_layer_indices(num_hidden_layers: int, lo: float, hi: float) -> list[int]:
    """Indices into `hidden_states` for the relative depth band [lo, hi].

    `hidden_states[i]` is the output of block i-1, and index 0 is the embedding
    output. With DINOv2-G (40 blocks) and the paper's band this returns 23..29,
    i.e. exactly blocks 22-28.
    """
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"expected 0 <= lo <= hi <= 1, got lo={lo}, hi={hi}")
    i_lo = max(1, int(round(lo * num_hidden_layers)) + 1)
    i_hi = min(num_hidden_layers, int(hi * num_hidden_layers) + 1)
    if i_hi < i_lo:
        i_hi = i_lo
    return list(range(i_lo, i_hi + 1))


class Backbone:
    """A frozen DINOv2 encoder plus the metadata the pipeline needs."""

    def __init__(self, params: InferParams, device: str = "cpu"):
        self.params = params
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(params.backbone)
        self.model = AutoModel.from_pretrained(params.backbone).eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

        cfg = self.model.config
        self.patch_size = int(cfg.patch_size)
        self.hidden_size = int(cfg.hidden_size)
        self.num_hidden_layers = int(cfg.num_hidden_layers)
        self.num_register_tokens = int(getattr(cfg, "num_register_tokens", 0) or 0)
        self.drop_front = 1 + self.num_register_tokens
        self.layer_indices = resolve_layer_indices(
            self.num_hidden_layers, params.layer_lo, params.layer_hi
        )

    @property
    def grid_size(self) -> tuple[int, int]:
        g = self.params.image_res // self.patch_size
        return g, g

    @property
    def n_params_m(self) -> float:
        return sum(p.numel() for p in self.model.parameters()) / 1e6

    @torch.no_grad()
    def patch_features(self, images: list) -> torch.Tensor:
        """Mean-pooled patch tokens of the selected blocks: [B, H_p, W_p, C].

        `output_attentions` is deliberately left off. The official implementation
        requests it for an optional saliency mask, which allocates an attention
        matrix per block and is what makes the published setting impossible to
        run here.
        """
        res = self.params.image_res
        inputs = self.processor(
            images=images,
            return_tensors="pt",
            do_resize=True,
            size={"height": res, "width": res},
            do_center_crop=False,
        ).to(self.device)
        out = self.model(**inputs, output_hidden_states=True)
        hs = out.hidden_states
        h_p, w_p = self.grid_size
        n_expected = h_p * w_p
        picked = [
            hs[i][:, self.drop_front : self.drop_front + n_expected, :]
            for i in self.layer_indices
        ]
        fused = torch.stack(picked, dim=0).mean(dim=0)
        return fused.reshape(fused.shape[0], h_p, w_p, fused.shape[-1])
