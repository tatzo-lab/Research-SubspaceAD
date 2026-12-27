"""Figures for the article: always input next to output."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Japanese labels need a CJK face: the first three are Linux, the last is macOS.
for _face in ("Noto Sans CJK JP", "IPAGothic", "IPAPGothic", "Hiragino Sans"):
    if any(f.name == _face for f in matplotlib.font_manager.fontManager.ttflist):
        matplotlib.rcParams["font.family"] = _face
        break
matplotlib.rcParams["axes.unicode_minus"] = False

_CMAP = "inferno"


def _square(image: Image.Image, res: int) -> np.ndarray:
    return np.asarray(image.convert("RGB").resize((res, res), Image.Resampling.BILINEAR))


def input_output_grid(
    rows: list[dict],
    out_path: str,
    res: int,
    title: str | None = None,
    show_gt: bool = True,
) -> str:
    """One row per example: input, anomaly map, overlay, and ground truth.

    Each row dict takes: image (PIL), pixel_map (HxW float, raw scores), label
    (str), score (float), and optionally gt (HxW binary). Every row is drawn on
    one shared colour scale, so a good part looks flat instead of being
    stretched to full range by per-image normalisation.
    """
    vmax = max(float(np.max(r["pixel_map"])) for r in rows)
    vmax = vmax if vmax > 0 else 1.0
    has_gt = show_gt and any(r.get("gt") is not None for r in rows)
    n_cols = 4 if has_gt else 3
    fig, axes = plt.subplots(
        len(rows), n_cols, figsize=(2.5 * n_cols, 2.65 * len(rows)), squeeze=False
    )
    col_titles = ["入力", "異常スコア", "重ね合わせ"] + (["正解マスク"] if has_gt else [])

    for r, row in enumerate(rows):
        img = _square(row["image"], res)
        pm = np.asarray(row["pixel_map"], dtype=np.float32)
        axes[r][0].imshow(img)
        axes[r][0].set_ylabel(
            f"{row['label']}\nscore={row['score']:.1f}", fontsize=8, rotation=0,
            ha="right", va="center", labelpad=34,
        )
        im = axes[r][1].imshow(pm, cmap=_CMAP, vmin=0.0, vmax=vmax)
        axes[r][2].imshow(img)
        axes[r][2].imshow(pm, cmap=_CMAP, vmin=0.0, vmax=vmax, alpha=0.55)
        if has_gt:
            gt = row.get("gt")
            axes[r][3].imshow(
                np.zeros_like(pm) if gt is None else np.asarray(gt, dtype=np.float32),
                cmap="gray", vmin=0.0, vmax=1.0,
            )
        for c in range(n_cols):
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])
            if r == 0:
                axes[r][c].set_title(col_titles[c], fontsize=9)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.016, pad=0.02)
    cbar.set_label("パッチの異常スコア（全行で共通スケール）", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def score_separation(
    ok_scores: np.ndarray,
    ng_scores: np.ndarray,
    threshold: float,
    out_path: str,
    title: str,
) -> str:
    """Image-score distribution of OK vs NG with the decision threshold."""
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.scatter(
        ok_scores, np.zeros_like(ok_scores) + 0.08, s=22, alpha=0.75, label="OK (良品)",
        color="#2b6cb0", edgecolors="none",
    )
    ax.scatter(
        ng_scores, np.zeros_like(ng_scores) - 0.08, s=22, alpha=0.75, label="NG (不良)",
        color="#c53030", edgecolors="none",
    )
    ax.axvline(threshold, color="#444", ls="--", lw=1.2, label=f"しきい値 {threshold:.1f}")
    ax.set_ylim(-0.35, 0.35)
    ax.set_yticks([])
    ax.set_xlabel("画像の異常スコア（上位1%パッチのスコアの平均）", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def latency_curve(
    resolutions: list[int], median_ms: list[float], peak_mb: list[float], out_path: str,
    threads: int,
) -> str:
    """Latency and peak memory against input resolution."""
    fig, ax1 = plt.subplots(figsize=(6.0, 3.1))
    ax1.plot(resolutions, median_ms, "o-", color="#2b6cb0", label="推論時間 中央値")
    ax1.set_xlabel("入力解像度 [px]", fontsize=9)
    ax1.set_ylabel("1枚あたり推論時間 [ms]", fontsize=9, color="#2b6cb0")
    ax1.tick_params(axis="y", labelcolor="#2b6cb0")
    ax1.set_ylim(0, max(median_ms) * 1.15)
    ax2 = ax1.twinx()
    ax2.plot(resolutions, peak_mb, "s--", color="#c53030", label="ピークRSS")
    ax2.set_ylabel("ピークRSS [MB]", fontsize=9, color="#c53030")
    ax2.tick_params(axis="y", labelcolor="#c53030")
    # Both axes start at zero: memory barely moves with resolution, and an
    # auto-scaled axis would turn a few percent into a dramatic climb.
    ax2.set_ylim(0, max(peak_mb) * 1.15)
    ax1.set_title(f"解像度ごとの推論時間とピークメモリ（CPU {threads}スレッド）", fontsize=10)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
