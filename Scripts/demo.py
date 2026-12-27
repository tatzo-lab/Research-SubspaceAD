#!/usr/bin/env python3
"""Normal operation: SubspaceAD on a synthetic brushed-metal inspection set.

Fits the normal subspace on k defect-free images, judges OK/NG on a held-out
set, and writes the figures and tables the article's "動作実験（合成データ）" section uses.

    python3 demo.py --image-res 448 --k-shot 1
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from src.dataset.loader import resize_mask
from src.dataset.synthetic import DEFECT_KINDS, build_split
from src.evaluation import metrics
from src.model.pipeline import build_pipeline
from src.reporting import figures, tables
from src.schemas.common import InferParams
from src.schemas.experiment import RunConfig

DOCS_IMAGES = os.path.join(os.path.dirname(__file__), "..", "docs", "images")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", default="facebook/dinov2-with-registers-base")
    p.add_argument("--image-res", type=int, default=448)
    p.add_argument("--k-shot", type=int, default=1)
    p.add_argument("--aug-count", type=int, default=30)
    p.add_argument("--pca-ev", type=float, default=0.99)
    p.add_argument("--source-res", type=int, default=448, help="Synthetic image size.")
    p.add_argument("--out-dir", default="exp/demo")
    p.add_argument("--figure-dir", default=DOCS_IMAGES)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.figure_dir, exist_ok=True)

    params = InferParams(
        backbone=args.backbone,
        image_res=args.image_res,
        pca_ev=args.pca_ev,
        aug_count=args.aug_count,
        seed=args.seed,
    )
    config = RunConfig(name="synthetic-demo", params=params, k_shot=args.k_shot,
                       out_dir=args.out_dir)

    split = build_split(res=args.source_res, seed=args.seed)
    support = split["train_good"][: config.k_shot]

    pipeline = build_pipeline(params)
    print(
        f"backbone={params.backbone} params={pipeline.backbone.n_params_m:.1f}M "
        f"grid={pipeline.backbone.grid_size} layers(hidden_states)={pipeline.backbone.layer_indices}"
    )
    pipeline.fit(support)
    print("fit:", json.dumps({k: round(v, 2) for k, v in pipeline.fit_stats.items()}))

    records: list[dict] = []
    for img in split["test_good"]:
        records.append({"image": img, "label": "OK", "kind": "good", "gt": None})
    for kind in DEFECT_KINDS:
        for img, mask in split["defects"][kind]:
            records.append({"image": img, "label": "NG", "kind": kind, "gt": mask})

    scores, labels, pixel_maps, gts = [], [], [], []
    for rec in records:
        s, grid = pipeline.score(rec["image"])
        pm = pipeline.pixel_map(grid)
        rec["score"], rec["pixel_map_raw"] = s, pm
        scores.append(s)
        labels.append(1 if rec["label"] == "NG" else 0)
        # Pixel AUROC covers every test image, good ones included with an
        # all-zero mask, which is what the official implementation reports.
        pixel_maps.append(pm)
        gts.append(
            np.zeros((params.image_res, params.image_res), dtype=np.uint8)
            if rec["gt"] is None
            else resize_mask(rec["gt"], params.image_res)
        )
    scores_arr, labels_arr = np.asarray(scores), np.asarray(labels)

    i_auroc = metrics.image_auroc(labels_arr, scores_arr)
    i_aupr = metrics.image_aupr(labels_arr, scores_arr)
    p_auroc = metrics.pixel_auroc(gts, pixel_maps)
    thr_f1, best_f1 = metrics.best_f1_threshold(labels_arr, scores_arr)
    thr_strict = metrics.threshold_at_fpr(labels_arr, scores_arr, target_fpr=0.0)
    conf_f1 = metrics.confusion_at(labels_arr, scores_arr, thr_f1)
    conf_strict = metrics.confusion_at(labels_arr, scores_arr, thr_strict)

    per_kind = {}
    for kind in ("good",) + DEFECT_KINDS:
        sel = [r["score"] for r in records if r["kind"] == kind]
        hit = sum(1 for r in records if r["kind"] == kind and r["score"] >= thr_strict)
        per_kind[kind] = {
            "n": len(sel),
            "score_mean": float(np.mean(sel)),
            "score_min": float(np.min(sel)),
            "score_max": float(np.max(sel)),
            "flagged_ng": hit,
        }

    summary = {
        "config": {"backbone": params.backbone, "image_res": params.image_res,
                   "k_shot": config.k_shot, "aug_count": params.aug_count,
                   "pca_ev": params.pca_ev, "layers": pipeline.backbone.layer_indices},
        "fit": pipeline.fit_stats,
        "image_auroc": i_auroc, "image_aupr": i_aupr, "pixel_auroc": p_auroc,
        "best_f1": best_f1, "confusion_best_f1": conf_f1,
        "confusion_zero_false_ng": conf_strict,
        "per_kind": per_kind,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    rows = []
    ok_rec = min((r for r in records if r["kind"] == "good"), key=lambda r: r["score"])
    rows.append(ok_rec)
    for kind in DEFECT_KINDS:
        rows.append(max((r for r in records if r["kind"] == kind), key=lambda r: r["score"]))
    fig_rows = [
        {"image": r["image"], "pixel_map": r["pixel_map_raw"],
         "label": {"good": "OK (良品)", "scratch": "NG 傷", "dent": "NG 打痕",
                   "contamination": "NG 異物"}[r["kind"]],
         "score": r["score"],
         "gt": None if r["gt"] is None else resize_mask(r["gt"], params.image_res)}
        for r in rows
    ]
    fig1 = figures.input_output_grid(
        fig_rows, os.path.join(args.figure_dir, "demo_synthetic_io.png"),
        res=params.image_res,
        title=f"合成データ 1-shot（{params.backbone.split('/')[-1]}, {params.image_res}px）",
    )
    fig2 = figures.score_separation(
        np.asarray([r["score"] for r in records if r["label"] == "OK"]),
        np.asarray([r["score"] for r in records if r["label"] == "NG"]),
        thr_strict, os.path.join(args.figure_dir, "demo_synthetic_scores.png"),
        title="合成データでの画像スコア分布（しきい値は良品の最大値）",
    )

    print(tables.markdown_table(
        ["指標", "値"],
        [["画像AUROC", f"{i_auroc * 100:.1f}"], ["画像AUPR", f"{i_aupr * 100:.1f}"],
         ["画素AUROC", f"{p_auroc * 100:.1f}"],
         ["主成分数 k", str(int(pipeline.fit_stats['n_components']))],
         ["特徴次元", str(int(pipeline.fit_stats['feature_dim']))],
         ["学習パッチ数", str(int(pipeline.fit_stats['n_patches']))]]))
    print()
    print(tables.markdown_table(
        ["種別", "枚数", "スコア平均", "スコア最小", "スコア最大", "NG判定"],
        [[tables.KIND_LABELS[k], v["n"], f"{v['score_mean']:.1f}", f"{v['score_min']:.1f}",
          f"{v['score_max']:.1f}", f"{v['flagged_ng']}/{v['n']}"]
         for k, v in per_kind.items()]))
    print(f"\nfigures: {fig1} {fig2}")
    print("summary:", os.path.join(args.out_dir, "summary.json"))


if __name__ == "__main__":
    main()
