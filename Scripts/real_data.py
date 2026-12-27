#!/usr/bin/env python3
"""Real surfaces: pitting defects on ball screw drive spindles (BSData).

Dataset: Schlagenhauf et al., "Industrial machine tool component surface defect
dataset", CC BY-SA 4.0, https://github.com/2Obe/BSData. Images are 1130x460
photographs of a real spindle surface; a defect is a pitting region given as a
polygon annotation. Nothing from the dataset is committed here; clone it next
to this repository and pass --bsdata.

    git clone https://github.com/2Obe/BSData.git ../upstream/BSData
    python3 real_data.py --bsdata ../upstream/BSData --n-ok 60 --n-ng 60
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image

from src.dataset.loader import load_bsdata, load_image, resize_mask
from src.evaluation import metrics
from src.model.pipeline import build_pipeline
from src.reporting import figures, tables
from src.schemas.common import InferParams

DOCS_IMAGES = os.path.join(os.path.dirname(__file__), "..", "docs", "images")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bsdata", default="../upstream/BSData")
    p.add_argument("--backbone", default="facebook/dinov2-with-registers-base")
    p.add_argument("--image-res", type=int, default=448)
    p.add_argument("--k-shot", type=int, default=4)
    p.add_argument("--aug-count", type=int, default=8)
    p.add_argument("--n-ok", type=int, default=60)
    p.add_argument("--n-ng", type=int, default=60)
    p.add_argument("--n-tiles", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="exp/real_data")
    p.add_argument("--figure-dir", default=DOCS_IMAGES)
    return p.parse_args()


def tile_boxes(width: int, height: int, n_tiles: int) -> list[tuple[int, int, int, int]]:
    """Square crops spanning the strip, overlapping where they must."""
    side = height
    if n_tiles <= 1 or width <= side:
        return [(0, 0, min(width, side), side)]
    step = (width - side) / (n_tiles - 1)
    return [(int(round(i * step)), 0, int(round(i * step)) + side, side)
            for i in range(n_tiles)]


def tiles_of(image: Image.Image, n_tiles: int) -> list[Image.Image]:
    return [image.crop(b) for b in tile_boxes(image.width, image.height, n_tiles)]


def score_whole(pipeline, image):
    """Squash the whole strip into the square the backbone expects."""
    score, grid = pipeline.score(image)
    return score, pipeline.pixel_map(grid), None


def score_tiled(pipeline, image, n_tiles: int):
    """Score each square crop at native scale; the worst tile decides."""
    best = (-np.inf, None, 0)
    for i, tile in enumerate(tiles_of(image, n_tiles)):
        s, grid = pipeline.score(tile)
        if s > best[0]:
            best = (s, pipeline.pixel_map(grid), i)
    return best


def mask_for_tile(mask: np.ndarray, image: Image.Image, tile_index: int, n_tiles: int, res: int):
    box = tile_boxes(image.width, image.height, n_tiles)[tile_index]
    return resize_mask(mask[box[1]:box[3], box[0]:box[2]], res)


def defect_tile_index(mask: np.ndarray, image: Image.Image, n_tiles: int) -> int:
    """The tile holding most of the annotated defect."""
    boxes = tile_boxes(image.width, image.height, n_tiles)
    areas = [int(mask[b[1]:b[3], b[0]:b[2]].sum()) for b in boxes]
    return int(np.argmax(areas))


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.figure_dir, exist_ok=True)

    data = load_bsdata(args.bsdata, n_ok=args.n_ok + args.k_shot, n_ng=args.n_ng)
    support_paths = data["ok_paths"][: args.k_shot]
    ok_paths = data["ok_paths"][args.k_shot : args.k_shot + args.n_ok]
    ng_paths, ng_masks = data["ng_paths"], data["ng_masks"]
    print(f"BSData: {data['n_ok_total']} OK / {data['n_ng_total']} NG in total; "
          f"using {len(support_paths)} support, {len(ok_paths)} OK, {len(ng_paths)} NG")

    defect_fracs = [float(m.mean()) for m in ng_masks]
    print("defect area fraction: median %.5f%%, max %.5f%%"
          % (100 * float(np.median(defect_fracs)), 100 * float(np.max(defect_fracs))))

    params = InferParams(
        backbone=args.backbone, image_res=args.image_res,
        aug_count=args.aug_count, seed=args.seed,
    )
    support_images = [load_image(p) for p in support_paths]
    ok_images = [load_image(p) for p in ok_paths]
    ng_images = [load_image(p) for p in ng_paths]

    results: dict[str, dict] = {}
    keep: dict[str, dict] = {}
    for mode in ("whole", "tiled"):
        pipeline = build_pipeline(params)
        if mode == "whole":
            pipeline.fit(support_images)
        else:
            tiles = [t for img in support_images for t in tiles_of(img, args.n_tiles)]
            pipeline.fit(tiles)
        print(f"[{mode}] fit on {int(pipeline.fit_stats['n_augmented'])} images, "
              f"k={int(pipeline.fit_stats['n_components'])}")

        scores, labels, pmaps, gts, records = [], [], [], [], []
        for img in ok_images:
            s, pm, ti = (score_whole(pipeline, img) if mode == "whole"
                         else score_tiled(pipeline, img, args.n_tiles))
            scores.append(s); labels.append(0)
            pmaps.append(pm)
            gts.append(np.zeros((params.image_res, params.image_res), dtype=np.uint8))
            records.append({"image": img, "score": s, "pixel_map": pm, "gt": None,
                            "tile": ti, "label": "OK",
                            "shown": {"tile": ti, "score": s, "pixel_map": pm,
                                      "gt": None}})
        for img, mask in zip(ng_images, ng_masks):
            s, pm, ti = (score_whole(pipeline, img) if mode == "whole"
                         else score_tiled(pipeline, img, args.n_tiles))
            gt = (resize_mask(mask, params.image_res) if mode == "whole"
                  else mask_for_tile(mask, img, ti, args.n_tiles, params.image_res))
            scores.append(s); labels.append(1)
            pmaps.append(pm); gts.append(gt)
            # For the figure, also score the tile that actually holds the
            # annotation, so the map can be read against the ground truth even
            # when a different tile won the image-level maximum.
            if mode == "tiled":
                d_ti = defect_tile_index(mask, img, args.n_tiles)
                d_tile = tiles_of(img, args.n_tiles)[d_ti]
                d_score, d_grid = pipeline.score(d_tile)
                shown = {"tile": d_ti, "score": d_score,
                         "pixel_map": pipeline.pixel_map(d_grid),
                         "gt": mask_for_tile(mask, img, d_ti, args.n_tiles,
                                             params.image_res)}
            else:
                shown = {"tile": None, "score": s, "pixel_map": pm, "gt": gt}
            records.append({"image": img, "score": s, "pixel_map": pm, "gt": gt,
                            "tile": ti, "label": "NG", "shown": shown})

        sa, la = np.asarray(scores), np.asarray(labels)
        thr_f1, best_f1 = metrics.best_f1_threshold(la, sa)
        thr_strict = metrics.threshold_at_fpr(la, sa, target_fpr=0.0)
        results[mode] = {
            "image_auroc": metrics.image_auroc(la, sa),
            "image_aupr": metrics.image_aupr(la, sa),
            "pixel_auroc": metrics.pixel_auroc(gts, pmaps),
            "best_f1": best_f1,
            "confusion_best_f1": metrics.confusion_at(la, sa, thr_f1),
            "confusion_zero_false_ng": metrics.confusion_at(la, sa, thr_strict),
            "n_components": int(pipeline.fit_stats["n_components"]),
        }
        keep[mode] = {"records": records, "thr_f1": thr_f1, "scores": sa, "labels": la}
        print(f"[{mode}] image AUROC {results[mode]['image_auroc']:.3f}, "
              f"best F1 {best_f1:.3f}, pixel AUROC {results[mode]['pixel_auroc']:.3f}")

    with open(os.path.join(args.out_dir, "real_data.json"), "w", encoding="utf-8") as fh:
        json.dump({"config": {"backbone": params.backbone, "image_res": params.image_res,
                              "k_shot": args.k_shot, "aug_count": params.aug_count,
                              "n_ok": len(ok_paths), "n_ng": len(ng_paths),
                              "n_tiles": args.n_tiles},
                   "defect_area_fraction_median": float(np.median(defect_fracs)),
                   "results": results}, fh, indent=2)

    best_mode = max(results, key=lambda m: results[m]["image_auroc"])
    sel = keep[best_mode]
    ngs = [r for r in sel["records"] if r["label"] == "NG"]
    oks = [r for r in sel["records"] if r["label"] == "OK"]
    rows = [
        {"rec": max(ngs, key=lambda r: r["shown"]["score"]), "name": "NG 欠陥に反応した例"},
        {"rec": min(ngs, key=lambda r: r["shown"]["score"]), "name": "NG 反応しなかった例"},
        {"rec": max(oks, key=lambda r: r["score"]), "name": "OK 最も疑われた例"},
    ]
    fig_rows = []
    for row in rows:
        r = row["rec"]
        shown = r["shown"]
        img = (r["image"] if best_mode == "whole" or shown["tile"] is None
               else tiles_of(r["image"], args.n_tiles)[shown["tile"]])
        fig_rows.append({"image": img, "pixel_map": shown["pixel_map"],
                         "label": row["name"], "score": shown["score"],
                         "gt": shown["gt"]})
    fig1 = figures.input_output_grid(
        fig_rows, os.path.join(args.figure_dir, "real_bsdata_io.png"),
        res=params.image_res,
        title=f"実写データ（ボールねじ表面）{best_mode} 条件での入出力",
    )
    fig2 = figures.score_separation(
        sel["scores"][sel["labels"] == 0], sel["scores"][sel["labels"] == 1],
        sel["thr_f1"], os.path.join(args.figure_dir, "real_bsdata_scores.png"),
        title=f"実写データの画像スコア分布（{best_mode} 条件, F1最大のしきい値）",
    )

    print()
    print(tables.markdown_table(
        ["条件", "画像AUROC", "画像AUPR", "画素AUROC", "最良F1", "主成分数 k"],
        [[{"whole": "全体リサイズ", "tiled": "タイル分割"}[m],
          f"{results[m]['image_auroc'] * 100:.1f}", f"{results[m]['image_aupr'] * 100:.1f}",
          f"{results[m]['pixel_auroc'] * 100:.1f}", f"{results[m]['best_f1']:.3f}",
          results[m]["n_components"]] for m in ("whole", "tiled")]))
    print()
    print(tables.markdown_table(
        ["条件", "しきい値基準", "正検出", "見逃し", "過検出", "正解率", "再現率"],
        [[{"whole": "全体リサイズ", "tiled": "タイル分割"}[m], name,
          c["tp"], c["fn"], c["fp"], f"{c['accuracy'] * 100:.1f}%", f"{c['recall'] * 100:.1f}%"]
         for m in ("whole", "tiled")
         for name, c in (("F1最大", results[m]["confusion_best_f1"]),
                         ("過検出ゼロ", results[m]["confusion_zero_false_ng"]))]))
    print(f"\nfigures: {fig1} {fig2}")


if __name__ == "__main__":
    main()
