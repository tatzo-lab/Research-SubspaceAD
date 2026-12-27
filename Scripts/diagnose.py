#!/usr/bin/env python3
"""Cross-check: does src/ reproduce the official implementation's numbers?

Writes the synthetic set in MVTec-AD layout, prints the command that runs the
official SubspaceAD main.py on it, and re-scores the same images with src/ so
the two image AUROCs can be compared.

    git clone https://github.com/CLendering/SubspaceAD.git ../upstream/SubspaceAD
    python3 diagnose.py --upstream ../upstream/SubspaceAD --run-upstream
    python3 diagnose.py --attention-cost --image-res 448
    python3 diagnose.py --sweep-k --bsdata ../upstream/BSData
    python3 diagnose.py --subset-variance
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

from src.dataset.loader import load_bsdata, load_image
from src.dataset.synthetic import DEFECT_KINDS, build_split, export_mvtec_layout
from src.evaluation import metrics
from src.model.network import resolve_layer_indices
from src.model.pipeline import build_pipeline, fit_subspace
from src.model.postprocess import topk_mean
from src.model.preprocess import rotation_bank
from src.reporting import tables
from src.schemas.common import InferParams


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", default="../upstream/SubspaceAD")
    p.add_argument("--backbone", default="facebook/dinov2-with-registers-base")
    p.add_argument("--image-res", type=int, default=448)
    p.add_argument("--source-res", type=int, default=448)
    p.add_argument("--k-shot", type=int, default=1)
    p.add_argument("--aug-count", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="exp/diagnose")
    p.add_argument("--run-upstream", action="store_true", help="Actually invoke main.py.")
    p.add_argument("--attention-cost", action="store_true",
                   help="Measure what output_attentions=True costs on CPU.")
    p.add_argument("--sweep-k", action="store_true",
                   help="Sweep support size and rotation augmentation on real data.")
    p.add_argument("--subset-variance", action="store_true",
                   help="Spread over support subsets, from the --sweep-k cache.")
    p.add_argument("--bsdata", default="../upstream/BSData")
    p.add_argument("--k-values", type=int, nargs="+", default=[1, 4, 16, 32])
    p.add_argument("--n-ok", type=int, default=40)
    p.add_argument("--n-ng", type=int, default=40)
    p.add_argument("--window", type=int, default=0,
                   help="Native-pixel crop size for the sweep; 0 squashes the strip.")
    return p.parse_args()


def negative_layer_spec(backbone: str, lo: float, hi: float) -> tuple[str, int]:
    """Translate the relative depth band into the official --layers argument.

    The official default (-12..-18) indexes a 40-block backbone's hidden_states
    tuple and raises IndexError on anything smaller, so it has to be restated.
    """
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(backbone)
    n_layers = int(cfg.num_hidden_layers)
    idx = resolve_layer_indices(n_layers, lo, hi)
    n_hidden_states = n_layers + 1
    return ",".join(str(i - n_hidden_states) for i in idx), n_layers


def windows_of(image, window: int):
    """Non-overlapping-ish square windows covering the strip."""
    if window <= 0:
        return [image]
    w, h = image.size
    side = min(window, h)
    nx = max(1, int(np.ceil(w / side)))
    ny = max(1, int(np.ceil(h / side)))
    xs = [int(round(i * (w - side) / max(1, nx - 1))) for i in range(nx)] if nx > 1 else [0]
    ys = [int(round(j * (h - side) / max(1, ny - 1))) for j in range(ny)] if ny > 1 else [0]
    return [image.crop((x, y, x + side, y + side)) for y in ys for x in xs]



def sweep_support_size(args) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    params = InferParams(
        backbone=args.backbone, image_res=args.image_res,
        aug_count=args.aug_count, seed=args.seed,
    )
    max_k = max(args.k_values)
    data = load_bsdata(args.bsdata, n_ok=args.n_ok + max_k, n_ng=args.n_ng)
    support_images = [load_image(p) for p in data["ok_paths"][:max_k]]
    ok_images = [load_image(p) for p in data["ok_paths"][max_k : max_k + args.n_ok]]
    ng_images = [load_image(p) for p in data["ng_paths"]]

    pipeline = build_pipeline(params)
    if args.window:
        scale = params.image_res / float(args.window)
        print(f"window={args.window}px -> input {params.image_res}px "
              f"(one 14px patch covers {14 / scale:.1f} source px)")
    else:
        print(f"whole strip -> input {params.image_res}px "
              "(one 14px patch covers a stretched slice of the strip)")

    def features_of(image) -> list[np.ndarray]:
        return [pipeline.extract(w) for w in windows_of(image, args.window)]

    # The backbone pass is the expensive part and does not depend on the
    # subspace, so it is cached and every setting below reuses it.
    cache_path = os.path.join(
        args.out_dir, f"features_w{args.window}_r{args.image_res}_a{args.aug_count}.npz"
    )
    if os.path.exists(cache_path):
        print(f"loading cached features from {cache_path}")
        blob = np.load(cache_path)
        n_win = int(blob["n_windows"])
        flat = blob["test"].astype(np.float32)
        test_feats = [list(flat[i : i + n_win]) for i in range(0, len(flat), n_win)]
        labels = blob["labels"]
        support_feats_plain = list(blob["sup_plain"].astype(np.float32))
        support_feats_aug = list(blob["sup_aug"].astype(np.float32))
    else:
        print("extracting test features ...")
        test_feats, labels = [], []
        for img in ok_images:
            test_feats.append(features_of(img)); labels.append(0)
        for img in ng_images:
            test_feats.append(features_of(img)); labels.append(1)
        labels = np.asarray(labels)

        print("extracting support features ...")
        support_feats_plain, support_feats_aug = [], []
        for i, img in enumerate(support_images):
            for win in windows_of(img, args.window):
                support_feats_plain.append(pipeline.extract(win))
                for rot in rotation_bank([win], params)[1:]:
                    support_feats_aug.append(pipeline.extract(rot))
            if (i + 1) % 8 == 0:
                print(f"  support {i + 1}/{len(support_images)}", flush=True)
        # float16 stacked arrays: object arrays make the save slow and large.
        np.savez(
            cache_path,
            test=np.stack([f for feats in test_feats for f in feats]).astype(np.float16),
            n_windows=np.int32(len(test_feats[0])),
            labels=labels,
            sup_plain=np.stack(support_feats_plain).astype(np.float16),
            sup_aug=(np.stack(support_feats_aug).astype(np.float16)
                     if support_feats_aug else np.zeros((0, 1, 1, 1), dtype=np.float16)),
        )
        print(f"cached features to {cache_path}")

    per_image = max(1, len(support_feats_plain) // max(1, len(support_images)))
    rows = []
    for k in args.k_values:
        for use_aug in (False, True):
            plain = support_feats_plain[: k * per_image]
            bank = plain + (
                support_feats_aug[: k * per_image * params.aug_count] if use_aug else []
            )
            stacked = np.concatenate([f.reshape(-1, f.shape[-1]) for f in bank], axis=0)
            subspace = fit_subspace(stacked, params.pca_ev)
            pipeline.set_subspace(subspace)
            scores = np.asarray([
                max(pipeline.score_features(f)[0] for f in feats) for feats in test_feats
            ])
            auroc = metrics.image_auroc(labels, scores)
            _, f1 = metrics.best_f1_threshold(labels, scores)
            rows.append({
                "k_shot": k, "aug": use_aug, "n_fit_images": len(bank),
                "n_patches": int(stacked.shape[0]), "n_components": subspace.k,
                "image_auroc": auroc, "best_f1": f1,
            })
            print(f"k={k:3d} aug={'on ' if use_aug else 'off'} "
                  f"fit_imgs={len(bank):4d} k_pca={subspace.k:4d} "
                  f"AUROC={auroc:.3f} F1={f1:.3f}", flush=True)
            with open(os.path.join(args.out_dir, f"sweep_w{args.window}.json"), "w",
                      encoding="utf-8") as fh:
                json.dump({"config": vars(args), "rows": rows}, fh, indent=2)

    with open(os.path.join(args.out_dir, f"sweep_w{args.window}.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"config": vars(args), "rows": rows}, fh, indent=2)

    print()
    print(tables.markdown_table(
        ["良品枚数 k", "回転拡張", "学習画像数", "主成分数", "画像AUROC", "最良F1"],
        [[r["k_shot"], "あり" if r["aug"] else "なし", r["n_fit_images"],
          r["n_components"], f"{r['image_auroc'] * 100:.1f}", f"{r['best_f1']:.3f}"]
         for r in rows]))


def subset_variance(args) -> None:
    """Image AUROC over disjoint support subsets, without rotation.

    A single support set per k confounds the effect of k with the luck of the
    draw. Subsets of the cached support images separate the two.
    """
    cache_path = os.path.join(
        args.out_dir, f"features_w{args.window}_r{args.image_res}_a{args.aug_count}.npz"
    )
    blob = np.load(cache_path)
    if int(blob["n_windows"]) != 1:
        raise SystemExit("--subset-variance expects a cache made with --window 0")
    params = InferParams(backbone=args.backbone, image_res=args.image_res)
    test = blob["test"].astype(np.float32)
    support = blob["sup_plain"].astype(np.float32)
    n, dim = len(support), support.shape[-1]
    rows = []
    for k in args.k_values:
        # k=1 is thinned to every fourth image to keep the run short.
        groups = [list(range(i, i + k)) for i in range(0, n - k + 1, max(k, 4))]
        aurocs = []
        for group in groups:
            subspace = fit_subspace(support[group].reshape(-1, dim), params.pca_ev)
            scores = np.asarray([
                topk_mean(subspace.residual(f.reshape(-1, dim)), params.top_percent)
                for f in test
            ])
            aurocs.append(metrics.image_auroc(blob["labels"], scores))
        rows.append({"k_shot": k, "image_auroc": aurocs})
    with open(os.path.join(args.out_dir, "subset_variance.json"), "w",
              encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(tables.markdown_table(
        ["良品の枚数 k", "組の数", "画像AUROCの平均", "最小", "最大"],
        [[r["k_shot"], len(r["image_auroc"]), f"{np.mean(r['image_auroc']) * 100:.1f}",
          f"{min(r['image_auroc']) * 100:.1f}", f"{max(r['image_auroc']) * 100:.1f}"]
         for r in rows]))


def attention_cost(args) -> dict:
    """Peak memory of one forward pass with and without attention outputs.

    The official feature extractor always asks for attentions, because a
    background-saliency option may need them. Each block then materialises a
    tokens x tokens matrix per head, which is what puts the published setting
    out of reach of a small machine.
    """
    import torch

    from src.evaluation.evaluator import PeakRSS
    from src.model.network import Backbone

    params = InferParams(backbone=args.backbone, image_res=args.image_res)
    backbone = Backbone(params)
    image = build_split(res=args.source_res, seed=args.seed)["train_good"][0]
    res = params.image_res
    inputs = backbone.processor(
        images=[image], return_tensors="pt", do_resize=True,
        size={"height": res, "width": res}, do_center_crop=False,
    )
    cfg = backbone.model.config
    n_tokens = backbone.grid_size[0] * backbone.grid_size[1] + backbone.drop_front
    out = {}
    for flag in (False, True):
        if flag:
            try:
                backbone.model.set_attn_implementation("eager")
            except Exception:
                pass
        with torch.no_grad(), PeakRSS() as peak:
            backbone.model(**inputs, output_hidden_states=True, output_attentions=flag)
        out["with_attn_mb" if flag else "without_attn_mb"] = round(peak.peak_mb, 1)
    heads = int(getattr(cfg, "num_attention_heads", 12))
    layers = int(cfg.num_hidden_layers)
    out.update({
        "image_res": res, "n_tokens": n_tokens, "heads": heads, "layers": layers,
        "attn_tensor_gb": round(layers * heads * n_tokens ** 2 * 4 / 1024 ** 3, 2),
        # Same arithmetic for the published setting: DINOv2-G at 672 px.
        "paper_setting_attn_tensor_gb": round(
            40 * 24 * ((672 // 14) ** 2 + 5) ** 2 * 4 / 1024 ** 3, 1
        ),
    })
    return out


def main() -> None:
    args = parse_args()
    if args.sweep_k:
        os.makedirs(args.out_dir, exist_ok=True)
        sweep_support_size(args)
        return
    if args.subset_variance:
        subset_variance(args)
        return
    if args.attention_cost:
        cost = attention_cost(args)
        print(json.dumps(cost, indent=2))
        with open(os.path.join(args.out_dir if os.path.isdir(args.out_dir) else ".",
                               "attention_cost.json"), "w", encoding="utf-8") as fh:
            json.dump(cost, fh, indent=2)
        return
    os.makedirs(args.out_dir, exist_ok=True)
    params = InferParams(
        backbone=args.backbone, image_res=args.image_res,
        aug_count=args.aug_count, seed=args.seed,
    )
    split = build_split(res=args.source_res, seed=args.seed)
    data_root = os.path.abspath(os.path.join(args.out_dir, "mvtec_layout"))
    category_dir = export_mvtec_layout(split, data_root)
    print(f"MVTec-layout data written to {category_dir}")

    layer_spec, n_layers = negative_layer_spec(
        args.backbone, params.layer_lo, params.layer_hi
    )
    upstream = os.path.abspath(args.upstream)
    # numpy>=2 removed np.trapz, which main.py still calls in compute_aupro.
    # The shim restores it from outside instead of editing the upstream tree.
    shim = (
        "import sys, runpy, numpy as np;"
        "np.trapz = np.trapz if hasattr(np, 'trapz') else np.trapezoid;"
        "sys.argv = ['main.py'] + sys.argv[1:];"
        "runpy.run_path('main.py', run_name='__main__')"
    )
    cmd = [
        sys.executable, "-c", shim,
        "--dataset_name", "mvtec_ad",
        "--dataset_path", data_root,
        "--categories", "metal_plate",
        "--model_ckpt", args.backbone,
        "--image_res", str(args.image_res),
        "--k_shot", str(args.k_shot),
        "--aug_count", str(args.aug_count),
        "--pca_ev", str(params.pca_ev),
        # argparse reads a leading "-" as a flag, so this one needs "=".
        f"--layers={layer_spec}",
        "--agg_method", "mean",
        "--seed", str(args.seed),
        "--outdir", os.path.abspath(os.path.join(args.out_dir, "upstream_run")),
    ]
    print(f"backbone has {n_layers} blocks -> official --layers {layer_spec}")
    print("official command:\n  cd", upstream, "&& PYTHONPATH=src",
          " ".join(["python3", "-c", "<np.trapz shim>"] + cmd[3:]))

    if args.run_upstream:
        # main.py imports "src.subspacead.*" while its own modules import
        # "subspacead.*", so the package has to be importable as well as the
        # repo root being the working directory.
        env = dict(os.environ, PYTHONPATH=os.path.join(upstream, "src"))
        proc = subprocess.run(
            cmd, cwd=upstream, capture_output=True, text=True, env=env
        )
        text = proc.stdout + proc.stderr
        with open(os.path.join(args.out_dir, "upstream_stdout.txt"), "w",
                  encoding="utf-8") as fh:
            fh.write(text)
        tail = [
            ln for ln in text.splitlines()
            if any(key in ln for key in
                   ("AUROC", "AUPR", "AU-PRO", "Avg. time", "Median time",
                    "F1", "Error", "Traceback"))
        ][-22:]
        print("--- official output (tail) ---")
        print("\n".join(tail))

    pipeline = build_pipeline(params)
    pipeline.fit(split["train_good"][: args.k_shot])
    scores, labels = [], []
    for img in split["test_good"]:
        scores.append(pipeline.score(img)[0])
        labels.append(0)
    for kind in DEFECT_KINDS:
        for img, _ in split["defects"][kind]:
            scores.append(pipeline.score(img)[0])
            labels.append(1)
    ours = {
        "image_auroc": metrics.image_auroc(np.asarray(labels), np.asarray(scores)),
        "n_components": int(pipeline.fit_stats["n_components"]),
        "layers_hidden_states": pipeline.backbone.layer_indices,
        "official_layers_arg": layer_spec,
    }
    with open(os.path.join(args.out_dir, "ours.json"), "w", encoding="utf-8") as fh:
        json.dump(ours, fh, indent=2)
    print("src/ image AUROC: %.4f (k=%d components)" % (ours["image_auroc"], ours["n_components"]))


if __name__ == "__main__":
    main()
