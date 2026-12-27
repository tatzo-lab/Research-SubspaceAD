#!/usr/bin/env python3
"""Inference latency and peak memory of SubspaceAD on CPU.

Sweeps input resolution at a fixed backbone, then backbone size at a fixed
resolution. The representative input and its anomaly map are written from the
same generation path as the sweep, so the figure in the article and the numbers
in the table come from one run.

    python3 benchmark.py --repeats 5
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from src.dataset.synthetic import make_defective, make_normal
from src.evaluation.evaluator import PeakRSS, set_threads, time_inference
from src.model.pipeline import build_pipeline
from src.reporting import figures, tables
from src.schemas.common import InferParams

DOCS_IMAGES = os.path.join(os.path.dirname(__file__), "..", "docs", "images")
BACKBONES = {
    "small": "facebook/dinov2-with-registers-small",
    "base": "facebook/dinov2-with-registers-base",
    "large": "facebook/dinov2-with-registers-large",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resolutions", type=int, nargs="+", default=[224, 308, 392, 448, 518])
    p.add_argument("--backbones", nargs="+", default=["small", "base", "large"])
    p.add_argument("--backbone-res", type=int, default=308)
    p.add_argument("--sweep-backbone", default="base")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--threads", type=int, default=0, help="0 keeps the torch default.")
    p.add_argument("--aug-count", type=int, default=30)
    p.add_argument("--source-res", type=int, default=448)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="exp/benchmark")
    p.add_argument("--figure-dir", default=DOCS_IMAGES)
    p.add_argument("--redraw", action="store_true",
                   help="Redraw the latency figure from a previous benchmark.json.")
    p.add_argument("--single", action="store_true",
                   help="Measure one setting and print JSON. Used internally.")
    p.add_argument("--single-backbone", default="base")
    p.add_argument("--single-res", type=int, default=308)
    return p.parse_args()


def environment() -> dict:
    import sklearn
    import transformers

    cpu_name = "unknown"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu_name = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem_gb = float("nan")
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem_gb = float(line.split()[1]) / 1024.0 / 1024.0
                    break
    except OSError:
        pass
    physical = None
    if sys.platform == "darwin":
        def sysctl(key: str) -> str:
            return subprocess.run(["sysctl", "-n", key], capture_output=True,
                                  text=True, check=True).stdout.strip()

        cpu_name = sysctl("machdep.cpu.brand_string")
        mem_gb = float(sysctl("hw.memsize")) / 1024.0 ** 3
        physical = int(sysctl("hw.physicalcpu"))
    return {
        "cpu": cpu_name,
        "cores": os.cpu_count(),
        "physical_cores": physical,
        "mem_gb": round(mem_gb, 1),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
    }


def measure(params: InferParams, support, probe, repeats: int, warmup: int) -> dict:
    pipeline = build_pipeline(params)
    t0 = time.perf_counter()
    with PeakRSS() as fit_peak:
        pipeline.fit(support)
    fit_s = time.perf_counter() - t0
    timing = time_inference(pipeline, probe, repeats=repeats, warmup=warmup)
    return {
        "backbone": params.backbone,
        "image_res": params.image_res,
        "n_params_m": round(pipeline.backbone.n_params_m, 1),
        "grid": list(pipeline.backbone.grid_size),
        "feature_dim": int(pipeline.fit_stats["feature_dim"]),
        "n_components": int(pipeline.fit_stats["n_components"]),
        "fit_s": round(fit_s, 2),
        "fit_peak_rss_mb": round(fit_peak.peak_mb, 1),
        **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in timing.items()},
        "_pipeline": pipeline,
    }


def measure_in_subprocess(short: str, res: int, args) -> dict:
    """Each setting gets a fresh interpreter.

    Resident set size never shrinks back after a large allocation is freed, so
    measuring several settings in one process reports the running maximum
    instead of what each setting needs.
    """
    cmd = [
        sys.executable, os.path.abspath(__file__), "--single",
        "--single-backbone", short, "--single-res", str(res),
        "--repeats", str(args.repeats), "--warmup", str(args.warmup),
        "--aug-count", str(args.aug_count), "--source-res", str(args.source_res),
        "--seed", str(args.seed),
    ]
    if args.threads:
        cmd += ["--threads", str(args.threads)]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          cwd=os.path.dirname(os.path.abspath(__file__)))
    if proc.returncode != 0:
        raise RuntimeError(f"child failed for {short}@{res}:\n{proc.stderr[-2000:]}")
    payload = proc.stdout.strip().splitlines()[-1]
    return json.loads(payload)


def run_single(args) -> None:
    if args.threads:
        set_threads(args.threads)
    support = [make_normal(res=args.source_res, seed=args.seed)]
    probe_ng, _ = make_defective("dent", res=args.source_res, seed=args.seed + 2100)
    params = InferParams(
        backbone=BACKBONES[args.single_backbone], image_res=args.single_res,
        aug_count=args.aug_count, seed=args.seed,
    )
    row = measure(params, support, probe_ng, args.repeats, args.warmup)
    row.pop("_pipeline", None)
    row["short"] = args.single_backbone
    print(json.dumps(row))


def main() -> None:
    args = parse_args()
    if args.single:
        run_single(args)
        return
    if args.redraw:
        with open(os.path.join(args.out_dir, "benchmark.json"), encoding="utf-8") as fh:
            saved = json.load(fh)
        rows = saved["resolution_sweep"]
        path = figures.latency_curve(
            [r["image_res"] for r in rows], [r["median_ms"] for r in rows],
            [r["peak_rss_mb"] for r in rows],
            os.path.join(args.figure_dir, "benchmark_latency.png"),
            threads=int(rows[0]["torch_threads"]),
        )
        print("redrew", path)
        return
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.figure_dir, exist_ok=True)
    if args.threads:
        set_threads(args.threads)

    env = environment()
    print(json.dumps(env, indent=2))

    support = [make_normal(res=args.source_res, seed=args.seed)]
    probe_ok = make_normal(res=args.source_res, seed=args.seed + 1000)
    probe_ng, probe_mask = make_defective("dent", res=args.source_res, seed=args.seed + 2100)

    res_rows = []
    for res in args.resolutions:
        row = measure_in_subprocess(args.sweep_backbone, res, args)
        print(f"res={res}: {row['median_ms']:.0f} ms, peak {row['peak_rss_mb']:.0f} MB, k={row['n_components']}")
        res_rows.append(row)

    bb_rows = []
    for name in args.backbones:
        row = measure_in_subprocess(name, args.backbone_res, args)
        print(f"{name}: {row['median_ms']:.0f} ms, peak {row['peak_rss_mb']:.0f} MB, k={row['n_components']}")
        bb_rows.append(row)

    # The representative condition's input and output, from the same path as
    # the sweep, so the figure cannot drift from the table.
    rep = next(
        (r for r in res_rows if r["image_res"] == args.backbone_res), res_rows[-1]
    )
    rep_params = InferParams(
        backbone=rep["backbone"], image_res=rep["image_res"],
        aug_count=args.aug_count, seed=args.seed,
    )
    pipe = build_pipeline(rep_params)
    pipe.fit(support)
    from src.dataset.loader import resize_mask

    rows_fig = []
    for img, label, gt in (
        (probe_ok, "OK (良品)", None), (probe_ng, "NG 打痕", probe_mask)
    ):
        score, grid = pipe.score(img)
        rows_fig.append({
            "image": img, "pixel_map": pipe.pixel_map(grid), "label": label,
            "score": score,
            "gt": None if gt is None else resize_mask(gt, rep["image_res"]),
        })
    fig_io = figures.input_output_grid(
        rows_fig, os.path.join(args.figure_dir, "benchmark_probe_io.png"),
        res=rep["image_res"],
        title=f"計測に使った入力と出力（{rep['image_res']}px, {rep['backbone'].split('/')[-1]}）",
    )
    fig_curve = figures.latency_curve(
        [r["image_res"] for r in res_rows],
        [r["median_ms"] for r in res_rows],
        [r["peak_rss_mb"] for r in res_rows],
        os.path.join(args.figure_dir, "benchmark_latency.png"),
        threads=int(res_rows[0]["torch_threads"]),
    )

    with open(os.path.join(args.out_dir, "benchmark.json"), "w", encoding="utf-8") as fh:
        json.dump({"environment": env, "resolution_sweep": res_rows,
                   "backbone_sweep": bb_rows}, fh, indent=2)

    print()
    print(tables.markdown_table(
        ["入力解像度", "パッチ格子", "主成分数 k", "推論時間 中央値", "最小〜最大", "ピークRSS", "部分空間構築"],
        [[f"{r['image_res']}px", f"{r['grid'][0]}×{r['grid'][1]}", r["n_components"],
          f"{r['median_ms']:.0f} ms", f"{r['min_ms']:.0f}〜{r['max_ms']:.0f} ms",
          f"{r['peak_rss_mb']:.0f} MB", f"{r['fit_s']:.0f} s"] for r in res_rows]))
    print()
    print(tables.markdown_table(
        ["DINOv2のモデル", "パラメータ数", "特徴次元", "主成分数 k", "推論時間 中央値", "ピークRSS"],
        [[r["backbone"].split("/")[-1], f"{r['n_params_m']:.0f}M", r["feature_dim"],
          r["n_components"], f"{r['median_ms']:.0f} ms", f"{r['peak_rss_mb']:.0f} MB"]
         for r in bb_rows]))
    print(f"\nfigures: {fig_io} {fig_curve}")


if __name__ == "__main__":
    main()
