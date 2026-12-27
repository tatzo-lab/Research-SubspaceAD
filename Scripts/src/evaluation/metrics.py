"""Metrics for OK/NG judgement and defect localisation.

Deliberately specific to this paper's protocol rather than generalised: image
AUROC on the top-1% aggregated score, pixel AUROC on the raw smoothed map, and
the OK/NG confusion that an inspection line actually cares about.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels).astype(int)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, np.asarray(scores, dtype=np.float64)))


def image_aupr(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels).astype(int)
    if labels.min() == labels.max():
        return float("nan")
    return float(average_precision_score(labels, np.asarray(scores, dtype=np.float64)))


def pixel_auroc(gt_masks: list[np.ndarray], pixel_maps: list[np.ndarray]) -> float:
    """AUROC over every pixel of every image, on raw (unnormalised) scores."""
    if not gt_masks:
        return float("nan")
    y = np.concatenate([m.reshape(-1).astype(int) for m in gt_masks])
    s = np.concatenate([p.reshape(-1).astype(np.float64) for p in pixel_maps])
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Threshold maximising F1 for the NG class, and that F1."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    candidates = np.unique(scores)
    if candidates.size == 0:
        return float("nan"), float("nan")
    mids = np.concatenate(
        [[candidates[0] - 1e-9], (candidates[:-1] + candidates[1:]) / 2.0, [candidates[-1] + 1e-9]]
    )
    best_t, best_f1 = float(mids[0]), -1.0
    for t in mids:
        pred = (scores >= t).astype(int)
        tp = int(np.sum((pred == 1) & (labels == 1)))
        fp = int(np.sum((pred == 1) & (labels == 0)))
        fn = int(np.sum((pred == 0) & (labels == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom else 0.0
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def threshold_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.0) -> float:
    """Smallest threshold whose false-NG rate on OK parts is <= target_fpr.

    target_fpr = 0 is the "never scrap a good part" operating point.
    """
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    ok_scores = scores[labels == 0]
    if ok_scores.size == 0:
        return float(np.min(scores))
    q = 100.0 * (1.0 - target_fpr)
    return float(np.percentile(ok_scores, min(100.0, q)) + 1e-12)


def confusion_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """OK/NG counts and rates at one threshold. NG is the positive class."""
    labels = np.asarray(labels).astype(int)
    pred = (np.asarray(scores, dtype=np.float64) >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (labels == 1)))
    tn = int(np.sum((pred == 0) & (labels == 0)))
    fp = int(np.sum((pred == 1) & (labels == 0)))
    fn = int(np.sum((pred == 0) & (labels == 1)))
    n = tp + tn + fp + fn
    return {
        "threshold": float(threshold),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / n if n else float("nan"),
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "false_ng_rate": fp / (fp + tn) if (fp + tn) else float("nan"),
    }
