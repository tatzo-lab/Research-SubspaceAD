"""Unit tests for the OK/NG decision metrics."""

import numpy as np
import pytest

from src.evaluation import metrics


def test_perfect_separation_scores_one():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert metrics.image_auroc(labels, scores) == pytest.approx(1.0)
    assert metrics.image_aupr(labels, scores) == pytest.approx(1.0)


def test_single_class_returns_nan_rather_than_crashing():
    assert np.isnan(metrics.image_auroc(np.zeros(4), np.arange(4.0)))


def test_best_f1_threshold_separates_a_clean_split():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([1.0, 1.5, 2.0, 8.0, 9.0, 10.0])
    thr, f1 = metrics.best_f1_threshold(labels, scores)
    assert f1 == pytest.approx(1.0)
    assert 2.0 < thr <= 8.0


def test_zero_false_ng_threshold_clears_every_good_part():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([1.0, 7.0, 6.0, 9.0])
    thr = metrics.threshold_at_fpr(labels, scores, target_fpr=0.0)
    conf = metrics.confusion_at(labels, scores, thr)
    assert conf["fp"] == 0
    assert conf["fn"] == 1  # the 6.0 defect hides under the worst good part


def test_confusion_counts_add_up():
    labels = np.array([0, 0, 1, 1, 1])
    scores = np.array([1.0, 5.0, 2.0, 6.0, 7.0])
    conf = metrics.confusion_at(labels, scores, threshold=4.0)
    assert conf["tp"] + conf["tn"] + conf["fp"] + conf["fn"] == labels.size
    assert conf["recall"] == pytest.approx(2 / 3)


def test_pixel_auroc_uses_every_image_including_clean_ones():
    gts = [np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 4), dtype=np.uint8)]
    gts[1][1, 1] = 1
    maps = [np.zeros((4, 4)), np.zeros((4, 4))]
    maps[1][1, 1] = 5.0
    assert metrics.pixel_auroc(gts, maps) == pytest.approx(1.0)
