"""Metric correctness: threshold rule, empty masks, ties, and per-image means."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.metrics import (  # noqa: E402
    compute_batch_metrics,
    compute_pixel_auc,
    mask_iou_f1,
    per_image_iou_f1,
)


def test_threshold_uses_greater_or_equal() -> None:
    logits = torch.zeros(1, 1, 2, 2)
    # sigmoid(0) == 0.5, so >= 0.5 flags every pixel and > 0.5 flags none.
    targets = torch.ones(1, 1, 2, 2)
    iou_ge, _ = compute_batch_metrics(logits, targets, threshold=0.5)
    assert iou_ge == pytest.approx(1.0)


def test_empty_authentic_masks_score_one_when_prediction_is_empty() -> None:
    pred = np.zeros((4, 4), dtype=np.float32)
    gt = np.zeros((4, 4), dtype=np.float32)
    iou, f1 = mask_iou_f1(pred, gt)
    assert iou == pytest.approx(1.0)
    assert f1 == pytest.approx(1.0)


def test_empty_gt_with_false_positives_is_near_zero() -> None:
    pred = np.ones((4, 4), dtype=np.float32)
    gt = np.zeros((4, 4), dtype=np.float32)
    iou, f1 = mask_iou_f1(pred, gt)
    assert iou < 1e-5
    assert f1 < 1e-5


def test_compute_batch_metrics_can_ignore_authentic_images() -> None:
    logits = torch.tensor(
        [
            [[[10.0, 10.0], [10.0, 10.0]]],
            [[[-10.0, -10.0], [-10.0, -10.0]]],
        ]
    )
    targets = torch.tensor(
        [
            [[[1.0, 1.0], [1.0, 1.0]]],
            [[[0.0, 0.0], [0.0, 0.0]]],
        ]
    )
    labels = torch.tensor([1, 0])
    iou_all, _ = compute_batch_metrics(logits, targets)
    iou_tp, _ = compute_batch_metrics(logits, targets, labels=labels)
    assert iou_all == pytest.approx(1.0)
    assert iou_tp == pytest.approx(1.0)

    # Authentic image with a full false-positive prediction should not drag
    # the tampered-only mean down, but it does drag the unfiltered mean.
    logits_fp = logits.clone()
    logits_fp[1] = 10.0
    iou_all_fp, _ = compute_batch_metrics(logits_fp, targets)
    iou_tp_fp, _ = compute_batch_metrics(logits_fp, targets, labels=labels)
    assert iou_tp_fp == pytest.approx(1.0)
    assert iou_all_fp < 0.6


def test_auc_ties_do_not_depend_on_pixel_order() -> None:
    y_true = np.array([0, 1, 0, 1], dtype=np.uint8)
    y_score = np.array([0.4, 0.4, 0.4, 0.4], dtype=np.float64)
    auc = compute_pixel_auc(y_true, y_score)
    assert auc == pytest.approx(0.5)
    auc_rev = compute_pixel_auc(y_true[::-1], y_score[::-1])
    assert auc_rev == pytest.approx(0.5)


def test_auc_none_when_a_class_is_missing() -> None:
    assert compute_pixel_auc(np.zeros((2, 2)), np.ones((2, 2))) is None
    assert compute_pixel_auc(np.ones((2, 2)), np.ones((2, 2))) is None


def test_per_image_iou_matches_mask_iou() -> None:
    logits = torch.tensor([[[[10.0, -10.0], [10.0, -10.0]]]])
    targets = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    iou, f1 = per_image_iou_f1(logits, targets)
    pred = (torch.sigmoid(logits) >= 0.5).numpy()[0, 0]
    exp_iou, exp_f1 = mask_iou_f1(pred, targets.numpy()[0, 0])
    assert float(iou[0]) == pytest.approx(exp_iou)
    assert float(f1[0]) == pytest.approx(exp_f1)
