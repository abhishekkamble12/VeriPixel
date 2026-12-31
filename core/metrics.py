"""Pixel-level localization metrics shared by training, evaluation, and the notebook."""

from __future__ import annotations

import numpy as np
import torch

DEFAULT_THRESHOLD = 0.5
DEFAULT_EPS = 1e-6


def binarize_probs(probs: torch.Tensor, threshold: float = DEFAULT_THRESHOLD) -> torch.Tensor:
    """Threshold probabilities with the same ``>=`` rule used at inference."""
    return (probs >= threshold).to(dtype=torch.float32)


def per_image_iou_f1(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = DEFAULT_THRESHOLD,
    eps: float = DEFAULT_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-image IoU and Dice/F1 for a batch of logits.

    Empty-empty pairs (authentic images with no predicted positives) score 1.0
    because of ``eps``. Callers that report tampered-only metrics should mask
    by label rather than relying on this value.
    """
    preds = binarize_probs(torch.sigmoid(logits), threshold)
    inter = (preds * targets).sum(dim=(1, 2, 3))
    p_sum = preds.sum(dim=(1, 2, 3))
    t_sum = targets.sum(dim=(1, 2, 3))
    union = p_sum + t_sum - inter
    iou = (inter + eps) / (union + eps)
    dice = (2 * inter + eps) / (p_sum + t_sum + eps)
    return iou, dice


def compute_batch_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = DEFAULT_THRESHOLD,
    eps: float = DEFAULT_EPS,
    labels: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Mean per-image IoU and Dice/F1 for a batch of logits.

    When ``labels`` is given, only tampered images (label == 1) contribute.
    Authentic empty masks otherwise inflate the mean toward 1.0.
    """
    iou, dice = per_image_iou_f1(logits, targets, threshold=threshold, eps=eps)
    if labels is not None:
        keep = labels.reshape(-1) == 1
        if bool(keep.any()):
            iou = iou[keep]
            dice = dice[keep]
        else:
            return float("nan"), float("nan")
    return float(iou.mean().item()), float(dice.mean().item())


def mask_iou_f1(
    pred: np.ndarray, gt: np.ndarray, eps: float = DEFAULT_EPS
) -> tuple[float, float]:
    """IoU and pixel F1 for one binary prediction / ground-truth pair."""
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    inter = float((pred * gt).sum())
    union = float(pred.sum() + gt.sum() - inter)
    iou = (inter + eps) / (union + eps)
    f1 = (2.0 * inter + eps) / (float(pred.sum() + gt.sum()) + eps)
    return float(iou), float(f1)


def compute_pixel_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Pixel ROC-AUC via Mann-Whitney ranks, with average ranks for tied scores.

    Returns ``None`` when either class is absent (authentic empty masks, or a
    fully forged map). Tied scores must not depend on pixel raster order.
    """
    y_true = y_true.astype(np.uint8).ravel()
    y_score = y_score.astype(np.float64).ravel()
    pos_total = int(y_true.sum())
    neg_total = int(y_true.size - pos_total)
    if pos_total == 0 or neg_total == 0:
        return None

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(y_score.size, dtype=np.float64)
    start = 0
    n = int(y_score.size)
    while start < n:
        end = start + 1
        while end < n and sorted_scores[end] == sorted_scores[start]:
            end += 1
        # 1-based average rank for the tied block.
        avg_rank = 0.5 * (start + 1 + end)
        ranks[order[start:end]] = avg_rank
        start = end

    sum_pos_ranks = float(ranks[y_true == 1].sum())
    auc = (sum_pos_ranks - pos_total * (pos_total + 1) / 2.0) / (pos_total * neg_total)
    return float(auc)
