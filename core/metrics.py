"""Pixel-level localization metrics shared by training, evaluation, and the notebook."""

from __future__ import annotations

import numpy as np
import torch


def compute_batch_metrics(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6
) -> tuple[float, float]:
    """Mean per-image IoU and Dice/F1 for a batch of logits."""
    preds = (torch.sigmoid(logits) > threshold).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    p_sum = preds.sum(dim=(1, 2, 3))
    t_sum = targets.sum(dim=(1, 2, 3))
    union = p_sum + t_sum - inter
    iou = ((inter + eps) / (union + eps)).mean().item()
    dice = ((2 * inter + eps) / (p_sum + t_sum + eps)).mean().item()
    return iou, dice


def mask_iou_f1(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> tuple[float, float]:
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    inter = float((pred * gt).sum())
    union = float(pred.sum() + gt.sum() - inter)
    iou = (inter + eps) / (union + eps)
    f1 = (2.0 * inter + eps) / (float(pred.sum() + gt.sum()) + eps)
    return float(iou), float(f1)


def compute_pixel_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute exact ROC-AUC via sorting without external dependencies."""
    y_true = y_true.astype(np.uint8).ravel()
    y_score = y_score.astype(np.float64).ravel()
    pos_total = int(y_true.sum())
    neg_total = int(y_true.size - pos_total)
    if pos_total == 0 or neg_total == 0:
        return None

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tps = np.cumsum(y_sorted, dtype=np.float64)
    fps = np.cumsum(1 - y_sorted, dtype=np.float64)
    tpr = np.concatenate([[0.0], tps / pos_total])
    fpr = np.concatenate([[0.0], fps / neg_total])
    return float(np.trapezoid(tpr, fpr))
