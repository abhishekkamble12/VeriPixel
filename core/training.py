"""Training, threshold tuning, and evaluation for VeriPixel localization models.

Used by both ```scripts/train.py``` and the root ```notebook.ipynb```, so the notebook
and CLI share one implementation.
"""

from __future__ import annotations

import csv
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from core.dataset import SegmentationCSVDataset
from core.images import binarize_mask, load_aligned_mask
from core.inference import DEFAULT_MEAN, DEFAULT_STD
from core.metrics import compute_pixel_auc, mask_iou_f1, per_image_iou_f1
from core.runs import checkpoint_write_paths, find_best_checkpoint, find_last_checkpoint

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "baseline": {
        "arch": "unet",
        "encoder": "resnet34",
        "in_channels": 3,
        "img_size": 256,
        "loss": "bce_dice",
    },
    "ela": {
        "arch": "unetplusplus",
        "encoder": "efficientnet-b3",
        "in_channels": 6,
        "img_size": 384,
        "loss": "focal_dice",
    },
}

THRESHOLD_GRID = [round(0.20 + 0.05 * i, 2) for i in range(13)]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and ``random`` inside a DataLoader worker."""
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_model(
    arch: str, encoder: str, in_channels: int, encoder_weights: str | None = "imagenet"
) -> nn.Module:
    """Build a segmentation model. ``encoder_weights=None`` skips ImageNet download."""
    key = arch.strip().lower()
    model_cls = smp.UnetPlusPlus if key in {"unetplusplus", "unetpp"} else smp.Unet
    return model_cls(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=1,
    )


def arch_label(arch: str) -> str:
    """Return the checkpoint architecture label for ``arch``."""
    key = arch.strip().lower()
    return "UnetPlusPlus" if key in {"unetplusplus", "unetpp"} else "Unet"


def atomic_save(obj: Any, path: str | Path) -> None:
    """Write a checkpoint to a temp file and rename it, so interruptions never corrupt it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj: Any, path: str | Path) -> None:
    """Atomically write ``obj`` as indented JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def make_loader(
    csv_path: str | Path,
    img_size: int,
    in_channels: int,
    ela_quality: int,
    batch_size: int,
    augment: bool,
    num_workers: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool,
) -> tuple[SegmentationCSVDataset, DataLoader]:
    """Build a dataset and a seeded DataLoader for one split CSV."""
    ds = SegmentationCSVDataset(csv_path, img_size, in_channels, ela_quality, augment=augment)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=augment and len(ds) > batch_size,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    return ds, loader


def _checkpoint_metadata(cfg: dict[str, Any], best_val_iou: float) -> dict[str, Any]:
    # Pure-primitive metadata keeps checkpoints loadable under weights_only=True.
    return {
        "arch": arch_label(cfg["arch"]),
        "encoder_name": str(cfg["encoder"]),
        "in_channels": int(cfg["in_channels"]),
        "img_size": int(cfg["img_size"]),
        "ela_quality": int(cfg["ela_quality"]),
        "best_threshold": 0.5,
        "best_val_iou": float(best_val_iou),
        "seed": int(cfg["seed"]),
        "mean": [float(v) for v in DEFAULT_MEAN],
        "std": [float(v) for v in DEFAULT_STD],
    }


def train_model(
    cfg: dict[str, Any],
    train_csv: str | Path,
    val_csv: str | Path,
    run_dir: str | Path,
    resume: str | Path | None = None,
    log: Any = print,
) -> dict[str, Any]:
    """Train with AMP (CUDA), early stopping, and per-epoch best/last checkpoints.

    Writes into ```run_dir```:
      - ```checkpoints/best.pth```: inference-ready dict (weights_only safe)
      - ```checkpoints/last.pth```: full training state for resuming
      - ```history.json```: per-epoch losses and validation metrics

    Existing runs that still use the old flat names (```best_checkpoint.pth``` /
    ```last_checkpoint.pth``` in the run root) keep writing those files so resume
    stays consistent.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = checkpoint_write_paths(run_dir)
    history_path = run_dir / "history.json"

    seed_everything(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_device = "cuda" if use_amp else "cpu"
    log(f"Device: {device} | AMP: {use_amp}")

    _, train_loader = make_loader(
        train_csv, cfg["img_size"], cfg["in_channels"], cfg["ela_quality"], cfg["batch_size"],
        True, cfg["num_workers"], True, cfg["seed"], use_amp,
    )
    _, val_loader = make_loader(
        val_csv, cfg["img_size"], cfg["in_channels"], cfg["ela_quality"], cfg["batch_size"],
        False, cfg["num_workers"], False, cfg["seed"], use_amp,
    )

    model = build_model(
        cfg["arch"], cfg["encoder"], cfg["in_channels"], cfg.get("encoder_weights", "imagenet")
    ).to(device)
    primary_loss: nn.Module = (
        smp.losses.FocalLoss(mode="binary")
        if cfg["loss"] == "focal_dice"
        else nn.BCEWithLogitsLoss()
    )
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)

    def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return 0.5 * primary_loss(logits, targets) + 0.5 * dice_loss(logits, targets)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(cfg["epochs"]), 1), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler(amp_device, enabled=use_amp)

    start_epoch = 1
    best_val_iou = -1.0
    no_improve = 0
    history: dict[str, list[float]] = {
        "train_loss": [], "val_loss": [], "val_iou": [], "val_dice": [], "lr": []
    }

    if resume:
        resume_path = Path(resume)
        if resume_path.is_dir():
            found = find_last_checkpoint(resume_path)
            if found is None:
                raise FileNotFoundError(
                    f"No last checkpoint in {resume_path}. Expected checkpoints/last.pth "
                    "or last_checkpoint.pth."
                )
            resume_path = found
        state = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if state.get("scaler_state_dict"):
            scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_val_iou = float(state["best_val_iou"])
        no_improve = int(state.get("no_improve", 0))
        history = {k: list(v) for k, v in state["history"].items()}
        log(f"Resumed from {resume_path} at epoch {start_epoch} (best val IoU {best_val_iou:.4f})")

    epochs = int(cfg["epochs"])
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_loss_sum, train_n = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(amp_device, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.item()) * int(x.size(0))
            train_n += int(x.size(0))
        train_loss = train_loss_sum / max(train_n, 1)

        model.eval()
        val_loss_sum, val_loss_n = 0.0, 0
        tampered_ious: list[float] = []
        tampered_dices: list[float] = []
        with torch.no_grad():
            for x, y, labels in val_loader:
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast(amp_device, enabled=use_amp):
                    logits = model(x)
                    batch_loss = criterion(logits, y)
                val_loss_sum += float(batch_loss.item()) * int(x.size(0))
                val_loss_n += int(x.size(0))
                iou_vec, dice_vec = per_image_iou_f1(logits.float(), y)
                for i, label in enumerate(labels.tolist()):
                    if int(label) == 1:
                        tampered_ious.append(float(iou_vec[i].item()))
                        tampered_dices.append(float(dice_vec[i].item()))
        val_loss = val_loss_sum / max(val_loss_n, 1)
        # Tampered-only means: authentic empty masks otherwise score ~1.0 IoU.
        val_iou = float(np.mean(tampered_ious)) if tampered_ious else 0.0
        val_dice = float(np.mean(tampered_dices)) if tampered_dices else 0.0
        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_iou"].append(val_iou)
        history["val_dice"].append(val_dice)
        history["lr"].append(lr_now)
        log(
            f"Epoch [{epoch:02d}/{epochs}] | LR: {lr_now:.1e} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f} | Val F1: {val_dice:.4f}"
        )

        improved = val_iou > best_val_iou
        if improved:
            best_val_iou = val_iou
            no_improve = 0
            atomic_save(
                {"model_state_dict": model.state_dict(), **_checkpoint_metadata(cfg, best_val_iou)},
                best_path,
            )
            log(f"  -> Saved new best checkpoint (Val IoU: {best_val_iou:.4f})")
        else:
            no_improve += 1

        atomic_save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "epoch": int(epoch),
                "best_val_iou": float(best_val_iou),
                "no_improve": int(no_improve),
                "history": history,
                **_checkpoint_metadata(cfg, best_val_iou),
            },
            last_path,
        )
        write_json(history, history_path)

        if no_improve >= int(cfg["patience"]):
            log(f"Early stopping triggered at epoch {epoch}.")
            break

    resolved_best = find_best_checkpoint(run_dir) or best_path
    resolved_last = find_last_checkpoint(run_dir) or last_path
    if not resolved_best.is_file():
        raise RuntimeError(
            f"No best checkpoint in {run_dir}. Train at least one epoch or resume from an earlier run."
        )
    return {
        "best_path": str(resolved_best),
        "last_path": str(resolved_last),
        "history": history,
        "best_val_iou": float(best_val_iou),
        "device": device.type,
    }


def _predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probs_all, masks_all, labels_all = [], [], []
    use_amp = device.type == "cuda"
    amp_device = "cuda" if use_amp else "cpu"
    with torch.no_grad():
        for x, y, labels in loader:
            with torch.amp.autocast(amp_device, enabled=use_amp):
                probs = torch.sigmoid(model(x.to(device)))
            probs_all.append(probs.float().cpu())
            masks_all.append(y)
            labels_all.append(labels)
    if not probs_all:
        raise RuntimeError("Cannot predict on an empty DataLoader")
    return torch.cat(probs_all), torch.cat(masks_all), torch.cat(labels_all)


def tune_threshold(
    checkpoint_path: str | Path,
    val_csv: str | Path,
    cfg: dict[str, Any],
    thresholds: list[float] | None = None,
    log: Any = print,
) -> dict[str, Any]:
    """Pick the threshold with the best tampered-only mean IoU on validation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = build_model(cfg["arch"], cfg["encoder"], cfg["in_channels"], encoder_weights=None).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, val_loader = make_loader(
        val_csv, int(ckpt["img_size"]), int(ckpt["in_channels"]), int(ckpt["ela_quality"]),
        cfg["batch_size"], False, cfg["num_workers"], False, cfg["seed"], device.type == "cuda",
    )
    probs, masks, labels = _predict_probs(model, val_loader, device)
    tampered = labels.reshape(-1) == 1
    if bool(tampered.any()):
        probs = probs[tampered]
        masks = masks[tampered]

    curve = []
    best_t, best_iou = 0.5, -1.0
    for t in thresholds or THRESHOLD_GRID:
        preds = (probs >= t).float()
        inter = (preds * masks).sum(dim=(1, 2, 3))
        union = preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) - inter
        iou = float(((inter + 1e-6) / (union + 1e-6)).mean().item())
        curve.append({"threshold": float(t), "val_iou": iou})
        if iou > best_iou:
            best_iou, best_t = iou, float(t)

    ckpt["best_threshold"] = float(best_t)
    ckpt["threshold_val_iou"] = float(best_iou)
    atomic_save(ckpt, checkpoint_path)
    log(f"Tuned threshold on validation split: {best_t:.2f} (val IoU {best_iou:.4f})")
    return {"best_threshold": float(best_t), "val_iou": float(best_iou), "curve": curve}


def evaluate_split(
    checkpoint_path: str | Path,
    csv_path: str | Path,
    cfg: dict[str, Any],
    threshold: float | None = None,
    authentic_flag_pct: float = 1.5,
) -> dict[str, Any]:
    """Per-image evaluation at native resolution, mirroring ```TamperDetector.predict```.

    Returns summary metrics plus one row per image (IoU/F1/AUC for tampered images,
    flagged-area percentage for authentic images).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not (isinstance(ckpt, dict) and "model_state_dict" in ckpt):
        raise ValueError("evaluate_split expects a structured VeriPixel checkpoint")
    img_size = int(ckpt["img_size"])
    in_channels = int(ckpt["in_channels"])
    ela_quality = int(ckpt.get("ela_quality", 90))
    thr = float(ckpt.get("best_threshold", 0.5)) if threshold is None else float(threshold)

    model = build_model(cfg["arch"], cfg["encoder"], in_channels, encoder_weights=None).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds, loader = make_loader(
        csv_path, img_size, in_channels, ela_quality, cfg["batch_size"],
        False, cfg["num_workers"], False, cfg["seed"], device.type == "cuda",
    )
    use_amp = device.type == "cuda"
    amp_device = "cuda" if use_amp else "cpu"
    rows: list[dict[str, Any]] = []
    index = 0
    with torch.no_grad():
        for x, _, labels in loader:
            with torch.amp.autocast(amp_device, enabled=use_amp):
                probs = torch.sigmoid(model(x.to(device)))
            probs = probs.float().cpu().numpy()[:, 0]
            for b in range(probs.shape[0]):
                meta = ds.rows[index]
                index += 1
                prob_small = probs[b]
                h, w = int(meta["height"]), int(meta["width"])
                prob = cv2.resize(prob_small, (w, h), interpolation=cv2.INTER_LINEAR)
                pred = (prob >= thr).astype(np.float32)
                label = int(labels[b])
                mask_path = meta.get("mask_path", "").strip()
                if label == 1 and mask_path:
                    gt = binarize_mask(load_aligned_mask(mask_path, meta["image_path"]))
                    if gt.shape[:2] != (h, w):
                        gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
                else:
                    gt = np.zeros((h, w), dtype=np.float32)
                flagged_pct = float(pred.mean() * 100.0)
                row: dict[str, Any] = {
                    "filename": meta.get("filename", Path(meta["image_path"]).name),
                    "image_path": meta["image_path"],
                    "mask_path": mask_path,
                    "label": label,
                    "forgery_type": meta.get("forgery_type", "tampered" if label else "authentic"),
                    "flagged_pct": round(flagged_pct, 4),
                    "iou": "",
                    "f1": "",
                    "auc": "",
                }
                if label == 1 and gt.sum() > 0:
                    iou, f1 = mask_iou_f1(pred, gt)
                    auc = compute_pixel_auc(gt, prob)
                    row["iou"] = round(iou, 6)
                    row["f1"] = round(f1, 6)
                    row["auc"] = "" if auc is None else round(auc, 6)
                rows.append(row)

    tampered = [r for r in rows if r["iou"] != ""]
    authentic = [r for r in rows if r["label"] == 0]

    def _mean(key: str, items: list[dict[str, Any]]) -> float | None:
        vals = [float(r[key]) for r in items if r[key] != ""]
        return float(np.mean(vals)) if vals else None

    per_type: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tampered:
        grouped[str(r["forgery_type"])].append(r)
    for name, items in sorted(grouped.items()):
        per_type[name] = {
            "count": len(items),
            "iou": _mean("iou", items),
            "f1": _mean("f1", items),
            "auc": _mean("auc", items),
        }

    summary = {
        "checkpoint": str(checkpoint_path),
        "csv": str(csv_path),
        "threshold": thr,
        "images": len(rows),
        "tampered_evaluated": len(tampered),
        "iou": _mean("iou", tampered),
        "f1": _mean("f1", tampered),
        "auc": _mean("auc", tampered),
        "per_forgery_type": per_type,
        "authentic_evaluated": len(authentic),
        "authentic_mean_flagged_pct": (
            float(np.mean([r["flagged_pct"] for r in authentic])) if authentic else None
        ),
        "authentic_fpr": (
            float(np.mean([r["flagged_pct"] >= authentic_flag_pct for r in authentic]))
            if authentic
            else None
        ),
        "authentic_flag_pct_threshold": authentic_flag_pct,
    }
    return {"summary": summary, "rows": rows}


def save_evaluation(result: dict[str, Any], out_dir: str | Path, prefix: str = "test") -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{prefix}_metrics.json"
    csv_path = out_dir / f"{prefix}_per_image.csv"
    write_json(result["summary"], json_path)
    fields = ["filename", "image_path", "mask_path", "label", "forgery_type", "flagged_pct", "iou", "f1", "auc"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["rows"])
    return {"metrics_json": str(json_path), "per_image_csv": str(csv_path)}
