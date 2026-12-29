import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.inference import DEFAULT_MEAN, DEFAULT_STD, compute_ela  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SegmentationCSVDataset(Dataset):
    """Loads (image, mask) pairs from a split CSV, supporting 3ch RGB or 6ch RGB+ELA."""

    def __init__(
        self,
        csv_path: Path,
        img_size: int,
        in_channels: int,
        ela_quality: int = 90,
        augment: bool = False,
    ) -> None:
        with csv_path.open("r", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.img_size = img_size
        self.in_channels = in_channels
        self.ela_quality = ela_quality
        self.augment = augment
        self.mean = np.asarray(DEFAULT_MEAN, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(DEFAULT_STD, dtype=np.float32).reshape(1, 1, 3)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[idx]
        bgr = cv2.imread(row["image_path"])
        if bgr is None:
            raise FileNotFoundError(f"Unreadable image: {row['image_path']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        mask_path = row.get("mask_path", "").strip()
        if mask_path:
            mask_raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_raw is None:
                raise FileNotFoundError(f"Unreadable mask: {mask_path}")
            mask = (mask_raw > 127).astype(np.float32)
        else:
            mask = np.zeros(rgb.shape[:2], dtype=np.float32)

        ela = compute_ela(rgb, quality=self.ela_quality) if self.in_channels == 6 else None

        rgb_r = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        mask_r = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        ela_r = (
            cv2.resize(ela, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            if ela is not None
            else None
        )

        if self.augment:
            if random.random() < 0.5:
                rgb_r = np.ascontiguousarray(np.fliplr(rgb_r))
                mask_r = np.ascontiguousarray(np.fliplr(mask_r))
                if ela_r is not None:
                    ela_r = np.ascontiguousarray(np.fliplr(ela_r))
            if random.random() < 0.5:
                rgb_r = np.ascontiguousarray(np.flipud(rgb_r))
                mask_r = np.ascontiguousarray(np.flipud(mask_r))
                if ela_r is not None:
                    ela_r = np.ascontiguousarray(np.flipud(ela_r))
            k = random.randint(0, 3)
            if k:
                rgb_r = np.ascontiguousarray(np.rot90(rgb_r, k))
                mask_r = np.ascontiguousarray(np.rot90(mask_r, k))
                if ela_r is not None:
                    ela_r = np.ascontiguousarray(np.rot90(ela_r, k))

        rgb_norm = (rgb_r.astype(np.float32) / 255.0 - self.mean) / self.std
        if ela_r is not None:
            ela_norm = ela_r.astype(np.float32) / 255.0
            stacked = np.concatenate([rgb_norm, ela_norm], axis=2)
        else:
            stacked = rgb_norm

        x = torch.from_numpy(np.transpose(stacked, (2, 0, 1)).astype(np.float32))
        y = torch.from_numpy(mask_r).unsqueeze(0).float()
        label = int(row.get("label", 1 if mask_path else 0))
        return x, y, label


def compute_batch_metrics(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6
) -> tuple[float, float]:
    preds = (torch.sigmoid(logits) > threshold).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    p_sum = preds.sum(dim=(1, 2, 3))
    t_sum = targets.sum(dim=(1, 2, 3))
    union = p_sum + t_sum - inter
    iou = ((inter + eps) / (union + eps)).mean().item()
    dice = ((2 * inter + eps) / (p_sum + t_sum + eps)).mean().item()
    return iou, dice


def build_model(arch: str, encoder: str, in_channels: int) -> nn.Module:
    if arch == "unetplusplus":
        return smp.UnetPlusPlus(
            encoder_name=encoder,
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=1,
        )
    return smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet",
        in_channels=in_channels,
        classes=1,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train VeriPixel forgery localization model.")
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--val-csv", required=True, type=Path)
    parser.add_argument("--test-csv", default=None, type=Path)
    parser.add_argument("--arch", choices=["unet", "unetplusplus"], default="unetplusplus")
    parser.add_argument("--encoder", default="efficientnet-b3")
    parser.add_argument("--in-channels", choices=[3, 6], type=int, default=6)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--ela-quality", type=int, default=90)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--loss", choices=["bce_dice", "focal_dice"], default="focal_dice")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("models/casia2_best_checkpoint.pth"))
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_ds = SegmentationCSVDataset(
        args.train_csv, args.img_size, args.in_channels, args.ela_quality, augment=True
    )
    val_ds = SegmentationCSVDataset(
        args.val_csv, args.img_size, args.in_channels, args.ela_quality, augment=False
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=len(train_ds) >= args.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
    )

    model = build_model(args.arch, args.encoder, args.in_channels).to(device)
    if args.loss == "focal_dice":
        primary_loss: nn.Module = smp.losses.FocalLoss(mode="binary")
    else:
        primary_loss = nn.BCEWithLogitsLoss()
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)

    def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return 0.5 * primary_loss(logits, targets) + 0.5 * dice_loss(logits, targets)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_val_iou = -1.0
    no_improve = 0
    arch_label = "UnetPlusPlus" if args.arch == "unetplusplus" else "Unet"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item())
        train_loss /= max(len(train_loader), 1)

        model.eval()
        val_loss, val_iou, val_dice = 0.0, 0.0, 0.0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x)
                    val_loss += float(criterion(logits, y).item())
                iou, dice = compute_batch_metrics(logits, y)
                val_iou += iou
                val_dice += dice
        n_val = max(len(val_loader), 1)
        val_loss /= n_val
        val_iou /= n_val
        val_dice /= n_val
        scheduler.step()

        print(
            f"Epoch [{epoch:02d}/{args.epochs}] | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val IoU: {val_iou:.4f} | Val F1: {val_dice:.4f}"
        )

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            no_improve = 0
            # Pure-primitive metadata keeps checkpoints loadable under weights_only=True.
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": arch_label,
                    "encoder_name": args.encoder,
                    "in_channels": int(args.in_channels),
                    "img_size": int(args.img_size),
                    "ela_quality": int(args.ela_quality),
                    "best_threshold": 0.5,
                    "best_val_iou": float(best_val_iou),
                    "seed": int(args.seed),
                    "mean": [float(v) for v in DEFAULT_MEAN],
                    "std": [float(v) for v in DEFAULT_STD],
                },
                args.out,
            )
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    ckpt = torch.load(args.out, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_probs, all_masks = [], []
    with torch.no_grad():
        for x, y, _ in val_loader:
            probs = torch.sigmoid(model(x.to(device))).cpu()
            all_probs.append(probs)
            all_masks.append(y)
    probs_cat = torch.cat(all_probs, dim=0)
    masks_cat = torch.cat(all_masks, dim=0)

    best_t, best_t_iou = 0.5, -1.0
    for t in [round(0.20 + 0.05 * i, 2) for i in range(13)]:
        preds = (probs_cat > t).float()
        inter = (preds * masks_cat).sum(dim=(1, 2, 3))
        union = preds.sum(dim=(1, 2, 3)) + masks_cat.sum(dim=(1, 2, 3)) - inter
        iou = float(((inter + 1e-6) / (union + 1e-6)).mean().item())
        if iou > best_t_iou:
            best_t_iou, best_t = iou, float(t)

    ckpt["best_threshold"] = float(best_t)
    ckpt["best_val_iou"] = float(best_t_iou)
    torch.save(ckpt, args.out)
    print(f"Saved checkpoint to {args.out} | best_threshold={best_t:.2f} | val_iou={best_t_iou:.4f}")

    if args.test_csv is not None and args.test_csv.is_file():
        test_ds = SegmentationCSVDataset(
            args.test_csv, args.img_size, args.in_channels, args.ela_quality, augment=False
        )
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
        test_iou, test_dice = 0.0, 0.0
        with torch.no_grad():
            for x, y, _ in test_loader:
                logits = model(x.to(device))
                iou, dice = compute_batch_metrics(logits, y.to(device), threshold=best_t)
                test_iou += iou
                test_dice += dice
        n_test = max(len(test_loader), 1)
        print(f"Test IoU: {test_iou / n_test:.4f} | Test F1: {test_dice / n_test:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
