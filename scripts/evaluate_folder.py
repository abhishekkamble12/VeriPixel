import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.inference import TamperDetector  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def collect_images(folder: Path, limit: int) -> list[Path]:
    files = sorted(
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not p.name.lower().endswith("_gt.png")
    )
    return files[:limit] if limit > 0 else files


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


def _find_mask_for_image(image_path: Path, mask_dir: Path) -> Path | None:
    candidates = [
        mask_dir / f"{image_path.stem}_gt.png",
        mask_dir / f"{image_path.stem}.png",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate tamper localization over a folder or split CSV (with optional GT masks)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--folder", type=Path, help="Folder of images")
    group.add_argument("--csv", type=Path, help="Split CSV with image_path[,mask_path,label]")
    parser.add_argument(
        "--mask-dir",
        default=None,
        type=Path,
        help="Optional directory of ground-truth masks (<stem>_gt.png or <stem>.png)",
    )
    parser.add_argument(
        "--ckpt",
        default=Path("models/casia2_best_checkpoint.pth"),
        type=Path,
        help="Path to checkpoint file",
    )
    parser.add_argument(
        "--threshold",
        default=None,
        type=float,
        help="Override detection threshold (defaults to checkpoint best_threshold)",
    )
    parser.add_argument(
        "--limit",
        default=200,
        type=int,
        help="Maximum number of images to evaluate (default: 200; <=0 for all)",
    )
    args = parser.parse_args()

    try:
        detector = TamperDetector(args.ckpt)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    samples: list[tuple[Path, Path | None, int | None]] = []
    if args.csv is not None:
        if not args.csv.is_file():
            print(f"Error: CSV not found: {args.csv}", file=sys.stderr)
            return 1
        with args.csv.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if args.limit > 0:
            rows = rows[: args.limit]
        for row in rows:
            img_p = Path(row["image_path"])
            m_str = row.get("mask_path", "").strip()
            mask_p = Path(m_str) if m_str else None
            lbl = int(row["label"]) if "label" in row and row["label"] != "" else None
            samples.append((img_p, mask_p, lbl))
    else:
        if not args.folder.is_dir():
            print(f"Error: folder not found: {args.folder}", file=sys.stderr)
            return 1
        for img_p in collect_images(args.folder, args.limit):
            mask_p = _find_mask_for_image(img_p, args.mask_dir) if args.mask_dir else None
            lbl = 1 if mask_p is not None else None
            samples.append((img_p, mask_p, lbl))

    if not samples:
        print("No supported images found.")
        return 0

    flagged_pcts: list[float] = []
    ious: list[float] = []
    f1s: list[float] = []
    aucs: list[float] = []
    auth_flagged_pcts: list[float] = []

    for img_path, mask_path, label in samples:
        with Image.open(img_path) as img:
            rgb_np = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
        result = detector.predict(rgb_np, threshold=args.threshold)
        flagged_pcts.append(result["forged_pct"])

        gt_mask: np.ndarray | None = None
        if mask_path is not None and mask_path.is_file():
            raw_m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if raw_m is not None:
                if raw_m.shape[:2] != rgb_np.shape[:2]:
                    raw_m = cv2.resize(
                        raw_m,
                        (rgb_np.shape[1], rgb_np.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                gt_mask = (raw_m > 127).astype(np.float32)
        elif label == 0:
            gt_mask = np.zeros(rgb_np.shape[:2], dtype=np.float32)

        if label == 0:
            auth_flagged_pcts.append(result["forged_pct"])

        if gt_mask is not None and gt_mask.sum() > 0:
            pred = result["mask"].astype(np.float32)
            inter = float((pred * gt_mask).sum())
            union = float(pred.sum() + gt_mask.sum() - inter)
            iou = (inter + 1e-6) / (union + 1e-6)
            f1 = (2.0 * inter + 1e-6) / (float(pred.sum() + gt_mask.sum()) + 1e-6)
            ious.append(iou)
            f1s.append(f1)
            auc = compute_pixel_auc(gt_mask, result["prob_map"])
            if auc is not None:
                aucs.append(auc)

    arr = np.asarray(flagged_pcts, dtype=np.float64)
    print(f"Source: {args.csv or args.folder}")
    print(
        f"Model: {detector.arch_name} ({detector.encoder_name}, "
        f"in_channels={detector.in_channels}, img_size={detector.img_size}, "
        f"device={detector.device.type})"
    )
    print(f"Count: {len(arr)}")
    print(f"Mean flagged %: {arr.mean():.2f}%")
    print(f"Median flagged %: {np.median(arr):.2f}%")
    print(f"Images > 1% flagged: {(arr > 1.0).mean() * 100.0:.2f}%")
    print(f"Images > 5% flagged: {(arr > 5.0).mean() * 100.0:.2f}%")

    if ious:
        print(f"Tampered Samples Evaluated (with GT): {len(ious)}")
        print(f"Mean IoU: {np.mean(ious):.4f}")
        print(f"Mean Pixel F1: {np.mean(f1s):.4f}")
        if aucs:
            print(f"Mean Pixel ROC-AUC: {np.mean(aucs):.4f}")
    if auth_flagged_pcts:
        auth_arr = np.asarray(auth_flagged_pcts, dtype=np.float64)
        print(f"Authentic Samples Evaluated: {len(auth_arr)}")
        print(f"Authentic Mean Flagged %: {auth_arr.mean():.2f}%")
        print(f"Authentic FPR (>1.5% flagged): {(auth_arr >= 1.5).mean() * 100.0:.2f}%")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
