import argparse
import sys
from pathlib import Path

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
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return files[:limit] if limit > 0 else files


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch-evaluate tamper localization over a folder of images."
    )
    parser.add_argument("--folder", required=True, type=Path, help="Folder of images")
    parser.add_argument(
        "--ckpt",
        default="models/casia2_best_checkpoint.pth",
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
        help="Maximum number of images to evaluate (default: 200)",
    )
    args = parser.parse_args()

    if not args.folder.is_dir():
        print(f"Error: folder not found: {args.folder}", file=sys.stderr)
        return 1

    try:
        detector = TamperDetector(args.ckpt)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    image_paths = collect_images(args.folder, args.limit)
    if not image_paths:
        print(f"No supported images found in {args.folder}")
        return 0

    flagged_pcts: list[float] = []
    for path in image_paths:
        with Image.open(path) as img:
            rgb_np = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
        result = detector.predict(rgb_np, threshold=args.threshold)
        flagged_pcts.append(result["forged_pct"])

    arr = np.asarray(flagged_pcts, dtype=np.float64)
    gt_1 = float((arr > 1.0).mean() * 100.0)
    gt_5 = float((arr > 5.0).mean() * 100.0)

    print(f"Folder: {args.folder}")
    print(
        f"Model: {detector.arch_name} ({detector.encoder_name}, "
        f"in_channels={detector.in_channels}, device={detector.device.type})"
    )
    print(f"Count: {len(arr)}")
    print(f"Mean flagged %: {arr.mean():.2f}%")
    print(f"Median flagged %: {np.median(arr):.2f}%")
    print(f"Images > 1% flagged: {gt_1:.2f}%")
    print(f"Images > 5% flagged: {gt_5:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
