"""Train a VeriPixel forgery localization model (CLI wrapper around core.training)."""

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.dataset import SegmentationCSVDataset  # noqa: E402,F401  (backward-compatible import)
from core.metrics import compute_batch_metrics  # noqa: E402,F401
from core.training import (  # noqa: E402
    build_model,
    evaluate_split,
    save_evaluation,
    seed_everything,
    train_model,
    tune_threshold,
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
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Folder for best/last checkpoints, history, and metrics (default: alongside --out).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from a last_checkpoint.pth file or a run directory containing one.",
    )
    parser.add_argument(
        "--encoder-weights",
        default="imagenet",
        help="Encoder pretraining ('imagenet') or 'none' for random initialization.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir or args.out.parent
    cfg = {
        "arch": args.arch,
        "encoder": args.encoder,
        "in_channels": args.in_channels,
        "img_size": args.img_size,
        "ela_quality": args.ela_quality,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "loss": args.loss,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "encoder_weights": None if args.encoder_weights.lower() == "none" else args.encoder_weights,
    }

    result = train_model(cfg, args.train_csv, args.val_csv, run_dir, resume=args.resume)
    tuned = tune_threshold(result["best_path"], args.val_csv, cfg)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if Path(result["best_path"]).resolve() != args.out.resolve():
        shutil.copy2(result["best_path"], args.out)
    print(
        f"Saved checkpoint to {args.out} | best_threshold={tuned['best_threshold']:.2f} | "
        f"val_iou={tuned['val_iou']:.4f}"
    )

    if args.test_csv is not None and args.test_csv.is_file():
        evaluation = evaluate_split(args.out, args.test_csv, cfg)
        paths = save_evaluation(evaluation, run_dir, prefix="test")
        s = evaluation["summary"]
        fmt = lambda v: "n/a" if v is None else f"{v:.4f}"  # noqa: E731
        print(f"Test IoU: {fmt(s['iou'])} | Test F1: {fmt(s['f1'])} | Test AUC: {fmt(s['auc'])}")
        print(f"Saved test metrics to {paths['metrics_json']} and {paths['per_image_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
