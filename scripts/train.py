"""Train a VeriPixel forgery localization model (CLI wrapper around core.training)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.dataset import SegmentationCSVDataset  # noqa: E402,F401  (backward-compatible import)
from core.metrics import compute_batch_metrics  # noqa: E402,F401
from core.runs import (  # noqa: E402
    create_run,
    default_output_root,
    ensure_run_layout,
    finalize_run,
    model_tag_from_config,
    resolve_run_dir,
)
from core.training import (  # noqa: E402
    evaluate_split,
    save_evaluation,
    train_model,
    tune_threshold,
    write_json,
)


def _copy_splits(run_splits: Path, train_csv: Path, val_csv: Path, test_csv: Path | None) -> None:
    run_splits.mkdir(parents=True, exist_ok=True)
    shutil.copy2(train_csv, run_splits / "train.csv")
    shutil.copy2(val_csv, run_splits / "val.csv")
    if test_csv is not None and test_csv.is_file():
        shutil.copy2(test_csv, run_splits / "test.csv")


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
        help="Run folder for the tidy layout (checkpoints/, metrics/, plots/, splits/). "
        "Default: a new folder under ./outputs/VeriPixel/runs/.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from last.pth / last_checkpoint.pth, or a run directory containing one.",
    )
    parser.add_argument(
        "--encoder-weights",
        default="imagenet",
        help="Encoder pretraining ('imagenet') or 'none' for random initialization.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Mark this run as a smoke test (_smoke suffix; never promoted to best_model).",
    )
    args = parser.parse_args()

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
        "smoke_test": bool(args.smoke_test),
    }
    model = model_tag_from_config(cfg)
    output_root = default_output_root("local")

    if args.resume and args.run_dir is None:
        run_dir = resolve_run_dir(args.resume)
        run = ensure_run_layout(run_dir)
    elif args.run_dir is not None:
        run = ensure_run_layout(args.run_dir, output_root=output_root if args.run_dir.parent.name == "runs" else None)
    else:
        run = create_run(output_root, model=model, smoke_test=args.smoke_test)

    _copy_splits(run.splits_dir, args.train_csv, args.val_csv, args.test_csv)
    write_json({"config": cfg, "environment": "local", "model": model}, run.config_path)

    result = train_model(cfg, args.train_csv, args.val_csv, run.run_dir, resume=args.resume)
    best_ckpt = Path(result["best_path"])
    tuned = tune_threshold(best_ckpt, args.val_csv, cfg)
    write_json(tuned, run.metrics_dir / "threshold_tuning.json")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if best_ckpt.resolve() != args.out.resolve():
        shutil.copy2(best_ckpt, args.out)
    print(
        f"Saved checkpoint to {args.out} | best_threshold={tuned['best_threshold']:.2f} | "
        f"val_iou={tuned['val_iou']:.4f}"
    )

    test_metrics = None
    if args.test_csv is not None and args.test_csv.is_file():
        evaluation = evaluate_split(best_ckpt, args.test_csv, cfg)
        paths = save_evaluation(evaluation, run.metrics_dir, prefix="test")
        test_metrics = evaluation["summary"]
        s = evaluation["summary"]
        def _fmt(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.4f}"

        print(f"Test IoU: {_fmt(s['iou'])} | Test F1: {_fmt(s['f1'])} | Test AUC: {_fmt(s['auc'])}")
        print(f"Saved test metrics to {paths['metrics_json']} and {paths['per_image_csv']}")

    finished = finalize_run(
        run,
        platform="local",
        model=model,
        smoke_test=args.smoke_test,
        config=cfg,
        history=result["history"],
        test_metrics=test_metrics or {},
        threshold=tuned["best_threshold"],
        repo_root=PROJECT_ROOT,
    )
    print(f"Run folder: {run.run_dir}")
    print(f"Run card: {finished['run_card']}")
    print(f"Index: {finished['index_path']}")
    if finished["promoted"]:
        print(f"Promoted checkpoint to {run.best_model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
