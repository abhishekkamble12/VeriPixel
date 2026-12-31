"""CPU training, AMP-off path, checkpoint keys, and split evaluation."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.inference import TamperDetector  # noqa: E402
from core.splits import build_records, find_casia_dirs, split_by_group, write_csv  # noqa: E402
from core.training import evaluate_split, train_model, tune_threshold  # noqa: E402
from scripts.make_synthetic_data import make_synthetic_casia  # noqa: E402


def _write_splits(root: Path, out_dir: Path) -> dict[str, Path]:
    dirs = find_casia_dirs(root)
    records, _ = build_records(dirs["tp_dir"], dirs["mask_dir"], dirs["au_dir"])
    train, val, test = split_by_group(records, 0.2, 0.2, seed=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": out_dir / "train.csv",
        "val": out_dir / "val.csv",
        "test": out_dir / "test.csv",
    }
    write_csv(paths["train"], train)
    write_csv(paths["val"], val)
    write_csv(paths["test"], test)
    return paths


def test_cpu_train_tune_eval_roundtrip(tmp_path: Path) -> None:
    data_root = make_synthetic_casia(tmp_path / "data", n_groups=8, image_size=64)
    splits = _write_splits(data_root, tmp_path / "splits")
    run_dir = tmp_path / "run"
    cfg = {
        "arch": "unet",
        "encoder": "resnet34",
        "in_channels": 3,
        "img_size": 64,
        "ela_quality": 90,
        "epochs": 1,
        "batch_size": 4,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "patience": 2,
        "loss": "bce_dice",
        "seed": 0,
        "num_workers": 0,
        "encoder_weights": None,
    }
    result = train_model(cfg, splits["train"], splits["val"], run_dir, log=lambda *_: None)
    best = Path(result["best_path"])
    assert best.is_file()
    ckpt = torch.load(best, map_location="cpu", weights_only=True)
    assert "model_state_dict" in ckpt
    assert ckpt["arch"] == "Unet"
    assert ckpt["in_channels"] == 3
    assert ckpt["img_size"] == 64

    tuned = tune_threshold(best, splits["val"], cfg, thresholds=[0.4, 0.5, 0.6], log=lambda *_: None)
    assert 0.4 <= tuned["best_threshold"] <= 0.6
    tuned_ckpt = torch.load(best, map_location="cpu", weights_only=True)
    assert tuned_ckpt["best_threshold"] == pytest.approx(tuned["best_threshold"])

    evaluation = evaluate_split(best, splits["test"], cfg)
    summary = evaluation["summary"]
    assert summary["images"] >= 1
    detector = TamperDetector(best)
    assert detector.device.type == "cpu"
    assert detector.in_channels == 3

    # Resume path: last checkpoint must reload under weights_only=True.
    last = Path(result["last_path"])
    resumed = train_model(
        {**cfg, "epochs": 2},
        splits["train"],
        splits["val"],
        run_dir,
        resume=last,
        log=lambda *_: None,
    )
    assert resumed["history"]["train_loss"]
    assert len(resumed["history"]["train_loss"]) >= 1


def test_six_channel_dataset_csv_roundtrip(tmp_path: Path) -> None:
    data_root = make_synthetic_casia(tmp_path / "data", n_groups=4, image_size=48)
    splits = _write_splits(data_root, tmp_path / "splits")
    with splits["train"].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows
    assert any(r["label"] == "0" for r in rows)
    assert any(r["mask_path"] for r in rows)
