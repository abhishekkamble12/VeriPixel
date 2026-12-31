"""Tests for run index, run cards, checkpoint layout, and best-model promotion."""

import json
import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.inference import TamperDetector  # noqa: E402
from core.runs import (  # noqa: E402
    INDEX_COLUMNS,
    append_run_index,
    checkpoint_write_paths,
    create_run,
    default_output_root,
    find_last_checkpoint,
    make_run_name,
    promote_best_model,
    read_run_index,
    resolve_run_dir,
    write_run_card,
)
from core.training import _checkpoint_metadata  # noqa: E402


def _tiny_checkpoint(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {},
            **_checkpoint_metadata(
                {
                    "arch": "unet",
                    "encoder": "resnet34",
                    "in_channels": 3,
                    "img_size": 256,
                    "ela_quality": 90,
                    "seed": 42,
                },
                0.1,
            ),
        },
        path,
    )


def test_default_output_roots(tmp_path: Path) -> None:
    assert default_output_root("colab") == Path("/content/drive/MyDrive/VeriPixel")
    assert default_output_root("kaggle") == Path("/kaggle/working/VeriPixel")
    assert default_output_root("local", tmp_path) == tmp_path / "outputs" / "VeriPixel"


def test_run_name_and_smoke_suffix() -> None:
    from datetime import datetime

    when = datetime(2027, 1, 1, 15, 30)
    assert make_run_name("ela", False, when) == "2027-01-01_1530_ela"
    assert make_run_name("ela", True, when) == "2027-01-01_1530_ela_smoke"


def test_index_appender_writes_header_and_replaces_same_run(tmp_path: Path) -> None:
    index = tmp_path / "runs_index.csv"
    first = {col: col for col in INDEX_COLUMNS}
    first["run_name"] = "run_a"
    first["test_iou"] = 0.2
    rows = append_run_index(index, first)
    assert list(rows[0]) == INDEX_COLUMNS
    assert len(rows) == 1

    second = dict(first)
    second["run_name"] = "run_b"
    second["test_iou"] = 0.3
    rows = append_run_index(index, second)
    assert [r["run_name"] for r in rows] == ["run_a", "run_b"]

    updated = dict(first)
    updated["test_iou"] = 0.25
    rows = append_run_index(index, updated)
    assert [r["run_name"] for r in rows] == ["run_b", "run_a"]
    assert rows[-1]["test_iou"] == "0.25"
    assert read_run_index(index) == rows


def test_run_card_includes_metrics_and_plots(tmp_path: Path) -> None:
    run = create_run(tmp_path / "VeriPixel", "ela", when=__import__("datetime").datetime(2027, 1, 1, 15, 30))
    (run.plots_dir / "training_curves.png").write_bytes(b"png")
    card = write_run_card(
        run,
        {
            "timestamp": "2027-01-01T15:30:00",
            "platform": "local",
            "gpu": "cpu",
            "git_commit": "abc123",
            "model": "ela",
            "smoke_test": False,
            "best_epoch": 4,
            "epochs_trained": 5,
            "threshold": 0.45,
            "config": {"arch": "unetplusplus"},
            "split_sizes": {"train": 10, "val": 3, "test": 3, "metadata": 16},
            "test_metrics": {
                "iou": 0.31,
                "f1": 0.4,
                "auc": 0.8,
                "tampered_evaluated": 3,
                "authentic_fpr": 0.1,
                "per_forgery_type": {"splicing": {"count": 2, "iou": 0.3, "f1": 0.4, "auc": 0.7}},
            },
        },
    )
    text = card.read_text(encoding="utf-8")
    assert card == run.readme_path
    assert "2027-01-01T15:30:00" in text
    assert "abc123" in text
    assert "0.3100" in text
    assert "splicing" in text
    assert "plots/training_curves.png" in text
    assert "Train: 10" in text


def test_smoke_runs_are_never_promoted(tmp_path: Path) -> None:
    run = create_run(tmp_path / "VeriPixel", "baseline", smoke_test=True)
    _tiny_checkpoint(run.checkpoints_dir / "best.pth")
    promoted = promote_best_model(run, test_iou=0.99, smoke_test=True, metrics={"f1": 0.9})
    assert promoted is False
    assert not (run.best_model_dir / "best.pth").exists()


def test_promotion_updates_only_when_iou_improves(tmp_path: Path) -> None:
    root = tmp_path / "VeriPixel"
    first = create_run(root, "baseline")
    _tiny_checkpoint(first.checkpoints_dir / "best.pth")
    assert promote_best_model(first, 0.20, smoke_test=False, metrics={"f1": 0.3, "auc": 0.7, "threshold": 0.5})
    metrics = json.loads((first.best_model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["test_iou"] == pytest.approx(0.20)
    assert (first.best_model_dir / "model_card.md").is_file()
    assert (first.best_model_dir / "best.pth").is_file()

    weaker = create_run(root, "ela")
    _tiny_checkpoint(weaker.checkpoints_dir / "best.pth")
    assert promote_best_model(weaker, 0.19, smoke_test=False) is False
    metrics = json.loads((first.best_model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["run_name"] == first.run_name

    stronger = create_run(root, "ela")
    _tiny_checkpoint(stronger.checkpoints_dir / "best.pth")
    assert promote_best_model(stronger, 0.40, smoke_test=False, metrics={"f1": 0.5}) is True
    metrics = json.loads((stronger.best_model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["run_name"] == stronger.run_name
    assert metrics["test_iou"] == pytest.approx(0.40)


def test_resume_paths_cover_new_and_legacy_layouts(tmp_path: Path) -> None:
    new_run = tmp_path / "new_run"
    last = new_run / "checkpoints" / "last.pth"
    last.parent.mkdir(parents=True)
    last.write_bytes(b"ckpt")
    assert resolve_run_dir(last) == new_run
    assert find_last_checkpoint(new_run) == last
    best, last_write = checkpoint_write_paths(new_run)
    assert best == new_run / "checkpoints" / "best.pth"
    assert last_write == last

    old_run = tmp_path / "old_run"
    old_run.mkdir()
    legacy_last = old_run / "last_checkpoint.pth"
    legacy_best = old_run / "best_checkpoint.pth"
    legacy_last.write_bytes(b"last")
    legacy_best.write_bytes(b"best")
    assert resolve_run_dir(legacy_last) == old_run
    assert find_last_checkpoint(old_run) == legacy_last
    best, last_write = checkpoint_write_paths(old_run)
    assert best == legacy_best
    assert last_write == legacy_last


def test_detector_loads_new_checkpoint_paths(tmp_path: Path) -> None:
    import segmentation_models_pytorch as smp

    from core.inference import DEFAULT_MEAN, DEFAULT_STD

    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    run_dir = tmp_path / "2027-01-01_1530_baseline"
    ckpt = run_dir / "checkpoints" / "best.pth"
    ckpt.parent.mkdir(parents=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "arch": "Unet",
            "encoder_name": "resnet34",
            "in_channels": 3,
            "img_size": 256,
            "ela_quality": 90,
            "best_threshold": 0.5,
            "mean": DEFAULT_MEAN,
            "std": DEFAULT_STD,
        },
        ckpt,
    )
    from_file = TamperDetector(ckpt)
    from_run = TamperDetector(run_dir)
    from_best_model = tmp_path / "best_model"
    from_best_model.mkdir()
    (from_best_model / "best.pth").write_bytes(ckpt.read_bytes())
    loaded = TamperDetector(from_best_model)
    assert from_file.arch_name == from_run.arch_name == loaded.arch_name == "Unet"
