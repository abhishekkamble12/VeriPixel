"""Dataset/ELA alignment, CASIA path discovery, and synthetic-data helpers."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.data_setup import clone_or_update_repo, ensure_ground_truth_masks  # noqa: E402
from core.dataset import SegmentationCSVDataset  # noqa: E402
from core.images import load_aligned_mask, load_rgb_image  # noqa: E402
from core.inference import preprocess_image  # noqa: E402
from core.splits import find_casia_dirs, find_kaggle_casia_root, subsample_groups  # noqa: E402
from scripts.make_synthetic_data import make_synthetic_casia  # noqa: E402


def test_find_casia_dirs_prefers_casia2_over_casia1(tmp_path: Path) -> None:
    root = make_synthetic_casia(tmp_path / "casia", n_groups=4, image_size=64)
    found = find_casia_dirs(root)
    assert found["tp_dir"] is not None and "CASIA2" in str(found["tp_dir"])
    assert found["au_dir"] is not None and "CASIA2" in str(found["au_dir"])
    assert found["mask_dir"] is not None
    assert found["mask_dir"].name == "CASIA2.0_Groundtruth"


def test_kaggle_root_prefers_casia_named_dataset(tmp_path: Path) -> None:
    inputs = tmp_path / "input"
    other = inputs / "unrelated-tp-dataset" / "Tp"
    other.mkdir(parents=True)
    (other / "Tp_D_CRN_M_N_pla00001_nat00001_10001.jpg").write_bytes(b"not-an-image")
    make_synthetic_casia(inputs / "casia-dataset", n_groups=2, image_size=48)
    chosen = find_kaggle_casia_root(inputs)
    assert chosen.name == "casia-dataset"


def test_dataset_matches_inference_preprocessing(tmp_path: Path) -> None:
    root = make_synthetic_casia(tmp_path / "data", n_groups=2, image_size=64)
    image = next((root / "CASIA2" / "Tp").glob("*.jpg"))
    mask = root / "CASIA2.0_Groundtruth" / f"{image.stem}_gt.png"
    csv_path = tmp_path / "one.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "mask_path", "filename", "label", "height", "width"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": str(image),
                "mask_path": str(mask),
                "filename": image.name,
                "label": 1,
                "height": 64,
                "width": 64,
            }
        )
    ds = SegmentationCSVDataset(csv_path, img_size=64, in_channels=6, ela_quality=90)
    tensor, _, label = ds[0]
    rgb = load_rgb_image(image)
    expected, _ = preprocess_image(rgb, img_size=64, in_channels=6)
    assert label == 1
    assert tensor.shape == (6, 64, 64)
    assert torch.allclose(tensor, expected[0], atol=1e-5)


def test_authentic_row_gets_zero_mask(tmp_path: Path) -> None:
    root = make_synthetic_casia(tmp_path / "data", n_groups=2, image_size=48)
    image = next((root / "CASIA2" / "Au").glob("*.jpg"))
    csv_path = tmp_path / "au.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "mask_path", "label"])
        writer.writeheader()
        writer.writerow({"image_path": str(image), "mask_path": "", "label": 0})
    ds = SegmentationCSVDataset(csv_path, img_size=32, in_channels=3)
    _, mask, label = ds[0]
    assert label == 0
    assert float(mask.sum()) == 0.0


def test_subsample_keeps_tampered_and_authentic_when_possible() -> None:
    rows = []
    for i in range(6):
        rows.append({"source_group": f"tp{i}", "label": "1", "filename": f"t{i}"})
        rows.append({"source_group": f"au{i}", "label": "0", "filename": f"a{i}"})
    kept = subsample_groups(rows, 4, seed=0)
    labels = {r["label"] for r in kept}
    assert labels == {"0", "1"}


def test_subsample_adds_missing_class_when_first_group_fills_budget() -> None:
    rows = [{"source_group": "giant", "label": "1", "filename": f"t{i}"} for i in range(8)]
    rows.extend({"source_group": f"au{i}", "label": "0", "filename": f"a{i}"} for i in range(3))
    kept = subsample_groups(rows, 4, seed=0)
    assert {r["label"] for r in kept} == {"0", "1"}


def test_clone_or_update_reuses_existing_checkout(tmp_path: Path) -> None:
    target = tmp_path / "VeriPixel"
    (target / "core").mkdir(parents=True)
    (target / "core" / "training.py").write_text("# stub\n", encoding="utf-8")
    reused = clone_or_update_repo(target, "https://example.invalid/repo.git", pull=False)
    assert reused == target


def test_ensure_ground_truth_uses_data_root(tmp_path: Path) -> None:
    root = make_synthetic_casia(tmp_path / "data", n_groups=2, image_size=32)
    repo, mask_root = ensure_ground_truth_masks(tmp_path / "unused", data_root=root)
    assert repo == root
    assert mask_root == root
    found = find_casia_dirs(mask_root)
    assert found["mask_dir"] is not None


def test_load_rgb_image_reads_jpeg(tmp_path: Path) -> None:
    path = tmp_path / "x.jpg"
    Image.fromarray(np.full((8, 10, 3), 120, dtype=np.uint8), mode="RGB").save(path)
    rgb = load_rgb_image(path)
    assert rgb.shape == (8, 10, 3)
    assert rgb.dtype == np.uint8


def test_exif_orientation_is_applied_to_image_and_mask(tmp_path: Path) -> None:
    image_path = tmp_path / "oriented.jpg"
    mask_path = tmp_path / "oriented_gt.png"
    rgb = np.zeros((20, 40, 3), dtype=np.uint8)
    rgb[:, :10] = [255, 0, 0]
    mask = np.zeros((20, 40), dtype=np.uint8)
    mask[:, :10] = 255
    image = Image.fromarray(rgb, mode="RGB")
    exif = image.getexif()
    exif[274] = 6  # rotate 90 CW for display
    image.save(image_path, format="JPEG", quality=95, exif=exif)
    Image.fromarray(mask, mode="L").save(mask_path)

    loaded = load_rgb_image(image_path)
    aligned = load_aligned_mask(mask_path, image_path)
    assert loaded.shape[:2] == aligned.shape[:2]
    assert loaded.shape[0] == 40 and loaded.shape[1] == 20


def test_partial_mask_extract_is_completed(tmp_path: Path) -> None:
    import zipfile

    data_dir = tmp_path / "data"
    repo = data_dir / "casia2groundtruth"
    repo.mkdir(parents=True)
    zip_path = repo / "CASIA2.0_Groundtruth.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("CASIA2.0_Groundtruth/a_gt.png", b"one")
        zf.writestr("CASIA2.0_Groundtruth/b_gt.png", b"two")
    extracted = data_dir / "casia2groundtruth_extracted" / "CASIA2.0_Groundtruth"
    extracted.mkdir(parents=True)
    (extracted / "a_gt.png").write_bytes(b"partial")

    _, mask_root = ensure_ground_truth_masks(data_dir)
    found = sorted(p.name for p in Path(mask_root).glob("*_gt.png"))
    assert found == ["a_gt.png", "b_gt.png"]
