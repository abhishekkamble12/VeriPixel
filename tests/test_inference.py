import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import segmentation_models_pytorch as smp
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.inference import (  # noqa: E402
    DEFAULT_MEAN,
    DEFAULT_STD,
    TamperDetector,
    compute_ela,
    preprocess_image,
)
from scripts.evaluate_folder import compute_pixel_auc  # noqa: E402


def _sample_rgb(height: int = 240, width: int = 320) -> np.ndarray:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    img[60:140, 80:180] = [200, 40, 40]
    return img


def test_compute_ela_contract() -> None:
    rgb = _sample_rgb()
    ela = compute_ela(rgb, quality=90, scale=15.0)
    assert ela.shape == rgb.shape
    assert ela.dtype == np.uint8
    assert ela.min() >= 0
    assert ela.max() <= 255


def test_missing_checkpoint_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pth"
    with pytest.raises(FileNotFoundError, match="casia2_best_checkpoint.pth"):
        TamperDetector(missing)


def test_weights_only_blocks_unsafe_pickle_checkpoint(tmp_path: Path) -> None:
    class _UnsafePayload:
        def __reduce__(self):
            return (eval, ("1+1",))

    bad_ckpt = tmp_path / "unsafe.pth"
    with bad_ckpt.open("wb") as f:
        pickle.dump(_UnsafePayload(), f)

    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        TamperDetector(bad_ckpt)


def test_preprocessing_6ch_shape_and_normalization() -> None:
    rgb = np.full((256, 512, 3), 255, dtype=np.uint8)
    tensor, ela = preprocess_image(
        rgb,
        img_size=384,
        ela_quality=90,
        in_channels=6,
        mean=DEFAULT_MEAN,
        std=DEFAULT_STD,
    )
    assert ela.shape == rgb.shape
    assert ela.dtype == np.uint8
    assert tensor.shape == (1, 6, 384, 384)
    assert tensor.dtype == torch.float32

    for c in range(3):
        expected = (1.0 - DEFAULT_MEAN[c]) / DEFAULT_STD[c]
        assert np.allclose(tensor[0, c].numpy(), expected, atol=1e-4)

    ela_channels = tensor[0, 3:].numpy()
    assert ela_channels.min() >= 0.0
    assert ela_channels.max() <= 1.0


def test_detector_loads_6ch_unetpp_dict_checkpoint(tmp_path: Path) -> None:
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b3",
        encoder_weights=None,
        in_channels=6,
        classes=1,
    )
    ckpt_path = tmp_path / "mock_6ch.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "arch": "UnetPlusPlus",
            "encoder_name": "efficientnet-b3",
            "in_channels": 6,
            "img_size": 384,
            "ela_quality": 90,
            "best_threshold": 0.45,
            "mean": DEFAULT_MEAN,
            "std": DEFAULT_STD,
        },
        ckpt_path,
    )

    detector = TamperDetector(ckpt_path)
    assert detector.arch_name == "UnetPlusPlus"
    assert detector.encoder_name == "efficientnet-b3"
    assert detector.in_channels == 6
    assert detector.img_size == 384
    assert detector.best_threshold == pytest.approx(0.45)

    rgb = _sample_rgb(180, 220)
    out = detector.predict(rgb)
    assert set(out) == {
        "ela",
        "prob_map",
        "mask",
        "overlay",
        "forged_pct",
        "max_prob",
        "mean_prob",
    }
    assert out["ela"].shape == rgb.shape
    assert out["prob_map"].shape == (180, 220)
    assert out["mask"].shape == (180, 220)
    assert set(np.unique(out["mask"])).issubset({0, 1})
    assert out["overlay"].shape == rgb.shape
    assert out["overlay"].dtype == np.uint8
    assert 0.0 <= out["forged_pct"] <= 100.0


def test_detector_loads_3ch_raw_unet_checkpoint(tmp_path: Path) -> None:
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    ckpt_path = tmp_path / "mock_3ch.pth"
    torch.save(model.state_dict(), ckpt_path)

    detector = TamperDetector(ckpt_path)
    assert detector.arch_name == "Unet"
    assert detector.encoder_name == "resnet34"
    assert detector.in_channels == 3
    assert detector.img_size == 256

    rgb = _sample_rgb(120, 160)
    out = detector.predict(rgb)
    assert out["prob_map"].shape == (120, 160)
    assert out["mask"].shape == (120, 160)
    assert out["overlay"].shape == rgb.shape


def test_compute_pixel_auc_exact_separation() -> None:
    y_true = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    y_good = np.array([[0.1, 0.2], [0.8, 0.9]], dtype=np.float32)
    y_bad = np.array([[0.9, 0.8], [0.2, 0.1]], dtype=np.float32)
    assert compute_pixel_auc(y_true, y_good) == pytest.approx(1.0)
    assert compute_pixel_auc(y_true, y_bad) == pytest.approx(0.0)
