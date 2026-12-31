"""ELA preprocessing, checkpoint loading, and forgery-localization inference."""

from __future__ import annotations

import io
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]
DEFAULT_ELA_QUALITY = 90
DEFAULT_THRESHOLD = 0.5
BASELINE_IMG_SIZE = 256
RGB_ELA_IMG_SIZE = 384


def compute_ela(
    rgb_np: np.ndarray, quality: int = DEFAULT_ELA_QUALITY, scale: float = 15.0
) -> np.ndarray:
    """Compute Error Level Analysis (ELA) map as a uint8 RGB array."""
    if rgb_np.ndim != 3 or rgb_np.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {rgb_np.shape}")

    rgb_uint8 = np.clip(rgb_np, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8, mode="RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    recompressed = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)

    diff = np.abs(rgb_uint8.astype(np.float32) - recompressed) * float(scale)
    return np.clip(diff, 0.0, 255.0).astype(np.uint8)


def preprocess_image(
    rgb_np: np.ndarray,
    img_size: int = RGB_ELA_IMG_SIZE,
    ela_quality: int = DEFAULT_ELA_QUALITY,
    in_channels: int = 6,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> tuple[torch.Tensor, np.ndarray]:
    """Preprocess an RGB image into a model-ready (1, C, H, W) tensor and ELA map."""
    if rgb_np.ndim != 3 or rgb_np.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {rgb_np.shape}")
    if in_channels not in (3, 6):
        raise ValueError(f"Unsupported in_channels={in_channels}; expected 3 or 6")

    rgb_uint8 = np.clip(rgb_np, 0, 255).astype(np.uint8)
    ela = compute_ela(rgb_uint8, quality=ela_quality)

    rgb_resized = cv2.resize(
        rgb_uint8, (int(img_size), int(img_size)), interpolation=cv2.INTER_LINEAR
    )
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    rgb_norm = (rgb_resized.astype(np.float32) / 255.0 - mean_arr) / std_arr

    if in_channels == 6:
        ela_resized = cv2.resize(
            ela, (int(img_size), int(img_size)), interpolation=cv2.INTER_LINEAR
        )
        ela_norm = ela_resized.astype(np.float32) / 255.0
        stacked = np.concatenate([rgb_norm, ela_norm], axis=2)
    else:
        stacked = rgb_norm

    chw = np.transpose(stacked, (2, 0, 1)).astype(np.float32)
    return torch.from_numpy(chw).unsqueeze(0), ela


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Drop a leading ``module.`` prefix left by ``DataParallel`` checkpoints."""
    return {
        (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
    }


def normalize_arch_name(arch: str) -> str:
    """Map CLI / checkpoint architecture strings onto ``Unet`` or ``UnetPlusPlus``."""
    key = str(arch).strip().lower().replace("-", "").replace("_", "")
    if key in {"unetplusplus", "unetpp", "unet++"}:
        return "UnetPlusPlus"
    return "Unet"


_CHECKPOINT_DIR_CANDIDATES = (
    Path("best.pth"),
    Path("checkpoints") / "best.pth",
    Path("best_checkpoint.pth"),
    Path("casia2_best_checkpoint.pth"),
)


def _checkpoint_from_directory(directory: Path) -> Path | None:
    for rel in _CHECKPOINT_DIR_CANDIDATES:
        candidate = directory / rel
        if candidate.is_file():
            return candidate
    return None


def _resolve_checkpoint(
    ckpt_path: Path, hf_repo: str | None = None, hf_filename: str | None = None
) -> Path:
    if ckpt_path.is_file():
        return ckpt_path
    if ckpt_path.is_dir():
        found = _checkpoint_from_directory(ckpt_path)
        if found is not None:
            return found

    repo_id = hf_repo or os.environ.get("VERIPIXEL_HF_REPO")
    if repo_id:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        filename = hf_filename or ckpt_path.name
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(ckpt_path.parent),
        )
        return Path(downloaded)

    raise FileNotFoundError(
        f"Checkpoint not found at '{ckpt_path}'. "
        "Place 'casia2_best_checkpoint.pth' inside 'models/', pass a run folder or "
        "'checkpoints/best.pth', or set VERIPIXEL_HF_REPO to auto-download from Hugging Face Hub."
    )


def _extract_model_config(ckpt: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = _strip_module_prefix(ckpt["model_state_dict"])
        arch = ckpt.get("arch") or ckpt.get("architecture") or "UnetPlusPlus"
        in_channels = int(ckpt.get("in_channels", 6))
        default_size = RGB_ELA_IMG_SIZE if in_channels == 6 else BASELINE_IMG_SIZE
        config = {
            "arch_name": normalize_arch_name(str(arch)),
            "encoder_name": str(ckpt.get("encoder_name", "efficientnet-b3")),
            "in_channels": in_channels,
            "img_size": int(ckpt.get("img_size", default_size)),
            "ela_quality": int(ckpt.get("ela_quality", DEFAULT_ELA_QUALITY)),
            "best_threshold": float(ckpt.get("best_threshold", DEFAULT_THRESHOLD)),
            "mean": [float(v) for v in ckpt.get("mean", DEFAULT_MEAN)],
            "std": [float(v) for v in ckpt.get("std", DEFAULT_STD)],
        }
        return config, state_dict

    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt).__name__}")

    # Raw state_dict matches the CASIA2 ResNet-34 U-Net baseline trained at 256x256.
    state_dict = _strip_module_prefix(ckpt)
    config = {
        "arch_name": "Unet",
        "encoder_name": "resnet34",
        "in_channels": 3,
        "img_size": BASELINE_IMG_SIZE,
        "ela_quality": DEFAULT_ELA_QUALITY,
        "best_threshold": DEFAULT_THRESHOLD,
        "mean": list(DEFAULT_MEAN),
        "std": list(DEFAULT_STD),
    }
    return config, state_dict


class TamperDetector:
    """Loads a weights-only PyTorch checkpoint and runs forgery localization."""

    def __init__(
        self,
        ckpt_path: str | Path = "models/casia2_best_checkpoint.pth",
        hf_repo: str | None = None,
    ) -> None:
        self.ckpt_path = _resolve_checkpoint(Path(ckpt_path), hf_repo=hf_repo)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=True)
        config, state_dict = _extract_model_config(ckpt)

        self.arch_name: str = config["arch_name"]
        self.encoder_name: str = config["encoder_name"]
        self.in_channels: int = config["in_channels"]
        self.img_size: int = config["img_size"]
        self.ela_quality: int = config["ela_quality"]
        self.best_threshold: float = config["best_threshold"]
        self.mean: list[float] = config["mean"]
        self.std: list[float] = config["std"]

        self.arch_name = normalize_arch_name(self.arch_name)
        model_cls = smp.UnetPlusPlus if self.arch_name == "UnetPlusPlus" else smp.Unet
        self.model = model_cls(
            encoder_name=self.encoder_name,
            encoder_weights=None,
            in_channels=self.in_channels,
            classes=1,
        )
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def predict(
        self, rgb_np: np.ndarray, threshold: float | None = None
    ) -> dict[str, Any]:
        """Run localization on an RGB image and return maps at native resolution.

        The binary mask uses ``prob >= threshold`` (checkpoint ``best_threshold``
        when ``threshold`` is omitted), matching ``evaluate_split``.
        """
        if rgb_np.ndim != 3 or rgb_np.shape[2] != 3:
            raise ValueError(
                f"Expected RGB image with shape (H, W, 3), got {rgb_np.shape}"
            )

        orig_h, orig_w = rgb_np.shape[:2]
        rgb_uint8 = np.clip(rgb_np, 0, 255).astype(np.uint8)
        tensor, ela = preprocess_image(
            rgb_uint8,
            img_size=self.img_size,
            ela_quality=self.ela_quality,
            in_channels=self.in_channels,
            mean=self.mean,
            std=self.std,
        )

        with torch.no_grad():
            logits = self.model(tensor.to(self.device))
            prob_small = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()

        prob_map = cv2.resize(
            prob_small.astype(np.float32),
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        )

        active_threshold = (
            self.best_threshold if threshold is None else float(threshold)
        )
        mask = (prob_map >= active_threshold).astype(np.uint8)

        overlay = rgb_uint8.copy()
        masked = mask.astype(bool)
        if np.any(masked):
            red = np.array([255.0, 0.0, 0.0], dtype=np.float32)
            overlay_f = overlay.astype(np.float32)
            overlay_f[masked] = 0.55 * overlay_f[masked] + 0.45 * red
            overlay = np.clip(overlay_f, 0.0, 255.0).astype(np.uint8)

        return {
            "ela": ela,
            "prob_map": prob_map,
            "mask": mask,
            "overlay": overlay,
            "forged_pct": float(mask.mean() * 100.0),
            "max_prob": float(prob_map.max()),
            "mean_prob": float(prob_map.mean()),
        }
