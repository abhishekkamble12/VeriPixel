import io
import re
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
DEFAULT_IMG_SIZE = 384
DEFAULT_ELA_QUALITY = 90
DEFAULT_THRESHOLD = 0.5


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
    img_size: int = DEFAULT_IMG_SIZE,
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
    tensor = torch.from_numpy(chw).unsqueeze(0)
    return tensor, ela


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
    }


def _infer_resnet_encoder(state_dict: dict[str, Any]) -> str:
    layer_counts: list[int] = []
    for stage in range(1, 5):
        indices = {
            int(m.group(1))
            for k in state_dict
            if (m := re.match(rf"^encoder\.layer{stage}\.(\d+)\.", k))
        }
        layer_counts.append(len(indices))

    has_bottleneck = any("conv3.weight" in k for k in state_dict)
    counts = tuple(layer_counts)
    if not has_bottleneck:
        if counts == (2, 2, 2, 2):
            return "resnet18"
        if counts == (3, 4, 6, 3):
            return "resnet34"
    else:
        if counts == (3, 4, 6, 3):
            return "resnet50"
        if counts == (3, 4, 23, 3):
            return "resnet101"
    return "resnet34"


def _infer_model_spec(ckpt: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract normalized model config and state_dict from metadata or raw checkpoints."""
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = _strip_module_prefix(ckpt["model_state_dict"])
        has_unetpp_keys = any(
            re.match(r"^decoder\.blocks\.x_\d+", k) for k in state_dict
        )
        has_flat_unet_keys = any(
            re.match(r"^decoder\.blocks\.\d+\.", k) for k in state_dict
        )
        arch_name = ckpt.get("arch")
        if arch_name is None:
            arch_name = "Unet" if (has_flat_unet_keys and not has_unetpp_keys) else "UnetPlusPlus"

        config = {
            "arch_name": arch_name,
            "encoder_name": ckpt.get("encoder_name", "efficientnet-b3"),
            "in_channels": int(ckpt.get("in_channels", 6)),
            "img_size": int(ckpt.get("img_size", DEFAULT_IMG_SIZE)),
            "ela_quality": int(ckpt.get("ela_quality", DEFAULT_ELA_QUALITY)),
            "best_threshold": float(ckpt.get("best_threshold", DEFAULT_THRESHOLD)),
            "mean": list(ckpt.get("mean", DEFAULT_MEAN)),
            "std": list(ckpt.get("std", DEFAULT_STD)),
        }
        return config, state_dict

    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt).__name__}")

    state_dict = _strip_module_prefix(ckpt)
    has_unetpp_keys = any(
        re.match(r"^decoder\.blocks\.x_\d+", k) for k in state_dict
    )
    arch_name = "UnetPlusPlus" if has_unetpp_keys else "Unet"

    if "encoder._conv_stem.weight" in state_dict:
        in_channels = int(state_dict["encoder._conv_stem.weight"].shape[1])
        encoder_name = "efficientnet-b3"
    elif "encoder.conv1.weight" in state_dict:
        in_channels = int(state_dict["encoder.conv1.weight"].shape[1])
        encoder_name = _infer_resnet_encoder(state_dict)
    else:
        in_channels = 3
        encoder_name = "resnet34"

    config = {
        "arch_name": arch_name,
        "encoder_name": encoder_name,
        "in_channels": in_channels,
        "img_size": DEFAULT_IMG_SIZE,
        "ela_quality": DEFAULT_ELA_QUALITY,
        "best_threshold": DEFAULT_THRESHOLD,
        "mean": list(DEFAULT_MEAN),
        "std": list(DEFAULT_STD),
    }
    return config, state_dict


class TamperDetector:
    """Loads a segmentation checkpoint and runs RGB(+ELA) forgery localization."""

    def __init__(self, ckpt_path: str | Path = "models/casia2_best_checkpoint.pth") -> None:
        self.ckpt_path = Path(ckpt_path)
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found at '{self.ckpt_path}'. "
                "Place 'casia2_best_checkpoint.pth' inside the 'models/' directory "
                "or pass --ckpt with a valid file path."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        config, state_dict = _infer_model_spec(ckpt)

        self.arch_name: str = config["arch_name"]
        self.encoder_name: str = config["encoder_name"]
        self.in_channels: int = config["in_channels"]
        self.img_size: int = config["img_size"]
        self.ela_quality: int = config["ela_quality"]
        self.best_threshold: float = config["best_threshold"]
        self.mean: list[float] = config["mean"]
        self.std: list[float] = config["std"]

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
