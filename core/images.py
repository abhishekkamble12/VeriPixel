"""Shared RGB/mask loading so training, evaluation, and inference see the same pixels."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

import cv2
import numpy as np
from PIL import Image, ImageOps

ImageSource = str | Path | IO[Any]


def load_rgb_image(source: ImageSource) -> np.ndarray:
    """Load an image as uint8 RGB with EXIF orientation applied.

    ``source`` may be a filesystem path or a file-like object (Streamlit uploads).
    Inference and the Streamlit app already use this path. Training and split
    auditing must match it so CASIA JPEGs with an orientation tag are not
    trained sideways relative to serving.
    """
    with Image.open(source) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def load_gray_mask(path: str | Path) -> np.ndarray:
    """Load a ground-truth mask as a uint8 grayscale array."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Unreadable mask: {path}")
    return mask


def binarize_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Return a float32 {0, 1} mask from a grayscale array."""
    return (mask > threshold).astype(np.float32)
