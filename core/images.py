"""Shared RGB/mask loading so training, evaluation, and inference see the same pixels."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

import cv2
import numpy as np
from PIL import Image, ImageOps

ImageSource = str | Path | IO[Any]

# EXIF orientation tag. Masks are stored against the unoriented pixel grid.
_ORIENTATION_TAG = 274
_ORIENTATION_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def read_exif_orientation(source: ImageSource) -> int:
    """Return the EXIF orientation of ``source``, or 1 when none is stored."""
    with Image.open(source) as img:
        try:
            value = int(img.getexif().get(_ORIENTATION_TAG, 1) or 1)
        except Exception:
            return 1
    return value if value in range(1, 9) else 1


def apply_exif_orientation(array: np.ndarray, orientation: int) -> np.ndarray:
    """Apply an EXIF orientation transform to an HxW or HxWxC array."""
    method = _ORIENTATION_TRANSPOSE.get(int(orientation))
    if method is None:
        return array
    transposed = Image.fromarray(array).transpose(method)
    return np.asarray(transposed)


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


def load_aligned_mask(mask_path: str | Path, image_path: str | Path) -> np.ndarray:
    """Load a mask and apply the paired image's EXIF orientation.

    Ground-truth PNGs follow the stored pixel grid. After the RGB image is
    EXIF-transposed, the mask must receive the same transform or the training
    target is rotated relative to the photo.
    """
    mask = load_gray_mask(mask_path)
    orientation = read_exif_orientation(image_path)
    return apply_exif_orientation(mask, orientation)


def binarize_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Return a float32 {0, 1} mask from a grayscale array."""
    return (mask > threshold).astype(np.float32)
