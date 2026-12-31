"""VeriPixel core: splits, datasets, training, metrics, inference, and run layout."""

from .inference import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    TamperDetector,
    compute_ela,
    preprocess_image,
)

__all__ = [
    "DEFAULT_MEAN",
    "DEFAULT_STD",
    "TamperDetector",
    "compute_ela",
    "preprocess_image",
]
