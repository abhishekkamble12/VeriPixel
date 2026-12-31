"""PyTorch dataset for CASIA-style split CSVs (3-channel RGB or 6-channel RGB+ELA)."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from core.images import binarize_mask, load_aligned_mask, load_rgb_image
from core.inference import DEFAULT_MEAN, DEFAULT_STD, compute_ela


class SegmentationCSVDataset(Dataset):
    """Loads (image, mask, label) triples from a split CSV.

    Authentic rows have an empty ``mask_path`` and receive an all-zero mask.
    RGB pixels are loaded with EXIF orientation applied so training matches
    ``TamperDetector.predict``.
    """

    def __init__(
        self,
        csv_path: str | Path,
        img_size: int,
        in_channels: int,
        ela_quality: int = 90,
        augment: bool = False,
    ) -> None:
        self.csv_path = Path(csv_path)
        with self.csv_path.open("r", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.img_size = img_size
        self.in_channels = in_channels
        self.ela_quality = ela_quality
        self.augment = augment
        self.mean = np.asarray(DEFAULT_MEAN, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(DEFAULT_STD, dtype=np.float32).reshape(1, 1, 3)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[idx]
        rgb = load_rgb_image(row["image_path"])

        mask_path = row.get("mask_path", "").strip()
        if mask_path:
            mask_raw = load_aligned_mask(mask_path, row["image_path"])
            if mask_raw.shape[:2] != rgb.shape[:2]:
                raise ValueError(
                    f"Mask {mask_path} shape {mask_raw.shape[:2]} != image {rgb.shape[:2]}"
                )
            mask = binarize_mask(mask_raw)
        else:
            mask = np.zeros(rgb.shape[:2], dtype=np.float32)

        # ELA is computed at native resolution, then resized — same as inference.
        ela = compute_ela(rgb, quality=self.ela_quality) if self.in_channels == 6 else None

        rgb_r = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        mask_r = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        ela_r = (
            cv2.resize(ela, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            if ela is not None
            else None
        )

        if self.augment:
            # Geometric flips/rotations keep ELA residuals aligned with the RGB image.
            if random.random() < 0.5:
                rgb_r, mask_r = np.fliplr(rgb_r), np.fliplr(mask_r)
                if ela_r is not None:
                    ela_r = np.fliplr(ela_r)
            if random.random() < 0.5:
                rgb_r, mask_r = np.flipud(rgb_r), np.flipud(mask_r)
                if ela_r is not None:
                    ela_r = np.flipud(ela_r)
            k = random.randint(0, 3)
            if k:
                rgb_r, mask_r = np.rot90(rgb_r, k), np.rot90(mask_r, k)
                if ela_r is not None:
                    ela_r = np.rot90(ela_r, k)
            rgb_r = np.ascontiguousarray(rgb_r)
            mask_r = np.ascontiguousarray(mask_r)
            if ela_r is not None:
                ela_r = np.ascontiguousarray(ela_r)

        rgb_norm = (rgb_r.astype(np.float32) / 255.0 - self.mean) / self.std
        if ela_r is not None:
            ela_norm = ela_r.astype(np.float32) / 255.0
            stacked = np.concatenate([rgb_norm, ela_norm], axis=2)
        else:
            stacked = rgb_norm

        x = torch.from_numpy(np.transpose(stacked, (2, 0, 1)).astype(np.float32))
        y = torch.from_numpy(np.ascontiguousarray(mask_r)).unsqueeze(0).float()
        label = int(row.get("label") or (1 if mask_path else 0))
        return x, y, label
