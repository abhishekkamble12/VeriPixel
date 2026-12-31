"""Generate a tiny CASIA-like dataset for smoke tests and CI.

The layout mirrors Kaggle's ``sophatvathana/casia-dataset`` plus extracted
``*_gt.png`` masks:

```
<root>/
  CASIA1/Au, CASIA1/Sp     # decoy folders that must not be selected
  CASIA2/Au, CASIA2/Tp
  CASIA2.0_Groundtruth/*_gt.png
```

Images are synthetic; they are not CASIA data and are not a substitute for it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def _save_rgb(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(path, format="JPEG", quality=92)


def _save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(path, format="PNG")


def make_synthetic_casia(
    root: str | Path,
    n_groups: int = 16,
    image_size: int = 96,
    seed: int = 42,
) -> Path:
    """Write a tiny CASIA-like dataset under ``root`` and return that path."""
    if image_size < 32:
        raise ValueError("image_size must be at least 32")
    root = Path(root)
    rng = np.random.default_rng(seed)
    casia1_au = root / "CASIA1" / "Au"
    casia1_sp = root / "CASIA1" / "Sp"
    au_dir = root / "CASIA2" / "Au"
    tp_dir = root / "CASIA2" / "Tp"
    mask_dir = root / "CASIA2.0_Groundtruth"
    for folder in (casia1_au, casia1_sp, au_dir, tp_dir, mask_dir):
        folder.mkdir(parents=True, exist_ok=True)

    decoy = rng.integers(0, 256, size=(image_size, image_size, 3), dtype=np.uint8)
    _save_rgb(casia1_au / "Au_ani_00001.jpg", decoy)
    _save_rgb(casia1_sp / "Sp_d_00001.jpg", decoy)

    box = max(8, image_size // 4)
    src = max(2, image_size // 10)
    for i in range(n_groups):
        base = rng.integers(30, 220, size=(image_size, image_size, 3), dtype=np.uint8)
        _save_rgb(au_dir / f"Au_pla_{i:05d}.jpg", base)

        spliced = base.copy()
        mask = np.zeros((image_size, image_size), dtype=np.uint8)
        y0 = min(image_size - box - 1, 4 + (i % 5))
        x0 = min(image_size - box - 1, 6 + (i % 4))
        y1, x1 = y0 + box, x0 + box
        spliced[y0:y1, x0:x1] = rng.integers(0, 256, size=(box, box, 3), dtype=np.uint8)
        mask[y0:y1, x0:x1] = 255
        splice_stem = f"Tp_D_CRN_M_N_pla{i:05d}_nat{i:05d}_{10000 + i}"
        _save_rgb(tp_dir / f"{splice_stem}.jpg", spliced)
        _save_mask(mask_dir / f"{splice_stem}_gt.png", mask)

        copied = base.copy()
        cm_mask = np.zeros((image_size, image_size), dtype=np.uint8)
        cy0 = min(image_size - box - 1, src + box)
        cx0 = min(image_size - box - 1, src + (i % 3))
        cy1, cx1 = cy0 + box, cx0 + box
        copied[cy0:cy1, cx0:cx1] = copied[src : src + box, src : src + box]
        cm_mask[cy0:cy1, cx0:cx1] = 255
        cm_stem = f"Tp_S_NRN_S_N_pla{i:05d}_pla{i:05d}_{20000 + i}"
        _save_rgb(tp_dir / f"{cm_stem}.jpg", copied)
        _save_mask(mask_dir / f"{cm_stem}_gt.png", cm_mask)

    return root


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a tiny synthetic CASIA-like dataset.")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic_casia"))
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = make_synthetic_casia(args.out, args.groups, args.image_size, args.seed)
    print(f"Wrote synthetic CASIA-like dataset to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
