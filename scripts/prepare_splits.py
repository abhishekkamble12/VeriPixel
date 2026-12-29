import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _extract_casia_tokens(stem: str) -> list[str]:
    """Extract normalized image source IDs from CASIA2 Tp/Au filenames."""
    parts = stem.split("_")
    tokens: list[str] = []
    if stem.startswith("Tp_") and len(parts) >= 7:
        tokens.extend([parts[5].lower(), parts[6].lower()])
    elif stem.startswith("Au_") and len(parts) >= 3:
        tokens.append(f"{parts[1].lower()}{parts[2].lower()}")
    else:
        match = re.findall(r"[a-z]{3}\d{5}", stem.lower())
        tokens.extend(match or [stem.lower()])
    return tokens


def build_records(
    tp_dir: Path,
    mask_dir: Path,
    au_dir: Path | None = None,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    mask_lookup = {
        p.name.lower(): p for p in mask_dir.rglob("*_gt.png") if p.is_file()
    }
    tp_files = sorted(
        p
        for p in tp_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not p.name.lower().endswith("_gt.png")
    )

    uf = _UnionFind()
    records: list[dict[str, object]] = []
    stats = {
        "tp_found": len(tp_files),
        "masks_found": len(mask_lookup),
        "unmatched_tp": 0,
        "corrupted": 0,
        "mismatched_dims": 0,
        "non_binary_masks": 0,
        "au_found": 0,
    }

    for img_path in tp_files:
        expected_mask = f"{img_path.stem}_gt.png".lower()
        mask_path = mask_lookup.get(expected_mask)
        if mask_path is None:
            stats["unmatched_tp"] += 1
            continue

        img = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            stats["corrupted"] += 1
            continue

        h_img, w_img = img.shape[:2]
        h_mask, w_mask = mask.shape[:2]
        if (h_img, w_img) != (h_mask, w_mask):
            stats["mismatched_dims"] += 1
            continue

        unique_vals = set(np.unique(mask).tolist())
        if not unique_vals.issubset({0, 255}):
            stats["non_binary_masks"] += 1

        tokens = _extract_casia_tokens(img_path.stem)
        for t in tokens[1:]:
            uf.union(tokens[0], t)

        forged_pct = float((mask > 127).mean() * 100.0)
        parts = img_path.stem.split("_")
        forgery_type = parts[1] if len(parts) >= 2 else "Unknown"
        records.append(
            {
                "image_path": str(img_path),
                "mask_path": str(mask_path),
                "filename": img_path.name,
                "label": 1,
                "forgery_type": forgery_type,
                "raw_group_token": tokens[0],
                "width": w_img,
                "height": h_img,
                "forged_percentage": round(forged_pct, 4),
            }
        )

    if au_dir is not None and au_dir.is_dir():
        au_files = sorted(
            p
            for p in au_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        stats["au_found"] = len(au_files)
        for img_path in au_files:
            img = cv2.imread(str(img_path))
            if img is None:
                stats["corrupted"] += 1
                continue
            h_img, w_img = img.shape[:2]
            tokens = _extract_casia_tokens(img_path.stem)
            for t in tokens[1:]:
                uf.union(tokens[0], t)
            records.append(
                {
                    "image_path": str(img_path),
                    "mask_path": "",
                    "filename": img_path.name,
                    "label": 0,
                    "forgery_type": "Authentic",
                    "raw_group_token": tokens[0],
                    "width": w_img,
                    "height": h_img,
                    "forged_percentage": 0.0,
                }
            )

    for rec in records:
        rec["source_group"] = uf.find(str(rec.pop("raw_group_token")))

    return records, stats


def split_by_group(
    records: list[dict[str, object]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["source_group"])].append(rec)

    groups = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)

    total = len(records)
    target_test = int(round(total * test_ratio))
    target_val = int(round(total * val_ratio))

    test_recs: list[dict[str, object]] = []
    val_recs: list[dict[str, object]] = []
    train_recs: list[dict[str, object]] = []

    for g in groups:
        bucket = grouped[g]
        if len(test_recs) < target_test:
            test_recs.extend(bucket)
        elif len(val_recs) < target_val:
            val_recs.extend(bucket)
        else:
            train_recs.extend(bucket)

    train_groups = {str(r["source_group"]) for r in train_recs}
    val_groups = {str(r["source_group"]) for r in val_recs}
    test_groups = {str(r["source_group"]) for r in test_recs}
    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)
    return train_recs, val_recs, test_recs


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_path",
        "mask_path",
        "filename",
        "label",
        "forgery_type",
        "source_group",
        "width",
        "height",
        "forged_percentage",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build leakage-free grouped train/val/test CSV splits for CASIA2."
    )
    parser.add_argument("--tp-dir", required=True, type=Path, help="Tampered images folder")
    parser.add_argument("--mask-dir", required=True, type=Path, help="Ground-truth *_gt.png folder")
    parser.add_argument("--au-dir", default=None, type=Path, help="Optional authentic images folder")
    parser.add_argument("--out-dir", default=Path("data/splits"), type=Path)
    parser.add_argument("--val-ratio", default=0.15, type=float)
    parser.add_argument("--test-ratio", default=0.15, type=float)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    records, stats = build_records(args.tp_dir, args.mask_dir, args.au_dir)
    if not records:
        print("Error: no valid matched samples found.")
        return 1

    train_recs, val_recs, test_recs = split_by_group(
        records, args.val_ratio, args.test_ratio, args.seed
    )
    _write_csv(args.out_dir / "metadata.csv", records)
    _write_csv(args.out_dir / "train.csv", train_recs)
    _write_csv(args.out_dir / "val.csv", val_recs)
    _write_csv(args.out_dir / "test.csv", test_recs)

    print(f"Audit stats: {stats}")
    print(
        f"Saved splits to {args.out_dir}: "
        f"train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)} "
        f"(total={len(records)}, 0 group leakage)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
