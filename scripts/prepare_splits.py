"""Build leakage-free, balanced grouped train/val/test CSV splits for CASIA 2.0."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.splits import (  # noqa: E402
    IMAGE_EXTENSIONS,
    balance_report,
    build_records,
    format_balance_report,
    load_duplicate_authentic_pairs,
    load_filename_corrections,
    split_by_group,
    write_csv,
)
from core.splits import UnionFind as _UnionFind  # noqa: E402
from core.splits import extract_casia_tokens as _extract_casia_tokens  # noqa: E402

# Re-exported for backward compatibility with earlier imports from this script.
__all__ = [
    "IMAGE_EXTENSIONS",
    "_UnionFind",
    "_extract_casia_tokens",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build leakage-free grouped train/val/test CSV splits for CASIA2."
    )
    parser.add_argument("--tp-dir", required=True, type=Path, help="Tampered images folder")
    parser.add_argument("--mask-dir", required=True, type=Path, help="Ground-truth *_gt.png folder")
    parser.add_argument(
        "--au-dir",
        default=None,
        type=Path,
        help="Authentic images folder. If omitted, a sibling 'Au' folder next to --tp-dir is used when present.",
    )
    parser.add_argument(
        "--no-auto-au",
        action="store_true",
        help="Do not auto-detect a sibling 'Au' folder when --au-dir is omitted.",
    )
    parser.add_argument(
        "--corrections",
        default=None,
        type=Path,
        help="Optional Notes/fileNamesCorrection.xlsx from namtpham/casia2groundtruth.",
    )
    parser.add_argument("--out-dir", default=Path("data/splits"), type=Path)
    parser.add_argument("--val-ratio", default=0.15, type=float)
    parser.add_argument("--test-ratio", default=0.15, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument(
        "--balance-tolerance",
        default=0.05,
        type=float,
        help="Warn when a split's share deviates from its target by more than this.",
    )
    args = parser.parse_args()

    au_dir = args.au_dir
    if au_dir is None and not args.no_auto_au:
        sibling = args.tp_dir.parent / "Au"
        if sibling.is_dir():
            au_dir = sibling
            print(f"Auto-detected authentic images folder: {au_dir}")
    if au_dir is None:
        print(
            "Warning: no authentic (Au) images included. Training only on tampered images "
            "encourages false positives, and the grouped split can be unbalanced."
        )

    corrections = None
    duplicates = None
    if args.corrections is not None:
        corrections = load_filename_corrections(args.corrections)
        duplicates = load_duplicate_authentic_pairs(args.corrections)
        print(f"Loaded {len(corrections)} filename corrections and {len(duplicates)} duplicate pairs")

    records, stats = build_records(args.tp_dir, args.mask_dir, au_dir, corrections, duplicates)
    if not records:
        print("Error: no valid matched samples found.")
        return 1

    train_recs, val_recs, test_recs = split_by_group(
        records, args.val_ratio, args.test_ratio, args.seed
    )
    write_csv(args.out_dir / "metadata.csv", records)
    write_csv(args.out_dir / "train.csv", train_recs)
    write_csv(args.out_dir / "val.csv", val_recs)
    write_csv(args.out_dir / "test.csv", test_recs)

    report = balance_report(
        train_recs, val_recs, test_recs, args.val_ratio, args.test_ratio, args.balance_tolerance
    )
    print(f"Audit stats: {stats}")
    print(
        f"Saved splits to {args.out_dir}: "
        f"train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)} "
        f"(total={len(records)}, 0 group leakage)"
    )
    print(format_balance_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
