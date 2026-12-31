"""CASIA 2.0 discovery helpers, image/mask matching, and balanced grouped splits.

The split keeps every image that shares a source photograph (directly or through a
chain of forgeries) inside a single split, and assigns whole groups so that the
train/val/test sizes stay close to the requested ratios.
"""

from __future__ import annotations

import csv
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from core.images import load_aligned_mask, load_rgb_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

CSV_FIELDS = [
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

_XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


class UnionFind:
    """Disjoint-set forest used to group images that share a source photograph."""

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


def extract_casia_tokens(stem: str) -> list[str]:
    """Extract normalized source-image IDs from CASIA2 Tp/Au filenames.

    ```Tp_D_CRN_M_N_pla00035_pla00033_10997``` -> ```["pla00035", "pla00033"]```
    ```Au_ani_00001``` -> ```["ani00001"]```
    """
    parts = stem.split("_")
    tokens: list[str] = []
    if stem.lower().startswith("tp_") and len(parts) >= 7:
        tokens.extend([parts[5].lower(), parts[6].lower()])
    elif stem.lower().startswith("au_") and len(parts) >= 3:
        tokens.append(f"{parts[1].lower()}{parts[2].lower()}")
    else:
        match = re.findall(r"[a-z]{3}\d{4,5}", stem.lower())
        tokens.extend(match or [stem.lower()])
    return tokens


def _column_letters(cell_ref: str) -> str:
    return "".join(ch for ch in cell_ref if ch.isalpha())


def _read_xlsx_sheets(xlsx_path: Path) -> dict[str, list[dict[str, str]]]:
    """Minimal .xlsx reader (stdlib only) returning {sheet_name: [rows keyed by column]}."""
    sheets: dict[str, list[dict[str, str]]] = {}
    with zipfile.ZipFile(xlsx_path) as zf:
        names = set(zf.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", _XLSX_NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{_XLSX_NS['m']}}}t")))

        workbook = ElementTree.fromstring(zf.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_targets = {rel.get("Id"): rel.get("Target", "") for rel in rels}
        rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        for sheet in workbook.find("m:sheets", _XLSX_NS):
            target = rel_targets.get(sheet.get(rel_ns), "").lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            if target not in names:
                continue
            rows: list[dict[str, str]] = []
            for row in ElementTree.fromstring(zf.read(target)).findall(".//m:row", _XLSX_NS):
                values: dict[str, str] = {}
                for cell in row.findall("m:c", _XLSX_NS):
                    v = cell.find("m:v", _XLSX_NS)
                    value = v.text if v is not None and v.text is not None else ""
                    if cell.get("t") == "s" and value != "":
                        value = shared[int(value)]
                    elif cell.get("t") == "inlineStr":
                        value = "".join(t.text or "" for t in cell.iter(f"{{{_XLSX_NS['m']}}}t"))
                    values[_column_letters(cell.get("r", ""))] = value.strip()
                rows.append(values)
            sheets[sheet.get("name", target)] = rows
    return sheets


def load_filename_corrections(xlsx_path: str | Path) -> dict[str, str]:
    """Map original (misnamed) tampered stems to corrected stems.

    Reads ```Notes/fileNamesCorrection.xlsx``` from namtpham/casia2groundtruth.
    Keys and values are lowercase stems without extension.
    """
    sheets = _read_xlsx_sheets(Path(xlsx_path))
    rows = next((r for name, r in sheets.items() if "incorrect" in name.lower()), [])
    mapping: dict[str, str] = {}
    for row in rows:
        original, corrected = row.get("B", ""), row.get("C", "")
        if not original or not corrected or original.lower().startswith("original"):
            continue
        if not original.lower().startswith("tp_") or not corrected.lower().startswith("tp_"):
            continue
        mapping[Path(original).stem.lower()] = Path(corrected).stem.lower()
    return mapping


def load_duplicate_authentic_pairs(xlsx_path: str | Path) -> list[tuple[str, str]]:
    """Return duplicate authentic-image pairs (lowercase stems) from the correction workbook."""
    sheets = _read_xlsx_sheets(Path(xlsx_path))
    rows = next((r for name, r in sheets.items() if "duplicate" in name.lower()), [])
    pairs: list[tuple[str, str]] = []
    for row in rows:
        a, b = row.get("A", ""), row.get("B", "")
        if a.lower().startswith("au_") and b.lower().startswith("au_"):
            pairs.append((Path(a).stem.lower(), Path(b).stem.lower()))
    return pairs


def _list_images(folder: Path) -> list[Path]:
    return sorted(
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not p.name.lower().endswith("_gt.png")
        and "__MACOSX" not in p.parts
    )


def _is_casia1_path(folder: Path) -> bool:
    """True when ``folder`` sits under a CASIA1 tree (not CASIA2)."""
    text = str(folder).lower().replace("casia2", "")
    return "casia1" in text


def _casia_folder_rank(folder: Path) -> tuple[int, str]:
    """Prefer CASIA2 paths, then generic paths, and visit CASIA1 last."""
    text = str(folder).lower()
    if "casia2" in text:
        rank = 0
    elif "casia1" in text:
        rank = 2
    else:
        rank = 1
    return rank, text


def find_casia_dirs(root: str | Path) -> dict[str, Path | None]:
    """Locate CASIA2 ``Tp``/``Au`` folders and a ground-truth mask folder under ``root``.

    Kaggle's ``sophatvathana/casia-dataset`` ships both CASIA1 and CASIA2, and
    directory walk order is not stable. Candidates are ranked so CASIA2 is
    chosen even when a CASIA1 ``Au`` folder is visited first.
    """
    root = Path(root)
    found: dict[str, Path | None] = {"tp_dir": None, "au_dir": None, "mask_dir": None}
    if not root.exists():
        return found

    candidates = [root] + [p for p in root.rglob("*") if p.is_dir() and "__MACOSX" not in p.parts]
    candidates.sort(key=_casia_folder_rank)
    for folder in candidates:
        name = folder.name.lower()
        if _is_casia1_path(folder):
            continue
        if name == "tp" and found["tp_dir"] is None:
            found["tp_dir"] = folder
        elif name == "au" and found["au_dir"] is None:
            found["au_dir"] = folder
    if found["tp_dir"] is None:
        for folder in candidates:
            if _is_casia1_path(folder):
                continue
            files = [p for p in folder.glob("*") if p.is_file()]
            if any(p.name.lower().startswith("tp_") for p in files) and not any(
                p.name.lower().endswith("_gt.png") for p in files
            ):
                found["tp_dir"] = folder
                break

    best_count = 0
    for folder in candidates:
        count = sum(1 for p in folder.glob("*_gt.png"))
        if count > best_count:
            best_count, found["mask_dir"] = count, folder
    return found


def find_kaggle_casia_root(inputs: str | Path) -> Path:
    """Pick the attached Kaggle dataset that contains CASIA2 tampered images.

    Prefers a folder whose name contains ``casia`` so an unrelated dataset with
    a ``Tp`` directory is not selected first.
    """
    inputs = Path(inputs)
    if not inputs.is_dir():
        raise FileNotFoundError(f"Kaggle input directory not found: {inputs}")
    attached = [p for p in inputs.iterdir() if p.is_dir()]
    attached.sort(key=lambda p: (0 if "casia" in p.name.lower() else 1, p.name.lower()))
    for candidate in attached:
        dirs = find_casia_dirs(candidate)
        if dirs["tp_dir"] is not None:
            return candidate
        # Newer Kaggle mounts nest datasets under /kaggle/input/datasets/<owner>/<slug>.
        if candidate.name.lower() == "datasets":
            nested = find_casia_dirs(candidate)
            if nested["tp_dir"] is not None:
                return candidate
    raise FileNotFoundError(
        "No CASIA dataset found under "
        f"{inputs}. Use 'Add Input' to attach "
        "https://www.kaggle.com/datasets/sophatvathana/casia-dataset and rerun."
    )


def build_records(
    tp_dir: Path,
    mask_dir: Path,
    au_dir: Path | None = None,
    corrections: dict[str, str] | None = None,
    duplicate_pairs: list[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Match tampered images to ```*_gt.png``` masks and collect authentic images.

    ```corrections``` maps original lowercase stems to corrected lowercase stems, so
    images that still carry pre-correction CASIA names can be matched to masks.
    """
    corrections = corrections or {}
    mask_lookup: dict[str, Path] = {}
    for p in mask_dir.rglob("*_gt.png"):
        if p.is_file() and "__MACOSX" not in p.parts:
            stem = p.stem.lower()
            mask_lookup[stem[: -len("_gt")] if stem.endswith("_gt") else stem] = p
    tp_files = _list_images(tp_dir)

    uf = UnionFind()
    records: list[dict[str, object]] = []
    stats = {
        "tp_found": len(tp_files),
        "masks_found": len(mask_lookup),
        "matched_by_correction": 0,
        "unmatched_tp": 0,
        "corrupted": 0,
        "mismatched_dims": 0,
        "non_binary_masks": 0,
        "au_found": 0,
    }
    used_masks: set[str] = set()

    for img_path in tp_files:
        stem = img_path.stem.lower()
        canonical = stem
        mask_path = mask_lookup.get(stem)
        if mask_path is None and stem in corrections:
            canonical = corrections[stem]
            mask_path = mask_lookup.get(canonical)
            if mask_path is not None:
                stats["matched_by_correction"] += 1
        if mask_path is None:
            stats["unmatched_tp"] += 1
            continue

        try:
            img = load_rgb_image(img_path)
        except Exception:
            stats["corrupted"] += 1
            continue
        try:
            mask = load_aligned_mask(mask_path, img_path)
        except Exception:
            stats["corrupted"] += 1
            continue

        h_img, w_img = img.shape[:2]
        h_mask, w_mask = mask.shape[:2]
        if (h_img, w_img) != (h_mask, w_mask):
            stats["mismatched_dims"] += 1
            continue

        if not set(np.unique(mask).tolist()).issubset({0, 255}):
            stats["non_binary_masks"] += 1

        used_masks.add(Path(mask_path).stem.lower()[: -len("_gt")])
        # Group by the corrected name when available: corrections can fix source IDs.
        tokens = extract_casia_tokens(canonical)
        for t in tokens:
            uf.find(t)
        for t in tokens[1:]:
            uf.union(tokens[0], t)

        parts = canonical.split("_")
        kind = parts[1].upper() if len(parts) >= 2 else ""
        forgery_type = {"D": "splicing", "S": "copy-move"}.get(kind, "tampered")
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
                "forged_percentage": round(float((mask > 127).mean() * 100.0), 4),
            }
        )
    stats["unused_masks"] = len(set(mask_lookup) - used_masks)

    if au_dir is not None and Path(au_dir).is_dir():
        au_files = _list_images(Path(au_dir))
        stats["au_found"] = len(au_files)
        for img_path in au_files:
            try:
                img = load_rgb_image(img_path)
            except Exception:
                stats["corrupted"] += 1
                continue
            h_img, w_img = img.shape[:2]
            tokens = extract_casia_tokens(img_path.stem)
            uf.find(tokens[0])
            records.append(
                {
                    "image_path": str(img_path),
                    "mask_path": "",
                    "filename": img_path.name,
                    "label": 0,
                    "forgery_type": "authentic",
                    "raw_group_token": tokens[0],
                    "width": w_img,
                    "height": h_img,
                    "forged_percentage": 0.0,
                }
            )

    # Duplicate authentic photos listed by the mask authors share a group.
    for a, b in duplicate_pairs or []:
        ta, tb = extract_casia_tokens(a)[0], extract_casia_tokens(b)[0]
        if ta in uf.parent and tb in uf.parent:
            uf.union(ta, tb)

    for rec in records:
        rec["source_group"] = uf.find(str(rec.pop("raw_group_token")))
    return records, stats


def split_by_group(
    records: list[dict[str, object]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Assign whole source groups to train/val/test, keeping sizes near the targets.

    Groups are shuffled with ```seed``` and then processed largest-first. Each group
    goes to the split with the largest remaining deficit (target minus current
    size). Groups containing tampered images and authentic-only groups are
    assigned separately so every split keeps a similar tampered/authentic mix.
    """
    if not 0 < val_ratio < 1 or not 0 < test_ratio < 1 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be in (0, 1) and sum to < 1")

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["source_group"])].append(rec)

    # Stratify groups that contain tampered images separately from authentic-only
    # groups. CASIA2 has one very large connected tampered component; without
    # stratification it lands in train together with most other tampered groups,
    # leaving validation/test with almost no tampered images.
    strata: dict[str, list[str]] = {"tampered": [], "authentic": []}
    for g, rows in grouped.items():
        key = "tampered" if any(int(r.get("label", 1)) == 1 for r in rows) else "authentic"
        strata[key].append(g)

    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, object]]] = {"train": [], "val": [], "test": []}
    for key in ("tampered", "authentic"):
        groups = sorted(strata[key])
        rng.shuffle(groups)
        groups.sort(key=lambda g: len(grouped[g]), reverse=True)
        total = sum(len(grouped[g]) for g in groups)
        targets = {
            "test": total * test_ratio,
            "val": total * val_ratio,
            "train": total * (1.0 - val_ratio - test_ratio),
        }
        filled = {"train": 0, "val": 0, "test": 0}
        for g in groups:
            choice = max(("train", "val", "test"), key=lambda s: targets[s] - filled[s])
            buckets[choice].extend(grouped[g])
            filled[choice] += len(grouped[g])

    assert_no_group_overlap(buckets["train"], buckets["val"], buckets["test"])
    return buckets["train"], buckets["val"], buckets["test"]


def assert_no_group_overlap(*splits: list[dict[str, object]]) -> None:
    """Raise ``AssertionError`` if any source group appears in more than one split."""
    sets = [{str(r["source_group"]) for r in split} for split in splits]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            overlap = sets[i] & sets[j]
            if overlap:
                raise AssertionError(
                    f"Source-group leakage between splits {i} and {j}: {len(overlap)} groups"
                )


def balance_report(
    train: list[dict[str, object]],
    val: list[dict[str, object]],
    test: list[dict[str, object]],
    val_ratio: float,
    test_ratio: float,
    tolerance: float = 0.05,
) -> dict[str, object]:
    """Compare split sizes with the requested ratios and flag imbalances."""
    total = max(len(train) + len(val) + len(test), 1)
    expected = {"train": 1.0 - val_ratio - test_ratio, "val": val_ratio, "test": test_ratio}
    splits: dict[str, dict[str, object]] = {}
    balanced = True
    for name, rows in (("train", train), ("val", val), ("test", test)):
        share = len(rows) / total
        labels = Counter(int(r.get("label", 1)) for r in rows)
        deviation = share - expected[name]
        ok = abs(deviation) <= tolerance and len(rows) > 0
        balanced = balanced and ok
        splits[name] = {
            "count": len(rows),
            "share": round(share, 4),
            "target_share": round(expected[name], 4),
            "deviation": round(deviation, 4),
            "tampered": labels.get(1, 0),
            "authentic": labels.get(0, 0),
            "groups": len({str(r["source_group"]) for r in rows}),
            "within_tolerance": ok,
        }
    return {"total": total, "tolerance": tolerance, "splits": splits, "balanced": balanced}


def format_balance_report(report: dict[str, object]) -> str:
    """Render ``balance_report`` as a fixed-width text table."""
    lines = ["split   count   share  target    dev  tampered  authentic  groups"]
    splits = report["splits"]
    assert isinstance(splits, dict)
    for name, info in splits.items():
        lines.append(
            f"{name:<6} {info['count']:>6} {info['share']:>7.3f} {info['target_share']:>7.3f} "
            f"{info['deviation']:>+6.3f} {info['tampered']:>9} {info['authentic']:>10} {info['groups']:>7}"
        )
    lines.append(
        "Balance check: "
        + ("OK" if report["balanced"] else f"WARNING - a split deviates by more than {report['tolerance']}")
    )
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write split rows using the canonical VeriPixel CSV schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a split CSV into a list of row dicts."""
    with Path(path).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def subsample_groups(rows: list[dict[str, str]], max_samples: int, seed: int) -> list[dict[str, str]]:
    """Keep whole groups until roughly ``max_samples`` rows (smoke tests).

    Tampered and authentic groups are interleaved so a tiny smoke split still
    contains both classes when the parent split does.
    """
    if max_samples <= 0 or len(rows) <= max_samples:
        return list(rows)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["source_group"]].append(row)

    tampered_groups: list[str] = []
    authentic_groups: list[str] = []
    for group, members in grouped.items():
        if any(str(r.get("label", "1")) == "1" for r in members):
            tampered_groups.append(group)
        else:
            authentic_groups.append(group)

    rng = random.Random(seed)
    rng.shuffle(tampered_groups)
    rng.shuffle(authentic_groups)
    ordered: list[str] = []
    while tampered_groups or authentic_groups:
        if tampered_groups:
            ordered.append(tampered_groups.pop())
        if authentic_groups:
            ordered.append(authentic_groups.pop())

    kept: list[dict[str, str]] = []
    for group in ordered:
        if len(kept) >= max_samples:
            break
        kept.extend(grouped[group])

    # A single large group can fill the budget before the other class is added.
    parent_labels = {str(r.get("label", "1")) for r in rows}
    kept_labels = {str(r.get("label", "1")) for r in kept}
    if parent_labels >= {"0", "1"} and kept_labels != {"0", "1"}:
        missing = "0" if "0" not in kept_labels else "1"
        for group in ordered:
            members = grouped[group]
            if any(str(r.get("label", "1")) == missing for r in members):
                kept.extend(members)
                break
    return kept
