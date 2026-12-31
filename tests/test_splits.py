"""Tests for CASIA grouped splitting, balance checks, and filename corrections."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.splits import (  # noqa: E402
    assert_no_group_overlap,
    balance_report,
    extract_casia_tokens,
    load_duplicate_authentic_pairs,
    load_filename_corrections,
    split_by_group,
    subsample_groups,
)


def _records_with_giant_group() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    # One connected component holding ~60% of the data, like CASIA2 Tp-only splits.
    for i in range(600):
        records.append({"source_group": "giant", "label": 1, "filename": f"g{i}"})
    for g in range(80):
        for j in range(5):
            records.append({"source_group": f"grp{g:03d}", "label": g % 2, "filename": f"{g}_{j}"})
    return records


def test_balanced_split_keeps_giant_group_from_dominating_val() -> None:
    records = _records_with_giant_group()
    train, val, test = split_by_group(records, 0.15, 0.15, seed=42)
    assert len(train) + len(val) + len(test) == len(records)
    assert_no_group_overlap(train, val, test)
    report = balance_report(train, val, test, 0.15, 0.15, tolerance=0.05)
    assert report["balanced"], report
    assert "giant" in {r["source_group"] for r in train}


def test_split_is_deterministic_for_a_seed() -> None:
    records = _records_with_giant_group()
    a = split_by_group(records, 0.15, 0.15, seed=7)
    b = split_by_group(records, 0.15, 0.15, seed=7)
    assert [[r["filename"] for r in part] for part in a] == [[r["filename"] for r in part] for part in b]


def test_overlap_assertion_detects_leakage() -> None:
    with pytest.raises(AssertionError):
        assert_no_group_overlap([{"source_group": "a"}], [{"source_group": "a"}])


def test_extract_tokens() -> None:
    assert extract_casia_tokens("Tp_D_CRN_M_N_pla00035_pla00033_10997") == ["pla00035", "pla00033"]
    assert extract_casia_tokens("Au_ani_00001") == ["ani00001"]


def test_subsample_keeps_groups_together() -> None:
    rows = [{"source_group": f"g{i // 3}", "filename": str(i)} for i in range(30)]
    kept = subsample_groups(rows, 10, seed=1)
    groups = {r["source_group"] for r in kept}
    for g in groups:
        assert sum(r["source_group"] == g for r in kept) == sum(r["source_group"] == g for r in rows)
    assert len(kept) >= 10


def test_correction_workbook_if_available() -> None:
    xlsx = Path("/workspace/veripixel-audit/gt/Notes/fileNamesCorrection.xlsx")
    if not xlsx.is_file():
        pytest.skip("mask repository correction workbook not downloaded")
    mapping = load_filename_corrections(xlsx)
    dups = load_duplicate_authentic_pairs(xlsx)
    assert len(mapping) == 141
    assert mapping["tp_s_nrn_m_n_cha00085_ani10104_10029"] == "tp_d_nrn_m_n_cha00085_ani10104_10029"
    assert len(dups) == 23
