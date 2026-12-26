"""Offline unit tests for src/extract.py (no external API calls)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.extract import (
    AUDIT_CSV_COLUMNS,
    ExtractedPage,
    normalize_rupee_glyph,
    table_to_markdown,
    validate_no_silent_empty_pages,
    write_page_audit_csv,
)


def test_table_to_markdown_preserves_digits_signs_and_parentheses() -> None:
    raw_rows = [
        ["Particulars", "FY 2025-26", "FY 2024-25"],
        ["Revenue from operations", "23,502.43", "15,226.75"],
        ["Profit / (Loss) for the year", "(1,234.56)", "45.10%"],
        ["", "", ""],
    ]
    headers, body, md = table_to_markdown(
        raw_rows,
        title="Consolidated Statement of Profit and Loss",
        unit_hint="(₹ in Crore)",
    )
    assert headers == ["Particulars", "FY 2025-26", "FY 2024-25"]
    assert len(body) == 2
    assert "23,502.43" in md
    assert "(1,234.56)" in md
    assert "45.10%" in md
    assert "**Table: Consolidated Statement of Profit and Loss**" in md
    assert "*Unit: (₹ in Crore)*" in md


def test_table_to_markdown_drops_empty_columns_and_escapes_pipes() -> None:
    raw_rows = [
        ["Item", "", "A | B"],
        ["Cash", None, "100.00"],
    ]
    headers, body, md = table_to_markdown(raw_rows)
    assert headers == ["Item", "A \\| B"]
    assert body == [["Cash", "100.00"]]
    assert "| Item | A \\| B |" in md


def test_validate_no_silent_empty_pages_raises_on_non_blank_empty() -> None:
    pages = [
        ExtractedPage(pdf_page=1, combined_text="ok", is_blank=False),
        ExtractedPage(pdf_page=2, combined_text="", is_blank=True),
        ExtractedPage(pdf_page=3, combined_text="   ", is_blank=False),
    ]
    with pytest.raises(RuntimeError, match=r"\[3\]"):
        validate_no_silent_empty_pages(pages)


def test_write_page_audit_csv_schema(tmp_path: Path) -> None:
    out_csv = tmp_path / "page_audit.csv"
    pages = [
        ExtractedPage(
            pdf_page=1,
            printed_page="1",
            text_length=1200,
            image_coverage_pct=15.5,
            rotation_degrees=0,
            is_scanned_or_low_text=False,
            extraction_method="native",
            table_count=1,
            quality_flag="ok",
        )
    ]
    write_page_audit_csv(pages, out_csv)
    with out_csv.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == AUDIT_CSV_COLUMNS
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["pdf_page"] == "1"
        assert rows[0]["extraction_method"] == "native"
        assert rows[0]["table_count"] == "1"


def test_normalize_rupee_glyph_currency_context_only() -> None:
    sample = "(All amounts in ` Crore, unless otherwise stated) face value of ` 1 each; `keep`"
    normalized = normalize_rupee_glyph(sample)
    assert "in ₹ Crore" in normalized
    assert "of ₹ 1" in normalized
    assert "`keep`" in normalized
