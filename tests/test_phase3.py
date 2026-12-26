"""Offline unit tests for cleaning, chunking, and manifest logic (no external API calls)."""

from __future__ import annotations

from pathlib import Path

from src.chunk import build_chunks, make_chunk_id
from src.clean import (
    classify_statement_scope,
    clean_pages,
    clean_text,
    detect_fiscal_year,
)
from src.config import ChunkingConfig
from src.extract import ExtractedPage, ExtractedTable
from src.index import IngestionManifest, manifest_matches


class _WhitespaceTokenizer:
    """Deterministic word-level tokenizer for offline unit testing."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens = [idx for idx, _ in enumerate(text.split())]
        if add_special_tokens:
            return [101, *tokens, 102]
        return tokens

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok{i}" for i in token_ids)


REQUIRED_METADATA_KEYS = {
    "chunk_id",
    "source_file",
    "fiscal_year",
    "pdf_page",
    "printed_page",
    "section",
    "statement_scope",
    "content_type",
    "units",
    "extraction_method",
    "prev_chunk_id",
    "next_chunk_id",
}


def test_clean_text_hyphenation_filler_and_brackets() -> None:
    raw = (
        "Annual Report Header\n"
        "<This space has been intentionally left blank>\n"
        "Total reve-\nnue grew 42.5% to ` 23,053 Crore with loss of (4,154).\n"
        "123\n"
    )
    cleaned = clean_text(raw, repeating_keys={"annual report header"})
    assert "Annual Report Header" not in cleaned
    assert "intentionally left blank" not in cleaned
    assert "revenue" in cleaned
    assert "42.5%" in cleaned
    assert "(4,154)" in cleaned
    assert "\n123\n" not in cleaned


def test_detect_fiscal_year_and_scope() -> None:
    pages = [
        ExtractedPage(pdf_page=1, raw_text="Swiggy Limited Annual Report 2025-26"),
        ExtractedPage(pdf_page=2, raw_text="Consolidated Statement of Profit and Loss"),
        ExtractedPage(pdf_page=3, raw_text="Standalone Balance Sheet"),
    ]
    assert detect_fiscal_year(pages) == "FY 2025-26"
    assert classify_statement_scope("Consolidated Statement of Profit and Loss", "") == "consolidated"
    assert classify_statement_scope("Standalone Balance Sheet", "") == "standalone"
    assert classify_statement_scope("About Swiggy", "Corporate Overview") == "not_applicable"


def test_chunking_enforces_512_limit_table_headers_and_deterministic_ids() -> None:
    tok = _WhitespaceTokenizer()
    prose = (" ".join(f"word{i}" for i in range(90)) + "\n\n") * 8
    rows = [[f"Line item {i}", str(i), f"{1000 + i}", f"({900 + i})"] for i in range(45)]
    table = ExtractedTable(
        table_index=1,
        title="Consolidated Statement of Profit and Loss",
        unit_hint="(₹ in Crore)",
        headers=["Particulars", "Note", "FY 2025-26", "FY 2024-25"],
        rows=rows,
    )
    raw_pages = [
        ExtractedPage(
            pdf_page=10,
            printed_page="20",
            raw_text="Consolidated Statement of Profit and Loss\n\n" + prose,
            tables=[table],
            extraction_method="native",
        )
    ]
    _, cleaned = clean_pages(raw_pages, repeated_header_footer_min_ratio=0.9)
    cfg = ChunkingConfig(
        chunk_target_tokens=180,
        chunk_min_tokens=120,
        chunk_max_tokens=220,
        chunk_overlap_tokens=30,
        embedding_max_tokens=256,
    )

    chunks_a = build_chunks(raw_pages, cleaned, "report.pdf", "abc123", cfg, tok)
    chunks_b = build_chunks(raw_pages, cleaned, "report.pdf", "abc123", cfg, tok)

    # Deterministic IDs
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert chunks_a[0].chunk_id == make_chunk_id("abc123", 10, "text", 0)

    # Strict token ceiling & metadata completeness
    table_chunks = [c for c in chunks_a if c.content_type == "table"]
    assert len(table_chunks) >= 2
    for ch in chunks_a:
        assert ch.token_count <= cfg.embedding_max_tokens
        meta = ch.to_chroma_metadata()
        assert REQUIRED_METADATA_KEYS.issubset(meta.keys())

    # Repeated table title, units, and Markdown header row in every sub-chunk
    for tc in table_chunks:
        assert "**Table: Consolidated Statement of Profit and Loss**" in tc.text
        assert "*Unit: (₹ in Crore)*" in tc.text
        assert "| Particulars | Note | FY 2025-26 | FY 2024-25 |" in tc.text

    # Neighbor links wired
    assert chunks_a[0].prev_chunk_id == ""
    assert chunks_a[0].next_chunk_id == chunks_a[1].chunk_id
    assert chunks_a[-1].next_chunk_id == ""


def test_manifest_matches(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    settings = {"chunk_target_tokens": 400, "embedding_max_tokens": 512}
    m = IngestionManifest(
        pdf_sha256="deadbeef",
        source_file="test.pdf",
        fiscal_year="FY 2025-26",
        embedding_model="BAAI/bge-small-en-v1.5",
        tokenizer_max_length=512,
        chunk_settings=settings,
        chunk_count=10,
        timestamp="2026-12-26T00:00:00+00:00",
    )
    manifest_path.write_text(m.model_dump_json(), encoding="utf-8")
    assert manifest_matches(manifest_path, "deadbeef", "BAAI/bge-small-en-v1.5", 512, settings) is not None
    assert manifest_matches(manifest_path, "other", "BAAI/bge-small-en-v1.5", 512, settings) is None
