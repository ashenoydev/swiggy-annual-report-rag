"""Offline unit tests for src/retrieve.py (no external API calls)."""

from __future__ import annotations

from src.chunk import ChunkRecord
from src.retrieve import (
    RetrievedChunk,
    decompose_query,
    detect_scope_intent,
    expand_neighbors,
    rrf_fuse,
)


def _make_chunk(
    cid: str,
    section: str = "Consolidated Statement of Profit and Loss",
    scope: str = "consolidated",
    prev_id: str = "",
    next_id: str = "",
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=cid,
        text=f"Text for {cid}",
        token_count=100,
        source_file="test.pdf",
        fiscal_year="FY 2025-26",
        pdf_page=1,
        printed_page="1",
        section=section,
        statement_scope=scope,  # type: ignore[arg-type]
        content_type="table",
        units="INR Crore",
        extraction_method="native",
        prev_chunk_id=prev_id,
        next_chunk_id=next_id,
    )


def test_rrf_fuse_combines_dense_and_bm25_ranks() -> None:
    fused = rrf_fuse(
        dense_ids=["c1", "c2", "c3"],
        bm25_ids=["c2", "c4", "c1"],
        rrf_k=60,
    )
    # c2 is rank 2 dense + rank 1 bm25; c1 is rank 1 dense + rank 3 bm25 -> c2 > c1
    assert fused[0][0] == "c2"
    assert fused[1][0] == "c1"
    assert fused[0][2] == 2  # dense_rank
    assert fused[0][3] == 1  # bm25_rank


def test_detect_scope_intent() -> None:
    assert detect_scope_intent("What is standalone revenue?") == ("standalone", "standalone")
    assert detect_scope_intent("What is consolidated revenue?") == ("consolidated", "consolidated")
    assert detect_scope_intent("Compare standalone and consolidated loss") == (
        "both",
        "both (standalone & consolidated)",
    )
    assert detect_scope_intent("What was total revenue from operations?") == (
        "consolidated",
        "consolidated (default)",
    )
    assert detect_scope_intent("Who is the Chairman of Swiggy?") == (None, "all")


def test_expand_neighbors_stays_within_section_and_scope() -> None:
    c1 = _make_chunk("c1", prev_id="", next_id="c2")
    c2 = _make_chunk("c2", prev_id="c1", next_id="c3")
    c3 = _make_chunk("c3", section="Other Section", prev_id="c2", next_id="")
    chunk_map = {"c1": c1, "c2": c2, "c3": c3}

    selected = [RetrievedChunk(chunk=c2, rrf_score=0.03, rerank_score=0.9)]
    expanded = expand_neighbors(
        selected=selected,
        chunk_map=chunk_map,
        neighbor_top_n=1,
        max_context_chunks=4,
    )
    ids = [r.chunk.chunk_id for r in expanded]
    assert ids == ["c2", "c1"]
    assert expanded[1].is_neighbor is True


def test_decompose_query_multipart_and_comparison() -> None:
    sq_compare = decompose_query("Compare standalone vs consolidated loss for the year")
    assert len(sq_compare) == 2
    assert any("consolidated" in s.lower() for s in sq_compare)
    assert any("standalone" in s.lower() for s in sq_compare)

    sq_multi = decompose_query("What is total revenue? Who is the statutory auditor?")
    assert len(sq_multi) == 2
    assert "total revenue" in sq_multi[0].lower()
    assert "auditor" in sq_multi[1].lower()
