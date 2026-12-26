"""Offline unit tests for src/verify.py (no external API calls)."""

from __future__ import annotations

from src.chunk import ChunkRecord
from src.retrieve import RetrievalResult, RetrievedChunk
from src.verify import (
    REFUSAL_TEXT,
    GroundedResponse,
    check_pre_generation_threshold,
    verify_response,
)


def _sample_retrieval(rerank_score: float = 0.95) -> RetrievalResult:
    chunk = ChunkRecord(
        chunk_id="0123456789abcdef",
        text=(
            "Consolidated Statement of Profit and Loss (₹ in Crore). "
            "Revenue from operations: FY 2025-26 = 23,053; FY 2024-25 = 15,227. "
            "Loss for the year: (4,154) in FY 2025-26 vs (3,117) in FY 2024-25."
        ),
        token_count=60,
        source_file="annual-report-2025-26.pdf",
        fiscal_year="FY 2025-26",
        pdf_page=118,
        printed_page="232",
        section="Consolidated Statement of Profit and Loss",
        statement_scope="consolidated",
        content_type="table",
        units="INR Crore",
        extraction_method="native",
    )
    return RetrievalResult(
        query="What was consolidated revenue in FY 2025-26?",
        scope_used="consolidated",
        results=[RetrievedChunk(chunk=chunk, rrf_score=0.03, rerank_score=rerank_score)],
        max_rerank_score=rerank_score,
        below_threshold=rerank_score < 0.25,
    )


def test_low_score_pre_generation_refusal() -> None:
    retrieval = _sample_retrieval(rerank_score=0.10)
    refusal = check_pre_generation_threshold(retrieval, threshold=0.25)
    assert refusal is not None
    assert refusal.answer == REFUSAL_TEXT
    assert refusal.found is False
    assert refusal.verification_passed is True


def test_hallucinated_chunk_id_rejected_fail_closed() -> None:
    retrieval = _sample_retrieval()
    draft = GroundedResponse(
        answer="Revenue was 23,053 Crore [deadbeefdeadbeef].",
        citations=["deadbeefdeadbeef"],
        found=True,
        basis_used="consolidated",
    )
    verified = verify_response(draft, retrieval)
    assert verified.verification_passed is False
    assert verified.found is False
    assert verified.answer == REFUSAL_TEXT


def test_fabricated_number_rejected_fail_closed() -> None:
    retrieval = _sample_retrieval()
    draft = GroundedResponse(
        answer="Revenue was 99,999 Crore [0123456789abcdef].",
        citations=["0123456789abcdef"],
        found=True,
        basis_used="consolidated",
    )
    verified = verify_response(draft, retrieval)
    assert verified.verification_passed is False
    assert verified.found is False
    assert verified.answer == REFUSAL_TEXT


def test_valid_python_yoy_calculation_passes() -> None:
    retrieval = _sample_retrieval()
    draft = GroundedResponse(
        answer="Consolidated revenue grew 51.4% YoY from ₹15,227 Crore to ₹23,053 Crore [0123456789abcdef].",
        citations=["0123456789abcdef"],
        found=True,
        basis_used="consolidated",
        calculations=[
            {
                "op": "yoy_growth_pct",
                "current": 23053,
                "prior": 15227,
                "result": 51.4,
                "unit": "%",
            }
        ],
    )
    verified = verify_response(draft, retrieval)
    assert verified.verification_passed is True
    assert verified.found is True
    assert verified.calculations[0]["python_result"] == 51.4
