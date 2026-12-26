"""Stateless Streamlit Q&A UI for the Swiggy Annual Report RAG system."""

from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.request import urlopen

import streamlit as st

from src.cli import MAX_QUESTION_CHARS, check_index_ready, validate_question
from src.config import AppConfig, load_config
from src.generate import generate_grounded_answer
from src.ingest import run_ingest
from src.retrieve import HybridRetriever

OFFICIAL_REPORT_URL = (
    "https://www.swiggy.com/corporate/wp-content/uploads/2026/07/annual-report-2025-26.pdf"
)

EXAMPLE_QUESTIONS = [
    "What was Swiggy's consolidated revenue from operations in FY 2025-26 and FY 2024-25?",
    "What are the key performance indicators highlighted for the Swiggy platform?",
    "Who is the Chairman and MD & Group CEO of Swiggy?",
    "Compare Swiggy's standalone vs consolidated loss for the year in FY 2025-26.",
    "Compare Swiggy's consolidated total expenses in FY 2025-26 vs FY 2024-25.",
    "What is Swiggy's stock price target for 2030?",
]


@st.cache_resource(show_spinner="Loading retrieval models and index...")
def _load_retriever() -> HybridRetriever:
    cfg = load_config()
    return HybridRetriever(config=cfg)


_INLINE_CITATION_RE = re.compile(
    r"\s*\[\s*(?:chunk_id\s*=\s*)?[0-9a-f]{16}(?:\s*,\s*(?:chunk_id\s*=\s*)?[0-9a-f]{16})*\s*\]",
    re.IGNORECASE,
)


def _strip_inline_citations(text: str) -> str:
    """Remove inline chunk-ID brackets from displayed answer text."""
    cleaned = _INLINE_CITATION_RE.sub("", text)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return re.sub(r" {2,}", " ", cleaned).strip()


def _bootstrap_index(cfg: AppConfig) -> None:
    """Download the official PDF if missing and build the Chroma + BM25 index."""
    pdf_path = Path(cfg.paths.default_pdf)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if not pdf_path.is_file():
        with st.spinner("Downloading official Swiggy Annual Report FY 2025–26 PDF..."):
            with urlopen(OFFICIAL_REPORT_URL, timeout=120) as resp, pdf_path.open("wb") as fh:
                while chunk := resp.read(1024 * 1024):
                    fh.write(chunk)
    with st.spinner("Running page audit, OCR, chunking, and building Chroma + BM25 index (first boot only)..."):
        run_ingest(pdf_path=pdf_path, config=cfg)


def main() -> None:
    st.set_page_config(
        page_title="Swiggy Annual Report AI Assistant",
        page_icon="📊",
        layout="wide",
    )

    cfg = load_config()
    ready, manifest, err_msg = check_index_ready(cfg)

    st.title("Swiggy Annual Report AI Assistant")
    st.caption("Stateless, grounded RAG Q&A — every answer must come strictly from the indexed Annual Report.")

    if not ready or manifest is None:
        if os.environ.get("AUTO_BOOTSTRAP_INDEX") == "1":
            _bootstrap_index(cfg)
            st.rerun()
        st.error(err_msg)
        if st.button("Download official FY 2025–26 PDF & build index now", type="primary"):
            _bootstrap_index(cfg)
            st.rerun()
        st.stop()

    with st.sidebar:
        st.header("Indexed Document")
        st.write(f"**File:** `{manifest.source_file}`")
        st.write(f"**Fiscal Year:** `{manifest.fiscal_year}`")
        st.write(f"**Chunks:** `{manifest.chunk_count}`")
        st.write(f"**Embeddings:** `{manifest.embedding_model}`")
        st.write(f"**Reranker:** `{cfg.retrieval.reranker_model}`")
        st.divider()
        st.header("Retrieval Controls")
        scope_label = st.selectbox(
            "Statement Scope",
            options=["Auto", "Consolidated", "Standalone"],
            index=0,
        )
        top_k = st.slider(
            "Final Top-K Chunks",
            min_value=2,
            max_value=10,
            value=cfg.retrieval.final_top_k,
        )
        use_reranker = st.checkbox(
            "Enable Cross-Encoder Reranker (~28s on CPU)",
            value=False,
            help="Unchecked uses Hybrid Dense + BM25 RRF (~0.2s warm), which matched reranker Recall@K (0.700) with higher MRR (0.414) in evaluation.",
        )
        st.divider()
        st.caption(
            f"LLM Provider: `{cfg.env.llm_provider}` | Temperature: `{cfg.generation.llm_temperature}`"
        )
        if cfg.env.llm_provider == "gemini" and not (
            cfg.env.gemini_api_key and cfg.env.gemini_api_key.strip() not in ("", "your_key_here")
        ):
            st.warning(
                "LLM generation is disabled until `GEMINI_API_KEY` is set in `.env` "
                "(or switch `LLM_PROVIDER=ollama`). Supporting context retrieval is active."
            )

    st.subheader("Example Questions")
    cols = st.columns(3)
    if "pending_question" not in st.session_state:
        st.session_state["pending_question"] = ""

    for idx, example in enumerate(EXAMPLE_QUESTIONS):
        with cols[idx % 3]:
            if st.button(example, key=f"ex_{idx}", use_container_width=True):
                st.session_state["pending_question"] = example

    with st.form("qa_form", clear_on_submit=False):
        question = st.text_input(
            "Ask a question about the Swiggy Annual Report",
            value=st.session_state["pending_question"],
            placeholder="e.g., What was Swiggy's consolidated revenue from operations in FY 2025-26?",
            max_chars=MAX_QUESTION_CHARS + 50,
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted or st.session_state.get("pending_question"):
        active_q = question if submitted else st.session_state["pending_question"]
        st.session_state["pending_question"] = ""
        err = validate_question(active_q)
        if err:
            st.error(err)
            return

        scope_override = None if scope_label == "Auto" else scope_label.lower()
        retrieval_mode = "full" if use_reranker else "hybrid"
        retriever = _load_retriever()
        with st.spinner("Retrieving relevant sections and generating verified answer..."):
            retrieval = retriever.retrieve(
                active_q,
                mode=retrieval_mode,
                scope_override=scope_override,
                top_k_override=top_k,
            )
            response = generate_grounded_answer(active_q, retrieval, config=cfg)

        st.divider()
        st.markdown("### Final Answer")
        if response.found and response.verification_passed:
            st.success(_strip_inline_citations(response.answer))
            if response.calculations:
                st.markdown("**Verified Python Calculations**")
                for calc in response.calculations:
                    st.code(calc.get("formula", str(calc)))
        elif not response.found and response.verification_passed:
            st.warning(f"**Not Found in Report:** {response.answer}")
        else:
            st.info(
                "Could not produce a verified answer.\n\n"
                f"**Details:** {response.answer}"
            )

        meta_cols = st.columns([1.2, 2.0, 1.0])
        with meta_cols[0]:
            if response.verification_passed and response.found:
                st.markdown("**Verification:** `PASSED`")
            elif response.verification_passed and not response.found:
                st.markdown("**Verification:** `NOT FOUND`")
            else:
                st.markdown("**Verification:** `UNVERIFIED / ERROR`")
        with meta_cols[1]:
            st.markdown(f"**Basis Used:** `{response.basis_used}`")
        with meta_cols[2]:
            score_txt = f"{retrieval.max_rerank_score:.4f}" if retrieval.max_rerank_score is not None else "n/a"
            st.markdown(f"**Top Rerank:** `{score_txt}`")

        if response.verification_notes:
            with st.expander("Verification Log", expanded=False):
                for note in response.verification_notes:
                    st.write(f"- {note}")

        with st.expander(f"Supporting Context ({len(retrieval.results)} chunk(s))", expanded=False):
            for idx, r in enumerate(retrieval.results, start=1):
                c = r.chunk
                score = f"{r.rerank_score:.4f}" if r.rerank_score is not None else "n/a"
                neighbor_tag = " · NEIGHBOR" if r.is_neighbor else ""
                st.markdown(
                    f"**#{idx} `{c.chunk_id}`** — *{c.section}* | "
                    f"scope: `{c.statement_scope}` | type: `{c.content_type}` | "
                    f"PDF p.{c.pdf_page} / printed p.{c.printed_page} | "
                    f"rerank: `{score}`{neighbor_tag}"
                )
                st.code(c.text, language="markdown")


if __name__ == "__main__":
    main()
