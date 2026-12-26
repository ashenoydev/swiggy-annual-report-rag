"""Structure-aware chunking with exact BGE tokenizer 512-token enforcement."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Protocol

from pydantic import BaseModel

from src.clean import CleanedPage, StatementScope
from src.config import ChunkingConfig
from src.extract import ExtractedPage, ExtractedTable


class TokenizerLike(Protocol):
    """Minimal tokenizer interface used for token counting and splitting."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Encode text into token IDs."""
        ...

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into text."""
        ...


class ChunkRecord(BaseModel):
    """Indexed document chunk with exact required metadata schema."""

    chunk_id: str
    text: str
    token_count: int
    source_file: str
    fiscal_year: str
    pdf_page: int
    printed_page: str
    section: str
    statement_scope: StatementScope
    content_type: str  # "text" | "table"
    units: str
    extraction_method: str
    prev_chunk_id: str = ""
    next_chunk_id: str = ""

    def to_chroma_metadata(self) -> dict[str, str | int]:
        """Serialize metadata to Chroma-safe primitive types."""
        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "fiscal_year": self.fiscal_year,
            "pdf_page": self.pdf_page,
            "printed_page": self.printed_page,
            "section": self.section,
            "statement_scope": self.statement_scope,
            "content_type": self.content_type,
            "units": self.units,
            "extraction_method": self.extraction_method,
            "prev_chunk_id": self.prev_chunk_id,
            "next_chunk_id": self.next_chunk_id,
            "token_count": self.token_count,
        }


def load_bge_tokenizer(model_name: str) -> Any:
    """Load the exact Hugging Face tokenizer for the embedding model."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def count_tokens(text: str, tokenizer: TokenizerLike) -> int:
    """Count exact token length including special tokens."""
    return len(tokenizer.encode(text, add_special_tokens=True))


def make_chunk_id(
    doc_sha256: str,
    pdf_page: int,
    content_type: str,
    local_index: int,
) -> str:
    """Generate a deterministic chunk ID from document hash, page, type, and index."""
    raw = f"{doc_sha256}|{pdf_page}|{content_type}|{local_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _build_context_header(
    fiscal_year: str,
    section: str,
    scope: StatementScope,
    printed_page: str,
    pdf_page: int,
    units: str,
) -> str:
    """Build compact contextual header prepended to each chunk."""
    parts = [fiscal_year, section]
    if scope != "not_applicable":
        parts.append(scope.capitalize())
    page_label = f"p.{printed_page} (PDF p.{pdf_page})" if printed_page else f"PDF p.{pdf_page}"
    parts.append(page_label)
    if units:
        parts.append(f"Units: {units}")
    return "[" + " | ".join(p for p in parts if p) + "]"


def _split_long_text_by_tokens(
    text: str,
    tokenizer: TokenizerLike,
    max_body_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split an oversized text block strictly by tokenizer token windows."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_body_tokens:
        return [text.strip()] if text.strip() else []

    step = max(1, max_body_tokens - min(overlap_tokens, max_body_tokens // 3))
    pieces: list[str] = []
    start = 0
    while start < len(token_ids):
        end = min(len(token_ids), start + max_body_tokens)
        piece = tokenizer.decode(token_ids[start:end], skip_special_tokens=True).strip()
        if piece:
            pieces.append(piece)
        if end >= len(token_ids):
            break
        start += step
    return pieces


def _split_prose_into_chunks(
    text: str,
    header: str,
    tokenizer: TokenizerLike,
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
    hard_limit: int,
) -> list[str]:
    """Split narrative prose into paragraph-aware overlapping chunks within hard limit."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return []

    header_tokens = count_tokens(header + "\n", tokenizer)
    effective_max = min(max_tokens, hard_limit - 8)
    max_body_tokens = max(64, effective_max - header_tokens)
    target_body_tokens = max(64, min(target_tokens - header_tokens, max_body_tokens))

    # Break any individual oversized paragraph before packing.
    normalized_units: list[str] = []
    for para in paragraphs:
        para_toks = len(tokenizer.encode(para, add_special_tokens=False))
        if para_toks <= max_body_tokens:
            normalized_units.append(para)
        else:
            # Split by sentences first, then fall back to token window.
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
            for sent in sentences:
                sent_toks = len(tokenizer.encode(sent, add_special_tokens=False))
                if sent_toks <= max_body_tokens:
                    normalized_units.append(sent)
                else:
                    normalized_units.extend(
                        _split_long_text_by_tokens(
                            sent, tokenizer, max_body_tokens, overlap_tokens
                        )
                    )

    chunks: list[str] = []
    current: list[str] = []
    current_toks = 0

    for unit in normalized_units:
        unit_toks = len(tokenizer.encode(unit, add_special_tokens=False))
        if current and (current_toks + unit_toks > max_body_tokens or current_toks >= target_body_tokens):
            body = "\n\n".join(current)
            chunks.append(f"{header}\n{body}")

            # Build overlap tail from most recent units.
            overlap_units: list[str] = []
            ov_toks = 0
            for prev_unit in reversed(current):
                pt = len(tokenizer.encode(prev_unit, add_special_tokens=False))
                if ov_toks + pt > overlap_tokens and overlap_units:
                    break
                overlap_units.append(prev_unit)
                ov_toks += pt
                if ov_toks >= overlap_tokens:
                    break
            overlap_units.reverse()
            current = overlap_units
            current_toks = sum(len(tokenizer.encode(u, add_special_tokens=False)) for u in current)

        if current_toks + unit_toks > max_body_tokens and current:
            current = []
            current_toks = 0

        current.append(unit)
        current_toks += unit_toks

    if current:
        body = "\n\n".join(current)
        chunks.append(f"{header}\n{body}")

    # Hard verification pass: guarantee every chunk is strictly <= hard_limit.
    verified: list[str] = []
    for ch in chunks:
        if count_tokens(ch, tokenizer) <= hard_limit:
            verified.append(ch)
        else:
            body = ch.split("\n", 1)[1] if "\n" in ch else ch
            safe_budget = max(32, hard_limit - header_tokens - 8)
            for piece in _split_long_text_by_tokens(body, tokenizer, safe_budget, overlap_tokens // 2):
                candidate = f"{header}\n{piece}"
                if count_tokens(candidate, tokenizer) > hard_limit:
                    raise ValueError(
                        f"Chunk still exceeds embedding_max_tokens={hard_limit}: "
                        f"{count_tokens(candidate, tokenizer)}"
                    )
                verified.append(candidate)
    return verified


def _split_table_into_chunks(
    table: ExtractedTable,
    header: str,
    tokenizer: TokenizerLike,
    hard_limit: int,
) -> list[str]:
    """Split a Markdown table by row groups, repeating title, units, and headers."""
    if not table.headers or not table.rows:
        return []

    prefix_lines = [header]
    if table.title.strip():
        prefix_lines.append(f"**Table: {table.title.strip()}**")
    if table.unit_hint.strip():
        prefix_lines.append(f"*Unit: {table.unit_hint.strip()}*")

    col_header = "| " + " | ".join(h if h else f"Col {i+1}" for i, h in enumerate(table.headers)) + " |"
    col_sep = "| " + " | ".join("---" for _ in table.headers) + " |"
    table_prefix = "\n".join([*prefix_lines, col_header, col_sep])

    # Safety check: if even a single header alone is huge, truncate title line gently.
    if count_tokens(table_prefix, tokenizer) >= hard_limit - 32:
        table_prefix = "\n".join([header, col_header, col_sep])

    row_lines = ["| " + " | ".join(row) + " |" for row in table.rows]
    full_candidate = table_prefix + "\n" + "\n".join(row_lines)
    if count_tokens(full_candidate, tokenizer) <= hard_limit:
        return [full_candidate]

    chunks: list[str] = []
    batch: list[str] = []
    for row_line in row_lines:
        candidate_lines = [*batch, row_line]
        candidate = table_prefix + "\n" + "\n".join(candidate_lines)
        if batch and count_tokens(candidate, tokenizer) > hard_limit:
            chunks.append(table_prefix + "\n" + "\n".join(batch))
            batch = [row_line]
        else:
            batch.append(row_line)

        # Guard against a single extraordinarily wide row exceeding hard_limit.
        if len(batch) == 1 and count_tokens(table_prefix + "\n" + batch[0], tokenizer) > hard_limit:
            safe_budget = max(32, hard_limit - count_tokens(table_prefix + "\n", tokenizer) - 4)
            pieces = _split_long_text_by_tokens(batch[0], tokenizer, safe_budget, 0)
            for piece in pieces:
                chunks.append(table_prefix + "\n" + piece)
            batch = []

    if batch:
        chunks.append(table_prefix + "\n" + "\n".join(batch))

    return chunks


def build_chunks(
    extracted_pages: list[ExtractedPage],
    cleaned_pages: list[CleanedPage],
    source_file: str,
    doc_sha256: str,
    chunk_config: ChunkingConfig,
    tokenizer: TokenizerLike,
) -> list[ChunkRecord]:
    """Build deterministic, header-enriched chunks strictly obeying embedding_max_tokens."""
    hard_limit = chunk_config.embedding_max_tokens
    chunks: list[ChunkRecord] = []

    for raw_page, clean_page in zip(extracted_pages, cleaned_pages):
        if raw_page.is_blank:
            continue

        header = _build_context_header(
            fiscal_year=clean_page.fiscal_year,
            section=clean_page.section,
            scope=clean_page.statement_scope,
            printed_page=clean_page.printed_page,
            pdf_page=clean_page.pdf_page,
            units=clean_page.units,
        )

        # 1. Narrative prose chunks
        prose_texts = _split_prose_into_chunks(
            text=clean_page.cleaned_text,
            header=header,
            tokenizer=tokenizer,
            target_tokens=chunk_config.chunk_target_tokens,
            max_tokens=chunk_config.chunk_max_tokens,
            overlap_tokens=chunk_config.chunk_overlap_tokens,
            hard_limit=hard_limit,
        )
        for idx, text in enumerate(prose_texts):
            tok_count = count_tokens(text, tokenizer)
            if tok_count > hard_limit:
                raise ValueError(
                    f"Prose chunk exceeds hard limit ({tok_count} > {hard_limit}) on PDF p.{clean_page.pdf_page}"
                )
            chunks.append(
                ChunkRecord(
                    chunk_id=make_chunk_id(doc_sha256, clean_page.pdf_page, "text", idx),
                    text=text,
                    token_count=tok_count,
                    source_file=source_file,
                    fiscal_year=clean_page.fiscal_year,
                    pdf_page=clean_page.pdf_page,
                    printed_page=clean_page.printed_page,
                    section=clean_page.section,
                    statement_scope=clean_page.statement_scope,
                    content_type="text",
                    units=clean_page.units,
                    extraction_method=clean_page.extraction_method,
                )
            )

        # 2. Structured Markdown table chunks
        table_idx = 0
        for table in raw_page.tables:
            table_texts = _split_table_into_chunks(
                table=table,
                header=header,
                tokenizer=tokenizer,
                hard_limit=hard_limit,
            )
            for t_text in table_texts:
                tok_count = count_tokens(t_text, tokenizer)
                if tok_count > hard_limit:
                    raise ValueError(
                        f"Table chunk exceeds hard limit ({tok_count} > {hard_limit}) on PDF p.{clean_page.pdf_page}"
                    )
                chunks.append(
                    ChunkRecord(
                        chunk_id=make_chunk_id(doc_sha256, clean_page.pdf_page, "table", table_idx),
                        text=t_text,
                        token_count=tok_count,
                        source_file=source_file,
                        fiscal_year=clean_page.fiscal_year,
                        pdf_page=clean_page.pdf_page,
                        printed_page=clean_page.printed_page,
                        section=clean_page.section,
                        statement_scope=clean_page.statement_scope,
                        content_type="table",
                        units=clean_page.units,
                        extraction_method=clean_page.extraction_method,
                    )
                )
                table_idx += 1

    # Link prev_chunk_id / next_chunk_id for neighbor expansion.
    for i, ch in enumerate(chunks):
        if i > 0:
            ch.prev_chunk_id = chunks[i - 1].chunk_id
        if i < len(chunks) - 1:
            ch.next_chunk_id = chunks[i + 1].chunk_id

    return chunks
