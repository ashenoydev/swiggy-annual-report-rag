"""Hybrid retrieval: Dense (Chroma) + BM25 + RRF + CrossEncoder + scope routing + expansion."""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Literal

import chromadb
from pydantic import BaseModel, Field

from src.chunk import ChunkRecord
from src.config import AppConfig, load_config
from src.index import load_chunks_and_bm25, tokenize_for_bm25

logger = logging.getLogger(__name__)

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank", "full"]

_FINANCIAL_TERMS_RE = re.compile(
    r"\b(revenue|income|expense|profit|loss|ebitda|eps|earning|earnings|asset|assets|"
    r"liabilit(?:y|ies)|equity|cash\s*flow|balance\s*sheet|p&l|profit\s+and\s+loss|"
    r"debt|borrowing|lease|goodwill|depreciation|amortisation|amortization|"
    r"receivable|payable|inventory|inventories|tax|margin|dividend|capex|"
    r"net\s+worth|total\s+income|operating\s+cash|financial\s+results)\b",
    re.IGNORECASE,
)

_COMPARE_RE = re.compile(r"\b(compare|comparison|versus|vs\.?|difference\s+between|both)\b", re.IGNORECASE)
_QUESTION_WORD_RE = re.compile(r"\b(what|how|who|when|where|which|why|list|state|give|report|show)\b", re.IGNORECASE)


class RetrievedChunk(BaseModel):
    """Retrieved chunk enriched with ranking and provenance signals."""

    chunk: ChunkRecord
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    is_neighbor: bool = False


class RetrievalResult(BaseModel):
    """Output of a retrieval pass, ready for generation and verification."""

    query: str
    sub_queries: list[str] = Field(default_factory=list)
    scope_used: str = "all"
    mode: RetrievalMode = "full"
    results: list[RetrievedChunk] = Field(default_factory=list)
    max_rerank_score: float | None = None
    below_threshold: bool = False


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid mapping raw cross-encoder logits to (0, 1)."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def detect_scope_intent(query: str) -> tuple[str | None, str]:
    """Detect statement scope intent from query text.

    Returns (filter_scope, scope_used_label):
      - filter_scope in {"standalone", "consolidated", "both", None}
      - scope_used_label describes the basis for the generator prompt.
    """
    q = query.lower()
    has_std = "standalone" in q
    has_cons = "consolidated" in q

    if has_std and has_cons:
        return "both", "both (standalone & consolidated)"
    if has_std:
        return "standalone", "standalone"
    if has_cons:
        return "consolidated", "consolidated"
    if _FINANCIAL_TERMS_RE.search(q):
        return "consolidated", "consolidated (default)"
    return None, "all"


def decompose_query(query: str) -> list[str]:
    """Decompose multi-part or explicit comparison queries into focused sub-queries."""
    cleaned = query.strip()
    if not cleaned:
        return []

    # 1. Explicit multiple questions separated by '?'
    if cleaned.count("?") >= 2:
        parts = [p.strip() + "?" for p in cleaned.split("?") if len(p.strip()) >= 8]
        if len(parts) >= 2:
            return parts[:4]

    # 2. Semicolon-separated sub-queries
    if ";" in cleaned:
        parts = [p.strip() for p in cleaned.split(";") if len(p.strip()) >= 8]
        if len(parts) >= 2:
            return parts[:4]

    # 3. Standalone vs consolidated explicit comparison
    q_low = cleaned.lower()
    if "standalone" in q_low and "consolidated" in q_low and _COMPARE_RE.search(q_low):
        base = re.sub(r"\b(standalone|consolidated|compare|versus|vs\.?|both|and|the|between)\b", " ", q_low)
        base = re.sub(r"\s+", " ", base).strip(" ?.,")
        if base:
            return [f"consolidated {base}", f"standalone {base}"]

    # 4. Two distinct clauses joined by " and " when the second starts with a question/verb
    if " and " in q_low:
        parts = re.split(r"\s+and\s+(?=(?:what|how|who|when|where|which|why|compare|also\s+what)\b)", cleaned, flags=re.IGNORECASE)
        parts = [p.strip(" ?.,") for p in parts if len(p.strip()) >= 10]
        if len(parts) >= 2 and all(_QUESTION_WORD_RE.search(p) for p in parts):
            return parts[:4]

    return [cleaned]


def rrf_fuse(
    dense_ids: list[str],
    bm25_ids: list[str],
    rrf_k: int = 60,
) -> list[tuple[str, float, int | None, int | None]]:
    """Fuse ranked dense and BM25 ID lists using Reciprocal Rank Fusion."""
    dense_rank_map = {cid: rank for rank, cid in enumerate(dense_ids, start=1)}
    bm25_rank_map = {cid: rank for rank, cid in enumerate(bm25_ids, start=1)}
    all_ids = list(dict.fromkeys([*dense_ids, *bm25_ids]))

    fused: list[tuple[str, float, int | None, int | None]] = []
    for cid in all_ids:
        dr = dense_rank_map.get(cid)
        br = bm25_rank_map.get(cid)
        score = 0.0
        if dr is not None:
            score += 1.0 / (rrf_k + dr)
        if br is not None:
            score += 1.0 / (rrf_k + br)
        fused.append((cid, score, dr, br))

    fused.sort(key=lambda item: item[1], reverse=True)
    return fused


def expand_neighbors(
    selected: list[RetrievedChunk],
    chunk_map: dict[str, ChunkRecord],
    neighbor_top_n: int,
    max_context_chunks: int,
) -> list[RetrievedChunk]:
    """Fetch adjacent prev/next chunks within the same section to preserve context."""
    if neighbor_top_n <= 0 or len(selected) >= max_context_chunks:
        return selected

    seen = {item.chunk.chunk_id for item in selected}
    expanded: list[RetrievedChunk] = list(selected)

    for item in selected[:neighbor_top_n]:
        if len(expanded) >= max_context_chunks:
            break
        base = item.chunk
        for neighbor_id in (base.prev_chunk_id, base.next_chunk_id):
            if not neighbor_id or neighbor_id in seen:
                continue
            neighbor = chunk_map.get(neighbor_id)
            if neighbor is None:
                continue
            # Keep expansion within the same section and statement scope.
            if neighbor.section != base.section or neighbor.statement_scope != base.statement_scope:
                continue
            expanded.append(
                RetrievedChunk(
                    chunk=neighbor,
                    dense_rank=None,
                    bm25_rank=None,
                    rrf_score=0.0,
                    rerank_score=item.rerank_score,
                    is_neighbor=True,
                )
            )
            seen.add(neighbor_id)
            if len(expanded) >= max_context_chunks:
                break

    return expanded


def _matches_scope(chunk: ChunkRecord, scope_filter: str | None) -> bool:
    """Return True if a chunk is eligible under the requested scope filter."""
    if scope_filter is None or scope_filter == "both":
        return True
    return chunk.statement_scope == scope_filter


class HybridRetriever:
    """Persistent hybrid retriever backed by ChromaDB, BM25, and BGE CrossEncoder."""

    def __init__(
        self,
        config: AppConfig | None = None,
        load_reranker: bool = True,
    ) -> None:
        """Initialize Chroma client, BM25 index, embedding model, and optional reranker."""
        self.config = config or load_config()
        self.chunks, self.bm25 = load_chunks_and_bm25(self.config.paths.index_dir)
        self.chunk_map: dict[str, ChunkRecord] = {c.chunk_id: c for c in self.chunks}

        self._chroma_client = chromadb.PersistentClient(path=str(self.config.paths.chroma_dir))
        self._collection = self._chroma_client.get_collection(
            name=self.config.indexing.chroma_collection_name
        )

        self._embedder: Any | None = None
        self._reranker: Any | None = None
        self._load_reranker_enabled = load_reranker

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s", self.config.chunking.embedding_model)
            self._embedder = SentenceTransformer(self.config.chunking.embedding_model)
        return self._embedder

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading reranker model %s", self.config.retrieval.reranker_model)
            self._reranker = CrossEncoder(self.config.retrieval.reranker_model)
        return self._reranker

    def _dense_search(
        self,
        query: str,
        top_k: int,
        scope_filter: str | None,
    ) -> list[str]:
        """Run cosine similarity search in Chroma with official BGE query instruction."""
        prefixed_query = self.config.chunking.bge_query_instruction + query
        embedder = self._get_embedder()
        q_emb = embedder.encode(
            [prefixed_query],
            normalize_embeddings=self.config.indexing.normalize_embeddings,
            show_progress_bar=False,
        )[0].tolist()

        # Fetch a slightly wider pool when filtering by scope in Python.
        where = None
        if scope_filter in ("consolidated", "standalone"):
            where = {"statement_scope": scope_filter}

        res = self._collection.query(
            query_embeddings=[q_emb],
            n_results=min(top_k, self._collection.count()),
            where=where,
        )
        ids = res.get("ids", [[]])[0]
        return list(ids)

    def _bm25_search(
        self,
        query: str,
        top_k: int,
        scope_filter: str | None,
    ) -> list[str]:
        """Run lexical BM25 search with optional scope filtering."""
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )
        results: list[str] = []
        for idx in ranked_indices:
            if scores[idx] <= 0:
                break
            chunk = self.chunks[idx]
            if not _matches_scope(chunk, scope_filter):
                continue
            results.append(chunk.chunk_id)
            if len(results) >= top_k:
                break
        return results

    def _retrieve_single_pool(
        self,
        sub_query: str,
        scope_filter: str | None,
        mode: RetrievalMode,
    ) -> list[tuple[str, float, int | None, int | None]]:
        """Retrieve and fuse candidate IDs for a single query."""
        dense_k = self.config.retrieval.dense_top_k
        bm25_k = self.config.retrieval.bm25_top_k
        rrf_k = self.config.retrieval.rrf_k

        dense_ids: list[str] = []
        bm25_ids: list[str] = []

        if mode in ("dense", "hybrid", "hybrid_rerank", "full"):
            dense_ids = self._dense_search(sub_query, dense_k, scope_filter)
        if mode in ("bm25", "hybrid", "hybrid_rerank", "full"):
            bm25_ids = self._bm25_search(sub_query, bm25_k, scope_filter)

        if mode == "dense":
            return [(cid, 1.0 / (rrf_k + r), r, None) for r, cid in enumerate(dense_ids, start=1)]
        if mode == "bm25":
            return [(cid, 1.0 / (rrf_k + r), None, r) for r, cid in enumerate(bm25_ids, start=1)]

        fused = rrf_fuse(dense_ids, bm25_ids, rrf_k=rrf_k)
        # Fallback: if strict scope filter returned nothing, retry unfiltered.
        if not fused and scope_filter in ("consolidated", "standalone"):
            dense_ids = self._dense_search(sub_query, dense_k, None)
            bm25_ids = self._bm25_search(sub_query, bm25_k, None)
            fused = rrf_fuse(dense_ids, bm25_ids, rrf_k=rrf_k)
        return fused

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "full",
        scope_override: str | None = None,
        top_k_override: int | None = None,
    ) -> RetrievalResult:
        """Execute hybrid retrieval, reranking, scope routing, and neighbor expansion."""
        if scope_override in ("consolidated", "standalone"):
            scope_filter, scope_used = scope_override, scope_override
        else:
            scope_filter, scope_used = detect_scope_intent(query)
        sub_queries = decompose_query(query)

        # Aggregate candidates across sub-queries, deduplicating by chunk_id.
        merged: dict[str, RetrievedChunk] = {}
        for sq in sub_queries:
            if scope_override in ("consolidated", "standalone"):
                active_scope = scope_override
            else:
                sq_scope, _ = detect_scope_intent(sq)
                active_scope = sq_scope if sq_scope in ("standalone", "consolidated") else scope_filter
            pool = self._retrieve_single_pool(sq, active_scope, mode=mode)
            for cid, rrf_score, dr, br in pool:
                chunk = self.chunk_map.get(cid)
                if chunk is None:
                    continue
                if cid not in merged:
                    merged[cid] = RetrievedChunk(
                        chunk=chunk,
                        dense_rank=dr,
                        bm25_rank=br,
                        rrf_score=rrf_score,
                    )
                else:
                    existing = merged[cid]
                    existing.rrf_score = max(existing.rrf_score, rrf_score)
                    if dr is not None and (existing.dense_rank is None or dr < existing.dense_rank):
                        existing.dense_rank = dr
                    if br is not None and (existing.bm25_rank is None or br < existing.bm25_rank):
                        existing.bm25_rank = br

        candidates = sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)
        final_k = top_k_override if top_k_override is not None else self.config.retrieval.final_top_k

        if mode in ("hybrid_rerank", "full") and self._load_reranker_enabled and candidates:
            rerank_pool = candidates[: max(final_k * 4, 24)]
            reranker = self._get_reranker()
            pairs = [(query, item.chunk.text) for item in rerank_pool]
            raw_scores = reranker.predict(pairs)
            has_sigmoid = type(getattr(reranker, "activation_fn", None)).__name__.lower() == "sigmoid"
            for item, raw_score in zip(rerank_pool, raw_scores):
                val = float(raw_score)
                item.rerank_score = round(val if has_sigmoid else sigmoid(val), 4)
            rerank_pool.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            selected = rerank_pool[:final_k]
        else:
            selected = candidates[:final_k]

        if mode == "full" and self.config.retrieval.neighbor_expansion and selected:
            selected = expand_neighbors(
                selected=selected,
                chunk_map=self.chunk_map,
                neighbor_top_n=self.config.retrieval.neighbor_top_n,
                max_context_chunks=self.config.retrieval.max_context_chunks,
            )

        scores = [c.rerank_score for c in selected if c.rerank_score is not None]
        max_rerank = max(scores) if scores else None
        below_threshold = (
            max_rerank is not None and max_rerank < self.config.retrieval.rerank_threshold
        )

        return RetrievalResult(
            query=query,
            sub_queries=sub_queries,
            scope_used=scope_used,
            mode=mode,
            results=selected,
            max_rerank_score=max_rerank,
            below_threshold=below_threshold,
        )
