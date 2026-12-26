"""ChromaDB cosine vector store, rank_bm25 lexical index, and manifest persistence."""

from __future__ import annotations

import json
import logging
import pickle
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from src.chunk import ChunkRecord
from src.config import AppConfig

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,'/-][a-z0-9]+)*", re.IGNORECASE)


class IngestionManifest(BaseModel):
    """Idempotent build manifest tying persisted indexes to exact source + config."""

    pdf_sha256: str
    source_file: str
    fiscal_year: str
    embedding_model: str
    tokenizer_max_length: int
    chunk_settings: dict[str, Any]
    chunk_count: int
    timestamp: str


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 keeping financial numbers and hyphenated terms intact."""
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


def manifest_matches(
    manifest_path: Path,
    pdf_sha256: str,
    embedding_model: str,
    tokenizer_max_length: int,
    chunk_settings: dict[str, Any],
) -> IngestionManifest | None:
    """Return existing manifest if it matches current source and config, else None."""
    if not manifest_path.is_file():
        return None
    try:
        existing = IngestionManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except Exception:
        return None

    if (
        existing.pdf_sha256 == pdf_sha256
        and existing.embedding_model == embedding_model
        and existing.tokenizer_max_length == tokenizer_max_length
        and existing.chunk_settings == chunk_settings
    ):
        return existing
    return None


def build_and_persist_indexes(
    chunks: list[ChunkRecord],
    config: AppConfig,
    pdf_sha256: str,
    source_file: str,
    fiscal_year: str,
) -> IngestionManifest:
    """Embed chunks, persist Chroma cosine store + BM25 index, and write manifest."""
    from sentence_transformers import SentenceTransformer

    model_name = config.chunking.embedding_model
    logger.info("Loading embedding model %s", model_name)
    embedder = SentenceTransformer(model_name)

    texts = [c.text for c in chunks]
    ids = [c.chunk_id for c in chunks]
    metadatas = [c.to_chroma_metadata() for c in chunks]

    logger.info("Encoding %d chunks (batch_size=%d)", len(texts), config.indexing.embedding_batch_size)
    embeddings = embedder.encode(
        texts,
        batch_size=config.indexing.embedding_batch_size,
        normalize_embeddings=config.indexing.normalize_embeddings,
        show_progress_bar=False,
    )

    # 1. Persistent ChromaDB cosine collection (clean rebuild to prevent stale IDs).
    chroma_dir = config.paths.chroma_dir
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    col_name = config.indexing.chroma_collection_name
    try:
        client.delete_collection(name=col_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=col_name,
        metadata={"hnsw:space": config.indexing.chroma_space},
    )

    batch_size = 500
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=texts[start:end],
            metadatas=metadatas[start:end],
        )
    logger.info("Persisted %d vectors to Chroma collection '%s' at %s", len(chunks), col_name, chroma_dir)

    # 2. Persistent rank_bm25 lexical index + chunks lookup table.
    index_dir = config.paths.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    tokenized_corpus = [tokenize_for_bm25(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    with (index_dir / "bm25.pkl").open("wb") as fh:
        pickle.dump(bm25, fh)

    chunks_payload = [c.model_dump() for c in chunks]
    (index_dir / "chunks.json").write_text(
        json.dumps(chunks_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Persisted BM25 index and chunks.json to %s", index_dir)

    # 3. Ingestion manifest.
    manifest = IngestionManifest(
        pdf_sha256=pdf_sha256,
        source_file=source_file,
        fiscal_year=fiscal_year,
        embedding_model=model_name,
        tokenizer_max_length=config.chunking.embedding_max_tokens,
        chunk_settings={
            "chunk_target_tokens": config.chunking.chunk_target_tokens,
            "chunk_min_tokens": config.chunking.chunk_min_tokens,
            "chunk_max_tokens": config.chunking.chunk_max_tokens,
            "chunk_overlap_tokens": config.chunking.chunk_overlap_tokens,
            "embedding_max_tokens": config.chunking.embedding_max_tokens,
        },
        chunk_count=len(chunks),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    manifest_path = index_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Wrote ingestion manifest to %s", manifest_path)
    return manifest


def load_chunks_and_bm25(index_dir: Path) -> tuple[list[ChunkRecord], BM25Okapi]:
    """Load persisted ChunkRecords and BM25Okapi index from disk."""
    chunks_raw = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    chunks = [ChunkRecord.model_validate(item) for item in chunks_raw]
    with (index_dir / "bm25.pkl").open("rb") as fh:
        bm25 = pickle.load(fh)
    return chunks, bm25
