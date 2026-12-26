"""End-to-end ingestion CLI: extract -> clean -> chunk -> Chroma + BM25 index."""

from __future__ import annotations

import argparse
import logging
import statistics
from collections import Counter
from pathlib import Path

from src.chunk import ChunkRecord, build_chunks, load_bge_tokenizer
from src.clean import clean_pages
from src.config import AppConfig, load_config
from src.extract import compute_file_sha256, extract_pdf
from src.index import IngestionManifest, build_and_persist_indexes, manifest_matches

logger = logging.getLogger(__name__)


def _print_chunk_stats(chunks: list[ChunkRecord], fiscal_year: str) -> None:
    """Print summary statistics for generated chunks."""
    if not chunks:
        print("No chunks generated.")
        return

    tokens = [c.token_count for c in chunks]
    type_counts = Counter(c.content_type for c in chunks)
    scope_counts = Counter(c.statement_scope for c in chunks)

    print("\n=== CHUNK STATISTICS ===")
    print(f"fiscal_year:     {fiscal_year}")
    print(f"total_chunks:    {len(chunks)}")
    print(f"min_tokens:      {min(tokens)}")
    print(f"median_tokens:   {statistics.median(tokens):.1f}")
    print(f"max_tokens:      {max(tokens)}")
    print(f"by_content_type: {dict(type_counts)}")
    print(f"by_scope:        {dict(scope_counts)}")


def run_ingest(
    pdf_path: str | Path,
    config: AppConfig | None = None,
    rebuild: bool = False,
) -> tuple[IngestionManifest, list[ChunkRecord] | None]:
    """Run idempotent extraction, cleaning, chunking, and dual indexing."""
    cfg = config or load_config()
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    pdf_sha256 = compute_file_sha256(path)
    chunk_settings = {
        "chunk_target_tokens": cfg.chunking.chunk_target_tokens,
        "chunk_min_tokens": cfg.chunking.chunk_min_tokens,
        "chunk_max_tokens": cfg.chunking.chunk_max_tokens,
        "chunk_overlap_tokens": cfg.chunking.chunk_overlap_tokens,
        "embedding_max_tokens": cfg.chunking.embedding_max_tokens,
    }
    manifest_path = cfg.paths.index_dir / "manifest.json"
    if not rebuild:
        existing = manifest_matches(
            manifest_path=manifest_path,
            pdf_sha256=pdf_sha256,
            embedding_model=cfg.chunking.embedding_model,
            tokenizer_max_length=cfg.chunking.embedding_max_tokens,
            chunk_settings=chunk_settings,
        )
        if existing is not None:
            logger.info("Manifest matches (%s); skipping rebuild. Pass --rebuild to force.", existing.pdf_sha256[:12])
            return existing, None

    extraction = extract_pdf(path, config=cfg, force=False, use_cache=True)
    fiscal_year, cleaned = clean_pages(
        extraction.pages,
        repeated_header_footer_min_ratio=cfg.extraction.repeated_header_footer_min_ratio,
    )
    tokenizer = load_bge_tokenizer(cfg.chunking.embedding_model)
    chunks = build_chunks(
        extracted_pages=extraction.pages,
        cleaned_pages=cleaned,
        source_file=path.name,
        doc_sha256=extraction.source_sha256,
        chunk_config=cfg.chunking,
        tokenizer=tokenizer,
    )

    manifest = build_and_persist_indexes(
        chunks=chunks,
        config=cfg,
        pdf_sha256=extraction.source_sha256,
        source_file=path.name,
        fiscal_year=fiscal_year,
    )
    _print_chunk_stats(chunks, fiscal_year=fiscal_year)
    return manifest, chunks


def main() -> None:
    """CLI entrypoint: python -m src.ingest --pdf data/<file>.pdf [--rebuild]."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Ingest a Swiggy Annual Report PDF into Chroma + BM25.")
    parser.add_argument("--pdf", type=str, required=True, help="Path to the PDF file.")
    parser.add_argument("--rebuild", action="store_true", help="Force index rebuild even if manifest matches.")
    args = parser.parse_args()

    manifest, _chunks = run_ingest(pdf_path=args.pdf, rebuild=args.rebuild)
    print(f"\nManifest: {manifest.source_file} | {manifest.fiscal_year} | chunks={manifest.chunk_count}")


if __name__ == "__main__":
    main()
