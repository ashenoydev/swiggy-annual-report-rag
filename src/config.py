"""Typed configuration loader merging config.yaml with .env overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PathsConfig(BaseModel):
    """Filesystem paths for inputs, indexes, and reports."""

    default_pdf: Path = Path("data/annual-report-2025-26.pdf")
    artifacts_dir: Path = Path("artifacts")
    chroma_dir: Path = Path("chroma_db")
    index_dir: Path = Path("index")
    reports_dir: Path = Path("reports")
    page_audit_csv: Path = Path("reports/page_audit.csv")
    eval_results_md: Path = Path("reports/eval_results.md")


class ExtractionConfig(BaseModel):
    """PDF parsing, rotation, and OCR parameters."""

    ocr_dpi: int = Field(default=300, ge=72, le=600)
    low_text_char_threshold: int = Field(default=80, ge=0)
    blank_image_coverage_threshold: float = Field(default=0.02, ge=0.0, le=1.0)
    repeated_header_footer_min_ratio: float = Field(default=0.35, ge=0.0, le=1.0)


class ChunkingConfig(BaseModel):
    """Tokenizer-aware chunking parameters."""

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    bge_query_instruction: str = (
        "Represent this sentence for searching relevant passages: "
    )
    chunk_target_tokens: int = Field(default=400, ge=64)
    chunk_min_tokens: int = Field(default=350, ge=32)
    chunk_max_tokens: int = Field(default=450, ge=64)
    chunk_overlap_tokens: int = Field(default=60, ge=0)
    embedding_max_tokens: int = Field(default=512, ge=64, le=8192)


class IndexingConfig(BaseModel):
    """Dense (Chroma) and lexical (BM25) indexing parameters."""

    chroma_collection_name: str = "swiggy_annual_report"
    chroma_space: Literal["cosine", "l2", "ip"] = "cosine"
    embedding_batch_size: int = Field(default=32, ge=1)
    normalize_embeddings: bool = True


class RetrievalConfig(BaseModel):
    """Hybrid retrieval, RRF, reranking, and expansion parameters."""

    reranker_model: str = "BAAI/bge-reranker-base"
    dense_top_k: int = Field(default=20, ge=1)
    bm25_top_k: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    final_top_k: int = Field(default=6, ge=1)
    rerank_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    neighbor_expansion: bool = True
    neighbor_top_n: int = Field(default=2, ge=0)
    max_context_chunks: int = Field(default=10, ge=1)


class GenerationConfig(BaseModel):
    """LLM generation parameters."""

    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64)
    ollama_timeout_seconds: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0)


class EnvSettings(BaseSettings):
    """Environment variables loaded from .env and process environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "ollama"] = "gemini"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-4-helium"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"


class AppConfig(BaseModel):
    """Merged application configuration from config.yaml and .env."""

    paths: PathsConfig = Field(default_factory=PathsConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    env: EnvSettings = Field(default_factory=EnvSettings)


def load_config(
    config_path: str | Path = "config.yaml",
    env_file: str | Path | None = ".env",
) -> AppConfig:
    """Load YAML pipeline configuration and merge .env settings."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    raw_data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected mapping at root of {path}")

    env_settings = (
        EnvSettings(_env_file=env_file) if env_file is not None else EnvSettings()
    )
    return AppConfig(**raw_data, env=env_settings)
