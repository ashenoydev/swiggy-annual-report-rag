"""Offline unit tests for src/cli.py input and index checks."""

from __future__ import annotations

from pathlib import Path

from src.cli import MAX_QUESTION_CHARS, check_index_ready, validate_question
from src.config import AppConfig, PathsConfig


def test_validate_question_rejects_empty_and_too_long() -> None:
    assert validate_question("") is not None
    assert validate_question("   ") is not None
    assert validate_question("x" * (MAX_QUESTION_CHARS + 1)) is not None
    assert validate_question("What was consolidated revenue in FY 2025-26?") is None


def test_check_index_ready_missing_index(tmp_path: Path) -> None:
    cfg = AppConfig(
        paths=PathsConfig(
            chroma_dir=tmp_path / "chroma",
            index_dir=tmp_path / "index",
        )
    )
    ready, manifest, msg = check_index_ready(cfg)
    assert ready is False
    assert manifest is None
    assert "python3 -m src.ingest --pdf" in msg
