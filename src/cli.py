"""Stateless Rich CLI for querying the indexed Swiggy Annual Report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import AppConfig, load_config
from src.generate import generate_grounded_answer
from src.index import IngestionManifest
from src.retrieve import HybridRetriever, RetrievalResult
from src.verify import GroundedResponse

MAX_QUESTION_CHARS = 1000
console = Console()


def validate_question(question: str) -> str | None:
    """Return an error message if question is empty or exceeds max length."""
    cleaned = question.strip()
    if not cleaned:
        return "Please enter a non-empty question."
    if len(cleaned) > MAX_QUESTION_CHARS:
        return (
            f"Question is too long ({len(cleaned)} chars). "
            f"Maximum allowed is {MAX_QUESTION_CHARS} characters."
        )
    return None


def check_index_ready(config: AppConfig) -> tuple[bool, IngestionManifest | None, str]:
    """Check whether ChromaDB, BM25, and manifest exist on disk."""
    manifest_path = config.paths.index_dir / "manifest.json"
    bm25_path = config.paths.index_dir / "bm25.pkl"
    chunks_path = config.paths.index_dir / "chunks.json"

    if not (manifest_path.is_file() and bm25_path.is_file() and chunks_path.is_file() and config.paths.chroma_dir.is_dir()):
        cmd = f"python3 -m src.ingest --pdf {config.paths.default_pdf}"
        return False, None, f"Index not found. Build it first with:\n  {cmd}"

    try:
        manifest = IngestionManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        return True, manifest, ""
    except Exception as exc:
        cmd = f"python3 -m src.ingest --pdf {config.paths.default_pdf} --rebuild"
        return False, None, f"Index manifest is unreadable ({exc}). Rebuild with:\n  {cmd}"


def _render_context_table(retrieval: RetrievalResult) -> None:
    """Render retrieved chunks in a clean Rich table."""
    table = Table(title="Supporting Context", show_lines=True)
    table.add_column("Chunk ID", style="cyan", no_wrap=True)
    table.add_column("Scope", style="magenta", no_wrap=True)
    table.add_column("Type", no_wrap=True)
    table.add_column("Pages (PDF/Pr)", no_wrap=True)
    table.add_column("Rerank", justify="right", no_wrap=True)
    table.add_column("Section & Snippet")

    for r in retrieval.results:
        c = r.chunk
        score = f"{r.rerank_score:.4f}" if r.rerank_score is not None else "n/a"
        tag = " [NEIGHBOR]" if r.is_neighbor else ""
        snippet = c.text.replace("\n", " ")[:220]
        table.add_row(
            c.chunk_id,
            c.statement_scope,
            c.content_type,
            f"{c.pdf_page} / {c.printed_page}",
            score,
            f"[bold]{c.section}{tag}[/bold]\n{snippet}...",
        )
    console.print(table)


def _render_response(response: GroundedResponse, retrieval: RetrievalResult, show_context: bool) -> None:
    """Print final grounded answer, verification status, and optional context."""
    status = "[green]VERIFIED[/green]" if response.verification_passed else "[yellow]UNVERIFIED / FALLBACK[/yellow]"
    if not response.found and response.verification_passed:
        title = f"Not Found in Report | Basis: {response.basis_used}"
        border = "yellow"
    elif response.verification_passed and response.found:
        title = f"Grounded Answer ({status}) | Basis: {response.basis_used}"
        border = "green"
    else:
        title = f"Generation Status ({status}) | Basis: {response.basis_used}"
        border = "red"

    body = response.answer
    if response.citations:
        body += f"\n\n[dim]Citations: {', '.join(response.citations)}[/dim]"
    if response.calculations:
        calc_lines = [f"  - {c.get('formula', '')}" for c in response.calculations if c.get("formula")]
        if calc_lines:
            body += "\n\n[bold]Verified Python Calculations:[/bold]\n" + "\n".join(calc_lines)

    console.print(Panel(body, title=title, border_style=border))

    if response.verification_notes:
        for note in response.verification_notes:
            console.print(f"[dim]• {note}[/dim]")

    # Always display context on --show-context or when LLM generation is unavailable.
    llm_unavailable = any(
        k in note.lower() for note in response.verification_notes for k in ("not configured", "request failed")
    )
    if show_context or llm_unavailable:
        _render_context_table(retrieval)


def _run_single_question(
    retriever: HybridRetriever,
    config: AppConfig,
    question: str,
    scope: str,
    show_context: bool,
) -> int:
    err = validate_question(question)
    if err:
        console.print(f"[red]Error:[/red] {err}")
        return 2

    scope_override = None if scope == "auto" else scope
    retrieval = retriever.retrieve(question, mode="full", scope_override=scope_override)
    response = generate_grounded_answer(question, retrieval, config=config)
    _render_response(response, retrieval, show_context=show_context)
    return 0


def main() -> None:
    """CLI entrypoint supporting single-query and stateless interactive REPL modes."""
    parser = argparse.ArgumentParser(description="Ask grounded questions on the Swiggy Annual Report.")
    parser.add_argument("--question", type=str, default=None, help="Single question to ask.")
    parser.add_argument("--show-context", action="store_true", help="Print supporting retrieved chunks.")
    parser.add_argument(
        "--scope",
        choices=["auto", "consolidated", "standalone"],
        default="auto",
        help="Statement scope routing mode.",
    )
    args = parser.parse_args()

    cfg = load_config()
    ready, manifest, err_msg = check_index_ready(cfg)
    if not ready:
        console.print(Panel(err_msg, title="Missing Index", border_style="red"))
        sys.exit(1)

    retriever = HybridRetriever(config=cfg)
    if args.question is not None:
        code = _run_single_question(retriever, cfg, args.question, args.scope, args.show_context)
        sys.exit(code)

    assert manifest is not None
    console.print(
        Panel(
            f"[bold]{manifest.source_file}[/bold] | {manifest.fiscal_year} | "
            f"{manifest.chunk_count} chunks | Model: {manifest.embedding_model}\n"
            "Each question is independent (stateless). Type [bold]exit[/bold] or Ctrl+D to quit.",
            title="Swiggy Annual Report RAG — Interactive CLI",
            border_style="cyan",
        )
    )
    while True:
        try:
            q = console.input("\n[bold cyan]Question>[/bold cyan] ")
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye.")
            break
        if q.strip().lower() in ("exit", "quit"):
            break
        _run_single_question(retriever, cfg, q, args.scope, args.show_context)


if __name__ == "__main__":
    main()
