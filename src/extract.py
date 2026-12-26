"""PDF page audit, rotation correction, 300-DPI OCR, and Markdown table extraction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber
import pymupdf
from pydantic import BaseModel, Field

from src.config import AppConfig, load_config

logger = logging.getLogger(__name__)

AUDIT_CSV_COLUMNS = [
    "pdf_page",
    "printed_page",
    "text_length",
    "image_coverage_pct",
    "rotation_degrees",
    "is_scanned_or_low_text",
    "extraction_method",
    "table_count",
    "quality_flag",
]

_UNIT_PATTERN = re.compile(
    r"(\(\s*(?:₹|INR|Rs\.?|`)\s*(?:in\s+)?(?:crores?|millions?|lakhs?|billions?)\s*(?:,\s*(?:except|unless)[^)]*)?\)"
    r"|(?:all\s+amounts?\s+(?:are\s+)?in|amounts?\s+in|currency\s*:)\s*(?:₹|INR|Rs\.?|`)\s*(?:in\s+)?(?:crores?|millions?|lakhs?|billions?)[^\n]{0,40})",
    re.IGNORECASE,
)

_RUPEE_BACKTICK_PATTERN = re.compile(
    r"(?<=\bin\s)`(?=\s*(?:crores?|millions?|lakhs?|billions?)\b)"
    r"|(?<=\bof\s)`(?=\s*\d)"
    r"|(?<=\()`(?=\s*\d)"
    r"|(?<=value of\s)`(?=\s*\d)",
    re.IGNORECASE,
)


def normalize_rupee_glyph(text: str) -> str:
    """Replace backtick glyph artifact with ₹ strictly in currency contexts."""
    return _RUPEE_BACKTICK_PATTERN.sub("₹", text)


class ExtractedTable(BaseModel):
    """Structured representation of a table extracted from a single PDF page."""

    table_index: int
    title: str = ""
    unit_hint: str = ""
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    markdown: str = ""


class ExtractedPage(BaseModel):
    """Raw text, OCR text, tables, and audit metadata for a single PDF page."""

    pdf_page: int
    printed_page: str = ""
    raw_text: str = ""
    ocr_text: str = ""
    combined_text: str = ""
    tables: list[ExtractedTable] = Field(default_factory=list)
    text_length: int = 0
    image_coverage_pct: float = 0.0
    rotation_degrees: int = 0
    is_scanned_or_low_text: bool = False
    extraction_method: str = "native"
    table_count: int = 0
    quality_flag: str = "ok"
    is_blank: bool = False


class ExtractionResult(BaseModel):
    """Complete extraction output for a PDF document."""

    pdf_path: str
    source_sha256: str
    page_count: int
    pages: list[ExtractedPage] = Field(default_factory=list)


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_cell(value: Any) -> str:
    """Normalize cell whitespace while preserving digits, signs, and parentheses."""
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ")
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    text = normalize_rupee_glyph(text)
    return text.replace("|", "\\|")


def table_to_markdown(
    raw_rows: list[list[Any]],
    title: str = "",
    unit_hint: str = "",
) -> tuple[list[str], list[list[str]], str]:
    """Convert raw table rows into normalized headers, rows, and Markdown."""
    cleaned_rows: list[list[str]] = []
    for row in raw_rows:
        if not row:
            continue
        cells = [_clean_cell(c) for c in row]
        if any(cells):
            cleaned_rows.append(cells)

    if not cleaned_rows:
        return [], [], ""

    max_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]

    # Drop columns that are completely empty across all rows.
    keep_cols = [
        idx for idx in range(max_cols) if any(row[idx] != "" for row in padded)
    ]
    if not keep_cols:
        return [], [], ""

    pruned = [[row[idx] for idx in keep_cols] for row in padded]
    headers = pruned[0]
    body = pruned[1:]

    md_lines: list[str] = []
    if title.strip():
        md_lines.append(f"**Table: {title.strip()}**")
    if unit_hint.strip():
        md_lines.append(f"*Unit: {unit_hint.strip()}*")

    header_line = "| " + " | ".join(h if h else f"Col {i+1}" for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    md_lines.append(header_line)
    md_lines.append(sep_line)
    for row in body:
        md_lines.append("| " + " | ".join(row) + " |")

    return headers, body, "\n".join(md_lines)


def detect_printed_page(text: str, pdf_page: int) -> str:
    """Detect printed page label from top/bottom lines without hard-coded offsets."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    candidates = lines[:2] + lines[-2:]
    for line in reversed(candidates):
        if re.fullmatch(r"\d{1,4}", line):
            return line
        match = re.fullmatch(r"(?:page|p\.?)\s*(\d{1,4})", line, re.IGNORECASE)
        if match:
            return match.group(1)
    return str(pdf_page) if len(text.strip()) > 0 else ""


def compute_image_coverage_pct(page: pymupdf.Page) -> float:
    """Estimate percentage of page area covered by embedded raster images."""
    page_rect = page.rect
    page_area = float(page_rect.width * page_rect.height)
    if page_area <= 0:
        return 0.0

    total_area = 0.0
    for img in page.get_images(full=True):
        xref = img[0]
        for rect in page.get_image_rects(xref):
            clipped = rect & page_rect
            if not clipped.is_empty:
                total_area += float(clipped.width * clipped.height)

    pct = (total_area / page_area) * 100.0
    return round(min(100.0, max(0.0, pct)), 2)


def _find_unit_hint(text: str) -> str:
    """Extract currency/unit annotation from page or table-adjacent text."""
    match = _UNIT_PATTERN.search(text)
    if match:
        cleaned = re.sub(r"\s+", " ", match.group(1)).strip()
        cleaned = normalize_rupee_glyph(cleaned)
        if cleaned.endswith(")") and "(" not in cleaned:
            cleaned = cleaned[:-1].strip()
        return cleaned
    return ""


def _enclosing_x_bounds(
    plumber_page: Any,
    table_bbox: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Return horizontal bounds of the half-page for 2-page spreads, else full page."""
    x0, _top, x1, _bottom = table_bbox
    page_w = float(plumber_page.width)
    page_h = float(plumber_page.height)
    is_spread = page_w > page_h * 1.2
    if not is_spread:
        return 0.0, page_w
    mid = page_w / 2.0
    center_x = (x0 + x1) / 2.0
    if center_x < mid:
        return 0.0, mid
    return mid, page_w


def _find_table_title(
    plumber_page: Any,
    table_bbox: tuple[float, float, float, float],
) -> str:
    """Extract probable title text immediately above a table within its page half."""
    _x0, top, _x1, _bottom = table_bbox
    bound_left, bound_right = _enclosing_x_bounds(plumber_page, table_bbox)
    search_top = max(0.0, top - 110.0)
    if top <= search_top:
        return ""
    try:
        crop = plumber_page.crop((bound_left, search_top, bound_right, top))
        above_text = (crop.extract_text() or "").strip()
    except Exception:
        return ""

    lines = [normalize_rupee_glyph(ln.strip()) for ln in above_text.splitlines() if ln.strip()]
    if not lines:
        return ""
    title_lines: list[str] = []
    for ln in reversed(lines):
        low = ln.lower()
        if (
            _UNIT_PATTERN.fullmatch(ln)
            or low.startswith("cin:")
            or low.startswith("(all amount")
            or len(ln) <= 3
        ):
            continue
        title_lines.append(ln)
        if len(title_lines) >= 2:
            break
    return " ".join(reversed(title_lines))[:180]


def _extract_table_rows_with_outer_cols(
    plumber_page: Any,
    tbl: Any,
    bound_left: float,
    bound_right: float,
) -> list[list[Any]]:
    """Re-extract a table expanding horizontally to capture borderless outer columns."""
    x0, top, x1, bottom = tbl.bbox
    # Only expand when there is meaningful margin inside the enclosing page half.
    needs_expand = (x0 - bound_left) > 35.0 or (bound_right - x1) > 35.0
    if not needs_expand:
        return tbl.extract() or []

    # Collect interior vertical line x-positions from the detected table cells.
    v_positions: set[float] = set()
    for cell in tbl.cells or []:
        if cell is None:
            continue
        cx0, _ctop, cx1, _cbot = cell
        v_positions.add(round(cx0, 1))
        v_positions.add(round(cx1, 1))

    # Avoid duplicating lines that sit almost on the outer margin.
    sorted_vs = sorted(
        x for x in v_positions if (bound_left + 8.0) < x < (bound_right - 8.0)
    )
    if not sorted_vs:
        return tbl.extract() or []

    explicit_vs = [bound_left + 1.0, *sorted_vs, bound_right - 1.0]
    try:
        expanded_crop = plumber_page.crop(
            (bound_left, max(0.0, top - 2.0), bound_right, min(plumber_page.height, bottom + 2.0))
        )
        rows = expanded_crop.extract_table(
            table_settings={
                "vertical_strategy": "explicit",
                "explicit_vertical_lines": explicit_vs,
                "horizontal_strategy": "lines",
                "snap_tolerance": 3,
                "join_tolerance": 3,
            }
        )
        if rows:
            return rows
    except Exception as exc:
        logger.debug("Expanded table extraction failed, falling back: %s", exc)
    return tbl.extract() or []


def extract_tables_from_page(
    plumber_page: Any,
    raw_text: str,
) -> list[ExtractedTable]:
    """Extract structured Markdown tables from a pdfplumber page."""
    found_tables: list[Any] = []
    try:
        found_tables = plumber_page.find_tables(
            table_settings={
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines",
                "snap_tolerance": 3,
                "join_tolerance": 3,
            }
        )
    except Exception as exc:
        logger.debug("Line-based table detection failed: %s", exc)

    if not found_tables:
        try:
            found_tables = plumber_page.find_tables(
                table_settings={
                    "vertical_strategy": "text",
                    "horizontal_strategy": "lines",
                    "snap_tolerance": 3,
                    "min_words_horizontal": 1,
                }
            )
        except Exception as exc:
            logger.debug("Hybrid table detection failed: %s", exc)

    page_unit_hint = _find_unit_hint(raw_text)
    extracted: list[ExtractedTable] = []
    for idx, tbl in enumerate(found_tables, start=1):
        bound_left, bound_right = _enclosing_x_bounds(plumber_page, tbl.bbox)
        try:
            raw_rows = _extract_table_rows_with_outer_cols(
                plumber_page, tbl, bound_left, bound_right
            )
        except Exception as exc:
            logger.debug("Table %d extraction failed: %s", idx, exc)
            continue

        # Filter out trivial 1-row / 1-column layout boxes.
        non_empty_rows = [r for r in (raw_rows or []) if r and any(_clean_cell(c) for c in r)]
        if len(non_empty_rows) < 2:
            continue

        title = _find_table_title(plumber_page, tbl.bbox)
        headers, body, markdown = table_to_markdown(
            non_empty_rows,
            title=title,
            unit_hint=page_unit_hint,
        )
        if len(headers) < 2 or not body:
            continue

        extracted.append(
            ExtractedTable(
                table_index=idx,
                title=title,
                unit_hint=page_unit_hint,
                headers=headers,
                rows=body,
                markdown=markdown,
            )
        )
    return extracted


def _create_ocr_engine() -> Any:
    """Lazily initialize RapidOCR engine."""
    from rapidocr import RapidOCR

    return RapidOCR()


def ocr_page_image(
    page: pymupdf.Page,
    dpi: int,
    ocr_engine: Any,
) -> tuple[str, int]:
    """Render page upright at given DPI and run RapidOCR returning sorted text."""
    rotation = int(page.rotation or 0)
    # PyMuPDF get_pixmap() automatically applies page.rotation so image is upright.
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)

    result = ocr_engine(arr)
    txts = getattr(result, "txts", None)
    boxes = getattr(result, "boxes", None)
    if not txts:
        return "", rotation

    items: list[tuple[float, float, str]] = []
    if boxes is not None and len(boxes) == len(txts):
        for box, txt in zip(boxes, txts):
            pts = np.asarray(box, dtype=float)
            y_center = float(pts[:, 1].mean())
            x_min = float(pts[:, 0].min())
            items.append((y_center, x_min, str(txt).strip()))
        # Group lines roughly by vertical band before sorting left-to-right.
        items.sort(key=lambda t: (round(t[0] / 12.0), t[1]))
        lines = [t[2] for t in items if t[2]]
    else:
        lines = [str(t).strip() for t in txts if str(t).strip()]

    return "\n".join(lines), rotation


def _combine_page_text(
    raw_text: str,
    ocr_text: str,
    tables: list[ExtractedTable],
    method: str,
) -> str:
    """Build combined searchable text preserving raw text, OCR text, and tables."""
    parts: list[str] = []
    if method == "ocr":
        if ocr_text.strip():
            parts.append(ocr_text.strip())
    elif method == "native+ocr":
        if raw_text.strip():
            parts.append(raw_text.strip())
        if ocr_text.strip():
            parts.append("[OCR]\n" + ocr_text.strip())
    else:
        if raw_text.strip():
            parts.append(raw_text.strip())

    if tables:
        table_block = "\n\n".join(t.markdown for t in tables if t.markdown.strip())
        if table_block:
            parts.append(table_block)

    return "\n\n".join(parts).strip()


def write_page_audit_csv(pages: list[ExtractedPage], output_path: Path) -> None:
    """Write per-page audit CSV with the required schema."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=AUDIT_CSV_COLUMNS)
        writer.writeheader()
        for page in pages:
            writer.writerow(
                {
                    "pdf_page": page.pdf_page,
                    "printed_page": page.printed_page,
                    "text_length": page.text_length,
                    "image_coverage_pct": page.image_coverage_pct,
                    "rotation_degrees": page.rotation_degrees,
                    "is_scanned_or_low_text": page.is_scanned_or_low_text,
                    "extraction_method": page.extraction_method,
                    "table_count": page.table_count,
                    "quality_flag": page.quality_flag,
                }
            )


def _summarize_audit(pages: list[ExtractedPage]) -> dict[str, int]:
    """Count extraction method and quality flag totals for logging."""
    summary: dict[str, int] = {
        "total_pages": len(pages),
        "native": 0,
        "native+ocr": 0,
        "ocr": 0,
        "blank": 0,
        "rotated": 0,
        "pages_with_tables": 0,
        "total_tables": 0,
        "low_quality": 0,
    }
    for p in pages:
        if p.extraction_method in summary:
            summary[p.extraction_method] += 1
        if p.rotation_degrees % 360 != 0:
            summary["rotated"] += 1
        if p.table_count > 0:
            summary["pages_with_tables"] += 1
            summary["total_tables"] += p.table_count
        if p.quality_flag in {"low_text", "empty_error"}:
            summary["low_quality"] += 1
    return summary


def validate_no_silent_empty_pages(pages: list[ExtractedPage]) -> None:
    """Fail loudly if any non-blank page ended up with empty extracted text."""
    empty_pages = [
        p.pdf_page
        for p in pages
        if not p.is_blank and not p.combined_text.strip()
    ]
    if empty_pages:
        raise RuntimeError(
            f"Silent page loss prevented: empty extracted text on non-blank PDF pages: {empty_pages}"
        )


def extract_pdf(
    pdf_path: str | Path,
    config: AppConfig | None = None,
    force: bool = False,
    use_cache: bool = True,
) -> ExtractionResult:
    """Audit, extract text/OCR/tables for every page of a PDF with SHA-256 caching."""
    cfg = config or load_config()
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    source_sha256 = compute_file_sha256(path)
    cache_dir = cfg.paths.artifacts_dir / "extract_cache"
    cache_path = cache_dir / f"{source_sha256}.json"

    if use_cache and not force and cache_path.is_file():
        logger.info("Loading cached extraction from %s", cache_path)
        cached = ExtractionResult.model_validate_json(
            cache_path.read_text(encoding="utf-8")
        )
        validate_no_silent_empty_pages(cached.pages)
        write_page_audit_csv(cached.pages, cfg.paths.page_audit_csv)
        return cached

    low_text_threshold = cfg.extraction.low_text_char_threshold
    blank_cov_threshold_pct = cfg.extraction.blank_image_coverage_threshold * 100.0
    ocr_dpi = cfg.extraction.ocr_dpi

    ocr_engine: Any | None = None
    pages: list[ExtractedPage] = []

    with pymupdf.open(str(path)) as doc, pdfplumber.open(str(path)) as plumber_doc:
        total_pages = len(doc)
        logger.info("Auditing and extracting %d pages from %s", total_pages, path)

        for idx in range(total_pages):
            pdf_page_num = idx + 1
            mu_page = doc[idx]
            pl_page = plumber_doc.pages[idx]

            rotation = int(mu_page.rotation or 0)
            raw_text = normalize_rupee_glyph((mu_page.get_text("text", sort=True) or "").strip())
            image_cov = compute_image_coverage_pct(mu_page)
            has_drawings = len(mu_page.get_drawings()) > 0
            raw_len = len(raw_text)

            is_blank = (
                raw_len == 0
                and image_cov < blank_cov_threshold_pct
                and not has_drawings
            )
            needs_ocr = (not is_blank) and (
                raw_len < low_text_threshold
                or (image_cov >= 65.0 and raw_len < 250)
            )

            ocr_text = ""
            method = "blank" if is_blank else "native"
            quality_flag = "blank" if is_blank else "ok"

            if needs_ocr:
                if ocr_engine is None:
                    ocr_engine = _create_ocr_engine()
                ocr_text, rotation = ocr_page_image(mu_page, dpi=ocr_dpi, ocr_engine=ocr_engine)
                if raw_len < low_text_threshold:
                    method = "ocr" if raw_len == 0 else "native+ocr"
                else:
                    method = "native+ocr"
                quality_flag = "ocr_applied"

            tables: list[ExtractedTable] = []
            if not is_blank:
                tables = extract_tables_from_page(pl_page, raw_text)

            combined_text = _combine_page_text(raw_text, ocr_text, tables, method)
            combined_len = len(combined_text)

            if not is_blank and combined_len == 0:
                quality_flag = "empty_error"
            elif not is_blank and combined_len < low_text_threshold and quality_flag == "ok":
                quality_flag = "low_text"

            printed_page = detect_printed_page(raw_text or ocr_text, pdf_page_num)

            pages.append(
                ExtractedPage(
                    pdf_page=pdf_page_num,
                    printed_page=printed_page,
                    raw_text=raw_text,
                    ocr_text=ocr_text,
                    combined_text=combined_text,
                    tables=tables,
                    text_length=combined_len,
                    image_coverage_pct=image_cov,
                    rotation_degrees=rotation,
                    is_scanned_or_low_text=needs_ocr,
                    extraction_method=method,
                    table_count=len(tables),
                    quality_flag=quality_flag,
                    is_blank=is_blank,
                )
            )

            if pdf_page_num % 25 == 0 or pdf_page_num == total_pages:
                logger.info("Processed %d / %d pages", pdf_page_num, total_pages)

    validate_no_silent_empty_pages(pages)
    write_page_audit_csv(pages, cfg.paths.page_audit_csv)

    result = ExtractionResult(
        pdf_path=str(path),
        source_sha256=source_sha256,
        page_count=len(pages),
        pages=pages,
    )

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved extraction cache to %s", cache_path)

    return result


def render_page_png(pdf_path: str | Path, pdf_page: int, out_path: Path, dpi: int = 180) -> Path:
    """Render a 1-indexed PDF page to PNG for manual spot-checking."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(str(pdf_path)) as doc:
        page = doc[pdf_page - 1]
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        pix.save(str(out_path))
    return out_path


def main() -> None:
    """CLI entrypoint for PDF page audit and extraction."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Audit and extract text/tables from a PDF.")
    parser.add_argument("--pdf", type=str, default=None, help="Path to target PDF file.")
    parser.add_argument("--force", action="store_true", help="Ignore SHA-256 extraction cache.")
    parser.add_argument("--no-cache", action="store_true", help="Do not read or write cache.")
    args = parser.parse_args()

    cfg = load_config()
    pdf_path = Path(args.pdf) if args.pdf else cfg.paths.default_pdf
    result = extract_pdf(pdf_path, config=cfg, force=args.force, use_cache=not args.no_cache)
    summary = _summarize_audit(result.pages)

    print("\n=== PAGE AUDIT SUMMARY ===")
    print(f"PDF:               {result.pdf_path}")
    print(f"SHA-256:           {result.source_sha256[:16]}...")
    print(f"Audit CSV:         {cfg.paths.page_audit_csv}")
    for key, val in summary.items():
        print(f"{key:<20} {val}")


if __name__ == "__main__":
    main()
