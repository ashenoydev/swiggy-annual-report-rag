"""Text cleaning, header/footer removal, fiscal year detection, and scope classification."""

from __future__ import annotations

import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel

from src.extract import ExtractedPage, normalize_rupee_glyph

StatementScope = Literal["standalone", "consolidated", "not_applicable"]

_FILLER_LINE_PATTERNS = [
    re.compile(r"^\s*<\s*this\s+space\s+(?:has\s+been\s+)?intentionally\s+left\s+blank\s*>\s*$", re.IGNORECASE),
    re.compile(r"^\s*\(\s*this\s+space\s+(?:has\s+been\s+)?intentionally\s+left\s+blank\s*\)\s*$", re.IGNORECASE),
    re.compile(r"^\s*this\s+page\s+(?:has\s+been\s+)?intentionally\s+left\s+blank\s*$", re.IGNORECASE),
    re.compile(r"^\s*page\s+\d+\s+of\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*confidential\s*$", re.IGNORECASE),
]

_FISCAL_YEAR_PATTERNS = [
    re.compile(r"\bFY\s*['’]?\s*(20\d{2})\s*[-–/]\s*(\d{2,4})\b", re.IGNORECASE),
    re.compile(r"\b(?:annual\s+report|financial\s+year)\s*(?:for\s+)?(?:the\s+year\s+)?(20\d{2})\s*[-–/]\s*(\d{2,4})\b", re.IGNORECASE),
    re.compile(r"\b(20\d{2})\s*[-–]\s*(\d{2})\b"),
]

_UNIT_LABEL_PATTERN = re.compile(
    r"(?:₹|INR|Rs\.?)\s*(?:in\s+)?(crores?|millions?|lakhs?|billions?)",
    re.IGNORECASE,
)

_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")

_SECTION_HEADING_PATTERNS = [
    re.compile(
        r"^(consolidated\s+(?:balance\s+sheet|statement\s+of\s+profit\s+and\s+loss|statement\s+of\s+cash\s+flows|statement\s+of\s+changes\s+in\s+equity|financial\s+statements)|"
        r"standalone\s+(?:balance\s+sheet|statement\s+of\s+profit\s+and\s+loss|statement\s+of\s+cash\s+flows|statement\s+of\s+changes\s+in\s+equity|financial\s+statements)|"
        r"independent\s+auditor[’']?s\s+report|board[’']?s\s+report|management\s+discussion\s+and\s+analysis|"
        r"corporate\s+governance\s+report|business\s+responsibility\s+and\s+sustainability\s+report|"
        r"notes\s+to\s+(?:the\s+)?(?:consolidated|standalone)\s+financial\s+statements|"
        r"chairman[’']?s\s+message|md\s*&\s*group\s+ceo[’']?s\s+message|"
        r"key\s+performance\s+indicators|financial\s+profile|annual\s+highlights|about\s+swiggy|"
        r"risk\s+management|glossary|corporate\s+information|notice\s+of\s+the\s+.*annual\s+general\s+meeting)",
        re.IGNORECASE,
    )
]


class CleanedPage(BaseModel):
    """Cleaned text and dynamically inferred metadata for a single PDF page."""

    pdf_page: int
    printed_page: str
    cleaned_text: str
    section: str
    statement_scope: StatementScope
    units: str
    extraction_method: str
    fiscal_year: str


def _normalize_line_key(line: str) -> str:
    """Normalize a line for repeating header/footer detection."""
    s = re.sub(r"\d+", "#", line.strip().lower())
    s = re.sub(r"\s+", " ", s)
    return s


def detect_repeating_lines(
    pages: list[ExtractedPage],
    min_ratio: float = 0.35,
) -> set[str]:
    """Identify repeating top/bottom lines (headers/footers) across pages."""
    if len(pages) < 5:
        return set()

    counter: Counter[str] = Counter()
    for page in pages:
        text = page.raw_text or page.ocr_text
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            continue
        edge_lines = set(_normalize_line_key(ln) for ln in (lines[:3] + lines[-3:]))
        for key in edge_lines:
            if 3 <= len(key) <= 140:
                counter[key] += 1

    threshold = max(3, int(len(pages) * min_ratio))
    return {key for key, count in counter.items() if count >= threshold}


def detect_fiscal_year(pages: list[ExtractedPage]) -> str:
    """Dynamically infer the report fiscal year from the earliest pages."""
    sample_text = "\n".join(
        (p.raw_text + "\n" + p.ocr_text) for p in pages[:10]
    )
    for pattern in _FISCAL_YEAR_PATTERNS:
        match = pattern.search(sample_text)
        if match:
            start_year = match.group(1)
            end_part = match.group(2)
            end_short = end_part[-2:] if len(end_part) == 4 else end_part
            return f"FY {start_year}-{end_short}"
    return "unknown"


def detect_units(text: str) -> str:
    """Normalize detected reporting unit label (e.g., INR Crore, INR Million)."""
    normalized = normalize_rupee_glyph(text)
    match = _UNIT_LABEL_PATTERN.search(normalized)
    if not match:
        return ""
    unit = match.group(1).lower()
    if unit.startswith("crore"):
        return "INR Crore"
    if unit.startswith("million"):
        return "INR Million"
    if unit.startswith("lakh"):
        return "INR Lakh"
    if unit.startswith("billion"):
        return "INR Billion"
    return ""


def _is_filler_line(line: str) -> bool:
    """Return True if a line is boilerplate filler or empty-page marker."""
    stripped = line.strip()
    if not stripped:
        return False
    return any(p.match(stripped) for p in _FILLER_LINE_PATTERNS)


def _collapse_wide_spread_columns(line: str) -> str:
    """Normalize excessive horizontal whitespace while preserving readability."""
    return re.sub(r"[ \t]{2,}", "  ", line).strip()


def clean_text(
    raw_text: str,
    repeating_keys: set[str] | None = None,
) -> str:
    """Clean extracted prose while preserving numbers, decimals, brackets, and headings."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = normalize_rupee_glyph(text)

    lines = text.split("\n")
    kept_lines: list[str] = []
    rep = repeating_keys or set()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            kept_lines.append("")
            continue
        if _is_filler_line(stripped):
            continue
        if rep and _normalize_line_key(stripped) in rep:
            continue
        # Drop isolated page-number-only lines that are short integers.
        if re.fullmatch(r"\d{1,4}", stripped):
            continue
        kept_lines.append(_collapse_wide_spread_columns(stripped))

    joined = "\n".join(kept_lines)
    # Fix broken hyphenation across line wraps (e.g., "reve-\nnue" -> "revenue").
    joined = _HYPHEN_WRAP_RE.sub(r"\1\2", joined)
    # Collapse 3+ blank lines down to a single paragraph break.
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def detect_section_heading(text: str, fallback: str) -> str:
    """Detect a major section heading from cleaned page text."""
    for line in text.splitlines()[:20]:
        candidate = re.sub(r"\s+", " ", line).strip(" -|:\t")
        if not candidate or len(candidate) > 120:
            continue
        for pat in _SECTION_HEADING_PATTERNS:
            match = pat.search(candidate)
            if match:
                return match.group(1).strip()
    return fallback


def classify_statement_scope(
    section: str,
    text: str,
    previous_scope: StatementScope = "not_applicable",
) -> StatementScope:
    """Classify a page's financial statement scope from headings and content."""
    probe = (section + "\n" + "\n".join(text.splitlines()[:12])).lower()
    has_cons = "consolidated" in probe
    has_std = "standalone" in probe

    # Explicit standalone/consolidated financial headings take precedence.
    if has_cons and not has_std:
        return "consolidated"
    if has_std and not has_cons:
        return "standalone"
    if has_cons and has_std:
        # Check which appears first in the section heading itself.
        sec_low = section.lower()
        if "consolidated" in sec_low and "standalone" not in sec_low:
            return "consolidated"
        if "standalone" in sec_low and "consolidated" not in sec_low:
            return "standalone"
        return previous_scope

    # Non-financial sections reset scope back to not_applicable.
    if any(
        k in probe
        for k in (
            "corporate overview",
            "about swiggy",
            "chairman",
            "ceo",
            "glossary",
            "corporate information",
            "notice of",
            "environment, social",
            "brsr",
            "business responsibility",
        )
    ):
        return "not_applicable"

    # Notes continuation inherits prior statement scope.
    if previous_scope in ("consolidated", "standalone") and (
        "note " in probe or "notes to" in probe or "financial statement" in probe
    ):
        return previous_scope
    return "not_applicable"


def clean_pages(
    pages: list[ExtractedPage],
    repeated_header_footer_min_ratio: float = 0.35,
) -> tuple[str, list[CleanedPage]]:
    """Clean all extracted pages, returning inferred fiscal year and CleanedPage list."""
    fiscal_year = detect_fiscal_year(pages)
    repeating_keys = detect_repeating_lines(pages, min_ratio=repeated_header_footer_min_ratio)

    cleaned_pages: list[CleanedPage] = []
    current_section = "Corporate Overview"
    current_scope: StatementScope = "not_applicable"

    for page in pages:
        source_text = page.raw_text if page.extraction_method != "ocr" else page.ocr_text
        if page.extraction_method == "native+ocr" and page.ocr_text.strip():
            source_text = (source_text + "\n\n" + page.ocr_text).strip()

        cleaned = clean_text(source_text, repeating_keys=repeating_keys)
        section = detect_section_heading(cleaned, fallback=current_section)
        scope = classify_statement_scope(section, cleaned, previous_scope=current_scope)
        table_unit_text = " ".join(t.unit_hint for t in page.tables if t.unit_hint)
        units = detect_units(table_unit_text or cleaned)

        current_section = section
        current_scope = scope

        cleaned_pages.append(
            CleanedPage(
                pdf_page=page.pdf_page,
                printed_page=page.printed_page,
                cleaned_text=cleaned,
                section=section,
                statement_scope=scope,
                units=units,
                extraction_method=page.extraction_method,
                fiscal_year=fiscal_year,
            )
        )

    return fiscal_year, cleaned_pages
