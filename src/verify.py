"""Code-level grounding, citation, numeric, and Python calculation verification."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from src.retrieve import RetrievalResult

REFUSAL_TEXT = "I could not find this in the Swiggy Annual Report."

_CHUNK_ID_RE = re.compile(r"\b[0-9a-f]{16}\b")
_NUMBER_RE = re.compile(r"(?:\(\s*\d[\d,]*(?:\.\d+)?\s*\)|-?\d[\d,]*(?:\.\d+)?%?)")
_YEAR_TOKENS = {"2020", "2021", "2022", "2023", "2024", "2025", "2026", "2027", "2028"}


class GroundedResponse(BaseModel):
    """Structured RAG answer with provenance, calculations, and verification status."""

    answer: str
    citations: list[str] = Field(default_factory=list)
    found: bool
    basis_used: str = "not_applicable"
    calculations: list[dict[str, Any]] = Field(default_factory=list)
    verification_passed: bool = False
    verification_notes: list[str] = Field(default_factory=list)


def check_pre_generation_threshold(
    retrieval: RetrievalResult,
    threshold: float,
) -> GroundedResponse | None:
    """Refuse before calling the LLM if best rerank score is below threshold."""
    if not retrieval.results:
        return GroundedResponse(
            answer=REFUSAL_TEXT,
            citations=[],
            found=False,
            basis_used=retrieval.scope_used,
            calculations=[],
            verification_passed=True,
            verification_notes=["Pre-generation refusal: no chunks retrieved."],
        )

    if retrieval.max_rerank_score is not None and retrieval.max_rerank_score < threshold:
        return GroundedResponse(
            answer=REFUSAL_TEXT,
            citations=[],
            found=False,
            basis_used=retrieval.scope_used,
            calculations=[],
            verification_passed=True,
            verification_notes=[
                f"Pre-generation refusal: max rerank score {retrieval.max_rerank_score:.4f} "
                f"< threshold {threshold:.4f}."
            ],
        )
    return None


def _normalize_numeric_token(token: str) -> float | None:
    """Parse a numeric token handling commas, %, and accounting parentheses."""
    s = token.strip().replace(",", "").replace(" ", "")
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1]
    is_neg = False
    if s.startswith("(") and s.endswith(")"):
        is_neg = True
        s = s[1:-1]
    try:
        val = float(s)
    except ValueError:
        return None
    return -val if is_neg else val


def extract_numbers(text: str) -> list[tuple[str, float]]:
    """Extract numeric tokens and normalized float values, skipping bare FY years and chunk IDs."""
    cleaned = _CHUNK_ID_RE.sub(" ", text)
    # Strip bracketed citation tags and FY strings like FY 2025-26 / March 31, 2026
    cleaned = re.sub(r"\bFY\s*20\d{2}\s*[-–/]\s*\d{2,4}\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:PDF\s+)?p\.\s*\d+\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:March|April|May|June|July|August|September|October|November|December|January|February)\s+\d{1,2},?\s+20\d{2}\b", " ", cleaned, flags=re.IGNORECASE)

    found: list[tuple[str, float]] = []
    for match in _NUMBER_RE.finditer(cleaned):
        raw = match.group(0).strip()
        bare = raw.strip("()% ,-")
        if bare in _YEAR_TOKENS:
            continue
        # Ignore standalone single-digit list markers when followed by period in prose elsewhere
        val = _normalize_numeric_token(raw)
        if val is not None:
            found.append((raw, val))
    return found


def _value_in_set(val: float, candidates: list[float], tol: float = 0.05) -> bool:
    """Check if val matches any candidate value allowing minor rounding/sign format."""
    for c in candidates:
        if abs(val - c) <= tol:
            return True
        # Accounting text sometimes reports losses as positive in prose ("loss of 4,154")
        # while tables use parentheses ("(4,154)").
        if abs(abs(val) - abs(c)) <= tol and abs(val) > 0:
            return True
    return False


def verify_citations(
    citations: list[str],
    found: bool,
    valid_chunk_ids: set[str],
) -> tuple[bool, list[str], list[str]]:
    """Verify all cited chunk IDs exist in retrieved context."""
    notes: list[str] = []
    valid_cited: list[str] = []
    invalid_cited: list[str] = []

    for cid in dict.fromkeys(c.strip() for c in citations if c.strip()):
        if cid in valid_chunk_ids:
            valid_cited.append(cid)
        else:
            invalid_cited.append(cid)

    if invalid_cited:
        notes.append(f"Rejected hallucinated citation IDs not in retrieved context: {invalid_cited}")
        return False, valid_cited, notes

    if found and not valid_cited:
        notes.append("Verification failed: found=True but zero valid chunk citations provided.")
        return False, valid_cited, notes

    notes.append(f"Citation check passed ({len(valid_cited)} valid cited chunk(s)).")
    return True, valid_cited, notes


def compute_calculation(calc: dict[str, Any]) -> tuple[float | None, str]:
    """Compute a derived metric in Python from explicit inputs."""
    op = str(calc.get("op", "")).lower().strip()
    try:
        if op == "yoy_growth_pct":
            curr = float(calc["current"])
            prior = float(calc["prior"])
            if prior == 0:
                return None, "Division by zero in yoy_growth_pct."
            res = round(((curr - prior) / abs(prior)) * 100.0, 2)
            return res, f"(({curr} - {prior}) / abs({prior})) * 100 = {res}%"
        if op == "diff":
            a = float(calc["current"])
            b = float(calc["prior"])
            res = round(a - b, 2)
            return res, f"{a} - {b} = {res}"
        if op == "sum":
            values = [float(v) for v in calc.get("values", [])]
            res = round(sum(values), 2)
            return res, f"sum({values}) = {res}"
        if op == "ratio":
            num = float(calc["numerator"])
            den = float(calc["denominator"])
            if den == 0:
                return None, "Division by zero in ratio."
            res = round(num / den, 4)
            return res, f"{num} / {den} = {res}"
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"Invalid calculation payload ({exc})."
    return None, f"Unsupported calculation op: {op!r}."


def verify_calculations(
    calculations: list[dict[str, Any]],
    source_numbers: list[float],
) -> tuple[bool, list[float], list[str], list[dict[str, Any]]]:
    """Verify derived calculations in Python against cited source numbers."""
    notes: list[str] = []
    verified_outputs: list[float] = []
    enriched: list[dict[str, Any]] = []

    for calc in calculations:
        op = str(calc.get("op", "")).lower().strip()
        inputs: list[float] = []
        try:
            if op in ("yoy_growth_pct", "diff"):
                inputs = [float(calc["current"]), float(calc["prior"])]
            elif op == "sum":
                inputs = [float(v) for v in calc.get("values", [])]
            elif op == "ratio":
                inputs = [float(calc["numerator"]), float(calc["denominator"])]
        except (KeyError, TypeError, ValueError) as exc:
            notes.append(f"Calculation input parse error: {exc}")
            return False, verified_outputs, notes, enriched

        for inp in inputs:
            if not _value_in_set(inp, source_numbers):
                notes.append(f"Calculation input {inp} not grounded in cited chunks.")
                return False, verified_outputs, notes, enriched

        computed, formula_str = compute_calculation(calc)
        if computed is None:
            notes.append(formula_str)
            return False, verified_outputs, notes, enriched

        claimed = calc.get("result")
        if claimed is not None and abs(float(claimed) - computed) > 0.1:
            notes.append(
                f"Calculation mismatch for {op}: claimed {claimed}, Python computed {computed} ({formula_str})."
            )
            return False, verified_outputs, notes, enriched

        calc_copy = dict(calc)
        calc_copy["python_result"] = computed
        calc_copy["formula"] = formula_str
        enriched.append(calc_copy)
        verified_outputs.append(computed)
        notes.append(f"Verified Python calculation: {formula_str}")

    return True, verified_outputs, notes, enriched


def verify_numbers_grounded(
    answer: str,
    cited_text: str,
    verified_calc_outputs: list[float],
) -> tuple[bool, list[str]]:
    """Verify every numeric figure in answer exists in cited chunks or verified math."""
    source_nums = [val for _, val in extract_numbers(cited_text)]
    allowed = [*source_nums, *verified_calc_outputs]
    answer_nums = extract_numbers(answer)

    ungrounded: list[str] = []
    for raw, val in answer_nums:
        # Skip tiny ordinal/list integers 1..9 when no decimals/%/comma
        if re.fullmatch(r"[0-9]", raw):
            continue
        if not _value_in_set(val, allowed):
            ungrounded.append(raw)

    if ungrounded:
        return False, [
            f"Number grounding failed: figures not found in cited chunks or verified calculations: {ungrounded}"
        ]
    return True, [f"Number grounding passed ({len(answer_nums)} figure(s) checked)."]


def verify_response(
    response: GroundedResponse,
    retrieval: RetrievalResult,
) -> GroundedResponse:
    """Run all code-level checks and fail closed if any check fails."""
    chunk_map = {r.chunk.chunk_id: r.chunk.text for r in retrieval.results}
    valid_ids = set(chunk_map.keys())
    all_notes: list[str] = []

    # Check exact refusal case.
    if not response.found or response.answer.strip() == REFUSAL_TEXT:
        return GroundedResponse(
            answer=REFUSAL_TEXT,
            citations=[],
            found=False,
            basis_used=response.basis_used or retrieval.scope_used,
            calculations=[],
            verification_passed=True,
            verification_notes=["Refusal returned: answer not present in retrieved context."],
        )

    # 1. Citation integrity check.
    cit_ok, valid_cited, cit_notes = verify_citations(
        citations=response.citations,
        found=response.found,
        valid_chunk_ids=valid_ids,
    )
    all_notes.extend(cit_notes)
    if not cit_ok:
        return GroundedResponse(
            answer=REFUSAL_TEXT,
            citations=[],
            found=False,
            basis_used=response.basis_used or retrieval.scope_used,
            calculations=[],
            verification_passed=False,
            verification_notes=all_notes,
        )

    cited_text = "\n\n".join(chunk_map[cid] for cid in valid_cited)
    source_nums = [val for _, val in extract_numbers(cited_text)]

    # 2. Python math verification.
    calc_ok, calc_outputs, calc_notes, enriched_calcs = verify_calculations(
        calculations=response.calculations,
        source_numbers=source_nums,
    )
    all_notes.extend(calc_notes)
    if not calc_ok:
        return GroundedResponse(
            answer=REFUSAL_TEXT,
            citations=[],
            found=False,
            basis_used=response.basis_used or retrieval.scope_used,
            calculations=[],
            verification_passed=False,
            verification_notes=all_notes,
        )

    # 3. Numeric grounding check.
    num_ok, num_notes = verify_numbers_grounded(
        answer=response.answer,
        cited_text=cited_text,
        verified_calc_outputs=calc_outputs,
    )
    all_notes.extend(num_notes)
    if not num_ok:
        return GroundedResponse(
            answer=REFUSAL_TEXT,
            citations=[],
            found=False,
            basis_used=response.basis_used or retrieval.scope_used,
            calculations=[],
            verification_passed=False,
            verification_notes=all_notes,
        )

    return GroundedResponse(
        answer=response.answer,
        citations=valid_cited,
        found=True,
        basis_used=response.basis_used or retrieval.scope_used,
        calculations=enriched_calcs,
        verification_passed=True,
        verification_notes=all_notes,
    )
