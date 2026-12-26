# Swiggy Annual Report AI Assistant – A Retrieval-Augmented Generation (RAG) Based Question Answering System

An AI-powered Retrieval-Augmented Generation (RAG) application built in **plain Python** (no LangChain / LlamaIndex) that answers natural-language questions strictly from Swiggy's Annual Report, with auditable PDF extraction, 300-DPI OCR, hybrid Dense + BM25 retrieval, cross-encoder reranking, and code-level anti-hallucination verification.

## Project Demo

![Swiggy Annual Report AI Assistant — Animated Demo](reports/screenshots/demo.gif)

- **HD Video Demo (MP4, H.264, 229 KB):** [reports/screenshots/demo.mp4](reports/screenshots/demo.mp4)

## Source Document

- **Report:** Swiggy Limited — Annual Report FY 2025–26 (*Bringing India closer to joy*)
- **Official Source URL:** https://www.swiggy.com/corporate/wp-content/uploads/2026/07/annual-report-2025-26.pdf
- **Investor Relations Page:** https://www.swiggy.com/corporate/investor-relations/reports-and-publications/
- **Fiscal Year:** FY 2025–26 (reporting currency units: **INR Crore**, detected dynamically)
- **File Info:** `data/annual-report-2025-26.pdf` (`22,303,872` bytes, `189` PDF pages)
- **Year-Agnostic Pipeline:** Works for any year's report via `--pdf data/<file>.pdf` with zero hard-coded page numbers, fiscal years, or currency units.

## System Architecture

```mermaid
flowchart TD
    A["Annual Report PDF (--pdf)"] --> B["Page Audit, Rotation Fix & 300-DPI RapidOCR (src/extract.py)"]
    B --> C["Text Cleaning, Hyphen Repair & Scope Detection (src/clean.py)"]
    C --> D["Structure-Aware Chunking + 512-Token Cap (src/chunk.py)"]
    D --> E["ChromaDB Cosine Store (BAAI/bge-small-en-v1.5)"]
    D --> F["BM25 Lexical Index (rank_bm25)"]
    Q["User Query"] --> G["Scope Router & Multi-Part Decomposer (src/retrieve.py)"]
    G --> E
    G --> F
    E --> H["Reciprocal Rank Fusion (RRF, k=60)"]
    F --> H
    H --> I["Cross-Encoder Reranker (BAAI/bge-reranker-base)"]
    I --> J["Neighbor Expansion (same section/scope)"]
    J --> K["Pre-Generation Threshold Gate (src/verify.py)"]
    K --> L["Grounded LLM: Gemini API or Ollama (src/generate.py)"]
    L --> M["Code-Level Citation, Number & Python Math Verifier (src/verify.py)"]
    M --> N["CLI (src/cli.py) & Streamlit Web UI (app.py)"]
```

## Setup

### Prerequisites
- **Python:** `3.11+` (verified on Python `3.14.4`, CPU-only `torch==2.16.0+cpu`)
- **System OCR packages:** None required (`rapidocr==3.10.1` + `onnxruntime==1.32.0` are pure pip-installable; `pdfinfo`/`pdftotext` are helpful optional CLI utilities).

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
*(If your machine has no NVIDIA GPU, install CPU-only PyTorch first: `pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0`.)*

### Environment Configuration (`.env`)
Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):

```bash
cp .env.example .env
```

- **Option A — Google Gemini API (default):**
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=your_key_here
  GEMINI_MODEL=gemini-4-helium
  ```
- **Option B — Local Ollama:**
  ```env
  LLM_PROVIDER=ollama
  OLLAMA_BASE_URL=http://localhost:11434
  OLLAMA_MODEL=llama3.1:8b
  ```

All tunable pipeline parameters (models, token limits, `top_k`, `rrf_k`, `rerank_threshold`, OCR DPI, temperature) live in `config.yaml`.

## Usage Commands

### 1. Ingest a PDF (Idempotent via SHA-256 Manifest)
```bash
python3 -m src.ingest --pdf data/annual-report-2025-26.pdf
# Force full rebuild:
python3 -m src.ingest --pdf data/annual-report-2025-26.pdf --rebuild
```

### 2. CLI (Interactive & Single-Query)
```bash
# Stateless interactive REPL
python3 -m src.cli

# Single-query mode with supporting context & scope override
python3 -m src.cli --question "What was Swiggy's consolidated revenue from operations in FY 2025-26?" --show-context --scope auto
```

### 3. Streamlit Web UI
```bash
streamlit run app.py
```

### 4. Tests & Evaluation Ablations
```bash
python3 -m pytest -v
python3 -m eval.run
```

## Design Choices & Trade-offs

- **Plain Python vs. Frameworks:** Implemented directly with `pymupdf`, `pdfplumber`, `rapidocr`, `sentence-transformers`, `chromadb`, `rank_bm25`, `google-genai`, and `httpx` so every step is transparent, debuggable, and easy to explain in an interview.
- **Chunk Size vs. 512-Token Limit:** Prose targets `350–450` tokens (`60`-token overlap) measured with the actual `BAAI/bge-small-en-v1.5` tokenizer; a hard check enforces `<= 512` tokens including prepended context headers. Oversized tables split by row groups while repeating the title, units, and Markdown header row in every sub-chunk.
- **BGE Embeddings + Query Prefix:** Queries prepend the official BGE instruction (`"Represent this sentence for searching relevant passages: "`) while documents are embedded raw and L2-normalized for cosine similarity.
- **Hybrid Dense + BM25 via RRF:** Dense search captures semantic paraphrases; BM25 captures exact financial terms, line items, and numbers. RRF (`k=60`) merges both rank lists without brittle score scaling.
- **Cross-Encoder Reranking:** `BAAI/bge-reranker-base` improves precision on the merged pool. Note: in `sentence-transformers==6.3.0`, `CrossEncoder.predict()` already applies `Sigmoid()`, so the retriever detects `activation_fn` to avoid double-sigmoid compression.
- **Standalone vs. Consolidated Default:** Financial statement queries default to `consolidated` (explicitly labeled `consolidated (default)` in `basis_used`); explicit `"standalone"` or comparison queries route to the requested scope(s).

## Anti-Hallucination Methodology

1. **Strict Grounding Prompt:** Treats context strictly as data, requires inline `[chunk_id]` citations, units, fiscal year, and statement basis, and mandates the exact refusal sentence when information is missing.
2. **Pre-Generation Threshold Gate (`src/verify.py`):** Refuses immediately without calling the LLM if the top cross-encoder score falls below `rerank_threshold`.
3. **Citation Integrity Check:** Rejects any hallucinated `chunk_id` not present in the retrieved context and fails if `found=True` with zero valid citations.
4. **Numeric Grounding & Python Math Verification:** Extracts numbers from the answer (handling commas, `%`, accounting parentheses, and trailing zeros) and verifies each against cited chunks or recomputed Python formulas (`yoy_growth_pct`, `diff`, `sum`, `ratio`).
5. **Fail-Closed Behavior:** Any failed check replaces the output with a safe refusal/notice instead of surfacing an unverified answer.

> **Honesty Note:** These layered safeguards substantially reduce hallucinations and catch fabricated citations, numbers, and math errors, but **cannot mathematically guarantee zero hallucinations**—especially on subtle semantic misinterpretations of valid retrieved numbers.

## Extraction & Audit Results (`reports/page_audit.csv`)

- `total_pages`: **189** | `native`: **187** | `native+ocr`: **2** (p.1 cover, p.23 infographic at 300 DPI) | `ocr`: **0** | `blank`: **0** | `low_quality`: **0**
- `pages_with_tables`: **85** | `total_tables`: **239** Markdown tables
- **Chunk stats:** `1,119` total chunks (`text`: 858, `table`: 261), token length `min=35`, `median=380.0`, `max=512` (`consolidated`: 308, `standalone`: 274, `not_applicable`: 537).

## Evaluation & Ablation Results (`reports/eval_results.md`)

Golden set: `eval/golden_set.json` (25 questions: 20 answerable verified from rendered PDF page images, 5 unanswerable/adversarial). *Live LLM Answer/Citation Correctness are honestly reported as `N/A (no LLM)` because `GEMINI_API_KEY` was unset and Ollama was stopped during evaluation.*

| Mode | Recall@K | MRR | Avg Latency (s) | p95 Latency (s) | Answer Correctness | Citation Correctness |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `dense` | 0.550 (11/20) | 0.295 | 0.402 | 0.202 | N/A (no LLM) | N/A (no LLM) |
| `hybrid` | **0.700 (14/20)** | **0.414** | **0.168** | 0.244 | N/A (no LLM) | N/A (no LLM) |
| `hybrid_rerank` | 0.700 (14/20) | 0.400 | 28.342 | 30.307 | N/A (no LLM) | N/A (no LLM) |

- **Threshold tuning (`hybrid_rerank`):** Answerable max rerank scores `0.9460–0.9997` (median `0.9956`); unanswerable scores `0.0003–0.9981` (median `0.9750`). The pure prompt-injection trap (`Q25`) scored `0.0003` (blocked pre-generation), while entity-overlapping unanswerable questions (`Q21–Q24`) scored high because of `"Swiggy"` / `"revenue"` overlap—confirming why LLM grounding + `src/verify.py` fail-closed checks are essential alongside the threshold gate.
- **Retrieval page misses (`hybrid_rerank`):** `Q01`, `Q06`, `Q11`, `Q13`, `Q17`, `Q18` (full per-question trace in `reports/eval_results.md`).

## Sample Outputs & UI Screenshot

**CLI (`--question "What was Swiggy's consolidated revenue from operations in FY 2025-26?" --show-context`):**
- Without `GEMINI_API_KEY`, the CLI gracefully prints `Basis: consolidated`, the missing-key notice, and the ranked Supporting Context table (top hit `8b2ddb3006596619`, `consolidated`, `table`, `PDF p.28`, `rerank=0.9950`).

**Streamlit UI Demo (`app.py`, verified on `http://localhost:8501` with zero console/UI errors):**

1. **Live verified Gemini answer upfront (clean text, zero inline citation clutter, `Verification: PASSED`, ~2s):**

![Swiggy Annual Report AI Assistant — Live Verified Answer](reports/screenshots/streamlit_live_answer.png)

2. **Expandable Supporting Context (consolidated revenue query, `rerank=0.9965`, 9 chunks):**

![Swiggy Annual Report AI Assistant — Answerable Query](reports/screenshots/streamlit_answerable.png)

3. **Prompt-injection / out-of-scope refusal gate (`rerank=0.0003` → exact refusal):**

![Swiggy Annual Report AI Assistant — Refusal Gate](reports/screenshots/streamlit_refusal.png)

## Limitations & Future Work

- **CPU Reranker Latency:** `BAAI/bge-reranker-base` averages ~28.3s per query on CPU vs. 0.168s for `hybrid` RRF. Future work: smaller distilled reranker (e.g., `bge-reranker-v2-m3`/ONNX INT8 quantized) or GPU inference.
- **Live LLM Evaluation:** Add `GEMINI_API_KEY` (or run Ollama) to populate live Answer Correctness, Citation Correctness, and Refusal Rate on the 25-question golden set.
- **Two-Page Spread Splitting:** Split wide landscape spreads (`width > height * 1.2`) into logical single pages prior to extraction so printed page numbers map 1:1 instead of spread-level PDF page numbers.
