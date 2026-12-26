# STANDING RULES FOR THIS REPOSITORY (SWIGGY ANNUAL REPORT RAG)

1. **Grounding**: Answers must come strictly and exclusively from the indexed Swiggy Annual Report PDF. Never use outside or pretrained knowledge.
2. **No silent page loss**: Audit every page of the PDF before indexing. OCR low-text or scanned pages at 300 DPI, fix sideways/rotated pages, and fail loudly if any non-blank page yields empty text.
3. **No hacks**: Never hard-code answers, page numbers, fiscal years, or page-specific rules for test questions. The pipeline must work for any year's report via the `--pdf` flag.
4. **Honesty and verification**: Never invent package versions, model IDs, metrics, figures, links, or test results. Check official docs for current versions and pin them. If something fails, report the exact failure.
5. **Safety and hygiene**: Ask before deleting files or installing system packages (e.g., `tesseract-ocr`, `poppler-utils`). Never print, log, or commit API keys, `.env` files, vector store files, or large PDFs/binaries to git.
6. **Engineering standards**: Plain Python 3.11+ (no LangChain/LlamaIndex), type hints, short docstrings, structured logging, deterministic chunk IDs, and all tunable parameters in `config.yaml`.
7. **Phase discipline**: Work one phase at a time. Run tests and show real terminal output before calling any phase done. Unit tests must never call real external APIs.
