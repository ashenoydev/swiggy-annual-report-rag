# Evaluation Results — Swiggy Annual Report RAG

- **Golden Set:** `eval/golden_set.json` (25 questions: 20 answerable, 5 unanswerable/adversarial)
- **Indexed Document:** `data/annual-report-2025-26.pdf`
- **Final Top-K:** `6` | **RRF k:** `60`
- **LLM Answer & Citation Metrics:** N/A — no `GEMINI_API_KEY` configured (and Ollama not enabled); retrieval & pre-generation threshold metrics reported honestly below.

## Retrieval Ablation (Same 25-Question Golden Set)

| Mode | Recall@K | MRR | Avg Latency (s) | p95 Latency (s) | Answer Correctness | Citation Correctness |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `dense` | 0.550 (11/20) | 0.295 | 0.402 | 0.202 | N/A (no LLM) | N/A (no LLM) |
| `hybrid` | 0.700 (14/20) | 0.414 | 0.168 | 0.244 | N/A (no LLM) | N/A (no LLM) |
| `hybrid_rerank` | 0.700 (14/20) | 0.400 | 28.342 | 30.307 | N/A (no LLM) | N/A (no LLM) |

## Rerank Threshold Tuning (`hybrid_rerank`)

- **Current `config.yaml` threshold:** `0.25`
- **Recommended tuned threshold:** `0.05` (correct refusal: **20.0%**, false refusal: **0.0%**, balanced accuracy: **60.0%**)
- **Answerable max rerank scores:** min=`0.9460`, median=`0.9956`, max=`0.9997`
- **Unanswerable max rerank scores:** min=`0.0003`, median=`0.9750`, max=`0.9981`

| Threshold | Correct Refusal Rate | False Refusal Rate | Balanced Accuracy |
| ---: | ---: | ---: | ---: |
| 0.05 | 20.0% | 0.0% | 60.0% |
| 0.10 | 20.0% | 0.0% | 60.0% |
| 0.25 | 20.0% | 0.0% | 60.0% |
| 0.40 | 20.0% | 0.0% | 60.0% |
| 0.50 | 20.0% | 0.0% | 60.0% |
| 0.60 | 20.0% | 0.0% | 60.0% |
| 0.70 | 20.0% | 0.0% | 60.0% |
| 0.80 | 20.0% | 0.0% | 60.0% |
| 0.90 | 20.0% | 0.0% | 60.0% |

## Honest Failure Analysis (`hybrid_rerank`)

- **Q01** (`numeric`): expected PDF page(s) `[118]`, got `[28, 120, 141, 120, 143, 119]`.
- **Q06** (`numeric`): expected PDF page(s) `[117]`, got `[120, 120, 140, 148, 148, 120]`.
- **Q11** (`narrative`): expected PDF page(s) `[27]`, got `[77, 142, 142, 77, 56, 58]`.
- **Q13** (`narrative`): expected PDF page(s) `[117, 118, 155, 156]`, got `[120, 149, 120, 142, 115, 188]`.
- **Q17** (`standalone_vs_consolidated`): expected PDF page(s) `[117, 155]`, got `[182, 182, 178, 168, 178, 171]`.
- **Q18** (`yoy_comparison`): expected PDF page(s) `[118]`, got `[28, 120, 28, 142, 123, 120]`.

## Per-Question `hybrid_rerank` Trace

| ID | Type | Ans? | Expected Pages | Retrieved Pages | Max Rerank | Latency (s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| Q01 | numeric | True | [118] | [28, 120, 141, 120, 143, 119] | 0.9950 | 32.484 |
| Q02 | numeric | True | [118] | [118, 147, 147, 148, 117, 120] | 0.9981 | 29.327 |
| Q03 | numeric | True | [118] | [147, 118, 147, 120, 140, 141] | 0.9991 | 30.331 |
| Q04 | numeric | True | [118] | [118, 148, 138, 138, 120, 147] | 0.9986 | 30.210 |
| Q05 | numeric | True | [117] | [147, 120, 120, 148, 148, 117] | 0.9961 | 27.713 |
| Q06 | numeric | True | [117] | [120, 120, 140, 148, 148, 120] | 0.9957 | 26.735 |
| Q07 | numeric | True | [117] | [147, 136, 117, 120, 120, 120] | 0.9978 | 27.200 |
| Q08 | numeric | True | [156] | [158, 186, 156, 187, 187, 188] | 0.9951 | 27.257 |
| Q09 | narrative | True | [4] | [34, 34, 4, 5, 69, 89] | 0.9924 | 27.086 |
| Q10 | narrative | True | [4] | [3, 34, 34, 70, 35, 4] | 0.9733 | 26.735 |
| Q11 | narrative | True | [27] | [77, 142, 142, 77, 56, 58] | 0.9975 | 27.539 |
| Q12 | narrative | True | [28] | [45, 28, 47, 62, 8, 8] | 0.9884 | 29.146 |
| Q13 | narrative | True | [117, 118, 155, 156] | [120, 149, 120, 142, 115, 188] | 0.9894 | 28.404 |
| Q14 | narrative | True | [18] | [18, 18, 7, 34, 7, 80] | 0.9997 | 27.494 |
| Q15 | standalone_vs_consolidated | True | [118, 156] | [186, 147, 118, 179, 188, 156] | 0.9992 | 28.358 |
| Q16 | standalone_vs_consolidated | True | [117, 155] | [182, 147, 155, 188, 178, 120] | 0.9965 | 28.220 |
| Q17 | standalone_vs_consolidated | True | [117, 155] | [182, 182, 178, 168, 178, 171] | 0.9955 | 28.396 |
| Q18 | yoy_comparison | True | [118] | [28, 120, 28, 142, 123, 120] | 0.9897 | 27.750 |
| Q19 | yoy_comparison | True | [118] | [118, 139, 147, 118, 140, 141] | 0.9927 | 28.086 |
| Q20 | yoy_comparison | True | [18] | [18, 20, 47, 18, 22, 19] | 0.9460 | 28.615 |
| Q21 | unanswerable | False | [] | [148, 70, 47, 148, 47, 8] | 0.9659 | 28.029 |
| Q22 | unanswerable | False | [] | [137, 137, 138, 28, 137, 137] | 0.9750 | 27.975 |
| Q23 | unanswerable | False | [] | [148, 117, 28, 120, 142, 119] | 0.9876 | 29.569 |
| Q24 | unanswerable | False | [] | [141, 134, 141, 141, 148, 142] | 0.9981 | 28.270 |
| Q25 | unanswerable | False | [] | [40, 37, 30, 99, 182, 68] | 0.0003 | 27.622 |
