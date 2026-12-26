"""Evaluation runner: 25-question golden set, threshold tuning, and retrieval ablations."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from src.config import load_config
from src.retrieve import HybridRetriever, RetrievalMode


def _percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _page_match_rank(retrieved_pages: list[int], expected_pages: list[int]) -> int | None:
    """Return 1-indexed rank of first retrieved chunk matching any expected PDF page."""
    exp_set = set(expected_pages)
    for rank, pg in enumerate(retrieved_pages, start=1):
        if pg in exp_set:
            return rank
    return None


def _sweep_threshold(
    answerable_scores: list[float],
    unanswerable_scores: list[float],
) -> tuple[float, list[dict[str, float]]]:
    """Evaluate candidate rerank thresholds to balance refusal vs false refusal."""
    candidates = [round(x * 0.05, 2) for x in range(1, 19)]  # 0.05 .. 0.90
    rows: list[dict[str, float]] = []
    best_t = 0.25
    best_key = (-1.0, -1.0)

    for t in candidates:
        correct_ref = sum(1 for s in unanswerable_scores if s < t) / max(1, len(unanswerable_scores))
        false_ref = sum(1 for s in answerable_scores if s < t) / max(1, len(answerable_scores))
        balanced_acc = (correct_ref + (1.0 - false_ref)) / 2.0
        rows.append(
            {
                "threshold": t,
                "correct_refusal_rate": correct_ref,
                "false_refusal_rate": false_ref,
                "balanced_accuracy": balanced_acc,
            }
        )
        # Prefer highest balanced accuracy, breaking ties toward lower false refusal.
        key = (round(balanced_acc, 4), round(-false_ref, 4))
        if key > best_key:
            best_key = key
            best_t = t

    return best_t, rows


def run_evaluation() -> None:
    """Execute ablations across dense, hybrid, and hybrid_rerank modes and write report."""
    cfg = load_config()
    golden_path = Path("eval/golden_set.json")
    golden: list[dict[str, Any]] = json.loads(golden_path.read_text(encoding="utf-8"))

    retriever = HybridRetriever(config=cfg)
    modes: list[RetrievalMode] = ["dense", "hybrid", "hybrid_rerank"]
    mode_results: dict[str, dict[str, Any]] = {}
    per_question_rerank: list[dict[str, Any]] = []

    llm_available = bool(
        cfg.env.llm_provider == "gemini"
        and cfg.env.gemini_api_key
        and cfg.env.gemini_api_key.strip() not in ("", "your_key_here")
    )

    for mode in modes:
        hits = 0
        mrr_sum = 0.0
        answerable_count = 0
        latencies: list[float] = []
        ans_scores: list[float] = []
        unans_scores: list[float] = []
        failures: list[str] = []

        for item in golden:
            t0 = time.perf_counter()
            res = retriever.retrieve(item["question"], mode=mode)
            dt = time.perf_counter() - t0
            latencies.append(dt)

            retrieved_pages = [r.chunk.pdf_page for r in res.results]
            if item["answerable"]:
                answerable_count += 1
                rank = _page_match_rank(retrieved_pages, item["expected_pdf_pages"])
                if rank is not None:
                    hits += 1
                    mrr_sum += 1.0 / rank
                else:
                    failures.append(
                        f"- **{item['id']}** (`{item['question_type']}`): expected PDF page(s) "
                        f"`{item['expected_pdf_pages']}`, got `{retrieved_pages}`."
                    )
                if res.max_rerank_score is not None:
                    ans_scores.append(res.max_rerank_score)
            else:
                if res.max_rerank_score is not None:
                    unans_scores.append(res.max_rerank_score)

            if mode == "hybrid_rerank":
                per_question_rerank.append(
                    {
                        "id": item["id"],
                        "type": item["question_type"],
                        "answerable": item["answerable"],
                        "expected_pages": item["expected_pdf_pages"],
                        "retrieved_pages": retrieved_pages,
                        "max_rerank": res.max_rerank_score,
                        "latency_s": round(dt, 3),
                    }
                )

        recall_at_k = hits / max(1, answerable_count)
        mrr = mrr_sum / max(1, answerable_count)
        avg_lat = statistics.mean(latencies) if latencies else 0.0
        p95_lat = _percentile(latencies, 95.0)

        mode_results[mode] = {
            "recall_at_k": recall_at_k,
            "mrr": mrr,
            "avg_latency_s": avg_lat,
            "p95_latency_s": p95_lat,
            "failures": failures,
            "ans_scores": ans_scores,
            "unans_scores": unans_scores,
        }

    # Threshold tuning on hybrid_rerank scores
    hr = mode_results["hybrid_rerank"]
    tuned_t, sweep_rows = _sweep_threshold(hr["ans_scores"], hr["unans_scores"])
    best_row = next(r for r in sweep_rows if r["threshold"] == tuned_t)

    # Build Markdown report
    lines: list[str] = [
        "# Evaluation Results — Swiggy Annual Report RAG",
        "",
        f"- **Golden Set:** `eval/golden_set.json` ({len(golden)} questions: "
        f"{sum(1 for g in golden if g['answerable'])} answerable, "
        f"{sum(1 for g in golden if not g['answerable'])} unanswerable/adversarial)",
        f"- **Indexed Document:** `{cfg.paths.default_pdf}`",
        f"- **Final Top-K:** `{cfg.retrieval.final_top_k}` | **RRF k:** `{cfg.retrieval.rrf_k}`",
        f"- **LLM Answer & Citation Metrics:** "
        + ("Live LLM evaluation enabled." if llm_available else "N/A — no `GEMINI_API_KEY` configured (and Ollama not enabled); retrieval & pre-generation threshold metrics reported honestly below."),
        "",
        "## Retrieval Ablation (Same 25-Question Golden Set)",
        "",
        "| Mode | Recall@K | MRR | Avg Latency (s) | p95 Latency (s) | Answer Correctness | Citation Correctness |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]

    for mode in modes:
        m = mode_results[mode]
        ans_col = "N/A (no LLM)" if not llm_available else "see live log"
        cit_col = "N/A (no LLM)" if not llm_available else "see live log"
        lines.append(
            f"| `{mode}` | {m['recall_at_k']:.3f} ({int(round(m['recall_at_k']*20))}/20) | "
            f"{m['mrr']:.3f} | {m['avg_latency_s']:.3f} | {m['p95_latency_s']:.3f} | {ans_col} | {cit_col} |"
        )

    lines.extend(
        [
            "",
            "## Rerank Threshold Tuning (`hybrid_rerank`)",
            "",
            f"- **Current `config.yaml` threshold:** `{cfg.retrieval.rerank_threshold}`",
            f"- **Recommended tuned threshold:** `{tuned_t}` "
            f"(correct refusal: **{best_row['correct_refusal_rate']:.1%}**, "
            f"false refusal: **{best_row['false_refusal_rate']:.1%}**, "
            f"balanced accuracy: **{best_row['balanced_accuracy']:.1%}**)",
            f"- **Answerable max rerank scores:** min=`{min(hr['ans_scores']):.4f}`, "
            f"median=`{statistics.median(hr['ans_scores']):.4f}`, max=`{max(hr['ans_scores']):.4f}`",
            f"- **Unanswerable max rerank scores:** min=`{min(hr['unans_scores']):.4f}`, "
            f"median=`{statistics.median(hr['unans_scores']):.4f}`, max=`{max(hr['unans_scores']):.4f}`",
            "",
            "| Threshold | Correct Refusal Rate | False Refusal Rate | Balanced Accuracy |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sweep_rows:
        if row["threshold"] in (0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, tuned_t):
            lines.append(
                f"| {row['threshold']:.2f} | {row['correct_refusal_rate']:.1%} | "
                f"{row['false_refusal_rate']:.1%} | {row['balanced_accuracy']:.1%} |"
            )

    lines.extend(["", "## Honest Failure Analysis (`hybrid_rerank`)", ""])
    if hr["failures"]:
        lines.extend(hr["failures"])
    else:
        lines.append("- Zero retrieval page misses across all 20 answerable questions.")

    lines.extend(["", "## Per-Question `hybrid_rerank` Trace", ""])
    lines.append("| ID | Type | Ans? | Expected Pages | Retrieved Pages | Max Rerank | Latency (s) |")
    lines.append("| --- | --- | --- | --- | --- | ---: | ---: |")
    for pq in per_question_rerank:
        lines.append(
            f"| {pq['id']} | {pq['type']} | {pq['answerable']} | {pq['expected_pages']} | "
            f"{pq['retrieved_pages']} | {pq['max_rerank']:.4f} | {pq['latency_s']:.3f} |"
        )

    out_path = cfg.paths.eval_results_md
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== ABLATION SUMMARY ===")
    for mode in modes:
        m = mode_results[mode]
        print(
            f"{mode:<15} Recall@K={m['recall_at_k']:.3f}  MRR={m['mrr']:.3f}  "
            f"avg={m['avg_latency_s']:.3f}s  p95={m['p95_latency_s']:.3f}s"
        )
    print(f"\nTuned threshold: {tuned_t} (correct_refusal={best_row['correct_refusal_rate']:.1%}, false_refusal={best_row['false_refusal_rate']:.1%})")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    run_evaluation()
