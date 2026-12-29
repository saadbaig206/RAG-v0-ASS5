"""Measure real token usage and average cost per answer across 10 representative questions from golden.json."""

from __future__ import annotations

import argparse
import json
import sys

import rag

GOLDEN_PATH = rag.ROOT / "golden.json"
COST_PATH = rag.ROOT / "cost_results.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure average token usage and cost per answer over 10 questions.")
    parser.add_argument("--retriever", choices=["dense", "bm25", "hybrid"], default=rag.DEFAULT_RETRIEVER)
    parser.add_argument("--k", type=int, default=rag.TOP_K)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    # Choose 9 answerable questions spread across markdown, messy PDF, and scanned PDF + 1 refusal
    answerable = [q for q in golden if q.get("answerable", True)]
    unanswerable = [q for q in golden if not q.get("answerable", True)]

    sample_ids = ["Q01", "Q03", "Q09", "Q11", "Q14", "Q18", "Q19", "Q22", "Q24", "U01"]
    selected = [q for q in golden if q["id"] in sample_ids]
    selected.sort(key=lambda q: sample_ids.index(q["id"]))
    selected = selected[: args.limit]

    model = rag.load_embedding_model()
    records, vectors = rag.load_index(model)
    client = rag.create_llm_client()

    rows = []
    for item in selected:
        res = rag.answer_question(
            item["question"],
            records,
            vectors,
            model,
            client,
            top_k=args.k,
            retriever=args.retriever,
        )
        u = res["usage"]
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answerable": item.get("answerable", True),
                "refused": res["refused"],
                "citations": [rag.format_citation(c) for c in res["citations"]],
                "answer": res["answer"],
                "input_tokens": u["input_tokens"],
                "cached_input_tokens": u["cached_input_tokens"],
                "output_tokens": u["output_tokens"],
                "total_tokens": u["total_tokens"],
                "cost_usd": u["cost_usd"],
            }
        )

    n = len(rows)
    if n == 0:
        sys.exit("No questions evaluated.")

    avg_in = sum(r["input_tokens"] for r in rows) / n
    avg_cached = sum(r["cached_input_tokens"] for r in rows) / n
    avg_out = sum(r["output_tokens"] for r in rows) / n
    avg_total = sum(r["total_tokens"] for r in rows) / n
    total_cost = sum(r["cost_usd"] for r in rows)
    avg_cost = total_cost / n

    print(f"Model: {rag.LLM_MODEL} | Retriever: {args.retriever} | Top-k: {args.k}")
    print(
        f"Pricing (USD / 1M tokens): input=${rag.INPUT_PRICE_PER_M:.2f}, "
        f"cached_input=${rag.CACHED_INPUT_PRICE_PER_M:.2f}, output=${rag.OUTPUT_PRICE_PER_M:.2f}"
    )
    print()
    print(f"| {'ID':<4} | {'In Tok':>7} | {'Cached':>7} | {'Out Tok':>7} | {'Total':>7} | {'Cost (USD)':>12} | {'Refused':<7} |")
    print(f"|{'-'*6}|{'-'*9}|{'-'*9}|{'-'*9}|{'-'*9}|{'-'*14}|{'-'*9}|")
    for r in rows:
        print(
            f"| {r['id']:<4} | {r['input_tokens']:>7} | {r['cached_input_tokens']:>7} | "
            f"{r['output_tokens']:>7} | {r['total_tokens']:>7} | ${r['cost_usd']:>11.6f} | {str(r['refused']):<7} |"
        )
    print(f"|{'-'*6}|{'-'*9}|{'-'*9}|{'-'*9}|{'-'*9}|{'-'*14}|{'-'*9}|")
    print(
        f"| {'AVG':<4} | {avg_in:>7.1f} | {avg_cached:>7.1f} | {avg_out:>7.1f} | "
        f"{avg_total:>7.1f} | ${avg_cost:>11.6f} | {'-':<7} |"
    )
    print(f"\nTotal cost for {n} questions: ${total_cost:.6f} USD")
    print(f"Average cost per answer:      ${avg_cost:.6f} USD")
    print(f"Cost per 1,000 answers:       ${avg_cost * 1000:.4f} USD")

    report = {
        "model": rag.LLM_MODEL,
        "retriever": args.retriever,
        "top_k": args.k,
        "pricing_per_million_usd": {
            "input": rag.INPUT_PRICE_PER_M,
            "cached_input": rag.CACHED_INPUT_PRICE_PER_M,
            "output": rag.OUTPUT_PRICE_PER_M,
            "source": "https://groq.com/pricing",
        },
        "question_count": n,
        "averages": {
            "input_tokens": round(avg_in, 2),
            "cached_input_tokens": round(avg_cached, 2),
            "output_tokens": round(avg_out, 2),
            "total_tokens": round(avg_total, 2),
            "cost_usd": round(avg_cost, 8),
        },
        "total_cost_usd": round(total_cost, 8),
        "rows": rows,
    }
    COST_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved cost report to {COST_PATH.name}")


if __name__ == "__main__":
    main()
