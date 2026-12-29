"""Evaluate retrieval Recall@5 on a golden set comparing v0 (dense) vs v1 (hybrid RRF)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import rag

RESULTS_PATH = rag.ROOT / "eval_results.json"


def _evaluate_targets(
    item: dict[str, Any],
    retrieved: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[int]]:
    """Match expected chunk IDs (preferred) or expected sources/pages against top-k retrieved chunks."""
    chunk_ids = item.get("expected_chunk_ids")
    found: list[str] = []
    missing: list[str] = []
    ranks: list[int] = []

    if chunk_ids:
        for cid in chunk_ids:
            rank = next((r for r, c in enumerate(retrieved, start=1) if c["chunk_id"] == cid), None)
            if rank is not None:
                found.append(cid)
                ranks.append(rank)
            else:
                missing.append(cid)
        return found, missing, ranks

    expected_sources = item.get("expected_sources", [])
    expected_pages = item.get("expected_pages", [])
    for src in expected_sources:
        rank = next(
            (
                r
                for r, c in enumerate(retrieved, start=1)
                if c["source"] == src and (not expected_pages or c.get("page") in expected_pages)
            ),
            None,
        )
        if rank is not None:
            found.append(src)
            ranks.append(rank)
        else:
            missing.append(src)
    return found, missing, ranks


def evaluate_run(
    label: str,
    retriever: str,
    questions: list[dict[str, Any]],
    records: list[dict[str, Any]],
    vectors: Any,
    model: Any,
    k: int = 5,
) -> dict[str, Any]:
    details = []
    by_type: dict[str, list[float]] = defaultdict(list)
    recall_sum = 0.0
    strict_hits = 0
    mrr_sum = 0.0

    for item in questions:
        retrieved = rag.retrieve(item["question"], records, vectors, model, top_k=k, retriever=retriever)
        found, missing, ranks = _evaluate_targets(item, retrieved)
        denom = max(len(found) + len(missing), 1)
        q_recall = len(found) / denom
        all_found = q_recall == 1.0
        first_rank = min(ranks) if ranks else None

        recall_sum += q_recall
        if all_found:
            strict_hits += 1
        if first_rank is not None:
            mrr_sum += 1.0 / first_rank

        qtype = item.get("type", "unknown")
        by_type[qtype].append(q_recall)
        details.append(
            {
                "id": item["id"],
                "type": qtype,
                "question": item["question"],
                "expected_chunk_ids": item.get("expected_chunk_ids", []),
                "expected_sources": item.get("expected_sources", []),
                "found": found,
                "missing": missing,
                "recall_at_k": round(q_recall, 4),
                "all_found": all_found,
                "first_rank": first_rank,
                "top_k_chunks": [
                    {
                        "chunk_id": c["chunk_id"],
                        "source": c["source"],
                        "page": c.get("page"),
                        "score": round(c["score"], 4),
                    }
                    for c in retrieved
                ],
            }
        )

    n = max(len(questions), 1)
    return {
        "label": label,
        "retriever": retriever,
        "k": k,
        "total_answerable": len(questions),
        "strict_all_chunk_hits": strict_hits,
        f"recall_at_{k}": round(recall_sum / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "by_type": {
            t: {"count": len(vals), "recall_at_k": round(sum(vals) / len(vals), 4)}
            for t, vals in sorted(by_type.items())
        },
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval Recall@5 on a golden JSON set.")
    parser.add_argument("--golden", default="golden.json", help="Path to golden JSON file (default: golden.json).")
    parser.add_argument("--k", type=int, default=5, help="Top-k cutoff for Recall@k (default: 5).")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild index.json before evaluating.")
    args = parser.parse_args()

    golden_path = Path(args.golden)
    if not golden_path.is_absolute():
        golden_path = rag.ROOT / golden_path
    golden_data = json.loads(golden_path.read_text(encoding="utf-8"))

    answerable = [q for q in golden_data if q.get("answerable", True)]
    must_refuse = [q for q in golden_data if not q.get("answerable", True)]

    model = rag.load_embedding_model()
    records, vectors = rag.load_index(model, force_rebuild=args.rebuild)

    type_counts: dict[str, int] = defaultdict(int)
    for q in golden_data:
        type_counts[q.get("type", "unknown")] += 1

    print(f"Golden set: {golden_path.name} ({len(golden_data)} total: {len(answerable)} answerable, {len(must_refuse)} must_refuse)")
    print("Question types:", ", ".join(f"{t}={c}" for t, c in sorted(type_counts.items())))
    print(f"Index: {len(records)} chunks | One change: v0 (dense cosine) -> v1 (hybrid dense + BM25 RRF)\n")

    runs = [
        evaluate_run("v0 (dense)", "dense", answerable, records, vectors, model, k=args.k),
        evaluate_run("v1 (hybrid)", "hybrid", answerable, records, vectors, model, k=args.k),
        evaluate_run("bm25 (diag)", "bm25", answerable, records, vectors, model, k=args.k),
    ]

    r_key = f"recall_at_{args.k}"
    print(f"| {'Run':<13} | {'All-Chunk Hits':<14} | {'Recall@' + str(args.k):<10} | {'MRR':<8} |")
    print(f"|{'-'*15}|{'-'*16}|{'-'*12}|{'-'*10}|")
    for r in runs:
        print(
            f"| {r['label']:<13} | {r['strict_all_chunk_hits']}/{r['total_answerable']:<12} | "
            f"{r[r_key]*100:>6.1f}%    | {r['mrr']:>6.4f}   |"
        )

    v0, v1 = runs[0], runs[1]
    print(f"\nRecall@{args.k} by question type (v0 dense vs v1 hybrid):")
    print(f"| {'Type':<12} | {'Count':>5} | {'v0 Recall@' + str(args.k):>12} | {'v1 Recall@' + str(args.k):>12} |")
    print(f"|{'-'*14}|{'-'*7}|{'-'*14}|{'-'*14}|")
    for qtype in sorted(v0["by_type"]):
        c = v0["by_type"][qtype]["count"]
        r0 = v0["by_type"][qtype]["recall_at_k"] * 100
        r1 = v1["by_type"][qtype]["recall_at_k"] * 100
        print(f"| {qtype:<12} | {c:>5} | {r0:>11.1f}% | {r1:>11.1f}% |")

    diffs = [
        (d0, d1)
        for d0, d1 in zip(v0["details"], v1["details"])
        if d0["recall_at_k"] != d1["recall_at_k"] or d0["first_rank"] != d1["first_rank"]
    ]
    print("\nPer-question differences (v0 vs v1):")
    if not diffs:
        print("None — v0 and v1 produced identical Recall@5 and first-hit ranks.")
    else:
        for d0, d1 in diffs:
            print(
                f"- {d0['id']} ({d0['type']}): "
                f"v0 recall={d0['recall_at_k']:.2f} rank={d0['first_rank']} missing={d0['missing']} | "
                f"v1 recall={d1['recall_at_k']:.2f} rank={d1['first_rank']} missing={d1['missing']}"
            )

    best = max(runs[:2], key=lambda s: (s[r_key], s["mrr"]))
    print(f"\nBest between v0 and v1: {best['label']} (Recall@{args.k}={best[r_key]*100:.1f}%, MRR={best['mrr']:.4f})")

    output = {
        "golden_file": golden_path.name,
        "k": args.k,
        "metric": f"chunk-level Recall@{args.k}",
        "change_v0_to_v1": "Retriever changed from dense cosine similarity (v0) to hybrid dense + BM25 Reciprocal Rank Fusion (v1).",
        "chunk_size": rag.CHUNK_SIZE,
        "chunk_overlap": rag.CHUNK_OVERLAP,
        "embed_model": rag.EMBED_MODEL,
        "total_chunks": len(records),
        "golden_total": len(golden_data),
        "golden_type_counts": dict(sorted(type_counts.items())),
        "answerable_count": len(answerable),
        "must_refuse_count": len(must_refuse),
        "best_run": best["label"],
        "summaries": [{k_name: v for k_name, v in r.items() if k_name != "details"} for r in runs],
        "v0_details": v0["details"],
        "v1_details": v1["details"],
    }
    RESULTS_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved evaluation report to {RESULTS_PATH.name}")


if __name__ == "__main__":
    main()
