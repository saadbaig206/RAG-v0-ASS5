"""CLI entry point for asking grounded questions over the Harbourview University documents."""

from __future__ import annotations

import argparse
import sys

import rag


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask questions about Harbourview University documents using RAG from scratch."
    )
    parser.add_argument("question", nargs="?", help='Question to ask, e.g. "What is the attendance policy?"')
    parser.add_argument("--rebuild", action="store_true", help="Rebuild index.json from documents/ (including PDFs).")
    parser.add_argument("--k", type=int, default=rag.TOP_K, help=f"Number of chunks to retrieve (default: {rag.TOP_K}).")
    parser.add_argument(
        "--retriever",
        choices=["dense", "bm25", "hybrid"],
        default=rag.DEFAULT_RETRIEVER,
        help=f"Retriever method (default: {rag.DEFAULT_RETRIEVER}).",
    )
    args = parser.parse_args()

    if not args.rebuild and not args.question:
        parser.error('Provide a question or use --rebuild. Example: uv run ask.py "What is the attendance policy?"')

    try:
        model = rag.load_embedding_model()
        records, vectors = rag.load_index(model, force_rebuild=args.rebuild)

        if not args.question:
            return

        client = rag.create_llm_client()
        result = rag.answer_question(
            args.question,
            records,
            vectors,
            model,
            client,
            top_k=args.k,
            retriever=args.retriever,
        )

        print(f"Answer: {result['answer']}")
        if result["citations"]:
            print("Citations:")
            for item in result["citations"]:
                print(f"- {rag.format_citation(item)}")
        else:
            print("Citations: None")

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
