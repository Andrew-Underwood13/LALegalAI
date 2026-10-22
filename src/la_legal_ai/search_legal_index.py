from __future__ import annotations

import argparse
import sqlite3
import textwrap
from contextlib import closing
from pathlib import Path

from .legal_references import expand_results_with_references
from .retrieval_index import DEFAULT_INDEX, lexical_search


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search the local Louisiana legal BM25 index.")
    parser.add_argument("query", help="Question, phrase, or citation to search for")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--expand-references",
        action="store_true",
        help="Append provisions directly cited by the lexical results.",
    )
    parser.add_argument("--reference-limit", type=int, default=20)
    return parser.parse_args()


def result_preview(text: str, width: int = 260) -> str:
    return textwrap.shorten(" ".join(text.split()), width=width, placeholder=" ...")


def main() -> int:
    args = parse_args()
    if not args.index.is_file():
        raise FileNotFoundError(
            f"Retrieval index not found: {args.index}\n"
            "Build it first with: python retrieval_index.py"
        )

    with closing(sqlite3.connect(f"file:{args.index.resolve()}?mode=ro", uri=True)) as connection:
        results = lexical_search(connection, args.query, args.limit)
        for result in results:
            result["retrieval_origin"] = "lexical"
        if args.expand_references:
            results.extend(
                expand_results_with_references(
                    connection, results, max_expanded_results=args.reference_limit
                )
            )

    if not results:
        print("No lexical matches found.")
        return 0

    for rank, result in enumerate(results, 1):
        heading = result["section_heading"] or "(no heading)"
        score = -float(result.get("bm25_score", 0.0))
        print(f"{rank}. {result['citation']} - {heading}")
        origin = result.get("retrieval_origin", "lexical")
        score_text = f"  BM25 relevance: {score:.4f}" if origin == "lexical" else ""
        print(f"   corpus: {result['corpus']}  origin: {origin}{score_text}")
        print(f"   {result_preview(result['text'])}")
        print(f"   {result['source_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
