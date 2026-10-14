from __future__ import annotations

import argparse
import sqlite3
import textwrap
from contextlib import closing
from pathlib import Path

from retrieval_index import DEFAULT_INDEX, lexical_search


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search the local Louisiana legal BM25 index.")
    parser.add_argument("query", help="Question, phrase, or citation to search for")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--limit", type=int, default=10)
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

    if not results:
        print("No lexical matches found.")
        return 0

    for rank, result in enumerate(results, 1):
        heading = result["section_heading"] or "(no heading)"
        score = -float(result["bm25_score"])
        print(f"{rank}. {result['citation']} - {heading}")
        print(f"   corpus: {result['corpus']}  BM25 relevance: {score:.4f}")
        print(f"   {result_preview(result['text'])}")
        print(f"   {result['source_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
