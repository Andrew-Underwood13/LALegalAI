"""Lexical-dense legal retrieval combined with reciprocal-rank fusion."""

from __future__ import annotations

import argparse
import json
import sqlite3
import textwrap
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

from .legal_references import expand_results_with_references
from .retrieval_index import DEFAULT_INDEX, lexical_search
from .vector_index import (
    DEFAULT_MANIFEST,
    DEFAULT_MODEL,
    DEFAULT_VECTOR_INDEX,
    encode_query,
    load_dependencies,
    load_model,
)


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]], rank_constant: int = 60
) -> dict[int, float]:
    """Combine ranked ID lists without requiring comparable raw score scales."""
    scores: dict[int, float] = defaultdict(float)
    for ranked_ids in ranked_lists:
        for rank, vector_id in enumerate(ranked_ids, 1):
            scores[vector_id] += 1.0 / (rank_constant + rank)
    return dict(scores)


def rows_by_vector_id(
    connection: sqlite3.Connection, vector_ids: list[int]
) -> dict[int, dict[str, Any]]:
    """Load chunk metadata for vector IDs while preserving ID-based lookup."""
    if not vector_ids:
        return {}
    connection.row_factory = sqlite3.Row
    placeholders = ",".join("?" for _ in vector_ids)
    rows = connection.execute(
        f"SELECT * FROM chunks WHERE vector_id IN ({placeholders})", vector_ids
    ).fetchall()
    return {int(row["vector_id"]): dict(row) for row in rows}


def dense_search(model: Any, index: Any, query: str, limit: int) -> list[tuple[int, float]]:
    """Embed a query and return the nearest FAISS vector IDs with similarity scores."""
    query_vector = encode_query(model, query)
    scores, positions = index.search(query_vector, limit)
    return [
        (int(position) + 1, float(score))
        for position, score in zip(positions[0], scores[0], strict=True)
        if position >= 0
    ]


def hybrid_search(
    connection: sqlite3.Connection,
    model: Any,
    vector_index: Any,
    query: str,
    candidate_limit: int = 50,
    result_limit: int = 10,
) -> list[dict[str, Any]]:
    """Fuse BM25 and dense rankings and reconstruct complete ranked chunk records."""
    lexical = lexical_search(connection, query, candidate_limit)
    lexical_ids = [int(result["vector_id"]) for result in lexical]
    dense = dense_search(model, vector_index, query, candidate_limit)
    dense_ids = [vector_id for vector_id, _ in dense]
    fused = reciprocal_rank_fusion([lexical_ids, dense_ids])
    ranked_ids = sorted(fused, key=fused.get, reverse=True)[:result_limit]
    records = rows_by_vector_id(connection, ranked_ids)
    dense_scores = dict(dense)
    lexical_ranks = {vector_id: rank for rank, vector_id in enumerate(lexical_ids, 1)}
    dense_ranks = {vector_id: rank for rank, vector_id in enumerate(dense_ids, 1)}
    results: list[dict[str, Any]] = []
    for vector_id in ranked_ids:
        record = records[vector_id]
        record.update(
            {
                "rrf_score": fused[vector_id],
                "lexical_rank": lexical_ranks.get(vector_id),
                "dense_rank": dense_ranks.get(vector_id),
                "dense_score": dense_scores.get(vector_id),
            }
        )
        results.append(record)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local hybrid legal retrieval.")
    parser.add_argument("query")
    parser.add_argument("--lexical-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--vector-index", type=Path, default=DEFAULT_VECTOR_INDEX)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--candidates", type=int, default=50)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--expand-references", action="store_true")
    parser.add_argument("--reference-limit", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.manifest.is_file() or not args.vector_index.is_file():
        raise FileNotFoundError("Vector index is missing. Build it first with vector_index.py")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("limited_smoke_index"):
        raise ValueError("The selected vector index is a limited smoke-test index")

    faiss, _, _ = load_dependencies()
    vector_index = faiss.read_index(str(args.vector_index.resolve()))
    model = load_model(
        str(manifest.get("model") or DEFAULT_MODEL),
        int(manifest["max_sequence_length"]),
        args.device,
    )
    with closing(
        sqlite3.connect(f"file:{args.lexical_index.resolve()}?mode=ro", uri=True)
    ) as connection:
        lexical_metadata = {
            row[0]: json.loads(row[1])
            for row in connection.execute("SELECT key, value FROM index_metadata")
        }
        chunk_count = int(connection.execute("SELECT count(*) FROM chunks").fetchone()[0])
        if manifest.get("source_chunks_sha256") != lexical_metadata.get("chunks_sha256"):
            raise ValueError("The vector and lexical indexes were built from different chunk files")
        if vector_index.ntotal != chunk_count:
            raise ValueError(
                f"Vector/metadata count mismatch: {vector_index.ntotal} vectors, "
                f"{chunk_count} metadata rows"
            )
        results = hybrid_search(
            connection, model, vector_index, args.query, args.candidates, args.limit
        )
        for result in results:
            result["retrieval_origin"] = "hybrid"
        if args.expand_references:
            results.extend(
                expand_results_with_references(
                    connection, results, max_expanded_results=args.reference_limit
                )
            )

    for rank, result in enumerate(results, 1):
        heading = result["section_heading"] or "(no heading)"
        preview = textwrap.shorten(
            " ".join(result["text"].split()), width=260, placeholder=" ..."
        )
        print(f"{rank}. {result['citation']} - {heading}")
        if result.get("retrieval_origin") == "cross_reference":
            print(
                f"   linked from {result.get('referenced_by_citation') or 'retrieved provision'}"
            )
        else:
            print(
                f"   RRF: {result['rrf_score']:.5f}  "
                f"BM25 rank: {result['lexical_rank'] or '-'}  "
                f"dense rank: {result['dense_rank'] or '-'}"
            )
        print(f"   {preview}")
        print(f"   {result['source_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
