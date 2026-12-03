"""Audit token lengths and build or query the FAISS semantic index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

from .paths import INDEXES_DIR, REPORTS_DIR
from .retrieval_index import DEFAULT_INDEX


DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_VECTOR_INDEX = INDEXES_DIR / "legal_vectors.faiss"
DEFAULT_MANIFEST = INDEXES_DIR / "legal_vectors.manifest.json"
DEFAULT_TOKEN_AUDIT = REPORTS_DIR / "retrieval-index" / "tokenizer_audit.json"
DEFAULT_MAX_SEQUENCE_LENGTH = 1536


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dependencies() -> tuple[Any, Any, Any]:
    try:
        import faiss
        import numpy
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Vector dependencies are not installed. Create the separate retrieval "
            "environment described in docs/PIPELINE_GUIDE.md and install requirements/retrieval.txt."
        ) from error
    return faiss, numpy, SentenceTransformer


def load_model(model_name: str, max_sequence_length: int, device: str | None = None) -> Any:
    """Load the configured embedding model on the requested compute device."""
    _, _, sentence_transformer = load_dependencies()
    kwargs: dict[str, Any] = {}
    if device:
        kwargs["device"] = device
    model = sentence_transformer(model_name, **kwargs)
    model.tokenizer.padding_side = "left"
    model.max_seq_length = max_sequence_length
    return model


def metadata(connection: sqlite3.Connection) -> dict[str, Any]:
    return {
        row[0]: json.loads(row[1])
        for row in connection.execute("SELECT key, value FROM index_metadata")
    }


def document_batches(
    connection: sqlite3.Connection, batch_size: int, limit: int | None = None
) -> Iterator[tuple[list[int], list[str]]]:
    """Stream indexed documents in deterministic vector-ID order."""
    sql = "SELECT vector_id, context, text FROM chunks ORDER BY vector_id"
    parameters: tuple[Any, ...] = ()
    if limit is not None:
        sql += " LIMIT ?"
        parameters = (limit,)
    cursor = connection.execute(sql, parameters)
    while rows := cursor.fetchmany(batch_size):
        yield (
            [int(row[0]) for row in rows],
            [f"{row[1]}\n\nLegal text:\n{row[2]}" for row in rows],
        )


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def audit_token_lengths(
    model: Any,
    connection: sqlite3.Connection,
    batch_size: int,
    max_sequence_length: int,
    limit: int | None = None,
) -> dict[str, Any]:
    """Measure corpus token lengths and report documents beyond the model limit."""
    lengths: list[int] = []
    lengths_by_id: list[tuple[int, int]] = []
    for vector_ids, documents in document_batches(connection, batch_size, limit):
        encoded = model.tokenizer(
            documents,
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_length=True,
        )
        batch_lengths = [int(value) for value in encoded["length"]]
        lengths.extend(batch_lengths)
        lengths_by_id.extend(zip(vector_ids, batch_lengths, strict=True))

    if not lengths:
        raise ValueError("The lexical index contains no documents to embed")
    result = {
        "documents": len(lengths),
        "minimum": min(lengths),
        "median": percentile(lengths, 0.5),
        "p90": percentile(lengths, 0.9),
        "p99": percentile(lengths, 0.99),
        "maximum": max(lengths),
        "max_sequence_length": max_sequence_length,
        "over_limit_count": sum(value > max_sequence_length for value in lengths),
    }
    longest = sorted(lengths_by_id, key=lambda item: item[1], reverse=True)[:10]
    longest_ids = [item[0] for item in longest]
    placeholders = ",".join("?" for _ in longest_ids)
    details = {
        int(row[0]): {"chunk_id": row[1], "citation": row[2]}
        for row in connection.execute(
            f"SELECT vector_id, chunk_id, citation FROM chunks "
            f"WHERE vector_id IN ({placeholders})",
            longest_ids,
        )
    }
    result["longest_documents"] = [
        {"vector_id": vector_id, "tokens": length, **details[vector_id]}
        for vector_id, length in longest
    ]
    return result


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def build_vector_index(
    lexical_index: Path,
    output_path: Path,
    manifest_path: Path,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 8,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    device: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Encode all indexed chunks, publish FAISS atomically, and record provenance."""
    faiss, numpy, _ = load_dependencies()
    lexical_index = lexical_index.resolve()
    output_path = output_path.resolve()
    manifest_path = manifest_path.resolve()
    if not lexical_index.is_file():
        raise FileNotFoundError(f"Lexical index not found: {lexical_index}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if max_sequence_length < 1:
        raise ValueError("max_sequence_length must be at least 1")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_index = output_path.with_name(f"{output_path.name}.tmp")
    temporary_index.unlink(missing_ok=True)

    model = load_model(model_name, max_sequence_length, device)
    with closing(sqlite3.connect(f"file:{lexical_index}?mode=ro", uri=True)) as connection:
        lexical_metadata = metadata(connection)
        total_chunks = int(
            connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
        )
        expected = min(total_chunks, limit) if limit is not None else total_chunks
        token_audit = audit_token_lengths(
            model, connection, max(1, batch_size * 4), max_sequence_length, limit
        )
        if token_audit["over_limit_count"]:
            raise ValueError(
                f"Tokenizer audit failed: {token_audit['over_limit_count']} documents exceed "
                f"{max_sequence_length} tokens; longest is {token_audit['maximum']}. "
                "Rerun chunking before building vectors."
            )

        vector_index = None
        encoded_count = 0
        expected_next_id = 1
        for vector_ids, documents in document_batches(connection, batch_size, limit):
            if vector_ids[0] != expected_next_id:
                raise RuntimeError(
                    f"Non-contiguous vector IDs: expected {expected_next_id}, got {vector_ids[0]}"
                )
            embeddings = model.encode(
                documents,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embeddings = numpy.asarray(embeddings, dtype="float32")
            if embeddings.ndim != 2 or embeddings.shape[0] != len(documents):
                raise RuntimeError(f"Unexpected embedding shape: {embeddings.shape}")
            if vector_index is None:
                vector_index = faiss.IndexFlatIP(int(embeddings.shape[1]))
            elif vector_index.d != embeddings.shape[1]:
                raise RuntimeError("Embedding dimension changed during indexing")
            vector_index.add(embeddings)
            encoded_count += len(documents)
            expected_next_id = vector_ids[-1] + 1
            if expected < 1000 or encoded_count % max(batch_size * 25, 1000) == 0:
                print(f"Embedded {encoded_count:,} / {expected:,} chunks", flush=True)

    if vector_index is None or encoded_count != expected:
        raise RuntimeError(f"Vector count mismatch: expected {expected}, built {encoded_count}")

    faiss.write_index(vector_index, str(temporary_index))
    verified = faiss.read_index(str(temporary_index))
    if verified.ntotal != expected or verified.d != vector_index.d:
        temporary_index.unlink(missing_ok=True)
        raise RuntimeError("Saved FAISS index failed count or dimension validation")
    os.replace(temporary_index, output_path)

    result = {
        "schema_version": 1,
        "model": model_name,
        "index_type": "FAISS IndexFlatIP",
        "similarity": "cosine via L2-normalized inner product",
        "embedding_dimension": int(vector_index.d),
        "vector_count": int(vector_index.ntotal),
        "lexical_index": str(lexical_index),
        "source_chunks_sha256": lexical_metadata.get("chunks_sha256"),
        "max_sequence_length": max_sequence_length,
        "token_audit": token_audit,
        "vector_index": str(output_path),
        "vector_index_bytes": output_path.stat().st_size,
        "vector_index_sha256": file_sha256(output_path),
        "limited_smoke_index": limit is not None,
    }
    atomic_json(manifest_path, result)
    return result


def encode_query(model: Any, query: str) -> Any:
    """Encode and normalize one query for cosine-distance FAISS search."""
    return model.encode(
        [query],
        prompt_name="query",
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def run_tokenizer_audit(
    lexical_index: Path,
    report_path: Path,
    model_name: str,
    batch_size: int,
    max_sequence_length: int,
    device: str | None,
) -> dict[str, Any]:
    """Run token-length validation without generating embeddings."""
    model = load_model(model_name, max_sequence_length, device)
    lexical_index = lexical_index.resolve()
    with closing(sqlite3.connect(f"file:{lexical_index}?mode=ro", uri=True)) as connection:
        lexical_metadata = metadata(connection)
        token_audit = audit_token_lengths(
            model, connection, max(1, batch_size * 4), max_sequence_length
        )
    result = {
        "schema_version": 1,
        "model": model_name,
        "source_chunks_sha256": lexical_metadata.get("chunks_sha256"),
        "token_audit": token_audit,
        "status": "pass" if token_audit["over_limit_count"] == 0 else "fail",
    }
    report_path = report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(report_path, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Qwen token lengths and build an exact local FAISS vector index."
    )
    parser.add_argument("--lexical-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output", type=Path, default=DEFAULT_VECTOR_INDEX)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--audit-report", type=Path, default=DEFAULT_TOKEN_AUDIT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-sequence-length", type=int, default=DEFAULT_MAX_SEQUENCE_LENGTH)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument(
        "--limit",
        type=int,
        help="Build only the first N vectors for a smoke test; do not use for production retrieval.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Audit every document with the model tokenizer without generating embeddings.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.audit_only:
        result = run_tokenizer_audit(
            lexical_index=args.lexical_index,
            report_path=args.audit_report,
            model_name=args.model,
            batch_size=args.batch_size,
            max_sequence_length=args.max_sequence_length,
            device=args.device,
        )
    else:
        result = build_vector_index(
            lexical_index=args.lexical_index,
            output_path=args.output,
            manifest_path=args.manifest,
            model_name=args.model,
            batch_size=args.batch_size,
            max_sequence_length=args.max_sequence_length,
            device=args.device,
            limit=args.limit,
        )
    print(json.dumps(result, indent=2))
    return 0 if result.get("status", "pass") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
