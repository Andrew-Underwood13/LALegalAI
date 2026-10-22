from __future__ import annotations

import argparse
import json
import uuid
from collections.abc import Iterator
from typing import Any

from .postgres_store import EMBEDDING_DIMENSION, connect, store_embeddings
from .vector_index import DEFAULT_MAX_SEQUENCE_LENGTH, DEFAULT_MODEL, load_model


def embedding_document(context: str, text: str) -> str:
    return f"{context}\n\n{text}" if context else text


def pending_batches(
    connection: Any, model_name: str, batch_size: int
) -> Iterator[list[tuple[str, str]]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    while True:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT chunk_id, context, text FROM legal_chunks "
                "WHERE embedding IS NULL OR embedding_model IS DISTINCT FROM %s "
                "ORDER BY vector_id LIMIT %s",
                (model_name, batch_size),
            )
            rows = cursor.fetchall()
        if not rows:
            break
        yield [
            (str(chunk_id), embedding_document(str(context), str(text)))
            for chunk_id, context, text in rows
        ]


def corpus_state(connection: Any, model_name: str) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT chunks_sha256, chunk_count FROM corpus_versions "
            "ORDER BY loaded_at DESC LIMIT 1"
        )
        row = cursor.fetchone()
        if row is None:
            raise ValueError("No corpus has been loaded into PostgreSQL")
        cursor.execute(
            "SELECT count(*) FROM legal_chunks "
            "WHERE embedding IS NULL OR embedding_model IS DISTINCT FROM %s",
            (model_name,),
        )
        remaining = int(cursor.fetchone()[0])
    return {
        "chunks_sha256": str(row[0]),
        "chunk_count": int(row[1]),
        "remaining": remaining,
    }


def set_run_status(
    connection: Any,
    run_id: uuid.UUID,
    status: str,
    embedded_chunks: int,
    error_message: str | None = None,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            "UPDATE embedding_runs SET status = %s, embedded_chunks = %s, "
            "updated_at = now(), error_message = %s WHERE run_id = %s",
            (status, embedded_chunks, error_message, run_id),
        )
    connection.commit()


def run_embedding_job(
    connection: Any,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 16,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    device: str | None = None,
    maximum_batches: int | None = None,
) -> dict[str, Any]:
    state = corpus_state(connection, model_name)
    run_id = uuid.uuid4()
    with connection.cursor() as cursor:
        cursor.execute(
            "INSERT INTO embedding_runs (run_id, model_name, chunks_sha256, "
            "expected_chunks, status) VALUES (%s, %s, %s, %s, 'running')",
            (run_id, model_name, state["chunks_sha256"], state["remaining"]),
        )
    connection.commit()
    if state["remaining"] == 0:
        set_run_status(connection, run_id, "complete", 0)
        return {"run_id": str(run_id), "embedded_chunks": 0, "remaining_chunks": 0}

    model = load_model(model_name, max_sequence_length, device)
    embedded = 0
    try:
        for batch_number, batch in enumerate(
            pending_batches(connection, model_name, batch_size), 1
        ):
            if maximum_batches is not None and batch_number > maximum_batches:
                break
            chunk_ids = [item[0] for item in batch]
            documents = [item[1] for item in batch]
            vectors = model.encode(
                documents,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            if vectors.ndim != 2 or vectors.shape != (len(batch), EMBEDDING_DIMENSION):
                raise RuntimeError(f"Unexpected embedding shape: {vectors.shape}")
            store_embeddings(
                connection,
                zip(chunk_ids, vectors, strict=True),
                model_name,
                batch_size=len(batch),
            )
            embedded += len(batch)
            set_run_status(connection, run_id, "running", embedded)
            print(
                f"Embedded {embedded:,} / {state['remaining']:,} pending chunks",
                flush=True,
            )
    except Exception as error:
        connection.rollback()
        set_run_status(connection, run_id, "failed", embedded, str(error)[:2000])
        raise

    remaining = corpus_state(connection, model_name)["remaining"]
    final_status = "complete" if remaining == 0 else "partial"
    message = None if remaining == 0 else "Stopped before all pending chunks were embedded"
    set_run_status(connection, run_id, final_status, embedded, message)
    return {
        "run_id": str(run_id),
        "embedded_chunks": embedded,
        "remaining_chunks": remaining,
        "status": final_status,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumably embed legal chunks directly into PostgreSQL/pgvector."
    )
    parser.add_argument("--database-url")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-sequence-length", type=int, default=DEFAULT_MAX_SEQUENCE_LENGTH)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument(
        "--maximum-batches",
        type=int,
        help="Stop after this many batches for a smoke test; the next run resumes.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with connect(args.database_url) as connection:
        result = run_embedding_job(
            connection,
            model_name=args.model,
            batch_size=args.batch_size,
            max_sequence_length=args.max_sequence_length,
            device=args.device,
            maximum_batches=args.maximum_batches,
        )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in {"complete", "partial"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
