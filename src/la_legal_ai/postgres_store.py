from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from .legal_references import extract_references, resolve_reference_citation
from .paths import MIGRATIONS_DIR
from .retrieval_index import CHUNK_COLUMNS, DEFAULT_CHUNKS, normalized_chunk, stream_chunks


DEFAULT_MIGRATIONS = MIGRATIONS_DIR
DATABASE_URL_ENV = "LA_LEGAL_DATABASE_URL"
EMBEDDING_DIMENSION = 1024


def require_database_url(value: str | None = None) -> str:
    database_url = value or os.environ.get(DATABASE_URL_ENV, "")
    if not database_url.strip():
        raise ValueError(
            f"Set {DATABASE_URL_ENV} to a PostgreSQL connection URL. "
            "Keep the real value in .env; never commit it."
        )
    return database_url


def connect(database_url: str | None = None) -> Any:
    try:
        import psycopg
    except ImportError as error:
        raise RuntimeError(
            "PostgreSQL support is not installed. Install requirements/postgres.txt."
        ) from error
    return psycopg.connect(require_database_url(database_url))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def migration_files(directory: Path = DEFAULT_MIGRATIONS) -> list[Path]:
    return sorted(directory.glob("[0-9][0-9][0-9]_*.sql"))


def apply_migrations(connection: Any, directory: Path = DEFAULT_MIGRATIONS) -> list[str]:
    applied: list[str] = []
    with connection.cursor() as cursor:
        cursor.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
        )
        cursor.execute("SELECT version FROM schema_migrations")
        existing = {row[0] for row in cursor.fetchall()}
        for path in migration_files(directory):
            if path.name in existing:
                continue
            cursor.execute(path.read_text(encoding="utf-8"))
            cursor.execute(
                "INSERT INTO schema_migrations(version) VALUES (%s)", (path.name,)
            )
            applied.append(path.name)
    connection.commit()
    return applied


def _chunk_dict(record: dict[str, Any], line_number: int) -> dict[str, Any]:
    values = normalized_chunk(record, line_number)
    return dict(zip(CHUNK_COLUMNS, values, strict=True))


def chunk_batches(path: Path, batch_size: int = 1000) -> Iterator[list[dict[str, Any]]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    batch: list[dict[str, Any]] = []
    for line_number, record in stream_chunks(path):
        batch.append(_chunk_dict(record, line_number))
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def load_chunks(
    connection: Any, chunks_path: Path = DEFAULT_CHUNKS, batch_size: int = 1000
) -> dict[str, Any]:
    chunks_path = chunks_path.resolve()
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Chunk file not found: {chunks_path}")
    chunks_hash = file_sha256(chunks_path)
    columns = ", ".join(CHUNK_COLUMNS)
    placeholders = ", ".join(f"%({column})s" for column in CHUNK_COLUMNS)
    updates = ", ".join(
        f"{column} = EXCLUDED.{column}"
        for column in CHUNK_COLUMNS
        if column != "chunk_id"
    )
    insert_sql = (
        f"INSERT INTO legal_chunks ({columns}) VALUES ({placeholders}) "
        f"ON CONFLICT (chunk_id) DO UPDATE SET {updates}, "
        "embedding = CASE WHEN legal_chunks.text_hash = EXCLUDED.text_hash "
        "THEN legal_chunks.embedding ELSE NULL END, "
        "embedding_model = CASE WHEN legal_chunks.text_hash = EXCLUDED.text_hash "
        "THEN legal_chunks.embedding_model ELSE NULL END, "
        "embedded_at = CASE WHEN legal_chunks.text_hash = EXCLUDED.text_hash "
        "THEN legal_chunks.embedded_at ELSE NULL END"
    )

    inserted = 0
    with connection.cursor() as cursor:
        cursor.execute(
            "CREATE TEMP TABLE incoming_chunk_ids(chunk_id TEXT PRIMARY KEY) ON COMMIT DROP"
        )
        for batch in chunk_batches(chunks_path, batch_size):
            cursor.executemany(insert_sql, batch)
            cursor.executemany(
                "INSERT INTO incoming_chunk_ids(chunk_id) VALUES (%s)",
                ((record["chunk_id"],) for record in batch),
            )
            inserted += len(batch)
        if inserted == 0:
            raise ValueError("No retrieval-eligible chunks were found")
        cursor.execute(
            "DELETE FROM legal_chunks WHERE NOT EXISTS ("
            "SELECT 1 FROM incoming_chunk_ids i WHERE i.chunk_id = legal_chunks.chunk_id)"
        )
        cursor.execute(
            "INSERT INTO corpus_versions(chunks_sha256, source_path, chunk_count) "
            "VALUES (%s, %s, %s) ON CONFLICT (chunks_sha256) DO UPDATE SET "
            "source_path = EXCLUDED.source_path, chunk_count = EXCLUDED.chunk_count, "
            "loaded_at = now()",
            (chunks_hash, str(chunks_path), inserted),
        )
        cursor.execute("SELECT count(*) FROM legal_chunks")
        stored_count = int(cursor.fetchone()[0])
    if stored_count != inserted:
        connection.rollback()
        raise RuntimeError(
            f"PostgreSQL load validation failed: expected {inserted}, stored {stored_count}"
        )
    connection.commit()
    return {
        "chunks_sha256": chunks_hash,
        "retrieval_eligible_chunks": inserted,
        "stored_chunks": stored_count,
    }


def load_cross_references(
    connection: Any, chunks_path: Path = DEFAULT_CHUNKS, batch_size: int = 1000
) -> dict[str, int]:
    with connection.cursor() as cursor:
        cursor.execute("SELECT DISTINCT citation FROM legal_chunks WHERE citation <> ''")
        known_citations = {str(row[0]) for row in cursor.fetchall()}
    references: list[tuple[Any, ...]] = []
    for line_number, record in stream_chunks(chunks_path.resolve()):
        chunk = _chunk_dict(record, line_number)
        for reference in extract_references(chunk["text"]):
            target = resolve_reference_citation(reference.citation, known_citations)
            references.append(
                (
                    chunk["chunk_id"],
                    target or reference.citation,
                    reference.reference_type,
                    reference.raw_reference,
                    reference.start_char,
                    reference.end_char,
                )
            )

    with connection.cursor() as cursor:
        cursor.execute("DELETE FROM legal_cross_references")
        insert_sql = (
            "INSERT INTO legal_cross_references (source_chunk_id, target_citation, "
            "reference_type, raw_reference, start_offset, end_offset) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING"
        )
        for offset in range(0, len(references), batch_size):
            cursor.executemany(insert_sql, references[offset : offset + batch_size])
        cursor.execute(
            "UPDATE legal_cross_references r SET target_chunk_id = target.chunk_id "
            "FROM (SELECT DISTINCT ON (citation) citation, chunk_id FROM legal_chunks "
            "ORDER BY citation, chunk_index) target "
            "WHERE target.citation = r.target_citation"
        )
        cursor.execute("SELECT count(*) FROM legal_cross_references")
        stored = int(cursor.fetchone()[0])
        cursor.execute(
            "SELECT count(*) FROM legal_cross_references WHERE target_chunk_id IS NOT NULL"
        )
        resolved = int(cursor.fetchone()[0])
    connection.commit()
    return {"stored_references": stored, "resolved_references": resolved}


def vector_literal(values: Sequence[float]) -> str:
    if len(values) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} embedding values, received {len(values)}"
        )
    return "[" + ",".join(format(float(value), ".9g") for value in values) + "]"


def store_embeddings(
    connection: Any,
    rows: Iterable[tuple[str, Sequence[float]]],
    model_name: str,
    batch_size: int = 250,
) -> int:
    pending: list[tuple[str, str, str]] = []
    written = 0
    sql = (
        "UPDATE legal_chunks SET embedding = %s::vector, embedding_model = %s, "
        "embedded_at = now() WHERE chunk_id = %s"
    )
    with connection.cursor() as cursor:
        for chunk_id, embedding in rows:
            pending.append((vector_literal(embedding), model_name, chunk_id))
            if len(pending) == batch_size:
                cursor.executemany(sql, pending)
                written += len(pending)
                pending = []
        if pending:
            cursor.executemany(sql, pending)
            written += len(pending)
    connection.commit()
    return written


def semantic_search(
    connection: Any, query_embedding: Sequence[float], limit: int = 10
) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError("limit must be at least 1")
    query_vector = vector_literal(query_embedding)
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT chunk_id, citation, section_heading, corpus, context, text, source_url, "
            "1 - (embedding <=> %s::vector) AS cosine_similarity "
            "FROM legal_chunks WHERE embedding IS NOT NULL "
            "ORDER BY embedding <=> %s::vector LIMIT %s",
            (query_vector, query_vector, limit),
        )
        columns = [description.name for description in cursor.description]
        return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]


def status(connection: Any) -> dict[str, int]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT count(*), count(embedding), count(*) - count(embedding) FROM legal_chunks"
        )
        total, embedded, remaining = (int(value) for value in cursor.fetchone())
        cursor.execute("SELECT count(*) FROM legal_cross_references")
        references = int(cursor.fetchone()[0])
    return {
        "chunks": total,
        "embedded_chunks": embedded,
        "remaining_chunks": remaining,
        "cross_references": references,
    }
