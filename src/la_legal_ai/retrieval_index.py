"""Build and query the SQLite chunk metadata, BM25, and reference index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .legal_references import populate_reference_graph
from .paths import DATA_DIR, INDEXES_DIR, REPORTS_DIR


SCHEMA_VERSION = 1
DEFAULT_CHUNKS = DATA_DIR / "chunks" / "legal_chunks.jsonl"
DEFAULT_INDEX = INDEXES_DIR / "retrieval.sqlite3"
DEFAULT_REFERENCE_REPORT = REPORTS_DIR / "reference-graph" / "reference_graph_manifest.json"
QUERY_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)

CHUNK_COLUMNS = (
    "chunk_id",
    "parent_record_id",
    "parent_text_hash",
    "corpus",
    "unit_type",
    "citation",
    "title_number",
    "article",
    "part",
    "chapter",
    "subchapter",
    "section",
    "section_heading",
    "source_url",
    "chunk_index",
    "chunk_count",
    "estimated_tokens",
    "context",
    "text",
    "text_hash",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stream_chunks(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield validated JSONL chunk objects with their source line numbers."""
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on {path}:{line_number}: {error}") from error
            if record.get("retrieval_eligible") is True:
                yield line_number, record


def normalized_chunk(record: dict[str, Any], line_number: int) -> tuple[Any, ...]:
    """Validate and flatten one retrieval-eligible chunk for SQLite insertion."""
    missing = [key for key in CHUNK_COLUMNS if key not in record]
    if missing:
        raise ValueError(f"Chunk line {line_number} is missing fields: {', '.join(missing)}")

    text = str(record["text"])
    expected_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if record["text_hash"] != expected_hash:
        raise ValueError(f"Chunk line {line_number} has an invalid text_hash")

    values: list[Any] = []
    for key in CHUNK_COLUMNS:
        value = record[key]
        if key in {"chunk_index", "chunk_count", "estimated_tokens"}:
            value = int(value)
        elif value is None:
            value = ""
        else:
            value = str(value)
        values.append(value)
    return tuple(values)


def create_schema(connection: sqlite3.Connection) -> None:
    """Create chunk metadata, FTS5, and build-metadata tables in SQLite."""
    connection.executescript(
        """
        CREATE TABLE index_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE chunks (
            vector_id INTEGER PRIMARY KEY,
            chunk_id TEXT NOT NULL UNIQUE,
            parent_record_id TEXT NOT NULL,
            parent_text_hash TEXT NOT NULL,
            corpus TEXT NOT NULL,
            unit_type TEXT NOT NULL,
            citation TEXT NOT NULL,
            title_number TEXT NOT NULL,
            article TEXT NOT NULL,
            part TEXT NOT NULL,
            chapter TEXT NOT NULL,
            subchapter TEXT NOT NULL,
            section TEXT NOT NULL,
            section_heading TEXT NOT NULL,
            source_url TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL,
            estimated_tokens INTEGER NOT NULL,
            context TEXT NOT NULL,
            text TEXT NOT NULL,
            text_hash TEXT NOT NULL
        );

        CREATE INDEX chunks_parent_record_id_idx ON chunks(parent_record_id);
        CREATE INDEX chunks_corpus_idx ON chunks(corpus);
        CREATE INDEX chunks_citation_idx ON chunks(citation);

        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            citation,
            context,
            text,
            content='chunks',
            content_rowid='vector_id',
            tokenize='unicode61 remove_diacritics 2'
        );
        """
    )
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def batched(
    records: Iterable[tuple[int, dict[str, Any]]], size: int = 1000
) -> Iterator[list[tuple[Any, ...]]]:
    batch: list[tuple[Any, ...]] = []
    for line_number, record in records:
        batch.append(normalized_chunk(record, line_number))
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def build_index(
    chunks_path: Path, output_path: Path, reference_report: Path | None = None
) -> dict[str, Any]:
    """Atomically build BM25 metadata and legal-reference indexes from chunk JSONL."""
    chunks_path = chunks_path.resolve()
    output_path = output_path.resolve()
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Chunk file not found: {chunks_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f"{output_path.name}.tmp")
    temporary_path.unlink(missing_ok=True)

    chunk_hash = file_sha256(chunks_path)
    inserted = 0
    connection = sqlite3.connect(temporary_path)
    try:
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute("PRAGMA temp_store = MEMORY")
        create_schema(connection)

        placeholders = ", ".join("?" for _ in CHUNK_COLUMNS)
        columns = ", ".join(CHUNK_COLUMNS)
        insert_sql = f"INSERT INTO chunks ({columns}) VALUES ({placeholders})"
        for batch in batched(stream_chunks(chunks_path)):
            try:
                connection.executemany(insert_sql, batch)
            except sqlite3.IntegrityError as error:
                raise ValueError(f"Duplicate or invalid chunk in {chunks_path}: {error}") from error
            inserted += len(batch)

        if inserted == 0:
            raise ValueError("No retrieval-eligible chunks were found")

        connection.execute(
            "INSERT INTO chunks_fts(rowid, citation, context, text) "
            "SELECT vector_id, citation, context, text FROM chunks"
        )
        reference_stats = populate_reference_graph(connection)
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "chunks_path": str(chunks_path),
            "chunks_sha256": chunk_hash,
            "retrieval_eligible_chunks": inserted,
            "lexical_engine": "SQLite FTS5 BM25",
            "citation_weight": 8.0,
            "context_weight": 3.0,
            "text_weight": 1.0,
            "reference_graph_schema_version": reference_stats["schema_version"],
            "cross_references": reference_stats["stored_references"],
        }
        connection.executemany(
            "INSERT INTO index_metadata(key, value) VALUES (?, ?)",
            ((key, json.dumps(value, ensure_ascii=True)) for key, value in metadata.items()),
        )
        connection.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
        connection.commit()

        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        fts_count = connection.execute("SELECT count(*) FROM chunks_fts").fetchone()[0]
        if integrity != "ok" or fts_count != inserted:
            raise RuntimeError(
                f"Index validation failed: integrity={integrity!r}, "
                f"chunks={inserted}, fts_rows={fts_count}"
            )
    except Exception:
        connection.close()
        temporary_path.unlink(missing_ok=True)
        raise
    else:
        connection.close()

    os.replace(temporary_path, output_path)
    result = {
        "output_path": str(output_path),
        "output_bytes": output_path.stat().st_size,
        "chunks_sha256": chunk_hash,
        "retrieval_eligible_chunks": inserted,
        "reference_graph": reference_stats,
    }
    if reference_report is not None:
        reference_report = reference_report.resolve()
        reference_report.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "status": "passed",
            "chunks_sha256": chunk_hash,
            **reference_stats,
        }
        temporary_report = reference_report.with_name(f"{reference_report.name}.tmp")
        temporary_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary_report, reference_report)
    return result


def fts_query(query: str) -> str:
    """Convert user text into a safely quoted FTS5 disjunction."""
    tokens = QUERY_TOKEN_PATTERN.findall(query)
    if not tokens:
        raise ValueError("Search query contains no searchable words or numbers")
    return " OR ".join(f'"{token}"' for token in tokens)


def lexical_search(
    connection: sqlite3.Connection, query: str, limit: int = 10
) -> list[dict[str, Any]]:
    """Return BM25-ranked chunks with metadata for a natural-language query."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        """
        SELECT
            c.*,
            bm25(chunks_fts, 8.0, 3.0, 1.0) AS bm25_score
        FROM chunks_fts
        JOIN chunks AS c ON c.vector_id = chunks_fts.rowid
        WHERE chunks_fts MATCH ?
        ORDER BY bm25_score
        LIMIT ?
        """,
        (fts_query(query), limit),
    ).fetchall()
    return [dict(row) for row in rows]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a validated local BM25 and metadata index from legal chunks."
    )
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--reference-report", type=Path, default=DEFAULT_REFERENCE_REPORT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = build_index(args.chunks, args.output, args.reference_report)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
