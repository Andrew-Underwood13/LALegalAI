"""Extract, resolve, store, and expand Louisiana legal cross-references."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any


RS_PATTERN = re.compile(
    r"\b(?:La\.?\s*)?R\.?\s*S\.?\s*"
    r"(?P<title>\d+)\s*:\s*"
    r"(?P<section>\d+[0-9A-Za-z]*(?:[.\-][0-9A-Za-z]+)*)",
    re.IGNORECASE,
)
LAC_PATTERN = re.compile(
    r"\bLAC\s+(?P<title>\d+)\s*:\s*"
    r"(?P<part>[IVXLCDM]+)\."
    r"(?P<section>\d+[0-9A-Za-z]*(?:[.\-][0-9A-Za-z]+)*)",
    re.IGNORECASE,
)
CONSTITUTION_PATTERN = re.compile(
    r"\b(?:La\.?\s+Const(?:itution)?\.?\s+)?"
    r"(?:Article|Art\.?)\s+(?P<article>[IVXLCDM]+|\d+)\s*,?\s*"
    r"(?:Section|Sec\.?|§)\s*(?P<section>\d+[0-9A-Za-z]*(?:[.\-][0-9A-Za-z]+)*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LegalReference:
    """A normalized citation mention found inside a legal provision."""

    citation: str
    reference_type: str
    raw_reference: str
    start_char: int
    end_char: int


def roman_to_int(value: str) -> int:
    if value.isdecimal():
        return int(value)
    numerals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    previous = 0
    for character in reversed(value.upper()):
        current = numerals[character]
        total += -current if current < previous else current
        previous = max(previous, current)
    return total


def extract_references(text: str) -> list[LegalReference]:
    """Recognize supported constitutional, statutory, and administrative citations."""
    references: list[LegalReference] = []
    occupied: list[tuple[int, int]] = []

    def add(reference: LegalReference) -> None:
        if any(reference.start_char < end and reference.end_char > start for start, end in occupied):
            return
        references.append(reference)
        occupied.append((reference.start_char, reference.end_char))

    for match in RS_PATTERN.finditer(text):
        add(
            LegalReference(
                citation=f"RS {match.group('title')}:{match.group('section')}",
                reference_type="revised_statute",
                raw_reference=match.group(0),
                start_char=match.start(),
                end_char=match.end(),
            )
        )
    for match in LAC_PATTERN.finditer(text):
        add(
            LegalReference(
                citation=(
                    f"LAC {match.group('title')}:"
                    f"{match.group('part').upper()}.{match.group('section')}"
                ),
                reference_type="administrative_code",
                raw_reference=match.group(0),
                start_char=match.start(),
                end_char=match.end(),
            )
        )
    for match in CONSTITUTION_PATTERN.finditer(text):
        add(
            LegalReference(
                citation=(
                    f"CONST {roman_to_int(match.group('article'))} "
                    f"{match.group('section')}"
                ),
                reference_type="constitution",
                raw_reference=match.group(0),
                start_char=match.start(),
                end_char=match.end(),
            )
        )
    return sorted(references, key=lambda reference: (reference.start_char, reference.end_char))


def resolve_reference_citation(citation: str, known_citations: set[str]) -> str | None:
    """Map a citation mention to an indexed canonical citation when possible."""
    if citation in known_citations:
        return citation
    if citation.startswith("RS "):
        prefix, section = citation.split(":", 1)
        range_match = re.fullmatch(r"(.+\d)-(\d+(?:\.\d+)*)", section)
        if range_match:
            candidate = f"{prefix}:{range_match.group(1)}"
            if candidate in known_citations:
                return candidate
        parts = section.split(".")
        while len(parts) > 1:
            parts.pop()
            candidate = f"{prefix}:{'.'.join(parts)}"
            if candidate in known_citations:
                return candidate
    if citation.startswith("LAC "):
        parts = citation.split(".")
        while len(parts) > 2:
            parts.pop()
            candidate = ".".join(parts)
            if candidate in known_citations:
                return candidate
    return None


def create_reference_schema(connection: sqlite3.Connection) -> None:
    """Create the SQLite tables and indexes used by the reference graph."""
    connection.executescript(
        """
        DROP TABLE IF EXISTS cross_references;
        DROP TABLE IF EXISTS reference_graph_metadata;

        CREATE TABLE reference_graph_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE cross_references (
            reference_id INTEGER PRIMARY KEY,
            source_vector_id INTEGER NOT NULL,
            source_chunk_id TEXT NOT NULL,
            source_parent_record_id TEXT NOT NULL,
            source_citation TEXT NOT NULL,
            target_citation TEXT NOT NULL,
            reference_type TEXT NOT NULL,
            raw_reference TEXT NOT NULL,
            start_char INTEGER NOT NULL,
            end_char INTEGER NOT NULL,
            resolved INTEGER NOT NULL CHECK (resolved IN (0, 1)),
            UNIQUE(source_vector_id, target_citation, start_char, end_char)
        );

        CREATE INDEX cross_references_source_idx
            ON cross_references(source_vector_id);
        CREATE INDEX cross_references_target_idx
            ON cross_references(target_citation);
        CREATE INDEX cross_references_resolved_idx
            ON cross_references(resolved);
        """
    )


def populate_reference_graph(connection: sqlite3.Connection) -> dict[str, Any]:
    """Rebuild resolved and unresolved citation edges from indexed chunk text."""
    create_reference_schema(connection)
    known_citations = {
        str(row[0])
        for row in connection.execute("SELECT DISTINCT citation FROM chunks WHERE citation <> ''")
    }
    insert_sql = """
        INSERT OR IGNORE INTO cross_references (
            source_vector_id, source_chunk_id, source_parent_record_id,
            source_citation, target_citation, reference_type, raw_reference,
            start_char, end_char, resolved
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    totals: Counter[str] = Counter()
    unique_targets: set[str] = set()
    batch: list[tuple[Any, ...]] = []
    for row in connection.execute(
        "SELECT vector_id, chunk_id, parent_record_id, citation, text FROM chunks ORDER BY vector_id"
    ):
        vector_id, chunk_id, parent_record_id, source_citation, text = row
        seen_in_chunk: set[tuple[str, int, int]] = set()
        for reference in extract_references(str(text)):
            identity = (reference.citation, reference.start_char, reference.end_char)
            if identity in seen_in_chunk:
                continue
            seen_in_chunk.add(identity)
            resolved_citation = resolve_reference_citation(reference.citation, known_citations)
            resolved = resolved_citation is not None
            batch.append(
                (
                    vector_id,
                    chunk_id,
                    parent_record_id,
                    source_citation,
                    resolved_citation or reference.citation,
                    reference.reference_type,
                    reference.raw_reference,
                    reference.start_char,
                    reference.end_char,
                    int(resolved),
                )
            )
            totals["references"] += 1
            totals["resolved" if resolved else "unresolved"] += 1
            totals[reference.reference_type] += 1
            unique_targets.add(reference.citation)
            if len(batch) >= 2000:
                connection.executemany(insert_sql, batch)
                batch = []
    if batch:
        connection.executemany(insert_sql, batch)

    stored = int(connection.execute("SELECT count(*) FROM cross_references").fetchone()[0])
    source_chunks = int(
        connection.execute("SELECT count(DISTINCT source_vector_id) FROM cross_references").fetchone()[0]
    )
    top_unresolved = [
        {"citation": str(row[0]), "occurrences": int(row[1])}
        for row in connection.execute(
            "SELECT target_citation, count(*) AS occurrences FROM cross_references "
            "WHERE resolved = 0 GROUP BY target_citation "
            "ORDER BY occurrences DESC, target_citation LIMIT 50"
        )
    ]
    result = {
        "schema_version": 1,
        "stored_references": stored,
        "source_chunks_with_references": source_chunks,
        "unique_target_citations": len(unique_targets),
        "resolved_references": totals["resolved"],
        "unresolved_references": totals["unresolved"],
        "reference_types": {
            "revised_statute": totals["revised_statute"],
            "administrative_code": totals["administrative_code"],
            "constitution": totals["constitution"],
        },
        "top_unresolved_citations": top_unresolved,
    }
    connection.executemany(
        "INSERT INTO reference_graph_metadata(key, value) VALUES (?, ?)",
        (
            (key, str(value))
            for key, value in result.items()
            if key not in {"reference_types", "top_unresolved_citations"}
        ),
    )
    return result


def expand_results_with_references(
    connection: sqlite3.Connection,
    results: list[dict[str, Any]],
    max_references_per_result: int = 5,
    max_chunks_per_citation: int = 2,
    max_expanded_results: int = 20,
    include_inbound: bool = False,
) -> list[dict[str, Any]]:
    """Append bounded incoming and outgoing linked provisions to ranked results."""
    if not results or max_expanded_results <= 0:
        return []
    connection.row_factory = sqlite3.Row
    existing_ids = {int(result["vector_id"]) for result in results}
    expanded: list[dict[str, Any]] = []

    def append_targets(seed: dict[str, Any], target_citations: list[str], direction: str) -> None:
        for target_citation in target_citations:
            rows = connection.execute(
                """
                SELECT * FROM chunks
                WHERE citation = ?
                ORDER BY chunk_index, vector_id
                LIMIT ?
                """,
                (target_citation, max_chunks_per_citation),
            ).fetchall()
            for row in rows:
                vector_id = int(row["vector_id"])
                if vector_id in existing_ids:
                    continue
                record = dict(row)
                record.update(
                    {
                        "retrieval_origin": "cross_reference",
                        "reference_direction": direction,
                        "referenced_by_vector_id": int(seed["vector_id"]),
                        "referenced_by_citation": seed.get("citation", ""),
                    }
                )
                expanded.append(record)
                existing_ids.add(vector_id)
                if len(expanded) >= max_expanded_results:
                    return

    for seed in results:
        targets = [
            str(row[0])
            for row in connection.execute(
                """
                SELECT DISTINCT target_citation
                FROM cross_references
                WHERE source_vector_id = ? AND resolved = 1
                ORDER BY target_citation
                LIMIT ?
                """,
                (int(seed["vector_id"]), max_references_per_result),
            )
        ]
        append_targets(seed, targets, "outbound")
        if len(expanded) >= max_expanded_results:
            break
        if include_inbound and seed.get("citation"):
            inbound_sources = [
                str(row[0])
                for row in connection.execute(
                    """
                    SELECT DISTINCT source_citation
                    FROM cross_references
                    WHERE target_citation = ? AND resolved = 1
                    ORDER BY source_citation
                    LIMIT ?
                    """,
                    (str(seed["citation"]), max_references_per_result),
                )
            ]
            append_targets(seed, inbound_sources, "inbound")
        if len(expanded) >= max_expanded_results:
            break
    return expanded


def references_as_dicts(text: str) -> list[dict[str, Any]]:
    """Expose extracted references as JSON-serializable dictionaries."""
    return [asdict(reference) for reference in extract_references(text)]
