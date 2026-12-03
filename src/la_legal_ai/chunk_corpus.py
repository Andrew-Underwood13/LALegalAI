"""Convert normalized legal records into hierarchy-aware, validated chunks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .paths import DATA_DIR, REPORTS_DIR


CORPUS_FILES = {
    "constitution": "constitution.jsonl",
    "revised_statutes": "revised_statutes.jsonl",
    "administrative_code": "administrative_code.jsonl",
}

CORPUS_LABELS = {
    "constitution": "Louisiana Constitution",
    "revised_statutes": "Louisiana Revised Statutes",
    "administrative_code": "Louisiana Administrative Code",
}

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
LEGAL_BOUNDARY_PATTERN = re.compile(
    r"^(?:"
    r"\[TABLE (?:START|END|(?:HEADER )?ROW\b)"
    r"|(?:§+|Section\s+)\s*\d"
    r"|(?:\([A-Za-z0-9ivxlcdm]+\))+"
    r"|(?:[A-Z]|\d+|[a-z]|[ivxlcdm]+)\.(?=\s|[A-Z(\[])"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Span:
    """A half-open character range within a normalized legal record."""

    start: int
    end: int


def normalized_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def estimated_token_weight(value: str) -> int:
    if value.isdecimal():
        return len(value)
    if any(character.isalpha() for character in value) and any(
        character.isdecimal() for character in value
    ):
        return math.ceil(len(value) / 2)
    if len(value) > 12 and value.isalnum():
        return math.ceil(len(value) / 4)
    return 1


def estimate_tokens(text: str) -> int:
    lexical_estimate = text.count("\n") + sum(
        estimated_token_weight(match.group(0)) for match in TOKEN_PATTERN.finditer(text)
    )
    character_estimate = math.ceil(len(text) / 4)
    return max(lexical_estimate, character_estimate)


def end_within_token_budget(text: str, start: int, end: int, max_tokens: int) -> int:
    used = 0
    cursor = start
    for match in TOKEN_PATTERN.finditer(text, start, end):
        newline_position = text.find("\n", cursor, match.start())
        while newline_position >= 0:
            if used == max_tokens:
                return max(start + 1, newline_position)
            used += 1
            newline_position = text.find("\n", newline_position + 1, match.start())

        value = match.group(0)
        weight = estimated_token_weight(value)
        if used + weight > max_tokens:
            remaining = max_tokens - used
            if value.isdecimal():
                return max(start + 1, match.start() + remaining)
            if any(character.isalpha() for character in value) and any(
                character.isdecimal() for character in value
            ):
                if match.start() > start:
                    return match.start()
                return min(match.end(), start + max(1, remaining * 2))
            if len(value) > 12 and value.isalnum():
                return max(start + 1, match.start() + remaining * 4)
            return max(start + 1, match.start())
        used += weight
        cursor = match.end()

    newline_position = text.find("\n", cursor, end)
    while newline_position >= 0:
        if used == max_tokens:
            return max(start + 1, newline_position)
        used += 1
        newline_position = text.find("\n", newline_position + 1, end)
    return end


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def line_spans(text: str) -> list[Span]:
    if not text:
        return []
    spans = [Span(match.start(), match.end()) for match in re.finditer(r".*?(?:\n|$)", text)]
    return [span for span in spans if span.end > span.start]


def is_legal_boundary(line: str) -> bool:
    return LEGAL_BOUNDARY_PATTERN.match(line.lstrip()) is not None


def semantic_units(text: str) -> list[Span]:
    """Group source text at legal-list and structural boundaries."""
    lines = line_spans(text)
    if not lines:
        return []
    units: list[Span] = []
    current_start = lines[0].start
    current_end = lines[0].end
    for line in lines[1:]:
        if is_legal_boundary(text[line.start : line.end]):
            units.append(Span(current_start, current_end))
            current_start = line.start
        current_end = line.end
    units.append(Span(current_start, current_end))
    return units


def split_oversized_span(text: str, span: Span, max_tokens: int) -> list[Span]:
    """Split one semantic unit that cannot fit within the hard token limit."""
    value = text[span.start : span.end]
    if estimate_tokens(value) <= max_tokens:
        return [span]

    pieces: list[Span] = []
    piece_start = 0
    while piece_start < len(value):
        remaining_length = len(value) - piece_start
        if remaining_length <= max_tokens * 4 and estimate_tokens(value[piece_start:]) <= max_tokens:
            piece_end = len(value)
        else:
            hard_end = min(piece_start + max_tokens * 4, len(value))
            hard_end = end_within_token_budget(
                value, piece_start, hard_end, max_tokens
            )

            minimum_break = piece_start + int((hard_end - piece_start) * 0.6)
            candidates = [
                value.rfind(marker, minimum_break, hard_end)
                for marker in ("\n", ".", ";", ":", "?", "!")
            ]
            preferred_break = max(candidates, default=-1)
            if preferred_break >= minimum_break:
                piece_end = preferred_break + 1
            else:
                whitespace_break = value.rfind(" ", minimum_break, hard_end)
                piece_end = whitespace_break + 1 if whitespace_break >= minimum_break else hard_end

        if piece_end <= piece_start:
            raise RuntimeError("Token fallback failed to make progress")
        pieces.append(Span(span.start + piece_start, span.start + piece_end))
        piece_start = piece_end
    return pieces


def primary_chunk_spans(text: str, target_tokens: int, max_tokens: int) -> list[Span]:
    """Assemble semantic units into contiguous chunks under both token budgets."""
    atoms: list[Span] = []
    for unit in semantic_units(text):
        atoms.extend(split_oversized_span(text, unit, max_tokens))
    if not atoms:
        return []

    chunks: list[Span] = []
    start = atoms[0].start
    end = atoms[0].end
    token_count = estimate_tokens(text[start:end])
    for atom in atoms[1:]:
        atom_tokens = estimate_tokens(text[atom.start : atom.end])
        if token_count >= target_tokens or token_count + atom_tokens > max_tokens:
            chunks.append(Span(start, end))
            start = atom.start
            token_count = atom_tokens
        else:
            token_count += atom_tokens
        end = atom.end
    chunks.append(Span(start, end))

    if len(chunks) > 1:
        final_tokens = estimate_tokens(text[chunks[-1].start : chunks[-1].end])
        combined = estimate_tokens(text[chunks[-2].start : chunks[-1].end])
        if final_tokens < max(40, target_tokens // 5) and combined <= max_tokens:
            chunks[-2:] = [Span(chunks[-2].start, chunks[-1].end)]
    return chunks


def overlap_start(
    text: str,
    primary: Span,
    previous_primary: Span | None,
    overlap_tokens: int,
    max_tokens: int,
) -> int:
    """Choose a boundary-aware start position for the next overlap window."""
    if previous_primary is None or overlap_tokens <= 0:
        return primary.start
    primary_tokens = estimate_tokens(text[primary.start : primary.end])
    allowance = min(overlap_tokens, max(0, max_tokens - primary_tokens))
    if allowance == 0:
        return primary.start

    prior_tokens = list(TOKEN_PATTERN.finditer(text, previous_primary.start, primary.start))
    if not prior_tokens:
        return primary.start
    first_token = prior_tokens[max(0, len(prior_tokens) - allowance)]
    candidate = max(
        previous_primary.start,
        primary.start - allowance * 4,
        first_token.start(),
    )

    low = candidate
    high = primary.start
    budget_start = primary.start
    while low <= high:
        candidate_start = (low + high) // 2
        if estimate_tokens(text[candidate_start : primary.start]) <= allowance:
            budget_start = candidate_start
            high = candidate_start - 1
        else:
            low = candidate_start + 1
    candidate = budget_start

    next_line = text.find("\n", candidate, primary.start)
    if next_line >= 0 and next_line + 1 < primary.start:
        boundary_candidate = next_line + 1
        if estimate_tokens(text[boundary_candidate : primary.start]) <= allowance:
            candidate = boundary_candidate
    return candidate


def context_prefix(record: dict[str, object]) -> str:
    """Build compact corpus and hierarchy context for retrieval embeddings."""
    corpus = str(record.get("corpus") or "")
    fields = [("Corpus", CORPUS_LABELS.get(corpus, corpus))]
    for label, key in (
        ("Citation", "citation"),
        ("Title", "title_number"),
        ("Article", "article"),
        ("Part", "part"),
        ("Chapter", "chapter"),
        ("Subchapter", "subchapter"),
        ("Heading", "section_heading"),
    ):
        value = normalized_text(record.get(key))
        if value:
            fields.append((label, value))
    return "\n".join(f"{label}: {value}" for label, value in fields)


def record_is_retrieval_eligible(record: dict[str, object]) -> bool:
    """Exclude navigation-only and non-substantive records from retrieval."""
    if record.get("unit_type") != "section":
        return False
    return normalized_text(record.get("text")).casefold() != normalized_text(
        record.get("citation")
    ).casefold()


def chunk_record(
    record: dict[str, object],
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
) -> list[dict[str, object]]:
    """Create stable, overlapping chunks for one normalized legal record."""
    text = str(record.get("text") or "")
    if not text:
        return []
    primary_spans = primary_chunk_spans(text, target_tokens, max_tokens)
    chunks: list[dict[str, object]] = []
    context = context_prefix(record)
    eligible = record_is_retrieval_eligible(record)
    for index, primary in enumerate(primary_spans):
        previous = primary_spans[index - 1] if index else None
        start = overlap_start(text, primary, previous, overlap_tokens, max_tokens)
        chunk_text = text[start : primary.end]
        text_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
        identity = f"{record.get('record_id')}|{index}|{text_hash}"
        chunks.append(
            {
                "chunk_id": hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24],
                "parent_record_id": record.get("record_id", ""),
                "parent_text_hash": record.get("text_hash", ""),
                "corpus": record.get("corpus", ""),
                "unit_type": record.get("unit_type", ""),
                "citation": record.get("citation", ""),
                "title_number": record.get("title_number", ""),
                "article": record.get("article", ""),
                "part": record.get("part", ""),
                "chapter": record.get("chapter", ""),
                "subchapter": record.get("subchapter", ""),
                "section": record.get("section", ""),
                "section_heading": record.get("section_heading", ""),
                "source_url": record.get("source_url", ""),
                "chunk_index": index,
                "chunk_count": len(primary_spans),
                "start_char": start,
                "end_char": primary.end,
                "primary_start_char": primary.start,
                "primary_end_char": primary.end,
                "estimated_tokens": estimate_tokens(chunk_text),
                "overlap_estimated_tokens": estimate_tokens(text[start : primary.start]),
                "retrieval_eligible": eligible,
                "context": context,
                "text": chunk_text,
                "text_hash": text_hash,
            }
        )
    return chunks


def validate_record_chunks(record: dict[str, object], chunks: list[dict[str, object]]) -> None:
    """Verify coverage, ordering, identity, and source-span invariants."""
    text = str(record.get("text") or "")
    if not text:
        if chunks:
            raise RuntimeError(f"Empty record {record.get('record_id')} produced chunks")
        return
    if not chunks:
        raise RuntimeError(f"Record {record.get('record_id')} produced no chunks")
    cursor = 0
    for expected_index, chunk in enumerate(chunks):
        if chunk["chunk_index"] != expected_index or chunk["chunk_count"] != len(chunks):
            raise RuntimeError(f"Chunk sequence is invalid for {record.get('record_id')}")
        primary_start = int(chunk["primary_start_char"])
        primary_end = int(chunk["primary_end_char"])
        start = int(chunk["start_char"])
        end = int(chunk["end_char"])
        if primary_start != cursor or primary_end <= primary_start:
            raise RuntimeError(f"Primary chunk coverage gap for {record.get('record_id')}")
        if start > primary_start or end != primary_end:
            raise RuntimeError(f"Invalid overlap span for {record.get('record_id')}")
        if chunk["text"] != text[start:end]:
            raise RuntimeError(f"Chunk text/span mismatch for {record.get('record_id')}")
        cursor = primary_end
    if cursor != len(text):
        raise RuntimeError(f"Incomplete chunk coverage for {record.get('record_id')}")


def write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def chunk_corpora(
    data_dir: Path,
    output_path: Path,
    manifest_path: Path,
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
) -> dict[str, object]:
    """Chunk every corpus and atomically publish JSONL plus an audit manifest."""
    if not 0 <= overlap_tokens < target_tokens <= max_tokens:
        raise ValueError("Require 0 <= overlap < target <= maximum tokens")

    counters: Counter[str] = Counter()
    corpus_counts = {corpus: Counter() for corpus in CORPUS_FILES}
    token_counts: list[int] = []
    chunk_ids: set[str] = set()
    input_files: dict[str, object] = {}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for corpus, filename in CORPUS_FILES.items():
                input_path = data_dir / filename
                if not input_path.exists():
                    raise FileNotFoundError(input_path)
                input_files[corpus] = {
                    "path": str(input_path),
                    "sha256": file_sha256(input_path),
                }
                with input_path.open("r", encoding="utf-8") as source:
                    for line in source:
                        record = json.loads(line)
                        chunks = chunk_record(
                            record,
                            target_tokens=target_tokens,
                            max_tokens=max_tokens,
                            overlap_tokens=overlap_tokens,
                        )
                        validate_record_chunks(record, chunks)
                        counters["records"] += 1
                        corpus_counts[corpus]["records"] += 1
                        corpus_counts[corpus]["chunks"] += len(chunks)
                        if len(chunks) > 1:
                            corpus_counts[corpus]["multi_chunk_records"] += 1
                        for chunk in chunks:
                            chunk_id = str(chunk["chunk_id"])
                            if chunk_id in chunk_ids:
                                raise RuntimeError(f"Duplicate chunk_id {chunk_id}")
                            chunk_ids.add(chunk_id)
                            token_count = int(chunk["estimated_tokens"])
                            if token_count > max_tokens:
                                raise RuntimeError(
                                    f"Chunk {chunk_id} exceeds maximum: {token_count} > {max_tokens}"
                                )
                            token_counts.append(token_count)
                            counters["chunks"] += 1
                            if chunk["retrieval_eligible"]:
                                counters["retrieval_eligible_chunks"] += 1
                            else:
                                counters["excluded_chunks"] += 1
                            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        os.replace(temporary, output_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    manifest = {
        "status": "passed",
        "algorithm": "hierarchy-aware-v2",
        "token_counting": "conservative legal-text estimate with numeric and mixed-code weighting; verified separately with the selected model tokenizer",
        "configuration": {
            "target_tokens": target_tokens,
            "max_tokens": max_tokens,
            "overlap_tokens": overlap_tokens,
        },
        "input_files": input_files,
        "source_records": counters["records"],
        "chunks": counters["chunks"],
        "retrieval_eligible_chunks": counters["retrieval_eligible_chunks"],
        "excluded_chunks": counters["excluded_chunks"],
        "estimated_token_distribution": {
            "minimum": min(token_counts, default=0),
            "p10": percentile(token_counts, 0.10),
            "median": percentile(token_counts, 0.50),
            "p90": percentile(token_counts, 0.90),
            "p99": percentile(token_counts, 0.99),
            "maximum": max(token_counts, default=0),
        },
        "corpora": {
            corpus: dict(sorted(counts.items())) for corpus, counts in corpus_counts.items()
        },
        "output": {
            "path": str(output_path),
            "sha256": file_sha256(output_path),
            "bytes": output_path.stat().st_size,
        },
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create validated legal RAG chunks.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "chunks" / "legal_chunks.jsonl")
    parser.add_argument(
        "--manifest", type=Path, default=REPORTS_DIR / "chunk-audit" / "chunking_manifest.json"
    )
    parser.add_argument("--target-tokens", type=int, default=500)
    parser.add_argument("--max-tokens", type=int, default=750)
    parser.add_argument("--overlap-tokens", type=int, default=75)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = chunk_corpora(
        data_dir=args.data_dir,
        output_path=args.output,
        manifest_path=args.manifest,
        target_tokens=args.target_tokens,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    print(f"Status: {manifest['status']}")
    print(f"Source records: {manifest['source_records']}")
    print(f"Chunks: {manifest['chunks']}")
    print(f"Retrieval eligible: {manifest['retrieval_eligible_chunks']}")
    print(f"Manifest: {args.manifest.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
