from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .scrape_louisiana_law import (
    clean_legis_document_text,
    normalize_revised_statute_citation,
    now_utc,
    parse_legis_metadata,
    validate_records,
    write_json_atomic,
    write_jsonl_atomic,
)


CORPUS_FILES = {
    "constitution": "constitution.jsonl",
    "revised_statutes": "revised_statutes.jsonl",
}

TOP_LEVEL_COUNTS = {
    "constitution": 14,
    "revised_statutes": 56,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reprocess_record(record: dict[str, object], corpus: str) -> dict[str, object]:
    updated = dict(record)
    text = clean_legis_document_text(str(record.get("text") or ""))
    citation = str(record.get("citation") or "")
    if corpus == "revised_statutes":
        citation = normalize_revised_statute_citation(citation)
        updated["citation"] = citation
    title = str(record.get("title") or "")
    metadata = parse_legis_metadata(corpus, citation, title, text)
    updated.update(metadata)
    updated["text"] = text
    updated["unit_type"] = "section" if metadata["section"] else "front_matter"
    updated["scraped_at"] = now_utc()
    updated.pop("citation_ambiguous", None)
    return updated


def reprocess_corpus(data_dir: Path, corpus: str) -> dict[str, object]:
    path = data_dir / CORPUS_FILES[corpus]
    input_hash = file_sha256(path)
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"{path}:{line_number} is not a JSON object")
            records.append(value)

    original_sources = {str(record.get("source_url") or "") for record in records}
    updated = [reprocess_record(record, corpus) for record in records]
    updated_sources = {str(record.get("source_url") or "") for record in updated}
    if len(updated) != len(records) or updated_sources != original_sources:
        raise RuntimeError(f"{corpus} record or source coverage changed during reprocessing")

    validated, report = validate_records(
        corpus,
        updated,
        original_sources,
        [],
        full_run=True,
        discovered_top_level=TOP_LEVEL_COUNTS[corpus],
    )
    if report["status"] != "passed" or len(validated) != len(records):
        raise RuntimeError(f"{corpus} reprocessing validation failed")

    report["reprocessed_from_existing"] = True
    report["input_file_sha256"] = input_hash
    write_json_atomic(data_dir / "manifests" / f"{corpus}_validation.json", report)
    write_jsonl_atomic(path, validated)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reapply tested parsing and cleaning rules to existing legislative JSONL files."
    )
    parser.add_argument(
        "--corpus",
        choices=["constitution", "revised_statutes", "all"],
        default="all",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    corpora = CORPUS_FILES if args.corpus == "all" else {args.corpus: CORPUS_FILES[args.corpus]}
    for corpus in corpora:
        report = reprocess_corpus(args.data_dir, corpus)
        print(
            f"{corpus}: {report['status']}; "
            f"records={report['records_published']}; sections={report['section_records']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
