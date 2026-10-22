from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any


CORPUS_FILES = (
    "constitution.jsonl",
    "revised_statutes.jsonl",
    "administrative_code.jsonl",
)
IDENTITY_FIELDS = (
    "citation",
    "unit_type",
    "title_number",
    "article",
    "part",
    "chapter",
    "subchapter",
    "section",
    "section_heading",
    "source_url",
)


def canonical_text_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            record_id = str(record.get("record_id") or "")
            if not record_id:
                raise ValueError(f"Missing record_id at {path}:{line_number}")
            if record_id in records:
                raise ValueError(f"Duplicate record_id {record_id!r} in {path}")
            text = str(record.get("text") or "")
            expected_hash = canonical_text_hash(text)
            if record.get("text_hash") != expected_hash:
                raise ValueError(f"Invalid text_hash for {record_id!r} in {path}")
            records[record_id] = record
    return records


def record_summary(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "record_id": record["record_id"],
        "citation": record.get("citation", ""),
        "section_heading": record.get("section_heading", ""),
        "source_url": record.get("source_url", ""),
        "text_hash": record.get("text_hash", ""),
    }


def compare_files(before_path: Path, after_path: Path) -> dict[str, Any]:
    before = read_records(before_path)
    after = read_records(after_path)
    before_ids = set(before)
    after_ids = set(after)
    added = [record_summary(after[key]) for key in sorted(after_ids - before_ids)]
    removed = [record_summary(before[key]) for key in sorted(before_ids - after_ids)]
    text_modified: list[dict[str, Any]] = []
    metadata_modified: list[dict[str, Any]] = []
    unchanged = 0
    for record_id in sorted(before_ids & after_ids):
        old = before[record_id]
        new = after[record_id]
        text_changed = old["text_hash"] != new["text_hash"]
        fields = [field for field in IDENTITY_FIELDS if old.get(field) != new.get(field)]
        if text_changed:
            text_modified.append(
                {
                    "record_id": record_id,
                    "citation_before": old.get("citation", ""),
                    "citation_after": new.get("citation", ""),
                    "heading_before": old.get("section_heading", ""),
                    "heading_after": new.get("section_heading", ""),
                    "text_hash_before": old["text_hash"],
                    "text_hash_after": new["text_hash"],
                    "source_url": new.get("source_url", ""),
                }
            )
        if fields:
            metadata_modified.append(
                {
                    "record_id": record_id,
                    "changed_fields": fields,
                    "before": {field: old.get(field) for field in fields},
                    "after": {field: new.get(field) for field in fields},
                }
            )
        if not text_changed and not fields:
            unchanged += 1
    return {
        "before_file": str(before_path.resolve()),
        "after_file": str(after_path.resolve()),
        "before_sha256": file_sha256(before_path),
        "after_sha256": file_sha256(after_path),
        "before_records": len(before),
        "after_records": len(after),
        "added": added,
        "removed": removed,
        "text_modified": text_modified,
        "metadata_modified": metadata_modified,
        "unchanged": unchanged,
    }


def iter_changes(comparison: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for change_type in ("added", "removed", "text_modified", "metadata_modified"):
        for item in comparison[change_type]:
            yield change_type, item


def compare_corpora(before_dir: Path, after_dir: Path) -> dict[str, Any]:
    corpora: dict[str, Any] = {}
    totals = {key: 0 for key in ("added", "removed", "text_modified", "metadata_modified")}
    for filename in CORPUS_FILES:
        before_path = before_dir / filename
        after_path = after_dir / filename
        if not before_path.is_file() or not after_path.is_file():
            raise FileNotFoundError(f"Both snapshots must contain {filename}")
        name = filename.removesuffix(".jsonl")
        comparison = compare_files(before_path, after_path)
        corpora[name] = comparison
        for key in totals:
            totals[key] += len(comparison[key])
    return {
        "schema_version": 1,
        "before_directory": str(before_dir.resolve()),
        "after_directory": str(after_dir.resolve()),
        "totals": totals,
        "changed": any(totals.values()),
        "corpora": corpora,
    }


def markdown_report(report: dict[str, Any]) -> str:
    totals = report["totals"]
    lines = [
        "# Louisiana Legal Corpus Change Report",
        "",
        f"- Added provisions: {totals['added']}",
        f"- Removed provisions: {totals['removed']}",
        f"- Text amendments: {totals['text_modified']}",
        f"- Metadata or hierarchy changes: {totals['metadata_modified']}",
        "",
    ]
    for corpus, comparison in report["corpora"].items():
        lines.extend([f"## {corpus.replace('_', ' ').title()}", ""])
        changes = list(iter_changes(comparison))
        if not changes:
            lines.extend(["No changes detected.", ""])
            continue
        for change_type, item in changes:
            citation = item.get("citation_after") or item.get("citation") or item["record_id"]
            lines.append(f"- **{change_type.replace('_', ' ').title()}**: {citation}")
        lines.append("")
    return "\n".join(lines)


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two validated Louisiana legal corpus snapshots."
    )
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = compare_corpora(args.before, args.after)
    atomic_write(args.output_dir / "corpus_changes.json", json.dumps(report, indent=2) + "\n")
    atomic_write(args.output_dir / "corpus_changes.md", markdown_report(report))
    print(json.dumps(report["totals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
