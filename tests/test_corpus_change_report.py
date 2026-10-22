from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from la_legal_ai.corpus_change_report import (
    CORPUS_FILES,
    canonical_text_hash,
    compare_corpora,
    markdown_report,
)


def record(record_id: str, text: str, heading: str = "Heading") -> dict[str, str]:
    return {
        "record_id": record_id,
        "text": text,
        "text_hash": canonical_text_hash(text),
        "citation": record_id,
        "unit_type": "section",
        "title_number": "1",
        "article": "",
        "part": "",
        "chapter": "",
        "subchapter": "",
        "section": "1",
        "section_heading": heading,
        "source_url": "https://legis.la.gov/example",
    }


def write_snapshot(directory: Path, records: list[dict[str, str]]) -> None:
    directory.mkdir()
    content = "".join(json.dumps(item) + "\n" for item in records)
    for filename in CORPUS_FILES:
        (directory / filename).write_text(content, encoding="utf-8")


class CorpusChangeReportTests(unittest.TestCase):
    def test_reports_add_remove_text_and_metadata_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            before = root / "before"
            after = root / "after"
            write_snapshot(
                before,
                [record("keep", "old text"), record("remove", "removed")],
            )
            write_snapshot(
                after,
                [record("keep", "new text", "New heading"), record("add", "added")],
            )
            report = compare_corpora(before, after)
            self.assertEqual(report["totals"]["added"], 3)
            self.assertEqual(report["totals"]["removed"], 3)
            self.assertEqual(report["totals"]["text_modified"], 3)
            self.assertEqual(report["totals"]["metadata_modified"], 3)
            self.assertIn("Text amendments: 3", markdown_report(report))

    def test_identical_snapshots_have_no_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            before = root / "before"
            after = root / "after"
            write_snapshot(before, [record("keep", "same")])
            write_snapshot(after, [record("keep", "same")])
            report = compare_corpora(before, after)
            self.assertFalse(report["changed"])


if __name__ == "__main__":
    unittest.main()
