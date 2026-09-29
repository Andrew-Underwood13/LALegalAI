import tempfile
import unittest
from pathlib import Path

from scrape_louisiana_law import Source, split_lac_records, validate_records, write_jsonl_atomic


def sample_record(citation: str, text: str) -> dict[str, object]:
    return {
        "corpus": "administrative_code",
        "unit_type": "section",
        "source_url": "https://example.test/code.docx",
        "citation": citation,
        "text": text,
    }


class LacParserTests(unittest.TestCase):
    def test_combined_volume_changes_title_number(self) -> None:
        source = Source(
            corpus="administrative_code",
            url="https://example.test/35v01-15.docx",
            title="Title 35, Horse Racing; and Title 46:XLI",
        )
        records = split_lac_records(
            source,
            [
                "Title 35",
                "Part I. Horse Racing",
                "§101. First rule",
                "Text for title 35.",
                "Title 46",
                "Part XLI. Professional Occupational Standards",
                "§101. Second rule",
                "Text for title 46.",
            ],
        )

        citations = [record["citation"] for record in records if record["unit_type"] == "section"]
        self.assertEqual(citations, ["LAC 35:I.101", "LAC 46:XLI.101"])


class ValidationTests(unittest.TestCase):
    def test_identical_duplicate_is_removed(self) -> None:
        records, report = validate_records(
            "administrative_code",
            [sample_record("LAC 1:I.101", "Same text"), sample_record("LAC 1:I.101", "Same text")],
            ["https://example.test/code.docx"],
            [],
            full_run=False,
        )
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["identical_duplicates_removed"], 1)
        self.assertEqual(len(records), 1)
        self.assertIn("record_id", records[0])
        self.assertIn("text_hash", records[0])

    def test_conflicting_duplicate_fails(self) -> None:
        _, report = validate_records(
            "administrative_code",
            [sample_record("LAC 1:I.101", "First text"), sample_record("LAC 1:I.101", "Different text")],
            ["https://example.test/code.docx"],
            [],
            full_run=False,
        )
        self.assertEqual(report["status"], "failed")
        self.assertTrue(any("Conflicting text" in error for error in report["errors"]))

    def test_atomic_writer_replaces_complete_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            write_jsonl_atomic(path, [sample_record("LAC 1:I.101", "Text")])
            self.assertTrue(path.exists())
            self.assertFalse(path.with_suffix(".jsonl.tmp").exists())
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
