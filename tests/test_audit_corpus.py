import hashlib
import tempfile
import unittest
from pathlib import Path

from la_legal_ai.audit_corpus import (
    audit_file,
    audit_record,
    normalized_text,
    stratified_sample,
    write_review_html,
)


def sample_record(**overrides: object) -> dict[str, object]:
    text = "RS 14:1 Section 1. This is a sufficiently long provision for an audit fixture."
    record: dict[str, object] = {
        "corpus": "revised_statutes",
        "unit_type": "section",
        "source_url": "https://legis.la.gov/legis/Law.aspx?d=1",
        "citation": "RS 14:1",
        "title_number": "14",
        "article": "",
        "part": "",
        "chapter": "1",
        "subchapter": "",
        "section": "1",
        "section_heading": "Example",
        "text": text,
        "record_id": "record-1",
        "text_hash": hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest(),
    }
    record.update(overrides)
    return record


class CorpusAuditTests(unittest.TestCase):
    def test_valid_record_has_no_hard_errors(self) -> None:
        findings, _ = audit_record(sample_record(), "revised_statutes", 1)
        self.assertFalse([finding for finding in findings if finding.severity == "error"])

    def test_hash_mismatch_is_an_error(self) -> None:
        findings, _ = audit_record(
            sample_record(text_hash="incorrect"), "revised_statutes", 1
        )
        self.assertIn("text_hash_mismatch", {finding.code for finding in findings})

    def test_duplicate_record_id_is_an_error(self) -> None:
        record = sample_record()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            import json

            path.write_text(
                json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8"
            )
            _, findings, _ = audit_file(path, "revised_statutes")
        self.assertIn("duplicate_record_id", {finding.code for finding in findings})

    def test_stratified_sample_covers_different_titles(self) -> None:
        records = [
            sample_record(record_id="one", citation="RS 1:1"),
            sample_record(record_id="two", citation="RS 2:1"),
            sample_record(record_id="three", citation="RS 3:1"),
        ]
        sample = stratified_sample(records, "revised_statutes", 3)
        self.assertEqual({record["record_id"] for record in sample}, {"one", "two", "three"})

    def test_stratified_sample_spans_title_range(self) -> None:
        records = [
            sample_record(record_id=str(number), citation=f"RS {number}:1")
            for number in range(1, 7)
        ]
        sample = stratified_sample(records, "revised_statutes", 3)
        self.assertEqual(
            [record["record_id"] for record in sample],
            ["1", "3", "6"],
        )

    def test_short_reserved_section_is_not_a_warning(self) -> None:
        text = "\u00a7717. Reserved."
        record = sample_record(
            corpus="administrative_code",
            source_url="https://www.doa.la.gov/example.docx",
            citation="LAC 1:III.717",
            title_number="1",
            section="717",
            text=text,
            text_hash=hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest(),
        )
        findings, markers = audit_record(record, "administrative_code", 1)
        self.assertNotIn("short_section_text", {finding.code for finding in findings})
        self.assertEqual(markers["short_disposition_sections"], 1)

    def test_citation_only_section_is_a_warning(self) -> None:
        text = "RS 13:2589.1"
        record = sample_record(
            citation=text,
            section="2589.1",
            text=text,
            text_hash=hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest(),
        )
        findings, _ = audit_record(record, "revised_statutes", 1)
        self.assertIn("citation_only_section", {finding.code for finding in findings})

    def test_short_complete_section_is_not_a_warning(self) -> None:
        text = "RS 14:1 Short title. This Chapter may be cited as the Criminal Code."
        record = sample_record(
            text=text,
            text_hash=hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest(),
        )
        findings, markers = audit_record(record, "revised_statutes", 1)
        self.assertFalse([finding for finding in findings if finding.severity == "warning"])
        self.assertEqual(markers["short_complete_sections"], 1)

    def test_revised_statute_section_metadata_excludes_title(self) -> None:
        record = sample_record(section="14:1")
        findings, _ = audit_record(record, "revised_statutes", 1)
        self.assertIn(
            "revised_statute_section_contains_title",
            {finding.code for finding in findings},
        )

    def test_revised_statute_citation_spacing_is_an_error(self) -> None:
        record = sample_record(citation="RS 14: 1")
        findings, _ = audit_record(record, "revised_statutes", 1)
        self.assertIn(
            "revised_statute_citation_spacing",
            {finding.code for finding in findings},
        )

    def test_review_html_embeds_records_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "review.html"
            write_review_html(path, [("revised_statutes", sample_record())])
            document = path.read_text(encoding="utf-8")
        self.assertIn("RS 14:1", document)
        self.assertIn("Open official source", document)
        self.assertIn("Export review CSV", document)


if __name__ == "__main__":
    unittest.main()
