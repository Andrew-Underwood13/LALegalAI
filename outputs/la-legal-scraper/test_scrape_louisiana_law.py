import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path

from scrape_louisiana_law import (
    LAC_SECTION_MARKER,
    Source,
    build_legis_record,
    extract_docx_paragraphs,
    split_lac_records,
    validate_records,
    write_jsonl_atomic,
)


def sample_record(citation: str, text: str) -> dict[str, object]:
    return {
        "corpus": "administrative_code",
        "unit_type": "section",
        "source_url": "https://example.test/code.docx",
        "citation": citation,
        "text": text,
    }


class LacParserTests(unittest.TestCase):
    def test_docx_extractor_skips_word_table_of_contents_styles(self) -> None:
        document_xml = b'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="TOC3"/></w:pPr><w:r><w:t>Section 101 from TOC</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Section"/></w:pPr><w:r><w:t>Section 101 body text</w:t></w:r></w:p>
  </w:body>
</w:document>'''
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", document_xml)

        self.assertEqual(
            extract_docx_paragraphs(buffer.getvalue()),
            [f"{LAC_SECTION_MARKER}Section 101 body text"],
        )

    def test_styled_sections_do_not_split_on_table_cross_references(self) -> None:
        source = Source(
            corpus="administrative_code",
            url="https://example.test/33v05.docx",
            title="Title 33:V, Environmental Quality",
        )
        records = split_lac_records(
            source,
            [
                "Title 33",
                "Part V. Hazardous Waste",
                "Chapter 5. Permit Applications",
                f"{LAC_SECTION_MARKER}§517. Permit Application Contents",
                "A. Required information.",
                "§517.T.6.a",
                "Cross-reference inside a table.",
            ],
        )

        sections = [record for record in records if record["unit_type"] == "section"]
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0]["citation"], "LAC 33:V.517")
        self.assertIn("§517.T.6.a", sections[0]["text"])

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


class ConstitutionParserTests(unittest.TestCase):
    def test_hyphenated_section_keeps_full_citation(self) -> None:
        record = build_legis_record(
            "constitution",
            "https://legis.la.gov/legis/Law.aspx?d=206537",
            "https://legis.la.gov/legis/Laws_Toc.aspx?folder=72",
            "CONST 7 10-A",
            "CONST 7 10-A\nSection 10-A. Special provision\nProvision text.",
        )

        self.assertEqual(record["citation"], "CONST 7 10-A")
        self.assertEqual(record["article"], "7")
        self.assertEqual(record["section"], "10-A")
        self.assertEqual(record["unit_type"], "section")


class RevisedStatutesParserTests(unittest.TestCase):
    def assert_section_citation(self, citation: str) -> None:
        record = build_legis_record(
            "revised_statutes",
            "https://legis.la.gov/legis/Law.aspx?d=1",
            "https://legis.la.gov/legis/Laws_Toc.aspx?folder=75",
            citation,
            f"{citation}\nSample heading\nProvision text.",
        )

        self.assertEqual(record["citation"], citation)
        self.assertEqual(record["section"], citation.removeprefix("RS "))
        self.assertEqual(record["unit_type"], "section")

    def test_deep_decimal_section_keeps_full_citation(self) -> None:
        self.assert_section_citation("RS 6:121.1.1")

    def test_ucc_hyphenated_section_keeps_full_citation(self) -> None:
        self.assert_section_citation("RS 10:1-102")

    def test_official_double_period_section_keeps_full_citation(self) -> None:
        self.assert_section_citation("RS 40:1236..26")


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

    def test_ambiguous_administrative_citations_are_preserved(self) -> None:
        records, report = validate_records(
            "administrative_code",
            [sample_record("LAC 1:I.101", "First text"), sample_record("LAC 1:I.101", "Different text")],
            ["https://example.test/code.docx"],
            [],
            full_run=False,
        )
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["ambiguous_citation_count"], 1)
        self.assertEqual(len(records), 2)
        self.assertEqual(len({record["record_id"] for record in records}), 2)
        self.assertTrue(all(record["citation_ambiguous"] for record in records))

    def test_conflicting_legislative_duplicate_fails(self) -> None:
        first = sample_record("RS 1:1", "First text")
        second = sample_record("RS 1:1", "Different text")
        first["corpus"] = "revised_statutes"
        second["corpus"] = "revised_statutes"
        _, report = validate_records(
            "revised_statutes",
            [first, second],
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
