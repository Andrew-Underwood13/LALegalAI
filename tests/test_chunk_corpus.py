import hashlib
import unittest

from la_legal_ai.chunk_corpus import chunk_record, estimate_tokens, validate_record_chunks


def sample_record(text: str, **overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "record_id": "parent-1",
        "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "corpus": "revised_statutes",
        "unit_type": "section",
        "citation": "RS 14:1",
        "title_number": "14",
        "article": "",
        "part": "PART I",
        "chapter": "CHAPTER 1",
        "subchapter": "",
        "section": "1",
        "section_heading": "Example provision",
        "source_url": "https://legis.la.gov/legis/Law.aspx?d=1",
        "text": text,
    }
    record.update(overrides)
    return record


class ChunkCorpusTests(unittest.TestCase):
    def test_token_estimate_accounts_for_run_together_text(self) -> None:
        self.assertEqual(estimate_tokens("x" * 100), 25)

    def test_token_estimate_accounts_for_dense_numeric_tables(self) -> None:
        self.assertEqual(estimate_tokens("5700\n1022\n1561"), 14)
        self.assertEqual(estimate_tokens("T2030XA"), 4)

    def test_dense_numeric_table_splits_within_budget(self) -> None:
        text = "RS 9:1\n§1. Numeric table\n" + "\n".join(str(5000 + i) for i in range(500))
        chunks = chunk_record(sample_record(text), 80, 100, 10)
        self.assertGreater(len(chunks), 10)
        self.assertTrue(all(chunk["estimated_tokens"] <= 100 for chunk in chunks))
        validate_record_chunks(sample_record(text), chunks)

    def test_short_provision_stays_whole(self) -> None:
        text = "RS 14:1\n§1. Short title\nA. This Chapter may be cited as the Criminal Code."
        record = sample_record(text)
        chunks = chunk_record(record, 50, 80, 10)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], text)
        validate_record_chunks(record, chunks)

    def test_long_provision_splits_at_subsection_boundaries(self) -> None:
        paragraphs = [
            f"{letter}. " + " ".join(f"word{number}" for number in range(30))
            for letter in "ABCDEFGH"
        ]
        text = "RS 14:2\n§2. Long provision\n" + "\n".join(paragraphs)
        record = sample_record(text, citation="RS 14:2", section="2")
        chunks = chunk_record(record, 70, 100, 10)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(any(chunk["overlap_estimated_tokens"] for chunk in chunks[1:]))
        self.assertTrue(all(chunk["overlap_estimated_tokens"] <= 10 for chunk in chunks))
        validate_record_chunks(record, chunks)

    def test_oversized_single_paragraph_uses_token_fallback(self) -> None:
        text = "RS 14:3\n§3. Geometry\n" + " ".join(f"coordinate{i}" for i in range(400))
        record = sample_record(text, citation="RS 14:3", section="3")
        chunks = chunk_record(record, 60, 90, 10)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(chunk["estimated_tokens"] <= 90 for chunk in chunks))
        validate_record_chunks(record, chunks)

    def test_table_rows_are_kept_as_boundaries(self) -> None:
        rows = [
            f"[TABLE ROW {number}] Column 1: {number} | Column 2: " + "value " * 12
            for number in range(1, 15)
        ]
        text = "§101. Rates\n[TABLE START]\n" + "\n".join(rows) + "\n[TABLE END]"
        record = sample_record(
            text,
            corpus="administrative_code",
            citation="LAC 1:I.101",
            title_number="1",
            part="Part I",
            section="101",
        )
        chunks = chunk_record(record, 80, 120, 10)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk["estimated_tokens"] <= 120 for chunk in chunks))
        validate_record_chunks(record, chunks)

    def test_front_matter_and_citation_only_records_are_not_retrievable(self) -> None:
        front = sample_record("Title 14", unit_type="front_matter")
        citation_only = sample_record("RS 14:1")
        self.assertFalse(chunk_record(front, 50, 80, 10)[0]["retrieval_eligible"])
        self.assertFalse(chunk_record(citation_only, 50, 80, 10)[0]["retrieval_eligible"])

    def test_context_contains_hierarchy_without_duplicating_text(self) -> None:
        text = "RS 14:1\n§1. Example\nA. Operative text."
        chunk = chunk_record(sample_record(text), 50, 80, 10)[0]
        self.assertIn("Corpus: Louisiana Revised Statutes", chunk["context"])
        self.assertIn("Citation: RS 14:1", chunk["context"])
        self.assertIn("Chapter: CHAPTER 1", chunk["context"])
        self.assertNotIn("Operative text", chunk["context"])
        self.assertEqual(chunk["estimated_tokens"], estimate_tokens(chunk["text"]))


if __name__ == "__main__":
    unittest.main()
