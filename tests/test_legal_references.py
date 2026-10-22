import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from la_legal_ai.legal_references import (
    expand_results_with_references,
    extract_references,
    resolve_reference_citation,
)
from la_legal_ai.retrieval_index import build_index, lexical_search


def make_chunk(chunk_id: str, citation: str, text: str, chunk_index: int = 0) -> dict:
    return {
        "chunk_id": chunk_id,
        "parent_record_id": f"parent-{citation}",
        "parent_text_hash": "parent-hash",
        "corpus": "revised_statutes" if citation.startswith("RS") else "constitution",
        "unit_type": "section",
        "citation": citation,
        "title_number": "14" if citation.startswith("RS") else "",
        "article": "1" if citation.startswith("CONST") else "",
        "part": "",
        "chapter": "",
        "subchapter": "",
        "section": citation.rsplit(" ", 1)[-1].split(":")[-1],
        "section_heading": f"Heading for {citation}",
        "source_url": "https://legis.la.gov/legis/Law.aspx?d=1",
        "chunk_index": chunk_index,
        "chunk_count": 1,
        "estimated_tokens": len(text.split()),
        "retrieval_eligible": True,
        "context": f"Citation: {citation}",
        "text": text,
        "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


class LegalReferenceTests(unittest.TestCase):
    def test_resolves_ranges_and_subsections_to_base_provisions(self) -> None:
        known = {"RS 30:901", "RS 37:2705", "LAC 33:IX.7303"}
        self.assertEqual(resolve_reference_citation("RS 30:901-932", known), "RS 30:901")
        self.assertEqual(resolve_reference_citation("RS 37:2705.C", known), "RS 37:2705")
        self.assertEqual(
            resolve_reference_citation("LAC 33:IX.7303.F", known), "LAC 33:IX.7303"
        )
        self.assertIsNone(resolve_reference_citation("RS 99:999", known))

    def test_extracts_and_normalizes_supported_citations(self) -> None:
        text = (
            "See La. R.S. 14:93.12, LAC 33:V.2263, and "
            "Article VII, Section 10.8 for related requirements."
        )
        citations = [reference.citation for reference in extract_references(text)]
        self.assertEqual(citations, ["RS 14:93.12", "LAC 33:V.2263", "CONST 7 10.8"])

    def test_builds_resolved_graph_and_expands_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            chunks = root / "chunks.jsonl"
            index = root / "retrieval.sqlite3"
            records = [
                make_chunk("source", "RS 14:1", "This provision applies R.S. 14:93.12."),
                make_chunk("target", "RS 14:93.12", "Alcoholic beverage restrictions."),
                make_chunk("other", "CONST 1 1", "Origin and purpose of government."),
            ]
            chunks.write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
            )
            result = build_index(chunks, index)
            self.assertEqual(result["reference_graph"]["stored_references"], 1)
            self.assertEqual(result["reference_graph"]["resolved_references"], 1)
            with closing(sqlite3.connect(index)) as connection:
                seeds = lexical_search(connection, "applies", 1)
                expanded = expand_results_with_references(connection, seeds)
            self.assertEqual([record["citation"] for record in expanded], ["RS 14:93.12"])
            self.assertEqual(expanded[0]["retrieval_origin"], "cross_reference")


if __name__ == "__main__":
    unittest.main()
