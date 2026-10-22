import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from la_legal_ai.hybrid_search import reciprocal_rank_fusion
from la_legal_ai.retrieval_index import build_index, fts_query, lexical_search
from la_legal_ai.vector_index import audit_token_lengths


def chunk(chunk_id: str, citation: str, heading: str, text: str, eligible: bool = True) -> dict:
    return {
        "chunk_id": chunk_id,
        "parent_record_id": f"parent-{chunk_id}",
        "parent_text_hash": "parent-hash",
        "corpus": "revised_statutes",
        "unit_type": "section",
        "citation": citation,
        "title_number": "14",
        "article": "",
        "part": "",
        "chapter": "",
        "subchapter": "",
        "section": citation.split(":")[-1],
        "section_heading": heading,
        "source_url": f"https://legis.la.gov/legis/Law.aspx?d={chunk_id}",
        "chunk_index": 0,
        "chunk_count": 1,
        "estimated_tokens": len(text.split()),
        "retrieval_eligible": eligible,
        "context": f"Citation: {citation}\nHeading: {heading}",
        "text": text,
        "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


class RetrievalIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.chunks_path = root / "chunks.jsonl"
        self.index_path = root / "retrieval.sqlite3"
        records = [
            chunk(
                "one",
                "RS 14:93.12",
                "Purchase of alcoholic beverages",
                "No person under twenty-one years of age shall purchase alcoholic beverages.",
            ),
            chunk(
                "two",
                "RS 32:80",
                "School buses",
                "A driver shall stop for a school bus displaying its visual signals.",
            ),
            chunk("excluded", "RS 1:1", "Front matter", "RS 1:1", eligible=False),
        ]
        self.chunks_path.write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_builds_valid_index_and_excludes_ineligible_chunks(self) -> None:
        result = build_index(self.chunks_path, self.index_path)
        self.assertEqual(result["retrieval_eligible_chunks"], 2)
        with closing(sqlite3.connect(self.index_path)) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM chunks").fetchone()[0], 2)
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_searches_words_and_legal_citations(self) -> None:
        build_index(self.chunks_path, self.index_path)
        with closing(sqlite3.connect(self.index_path)) as connection:
            words = lexical_search(connection, "minimum age alcoholic beverage", 5)
            citation = lexical_search(connection, "RS 14:93.12", 5)
        self.assertEqual(words[0]["chunk_id"], "one")
        self.assertEqual(citation[0]["chunk_id"], "one")

    def test_query_sanitizes_fts_punctuation(self) -> None:
        self.assertEqual(fts_query('R.S. 14:93.12 "alcohol"'), '"R" OR "S" OR "14" OR "93" OR "12" OR "alcohol"')

    def test_rejects_bad_hash_without_publishing_index(self) -> None:
        record = chunk("bad", "RS 1:2", "Bad", "Changed text")
        record["text_hash"] = "not-the-hash"
        self.chunks_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid text_hash"):
            build_index(self.chunks_path, self.index_path)
        self.assertFalse(self.index_path.exists())

    def test_reciprocal_rank_fusion_rewards_results_from_both_searches(self) -> None:
        scores = reciprocal_rank_fusion([[1, 2, 3], [3, 4, 1]], rank_constant=60)
        self.assertGreater(scores[1], scores[2])
        self.assertGreater(scores[3], scores[4])

    def test_token_audit_rejects_documents_above_model_limit(self) -> None:
        class FakeTokenizer:
            def __call__(self, documents, **kwargs):
                return {"length": [len(document.split()) for document in documents]}

        class FakeModel:
            tokenizer = FakeTokenizer()

        build_index(self.chunks_path, self.index_path)
        with closing(sqlite3.connect(self.index_path)) as connection:
            audit = audit_token_lengths(FakeModel(), connection, 2, 5)
        self.assertEqual(audit["over_limit_count"], 2)
        self.assertGreater(audit["maximum"], 5)


if __name__ == "__main__":
    unittest.main()
