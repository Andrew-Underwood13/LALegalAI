from __future__ import annotations

import hashlib
import unittest

from la_legal_ai.evidence_contract import package_evidence, validate_answer


def result() -> dict[str, object]:
    text = "No person shall sell alcoholic beverages to a person under twenty-one."
    return {
        "chunk_id": "rs-14-93-12-0",
        "citation": "RS 14:93.12",
        "section_heading": "Purchase of alcoholic beverages",
        "corpus": "revised_statutes",
        "source_url": "https://legis.la.gov/legis/Law.aspx?d=78726",
        "text": text,
        "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "retrieval_origin": "lexical",
    }


class EvidenceContractTests(unittest.TestCase):
    def test_packages_deduplicated_hash_checked_evidence(self) -> None:
        package = package_evidence("drinking age", [result(), result()])
        self.assertEqual(len(package["evidence"]), 1)
        self.assertTrue(package["evidence"][0]["evidence_id"].startswith("E-"))

    def test_rejects_uncited_or_unknown_claims(self) -> None:
        package = package_evidence("drinking age", [result()])
        invalid = validate_answer(
            {
                "answer": "The age is twenty-one.",
                "abstain": False,
                "claims": [{"claim": "The age is twenty-one.", "evidence_ids": ["E-bad"]}],
            },
            package,
        )
        self.assertFalse(invalid["valid"])
        self.assertTrue(any("unknown" in error for error in invalid["errors"]))

    def test_accepts_structured_grounded_answer(self) -> None:
        package = package_evidence("drinking age", [result()])
        evidence_id = package["evidence"][0]["evidence_id"]
        valid = validate_answer(
            {
                "answer": f"The cited provision uses age twenty-one. [{evidence_id}]",
                "abstain": False,
                "claims": [
                    {
                        "claim": "The provision uses age twenty-one.",
                        "evidence_ids": [evidence_id],
                    }
                ],
            },
            package,
        )
        self.assertTrue(valid["valid"], valid["errors"])


if __name__ == "__main__":
    unittest.main()
