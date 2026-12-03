from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from la_legal_ai.evaluation_report import (
    build_report,
    exact_paired_p_value,
    paired_rows,
    wilson_interval,
)


def result_record(question_id: str, *, valid: bool, abstention_correct: bool) -> dict:
    return {
        "question_id": question_id,
        "question": "What does the provision require?",
        "status": "completed",
        "elapsed_ms": 100,
        "reference": {"answer": "Expected", "abstain": False},
        "metadata": {
            "corpus": "revised_statutes",
            "resolved_citations": ["RS 1:1"],
            "required_facts": "one fact",
            "disallowed_claims": "none",
        },
        "metrics": {
            "contract_valid": valid,
            "abstention_correct": abstention_correct,
            "retrieval": {"recall": 1.0, "matched": ["RS 1:1"]},
        },
        "result": {
            "answer": {
                "answer": "Generated [E-one]",
                "claims": [{"claim": "Generated", "evidence_ids": ["E-one"]}],
                "abstain": False,
                "limitations": [],
            },
            "validation": {"valid": valid, "errors": [] if valid else ["bad citation"]},
            "evidence_package": {
                "evidence": [
                    {
                        "evidence_id": "E-one",
                        "citation": "RS 1:1",
                        "heading": "Test",
                        "source_url": "https://legis.la.gov/test",
                        "text": "Official text",
                    }
                ]
            },
        },
    }


class EvaluationReportTests(unittest.TestCase):
    def test_statistics_cover_paired_binary_results(self) -> None:
        self.assertLess(exact_paired_p_value(20, 1), 0.001)
        self.assertEqual(exact_paired_p_value(1, 1), 1.0)
        interval = wilson_interval(37, 40)
        self.assertIsNotNone(interval)
        assert interval is not None
        self.assertLess(interval[0], 37 / 40)
        self.assertGreater(interval[1], 37 / 40)

    def test_pairs_base_and_tuned_by_question_id(self) -> None:
        rows = paired_rows(
            [result_record("LA-001", valid=False, abstention_correct=False)],
            [result_record("LA-001", valid=True, abstention_correct=True)],
        )
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["base"]["contract_valid"])
        self.assertTrue(rows[0]["tuned"]["contract_valid"])

    def test_builds_summary_csv_and_review_html(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / "base.jsonl"
            tuned = root / "tuned.jsonl"
            base.write_text(
                json.dumps(result_record("LA-001", valid=False, abstention_correct=False)) + "\n",
                encoding="utf-8",
            )
            tuned.write_text(
                json.dumps(result_record("LA-001", valid=True, abstention_correct=True)) + "\n",
                encoding="utf-8",
            )
            summary = build_report(base, tuned, root / "report")
            self.assertEqual(summary["paired_questions"], 1)
            self.assertEqual(summary["paired_changes"]["contract_improved"], 1)
            self.assertEqual(
                summary["tuned_minus_base"]["contract_valid_rate_attempted"], 1.0
            )
            self.assertTrue((root / "report" / "comparison_summary.json").is_file())
            self.assertTrue((root / "report" / "automatic_results.md").is_file())
            document = (root / "report" / "manual_review.html").read_text(encoding="utf-8")
            self.assertIn(
                "Paired base and tuned evaluation review",
                document,
            )
            self.assertIn("lines.join('\\n')", document)


if __name__ == "__main__":
    unittest.main()
