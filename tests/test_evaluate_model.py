from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from la_legal_ai.evaluate_model import citation_recall, completed_question_ids, summarize


class EvaluationHarnessTests(unittest.TestCase):
    def test_citation_recall_matches_normalized_citations(self) -> None:
        result = citation_recall(
            ["RS 14:93.12", "RS 26:90"],
            [{"citation": "RS 26:90"}, {"citation": "RS 14:93.12"}],
        )
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(len(result["matched"]), 2)

    def test_completed_ids_ignores_partial_trailing_line(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "results.jsonl"
            path.write_text(
                json.dumps({"question_id": "LA-001", "status": "completed"})
                + "\n{unfinished",
                encoding="utf-8",
            )
            self.assertEqual(completed_question_ids(path), {"LA-001"})

    def test_failed_questions_remain_eligible_for_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "results.jsonl"
            path.write_text(
                json.dumps({"question_id": "LA-002", "status": "failed"}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(completed_question_ids(path), set())

    def test_summary_reports_contract_and_retrieval_metrics(self) -> None:
        summary = summarize(
            [
                {
                    "status": "completed",
                    "metrics": {
                        "contract_valid": True,
                        "abstention_correct": True,
                        "retrieval": {"recall": 0.5},
                    },
                },
                {"status": "failed"},
            ]
        )
        self.assertEqual(summary["attempted"], 2)
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["contract_valid_rate"], 1.0)
        self.assertEqual(summary["completion_rate"], 0.5)
        self.assertEqual(summary["contract_valid_rate_attempted"], 0.5)
        self.assertEqual(summary["abstention_accuracy_attempted"], 0.5)
        self.assertEqual(summary["mean_retrieval_citation_recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
