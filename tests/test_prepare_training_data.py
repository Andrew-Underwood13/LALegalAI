from __future__ import annotations

import unittest

from la_legal_ai.prepare_training_data import (
    assign_grouped_splits,
    corpus_references,
    decode_mixed_windows_utf8,
)


class PrepareTrainingDataTests(unittest.TestCase):
    def test_mixed_utf8_and_windows_bytes_are_repaired(self) -> None:
        value = "Art. I, \u00a71 - updated".encode("utf-8") + b" \x97 reviewed"
        self.assertEqual(
            decode_mixed_windows_utf8(value),
            "Art. I, \u00a71 - updated \u2014 reviewed",
        )

    def test_constitution_section_lists_expand(self) -> None:
        self.assertEqual(
            corpus_references("Art. III, \u00a715, 16, 17, 18", "constitution"),
            ["CONST 3 15", "CONST 3 16", "CONST 3 17", "CONST 3 18"],
        )

    def test_citation_groups_never_cross_splits(self) -> None:
        records = [
            {
                "question_id": "one",
                "corpus": "revised_statutes",
                "resolved_citations": ["RS 14:93.12"],
            },
            {
                "question_id": "two",
                "corpus": "revised_statutes",
                "resolved_citations": ["RS 14:93.12"],
            },
        ]
        assign_grouped_splits(records)
        self.assertEqual(records[0]["split"], records[1]["split"])
        self.assertEqual(records[0]["split_group"], records[1]["split_group"])


if __name__ == "__main__":
    unittest.main()
