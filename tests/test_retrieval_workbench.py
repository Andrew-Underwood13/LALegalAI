from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from la_legal_ai.retrieval_workbench import append_query_log


class RetrievalWorkbenchTests(unittest.TestCase):
    def test_query_log_contains_ids_not_legal_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "queries.jsonl"
            append_query_log(
                path,
                {
                    "query": "drinking age",
                    "elapsed_ms": 12,
                    "result_count": 1,
                    "results": [{"chunk_id": "chunk-1", "text": "large legal text"}],
                },
            )
            entry = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(entry["result_chunk_ids"], ["chunk-1"])
            self.assertNotIn("large legal text", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
