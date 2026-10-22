from __future__ import annotations

import unittest

from la_legal_ai.embed_postgres import embedding_document


class EmbedPostgresTests(unittest.TestCase):
    def test_embedding_document_matches_existing_vector_pipeline(self) -> None:
        self.assertEqual(embedding_document("RS 14", "Provision text"), "RS 14\n\nProvision text")
        self.assertEqual(embedding_document("", "Provision text"), "Provision text")


if __name__ == "__main__":
    unittest.main()
