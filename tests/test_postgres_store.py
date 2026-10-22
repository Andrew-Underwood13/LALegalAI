from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from la_legal_ai.postgres_store import (
    DEFAULT_MIGRATIONS,
    EMBEDDING_DIMENSION,
    migration_files,
    require_database_url,
    vector_literal,
)


class PostgresStoreTests(unittest.TestCase):
    def test_database_url_must_be_configured(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "LA_LEGAL_DATABASE_URL"):
                require_database_url()

    def test_explicit_database_url_wins(self) -> None:
        self.assertEqual(
            require_database_url("postgresql://localhost/legal"),
            "postgresql://localhost/legal",
        )

    def test_vector_literal_validates_qwen_dimension(self) -> None:
        value = vector_literal([0.0] * EMBEDDING_DIMENSION)
        self.assertTrue(value.startswith("["))
        self.assertTrue(value.endswith("]"))
        with self.assertRaisesRegex(ValueError, "1024"):
            vector_literal([0.0, 1.0])

    def test_migrations_define_pgvector_and_hnsw(self) -> None:
        paths = migration_files(DEFAULT_MIGRATIONS)
        self.assertEqual(
            [path.name for path in paths],
            ["001_postgres_pgvector.sql", "002_postgres_vector_index.sql"],
        )
        sql = "\n".join(path.read_text(encoding="utf-8") for path in paths)
        self.assertIn("CREATE EXTENSION IF NOT EXISTS vector", sql)
        self.assertIn("vector(1024)", sql)
        self.assertIn("USING hnsw", sql)


if __name__ == "__main__":
    unittest.main()
