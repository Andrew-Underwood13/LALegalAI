from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from la_legal_ai.release_manifest import artifact_entry


class ReleaseManifestTests(unittest.TestCase):
    def test_hashes_present_small_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "artifact.txt"
            path.write_text("legal evidence", encoding="utf-8")
            entry = artifact_entry(path, include_large=False, large_threshold=1024)
            self.assertTrue(entry["present"])
            self.assertEqual(len(entry["sha256"]), 64)
            self.assertFalse(entry["hash_deferred"])

    def test_reports_missing_artifact(self) -> None:
        entry = artifact_entry(Path("missing-artifact"), False, 1024)
        self.assertFalse(entry["present"])


if __name__ == "__main__":
    unittest.main()
