from __future__ import annotations

import unittest

from la_legal_ai.project_preflight import inspect_project


class ProjectPreflightTests(unittest.TestCase):
    def test_current_project_is_ready_for_pc(self) -> None:
        report = inspect_project(deep_hash_check=False)
        self.assertEqual(report["status"], "ready_for_pc", report["checks"])
        self.assertTrue(all(check["passed"] for check in report["checks"]))


if __name__ == "__main__":
    unittest.main()
