import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.evidence_memory import record_evidence, search_evidence


class EvidenceMemoryTests(unittest.TestCase):
    def test_records_only_an_exact_source_excerpt_and_retrieves_current_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine").mkdir()
            source = root / "engine" / "example.py"
            source.write_text("def calculate_edge():\\n    return 0.12\\n", encoding="utf-8")
            result = record_evidence(
                root, "Edge calculation returns a fixed test value",
                "engine/example.py", 1, 2, "return 0.12"
            )
            self.assertIn("Recorded evidence #1", result)
            found = search_evidence(root, "edge calculation")
            self.assertIn("[CURRENT]", found)
            self.assertIn("engine/example.py:1-2", found)

    def test_connections_are_closed_after_record_and_search(self):
        real_connect = sqlite3.connect
        opened = []

        def tracking_connect(*args, **kwargs):
            connection = real_connect(*args, **kwargs)
            opened.append(connection)
            return connection

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine").mkdir()
            (root / "engine" / "sample.py").write_text("VALUE = 7\\n", encoding="utf-8")
            with patch("agents.evidence_memory.sqlite3.connect", side_effect=tracking_connect):
                record_evidence(root, "Sample value", "engine/sample.py", 1, 1, "VALUE = 7")
                search_evidence(root, "Sample value")

        self.assertEqual(len(opened), 2)
        for connection in opened:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute("SELECT 1")

    def test_rejects_excerpt_that_does_not_match_cited_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "docs" / "note.md").write_text("Evidence is bounded.\\n")
            with self.assertRaisesRegex(ValueError, "does not exactly occur"):
                record_evidence(root, "Claim", "docs/note.md", 1, 1, "invented evidence")

    def test_changed_source_is_marked_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine").mkdir()
            source = root / "engine" / "logic.py"
            source.write_text("VALUE = 1\\n")
            record_evidence(root, "Value is one", "engine/logic.py", 1, 1, "VALUE = 1")
            source.write_text("VALUE = 2\\n")
            found = search_evidence(root, "Value is one")
            self.assertIn("[STALE_SOURCE_CHANGED]", found)

    def test_missing_source_is_marked_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir()
            source = root / "tests" / "sample.py"
            source.write_text("assert True\\n")
            record_evidence(root, "Test sample", "tests/sample.py", 1, 1, "assert True")
            source.unlink()
            found = search_evidence(root, "Test sample")
            self.assertIn("[STALE_SOURCE_UNAVAILABLE]", found)

    def test_rejects_invalid_line_ranges_and_unapproved_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "docs" / "readme.md").write_text("Line one\\n")
            with self.assertRaises(ValueError):
                record_evidence(root, "Claim", "docs/readme.md", True, 1, "Line one")
            with self.assertRaises(ValueError):
                record_evidence(root, "Claim", ".env", 1, 1, "SECRET=abc")


if __name__ == "__main__":
    unittest.main()
