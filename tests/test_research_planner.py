import sqlite3
import tempfile
import unittest
from pathlib import Path

from agents.evidence_memory import record_evidence
from agents.research_planner import (
    create_research_plan, get_research_plan, record_task_outcome,
)


class ResearchPlannerTests(unittest.TestCase):
    def _fixture(self, root):
        (root / "engine").mkdir()
        source = root / "engine" / "sample.py"
        source.write_text("VALUE = 7\n", encoding="utf-8")
        plan = create_research_plan(root, "Verify the sample implementation", [{
            "title": "Inspect sample",
            "question": "What value is defined?",
            "acceptance_criteria": "Cite the exact source line."
        }])
        task_id = sqlite3.connect(root / "artifacts/agent-memory/research-plans.sqlite3").execute(
            "SELECT id FROM tasks"
        ).fetchone()[0]
        return source, int(plan.split("#")[1].split()[0]), task_id

    def test_creates_and_reads_pending_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, plan_id, task_id = self._fixture(root)
            result = get_research_plan(root, plan_id)
            self.assertIn("TASK #" + str(task_id) + " [pending]", result)
            self.assertIn("Verify the sample implementation", result)

    def test_completed_task_requires_current_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _, task_id = self._fixture(root)
            with self.assertRaisesRegex(ValueError, "require at least one evidence"):
                record_task_outcome(root, task_id, "completed", "Verified")
            record_evidence(root, "The sample value is seven", "engine/sample.py",
                            1, 1, "VALUE = 7")
            result = record_task_outcome(root, task_id, "completed", "Verified source value", [1])
            self.assertIn("completed outcome", result)

    def test_stale_evidence_cannot_complete_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _, task_id = self._fixture(root)
            record_evidence(root, "The sample value is seven", "engine/sample.py",
                            1, 1, "VALUE = 7")
            source.write_text("VALUE = 8\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "is stale"):
                record_task_outcome(root, task_id, "completed", "Verified", [1])

    def test_outcomes_are_append_only_and_latest_status_is_shown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, plan_id, task_id = self._fixture(root)
            record_task_outcome(root, task_id, "blocked", "Need additional source")
            record_task_outcome(root, task_id, "inconclusive", "Evidence remains insufficient")
            result = get_research_plan(root, plan_id)
            self.assertIn("[inconclusive]", result)
            db = sqlite3.connect(root / "artifacts/agent-memory/research-plans.sqlite3")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0], 2)


    def test_completed_task_becomes_stale_when_source_changes_later(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, plan_id, task_id = self._fixture(root)
            record_evidence(root, "The sample value is seven", "engine/sample.py",
                            1, 1, "VALUE = 7")
            record_task_outcome(root, task_id, "completed", "Verified source value", [1])
            self.assertIn("[completed]", get_research_plan(root, plan_id))
            source.write_text("VALUE = 9\\n", encoding="utf-8")
            self.assertIn("[stale_evidence]", get_research_plan(root, plan_id))

    def test_rejects_oversized_plans_and_invalid_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                create_research_plan(root, "goal", [])
            _, _, task_id = self._fixture(root)
            with self.assertRaises(ValueError):
                record_task_outcome(root, task_id, "done", "Not an allowed outcome")


if __name__ == "__main__":
    unittest.main()
