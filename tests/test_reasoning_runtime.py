import json
import tempfile
import unittest
from pathlib import Path

from agents.reasoning_runtime import (
    AgentProtocolError, read_project_file, run_agent, run_unit_tests,
)


class ReasoningRuntimeTests(unittest.TestCase):
    def test_allowlist_blocks_arbitrary_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("SECRET=x")
            with self.assertRaises(ValueError):
                read_project_file(root, ".env")

    def test_read_allowlisted_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("BTC research")
            self.assertIn("BTC research", read_project_file(root, "README.md"))

    def test_tool_loop_saves_note_and_returns_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("BTC-only")
            replies = iter([
                json.dumps({"tool": "read_project_file", "arguments": {"path": "README.md"}}),
                json.dumps({"tool": "save_research_note", "arguments": {"note": "Finding: BTC-only."}}),
                json.dumps({"final": "Evidence reviewed; note saved."}),
            ])
            result = run_agent(root, endpoint="unused", model="test",
                               ask_model=lambda _: next(replies))
            self.assertIn("note saved", result)
            self.assertTrue((root / "artifacts/agent-notes/note-0001.md").exists())

    def test_unavailable_tool_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(AgentProtocolError):
                run_agent(root, endpoint="unused", model="test",
                          ask_model=lambda _: json.dumps({
                              "tool": "execute_shell", "arguments": {"command": "whoami"}
                          }))

    def test_tool_turn_limit_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(AgentProtocolError):
                run_agent(root, endpoint="unused", model="test", max_turns=1,
                          ask_model=lambda _: json.dumps({
                              "tool": "read_project_file", "arguments": {"path": "README.md"}
                          }))


if __name__ == "__main__":
    unittest.main()
