import json
import tempfile
import unittest
from pathlib import Path

from agents.evidence_memory import record_evidence
from agents.reasoning_runtime import (
    AgentProtocolError, list_project_files, read_project_file, read_project_files, run_agent,
)


class ReasoningRuntimeTests(unittest.TestCase):
    def test_allowlist_blocks_arbitrary_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("SECRET=x")
            with self.assertRaises(ValueError):
                read_project_file(root, ".env")

    def test_read_project_source_and_root_readme(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("BTC research")
            (root / "engine").mkdir()
            (root / "engine" / "depth_collector.py").write_text("def collect(): pass")
            self.assertIn("BTC research", read_project_file(root, "README.md"))
            self.assertIn("def collect", read_project_file(root, "engine/depth_collector.py"))

    def test_inventory_lists_real_files_but_not_secrets_or_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("readme")
            (root / "engine").mkdir()
            (root / "engine" / "depth_collector.py").write_text("source")
            (root / ".env").write_text("SECRET=x")
            (root / "artifacts").mkdir()
            (root / "artifacts" / "private.json").write_text("{}")
            inventory = list_project_files(root)
            self.assertIn("engine/depth_collector.py", inventory)
            self.assertNotIn(".env", inventory)
            self.assertNotIn("private.json", inventory)

    def test_batch_reads_multiple_files_with_explicit_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine").mkdir()
            (root / "engine" / "one.py").write_text("ONE")
            (root / "tests").mkdir()
            (root / "tests" / "two.py").write_text("TWO")
            output = read_project_files(root, ["engine/one.py", "tests/two.py"])
            self.assertIn("ONE", output)
            self.assertIn("TWO", output)
            with self.assertRaises(ValueError):
                read_project_files(root, ["engine/one.py"] * 6)

    def test_path_traversal_and_unapproved_directory_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine").mkdir()
            (root / "engine" / "safe.py").write_text("safe")
            with self.assertRaises(ValueError):
                read_project_file(root, "../outside.py")
            (root / "private").mkdir()
            (root / "private" / "notes.md").write_text("private")
            with self.assertRaises(ValueError):
                read_project_file(root, "private/notes.md")

    def test_tool_loop_saves_note_and_returns_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("BTC-only")
            replies = iter([
                json.dumps({"tool": "list_project_files", "arguments": {}}),
                json.dumps({"tool": "read_project_file", "arguments": {"path": "README.md"}}),
                json.dumps({"tool": "save_research_note", "arguments": {"note": "Finding: BTC-only."}}),
                json.dumps({"final": "Evidence reviewed; note saved."}),
            ])
            result = run_agent(root, endpoint="unused", model="test",
                               ask_model=lambda _: next(replies))
            self.assertIn("note saved", result)
            self.assertTrue((root / "artifacts/agent-notes/note-0001.md").exists())

    def test_runtime_exposes_independent_evidence_critic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine").mkdir()
            (root / "engine" / "sample.py").write_text("VALUE = 7\n", encoding="utf-8")
            record_evidence(root, "The value is seven", "engine/sample.py",
                            1, 1, "VALUE = 7")
            replies = iter([
                json.dumps({"tool": "list_project_files", "arguments": {}}),
                json.dumps({"tool": "audit_claims", "arguments": {
                    "claims": [{"claim": "The value is seven", "evidence_ids": [1]}]
                }}),
                json.dumps({"final": "Critic completed."}),
            ])
            seen_critic_result = []
            def ask(history):
                if len(history) >= 6:
                    seen_critic_result.append(history[-1]["content"])
                return next(replies)
            result = run_agent(root, endpoint="unused", model="test", ask_model=ask)
            self.assertIn("Critic completed", result)
            self.assertTrue(seen_critic_result)
            self.assertIn("EVIDENCE_CURRENT", seen_critic_result[0])

    def test_unavailable_tool_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(AgentProtocolError):
                run_agent(root, endpoint="unused", model="test",
                          ask_model=lambda _: json.dumps({
                              "tool": "execute_shell", "arguments": {"command": "whoami"}
                          }))

    def test_non_json_response_stops_immediately(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(AgentProtocolError, "prevent free-form repetition"):
                run_agent(Path(tmp), endpoint="unused", model="test",
                          ask_model=lambda _: "Thank you! Let me know if you need more help.")

    def test_inventory_must_be_first_tool_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(AgentProtocolError, "first tool call must inventory"):
                run_agent(root, endpoint="unused", model="test",
                          ask_model=lambda _: json.dumps({
                              "tool": "read_project_file",
                              "arguments": {"path": "README.md"}
                          }))

    def test_final_report_cannot_skip_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(AgentProtocolError, "inventoried before"):
                run_agent(Path(tmp), endpoint="unused", model="test",
                          ask_model=lambda _: json.dumps({"final": "unsupported"}))

    def test_symlinked_source_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root, external = Path(tmp), Path(outside)
            (root / "engine").mkdir()
            (external / "secret.py").write_text("secret")
            try:
                (root / "engine" / "linked.py").symlink_to(external / "secret.py")
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is unavailable on this platform")
            with self.assertRaises(ValueError):
                read_project_file(root, "engine/linked.py")

    def test_system_prompt_reserves_final_turn_and_discourages_repeated_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = 0

            def ask(history):
                nonlocal calls
                calls += 1
                system = history[0]["content"]
                self.assertIn("eighth model turn is reserved", system)
                self.assertIn("Do not repeat the inventory", system)
                self.assertIn("Never invent tool names", system)
                self.assertIn("name the exact test function", system)
                if calls == 1:
                    return json.dumps({"tool": "list_project_files", "arguments": {}})
                return json.dumps({"final": "No relevant source files were present."})

            report = run_agent(root, endpoint="unused", model="test", ask_model=ask)
            self.assertIn("No relevant source files", report)
            self.assertEqual(calls, 2)

    def test_final_report_budget_reminder_is_added_with_two_turns_left(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("No retention duration is documented.")
            calls = 0

            def ask(history):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return json.dumps({"tool": "list_project_files", "arguments": {}})
                if calls == 2:
                    return json.dumps({"tool": "read_project_file", "arguments": {"path": "README.md"}})
                self.assertIn("FINAL-REPORT BUDGET", history[-1]["content"])
                self.assertIn("say UNVERIFIED", history[-1]["content"])
                return json.dumps({"final": "Retention duration is UNVERIFIED."})

            report = run_agent(root, endpoint="unused", model="test",
                               ask_model=ask, max_turns=3)
            self.assertIn("UNVERIFIED", report)
            self.assertEqual(calls, 3)

    def test_tool_turn_limit_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(AgentProtocolError):
                run_agent(root, endpoint="unused", model="test", max_turns=1,
                          ask_model=lambda _: json.dumps({
                              "tool": "list_project_files", "arguments": {}
                          }))


if __name__ == "__main__":
    unittest.main()
