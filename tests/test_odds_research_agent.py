import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.odds_research_agent import (
    build_context, extract_output_text, request_analysis,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


class ResearchAgentTests(unittest.TestCase):
    def test_context_reads_only_allowlisted_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("BTC project")
            (root / ".env").write_text("SECRET=do-not-read")
            result = build_context(root)
            self.assertIn("BTC project", result)
            self.assertNotIn("SECRET", result)

    def test_extract_output_text(self):
        result = extract_output_text({"output": [{
            "type": "message",
            "content": [{"type": "output_text", "text": "Research memo"}],
        }]})
        self.assertEqual(result, "Research memo")

    def test_empty_output_rejected(self):
        with self.assertRaises(RuntimeError):
            extract_output_text({"output": []})

    def test_request_uses_responses_api_and_store_false(self):
        captured = {}

        def fake_opener(request, timeout):
            captured["url"] = request.full_url
            captured["body"] = json.loads(request.data)
            captured["auth"] = request.headers.get("Authorization")
            return FakeResponse({"output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "Assessment"}],
            }]})

        result = request_analysis("context", api_key="test-key",
                                  model="test-model", opener=fake_opener)
        self.assertEqual(result, "Assessment")
        self.assertTrue(captured["url"].endswith("/v1/responses"))
        self.assertFalse(captured["body"]["store"])
        self.assertEqual(captured["body"]["model"], "test-model")
        self.assertEqual(captured["auth"], "Bearer test-key")
        self.assertIn("paper-only", captured["body"]["instructions"])


if __name__ == "__main__":
    unittest.main()
