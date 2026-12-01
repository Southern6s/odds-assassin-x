import tempfile
import unittest
from pathlib import Path

from agents.evidence_memory import record_evidence
from agents.independent_critic import audit_claims


class IndependentCriticTests(unittest.TestCase):
    def _fixture(self, root):
        (root / "engine").mkdir()
        source = root / "engine" / "sample.py"
        source.write_text("VALUE = 7\n", encoding="utf-8")
        record_evidence(root, "The sample value is seven", "engine/sample.py",
                        1, 1, "VALUE = 7")
        return source

    def test_current_evidence_is_reported_as_integrity_not_semantic_proof(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._fixture(root)
            report = audit_claims(root, [{"claim": "The sample value is seven",
                                           "evidence_ids": [1]}])
            self.assertIn("[EVIDENCE_CURRENT]", report)
            self.assertIn("CURRENT_SOURCE_MATCH", report)

    def test_changed_source_is_flagged_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._fixture(root)
            source.write_text("VALUE = 8\n", encoding="utf-8")
            report = audit_claims(root, [{"claim": "The sample value is seven",
                                           "evidence_ids": [1]}])
            self.assertIn("[EVIDENCE_STALE_OR_INVALID]", report)
            self.assertIn("STALE_SOURCE_CHANGED", report)

    def test_missing_evidence_is_unverified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._fixture(root)
            report = audit_claims(root, [{"claim": "Unsupported claim",
                                                "evidence_ids": [999]}])
            self.assertIn("[UNVERIFIED]", report)
            self.assertIn("#999=missing", report)

    def test_rejects_unbounded_or_malformed_claims(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                audit_claims(Path(tmp), [{"claim": "No citation",
                                           "evidence_ids": []}])
            with self.assertRaises(ValueError):
                audit_claims(Path(tmp), [{"claim": "Bad ID",
                                           "evidence_ids": [True]}])


if __name__ == "__main__":
    unittest.main()
