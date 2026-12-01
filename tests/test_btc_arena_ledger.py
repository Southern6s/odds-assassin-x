import tempfile
import unittest
from pathlib import Path

from engine.btc_arena_ledger import ArenaLedger


class ArenaLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.ledger = ArenaLedger(Path(self.temp.name) / "arena.sqlite")
        self.ledger.create_replay(
            "replay-1", data_snapshot_hash="data-sha",
            execution_config_hash="config-sha",
            created_at="2026-12-01T12:00:00Z",
            accounts=[
                {"model_id": "model-a", "model_version": "v1", "starting_bankroll": 100},
                {"model_id": "model-b", "model_version": "v3", "starting_bankroll": 100},
            ],
        )

    def tearDown(self):
        self.temp.cleanup()

    def event(self, model="model-a", event_id="e1", at="2026-12-01T12:01:00Z",
              payload=None):
        return self.ledger.append_event(
            "replay-1", model, event_id=event_id, event_type="DECISION",
            occurred_at=at, market_ticker="KXBTC15M-TEST",
            payload=payload or {"action": "ABSTAIN"},
        )

    def test_accounts_are_separate_and_seeded_equally(self):
        summary = self.ledger.replay_summary("replay-1")
        self.assertEqual(len(summary["accounts"]), 2)
        self.assertEqual({a["starting_bankroll"] for a in summary["accounts"]}, {100.0})
        self.event()
        self.assertEqual(len(self.ledger.account_history("replay-1", "model-b")), 0)

    def test_identical_duplicate_is_idempotent(self):
        first = self.event()
        second = self.event()
        self.assertFalse(first["idempotent_duplicate"])
        self.assertTrue(second["idempotent_duplicate"])
        self.assertEqual(len(self.ledger.account_history("replay-1", "model-a")), 1)

    def test_conflicting_duplicate_is_rejected(self):
        self.event()
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.event(payload={"action": "BUY"})

    def test_events_cannot_move_backwards_in_time(self):
        self.event(at="2026-12-01T12:02:00Z")
        with self.assertRaisesRegex(ValueError, "move backwards"):
            self.event(event_id="e2", at="2026-12-01T12:01:30Z")

    def test_hive_report_is_blocked_until_replay_is_sealed(self):
        with self.assertRaisesRegex(ValueError, "until replay is sealed"):
            self.ledger.publish_hive_report(
                "replay-1", "model-a", {"finding": "test"},
                published_at="2026-12-01T12:03:00Z",
            )
        self.ledger.seal_replay("replay-1", sealed_at="2026-12-01T12:03:00Z")
        result = self.ledger.publish_hive_report(
            "replay-1", "model-a", {"finding": "test"},
            published_at="2026-12-01T12:04:00Z",
        )
        self.assertTrue(result["post_market_only"])

    def test_sealed_replay_rejects_more_events(self):
        self.ledger.seal_replay("replay-1", sealed_at="2026-12-01T12:03:00Z")
        with self.assertRaisesRegex(ValueError, "sealed replay"):
            self.event()

    def test_naive_timestamps_and_invalid_bankroll_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "timezone"):
            self.event(at="2026-12-01T12:01:00")
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            ArenaLedger(Path(self.temp.name) / "other.sqlite").create_replay(
                "bad", data_snapshot_hash="d", execution_config_hash="c",
                created_at="2026-12-01T12:00:00Z",
                accounts=[{"model_id": "x", "model_version": "v1",
                           "starting_bankroll": float("nan")}],
            )


if __name__ == "__main__":
    unittest.main()
