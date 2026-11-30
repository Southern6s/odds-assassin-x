import json
import tempfile
import unittest
from pathlib import Path

from engine.shared_brain_adapter import SharedBrainAdapter


class SharedBrainAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.adapter = SharedBrainAdapter(Path(self.temp.name) / "brain.jsonl",
                                          minimum_observations=2)
        self.row = {
            "market_ticker": "KXBTC15M-TEST",
            "out_of_sample": True,
            "forecast_at": "2026-01-01T00:00:00Z",
            "resolved_at": "2026-01-01T00:15:00Z",
            "underlying_symbol": "BTC-USD",
            "event_duration_seconds": 900,
            "is_binary": True,
            "settlement_source": "official_btc_index",
            "model_probability": 0.8,
            "market_yes_mid": 0.5,
            "outcome_yes": 1,
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_scores_only_after_maturity_and_against_market_baseline(self):
        early = self.adapter.score({"challenger": [self.row]},
                                   scored_as_of="2026-01-01T00:14:59Z")
        self.assertEqual(early["newly_scored"], 0)
        self.assertEqual(early["skipped"]["not_matured"], 1)
        late = self.adapter.score({"challenger": [self.row]},
                                  scored_as_of="2026-01-01T00:16:00Z")
        self.assertEqual(late["newly_scored"], 1)
        self.assertGreater(late["model_skill"]["challenger"]["brier_skill_vs_baseline"], 0)

    def test_scoring_is_idempotent(self):
        args = {"challenger": [self.row]}
        first = self.adapter.score(args, scored_as_of="2026-01-01T00:16:00Z")
        second = self.adapter.score(args, scored_as_of="2026-01-01T00:17:00Z")
        self.assertEqual(first["newly_scored"], 1)
        self.assertEqual(second["newly_scored"], 0)
        self.assertEqual(second["total_scored"], 1)

    def test_rejects_non_btc_or_non_15m_contracts(self):
        bad = dict(self.row, underlying_symbol="ETH-USD")
        result = self.adapter.score({"candidate": [bad]},
                                    scored_as_of="2026-01-01T01:00:00Z")
        self.assertEqual(result["newly_scored"], 0)
        self.assertEqual(result["skipped"]["not_btc_15m"], 1)

    def test_rejects_in_sample_rows(self):
        bad = dict(self.row, out_of_sample=False)
        result = self.adapter.score({"candidate": [bad]},
                                    scored_as_of="2026-01-01T01:00:00Z")
        self.assertEqual(result["newly_scored"], 0)
        self.assertEqual(result["skipped"]["not_btc_15m"], 1)

    def test_rejects_naive_timestamps_and_invalid_probability(self):
        bad_time = dict(self.row, forecast_at="2026-01-01T00:00:00")
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            self.adapter.score({"candidate": [bad_time]},
                               scored_as_of="2026-01-01T01:00:00Z")
        bad_probability = dict(self.row, model_probability=float("nan"))
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            self.adapter.score({"candidate": [bad_probability]},
                               scored_as_of="2026-01-01T01:00:00Z")

    def test_ledger_is_valid_jsonl_and_paper_only(self):
        self.adapter.score({"candidate": [self.row]},
                           scored_as_of="2026-01-01T01:00:00Z")
        saved = json.loads((Path(self.temp.name) / "brain.jsonl").read_text().strip())
        self.assertTrue(saved["paper_only"])
        self.assertFalse(saved["live_trading"])


if __name__ == "__main__":
    unittest.main()
