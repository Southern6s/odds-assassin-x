import unittest
from datetime import datetime, timezone

from engine.shadow_features import attach_point_in_time_trade_features


class ShadowFeatureTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "captured_at": "2026-11-29T12:30:00+00:00",
            "market": {"ticker": "TICKER-A", "event_ticker": "EVENT-A"},
        }
        self.trade = {
            "trade_id": "trade-1",
            "ticker": "TICKER-A",
            "created_time": "2026-11-29T11:30:00+00:00",
            "count": 5,
            "yes_price": 0.6,
            "no_price": 0.4,
            "taker_outcome_side": "yes",
            "taker_book_side": "bid",
            "is_block_trade": False,
        }

    def test_attaches_completed_bucket_using_historical_feature_names(self):
        result = attach_point_in_time_trade_features(
            [self.record], [self.trade], bucket_seconds=3600
        )[0]
        self.assertEqual(result["feature_status"], "completed_event_bucket_attached")
        self.assertEqual(result["feature_trade_count"], 1)
        self.assertAlmostEqual(result["feature_contract_volume"], 5)
        self.assertAlmostEqual(result["feature_yes_vwap"], 0.6)
        self.assertEqual(result["feature_market_count"], 1)

    def test_does_not_use_partial_current_bucket(self):
        record = dict(self.record, captured_at="2026-11-29T11:45:00+00:00")
        result = attach_point_in_time_trade_features(
            [record], [self.trade], bucket_seconds=3600
        )[0]
        self.assertEqual(result["feature_status"], "opt_out_missing_completed_trade_bucket")
        self.assertNotIn("feature_trade_count", result)

    def test_does_not_use_future_trades(self):
        trade = dict(self.trade, created_time="2026-11-29T12:40:00+00:00")
        result = attach_point_in_time_trade_features(
            [self.record], [trade], bucket_seconds=3600
        )[0]
        self.assertEqual(result["feature_status"], "opt_out_missing_completed_trade_bucket")

    def test_unknown_event_fails_closed(self):
        record = {
            "captured_at": self.record["captured_at"],
            "market": {"ticker": "TICKER-B"},
        }
        result = attach_point_in_time_trade_features(
            [record], [self.trade], bucket_seconds=3600
        )[0]
        self.assertEqual(result["feature_status"], "opt_out_missing_completed_trade_bucket")


if __name__ == "__main__":
    unittest.main()
