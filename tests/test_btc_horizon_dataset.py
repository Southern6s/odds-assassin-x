import unittest
from datetime import datetime, timedelta, timezone

from engine.btc_horizon_dataset import build_btc_horizon_dataset


class BtcHorizonDatasetTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.candles = []
        for minute in range(50):
            close = 100.0 + minute
            self.candles.append({
                "timestamp": (self.start + timedelta(minutes=minute)).isoformat(),
                "open": close - 0.2,
                "high": close + 0.5,
                "low": close - 0.5,
                "close": close,
                "volume": 100.0 + minute,
            })

    def test_builds_exact_15m_target_and_point_in_time_features(self):
        cutoff = self.start + timedelta(minutes=24)
        report = build_btc_horizon_dataset(self.candles, [cutoff])
        self.assertEqual(report["row_count"], 1)
        row = report["rows"][0]
        self.assertEqual(row["horizon_seconds"], 900)
        self.assertEqual(row["target_at"], (cutoff + timedelta(minutes=15)).isoformat())
        self.assertAlmostEqual(row["target_return"], 15 / 124)
        self.assertEqual(row["target_up"], 1)
        self.assertEqual(row["feature_crypto_latest_candle_at"], cutoff.isoformat())
        self.assertFalse(report["kalshi_contract_label"])
        self.assertFalse(report["live_trading"])

    def test_future_candle_changes_target_but_not_features(self):
        cutoff = self.start + timedelta(minutes=24)
        altered = [dict(item) for item in self.candles]
        target_index = 39
        altered[target_index]["open"] = 5000
        altered[target_index]["high"] = 6000
        altered[target_index]["low"] = 4000
        altered[target_index]["close"] = 5500
        altered[target_index]["volume"] = 999999
        original = build_btc_horizon_dataset(self.candles, [cutoff])["rows"][0]
        changed = build_btc_horizon_dataset(altered, [cutoff])["rows"][0]
        feature_keys = [key for key in original if key.startswith("feature_")]
        self.assertEqual({key: original[key] for key in feature_keys},
                         {key: changed[key] for key in feature_keys})
        self.assertNotEqual(original["target_return"], changed["target_return"])

    def test_missing_exact_cutoff_or_horizon_abstains(self):
        cutoff = self.start + timedelta(minutes=24)
        no_cutoff = build_btc_horizon_dataset(self.candles, [cutoff + timedelta(seconds=30)])
        self.assertEqual(no_cutoff["skipped"][0]["reason"], "no_exact_cutoff_candle")
        no_horizon = build_btc_horizon_dataset(self.candles[:35], [cutoff])
        self.assertEqual(no_horizon["skipped"][0]["reason"], "no_exact_horizon_candle")

    def test_duplicate_timestamps_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_btc_horizon_dataset(
                self.candles + [dict(self.candles[0])],
                [self.start + timedelta(minutes=24)],
            )

    def test_future_candle_is_not_used_as_a_feature(self):
        cutoff = self.start + timedelta(minutes=24)
        row = build_btc_horizon_dataset(self.candles, [cutoff])["rows"][0]
        self.assertEqual(row["feature_crypto_candle_count"], 25)
        self.assertLessEqual(datetime.fromisoformat(row["feature_crypto_latest_candle_at"]), cutoff)


if __name__ == "__main__":
    unittest.main()
