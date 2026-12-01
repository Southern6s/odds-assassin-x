import unittest
from datetime import datetime, timedelta, timezone

from engine.btc_horizon_dataset import build_btc_horizon_dataset


class BtcHorizonDatasetTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.candles = []
        for minute in range(50):
            close = 100.0 + minute
            stamp = self.start + timedelta(minutes=minute)
            self.candles.append({
                "timestamp": stamp.isoformat(),
                "available_at": (stamp + timedelta(seconds=1)).isoformat(),
                "open": close - 0.2,
                "high": close + 0.5,
                "low": close - 0.5,
                "close": close,
                "volume": 100.0 + minute,
            })

    def test_builds_exact_15m_target_from_latest_available_anchor(self):
        forecast_at = self.start + timedelta(minutes=24, seconds=2)
        report = build_btc_horizon_dataset(self.candles, [forecast_at])
        self.assertEqual(report["row_count"], 1)
        row = report["rows"][0]
        self.assertEqual(row["horizon_seconds"], 900)
        self.assertEqual(row["feature_anchor_at"], (self.start + timedelta(minutes=24)).isoformat())
        self.assertEqual(row["target_at"], (self.start + timedelta(minutes=39)).isoformat())
        self.assertEqual(row["actual_forecast_to_target_seconds"], 898)
        self.assertAlmostEqual(row["target_return"], 15 / 124)
        self.assertEqual(row["target_up"], 1)
        self.assertEqual(row["feature_crypto_latest_candle_at"], row["feature_anchor_at"])
        self.assertTrue(row["availability_verified"])
        self.assertFalse(report["kalshi_contract_label"])
        self.assertFalse(report["live_trading"])

    def test_future_candle_changes_target_but_not_features(self):
        forecast_at = self.start + timedelta(minutes=24, seconds=2)
        altered = [dict(item) for item in self.candles]
        target_index = 39
        altered[target_index]["open"] = 5000
        altered[target_index]["high"] = 6000
        altered[target_index]["low"] = 4000
        altered[target_index]["close"] = 5500
        altered[target_index]["volume"] = 999999
        original = build_btc_horizon_dataset(self.candles, [forecast_at])["rows"][0]
        changed = build_btc_horizon_dataset(altered, [forecast_at])["rows"][0]
        feature_keys = [key for key in original if key.startswith("feature_")]
        self.assertEqual({key: original[key] for key in feature_keys},
                         {key: changed[key] for key in feature_keys})
        self.assertNotEqual(original["target_return"], changed["target_return"])

    def test_missing_exact_horizon_abstains(self):
        forecast_at = self.start + timedelta(minutes=24, seconds=2)
        no_horizon = build_btc_horizon_dataset(self.candles[:35], [forecast_at])
        self.assertEqual(no_horizon["skipped"][0]["reason"], "no_exact_horizon_candle")

    def test_missing_availability_metadata_abstains(self):
        legacy = [{key: value for key, value in candle.items() if key != "available_at"}
                  for candle in self.candles]
        forecast_at = self.start + timedelta(minutes=24, seconds=2)
        report = build_btc_horizon_dataset(legacy, [forecast_at])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["skipped"][0]["reason"], "no_verified_available_features")

    def test_candle_downloaded_after_forecast_is_excluded(self):
        forecast_at = self.start + timedelta(minutes=24, seconds=2)
        delayed = [dict(item) for item in self.candles]
        delayed[24]["available_at"] = (forecast_at + timedelta(seconds=1)).isoformat()
        report = build_btc_horizon_dataset(delayed, [forecast_at])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["skipped"][0]["reason"], "stale_or_missing_btc_features")

    def test_future_candle_is_not_used_as_a_feature(self):
        forecast_at = self.start + timedelta(minutes=24, seconds=2)
        row = build_btc_horizon_dataset(self.candles, [forecast_at])["rows"][0]
        self.assertEqual(row["feature_crypto_candle_count"], 25)
        self.assertLessEqual(datetime.fromisoformat(row["feature_crypto_latest_candle_at"]), forecast_at)

    def test_rejects_availability_before_candle_close(self):
        bad = [dict(item) for item in self.candles]
        bad[0]["available_at"] = (self.start - timedelta(seconds=1)).isoformat()
        with self.assertRaisesRegex(ValueError, "cannot precede"):
            build_btc_horizon_dataset(bad, [self.start + timedelta(minutes=24)])

    def test_duplicate_timestamps_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_btc_horizon_dataset(
                self.candles + [dict(self.candles[0])],
                [self.start + timedelta(minutes=24, seconds=2)],
            )


if __name__ == "__main__":
    unittest.main()
