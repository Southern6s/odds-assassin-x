import unittest
from datetime import datetime, timezone

from engine.crypto_features import build_crypto_ohlcv_features


class CryptoFeatureTests(unittest.TestCase):
    def setUp(self):
        self.candles = [
            {"timestamp": f"2026-01-01T00:{minute:02d}:00Z",
             "open": 100 + minute, "high": 102 + minute,
             "low": 99 + minute, "close": 101 + minute, "volume": 10 + minute}
            for minute in range(25)
        ]

    def test_uses_only_completed_candles_and_calculates_features(self):
        future = dict(self.candles[-1], timestamp="2026-01-01T01:00:00Z", close=9999)
        result = build_crypto_ohlcv_features(
            self.candles + [future],
            as_of=datetime(2026, 1, 1, 0, 24, tzinfo=timezone.utc),
        )
        self.assertEqual(result["feature_crypto_candle_count"], 25)
        self.assertAlmostEqual(result["feature_crypto_return_1"], 1 / 124)
        self.assertIsNotNone(result["feature_crypto_realized_volatility"])
        self.assertEqual(result["feature_crypto_status"], "ready_for_research")

    def test_insufficient_history_fails_closed(self):
        result = build_crypto_ohlcv_features(
            self.candles[:3],
            as_of=datetime(2026, 1, 1, 0, 2, tzinfo=timezone.utc),
        )
        self.assertEqual(result["feature_crypto_status"], "insufficient_history")
        self.assertIsNone(result["feature_crypto_return_20"])
        self.assertIsNone(result["feature_crypto_volume_zscore"])

    def test_rejects_duplicate_timestamps_and_bad_prices(self):
        duplicated = self.candles[:2] + [dict(self.candles[1])]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_crypto_ohlcv_features(
                duplicated, as_of=datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
            )
        broken = [dict(self.candles[0], high=1)]
        with self.assertRaises(ValueError):
            build_crypto_ohlcv_features(
                broken, as_of=datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
            )


if __name__ == "__main__":
    unittest.main()
