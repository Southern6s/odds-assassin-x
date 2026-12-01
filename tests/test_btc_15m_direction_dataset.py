import unittest
from datetime import datetime, timedelta, timezone

from engine.btc_15m_direction_dataset import (
    build_btc_15m_direction_dataset,
    load_btc_1m_candles,
)


def records(start=None, count=70, *, gap_at=None, target_close_delta=1.0):
    start = start or datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)
    result = []
    for index in range(count):
        if index == gap_at:
            continue
        stamp = start + timedelta(minutes=index + 1)
        close = 100_000.0 + index
        if index == 45:
            close += target_close_delta
        result.append({
            "provider": "coinbase_exchange",
            "product_id": "BTC-USD",
            "granularity_seconds": 60,
            "timestamp": stamp.isoformat(),
            "open": close - 0.2,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 10.0 + index,
            "is_complete": True,
        })
    return result


class BTC15mDirectionDatasetTests(unittest.TestCase):
    def test_builds_aligned_btc_only_samples_with_future_label(self):
        data = records(count=70)
        data += [{
            "product_id": "ETH-USD", "granularity_seconds": 60,
            "timestamp": "2026-11-01T00:46:00+00:00",
            "open": 1, "high": 2, "low": 1, "close": 2,
            "volume": 10, "is_complete": True,
        }]
        report = build_btc_15m_direction_dataset(data)
        self.assertGreater(report["samples"], 0)
        self.assertEqual(report["asset"], "BTC-USD")
        self.assertFalse(report["kalshi_settlement_equivalence"])
        for row in report["dataset"]:
            forecast = datetime.fromisoformat(row["forecast_at"])
            target = datetime.fromisoformat(row["target_at"])
            self.assertEqual(int(forecast.timestamp()) % 900, 0)
            self.assertEqual((target - forecast).total_seconds(), 900)
            self.assertEqual(row["asset"], "BTC-USD")
            self.assertEqual(row["source_latest_timestamp"], row["forecast_at"])
            self.assertEqual(row["target_btc_up_15m"], int(row["btc_target_close"] > row["btc_reference_close"]))
            self.assertEqual(set(row["features"]), set(report["feature_names"]))

    def test_future_window_gap_prevents_sample(self):
        data = records(count=70, gap_at=40)
        report = build_btc_15m_direction_dataset(data)
        # Missing a required future minute invalidates the sample at 00:30.
        self.assertFalse(any(row["forecast_at"] == "2026-11-01T00:30:00+00:00" for row in report["dataset"]))

    def test_history_gap_prevents_sample(self):
        data = records(count=70, gap_at=10)
        report = build_btc_15m_direction_dataset(data)
        self.assertFalse(any(row["forecast_at"] == "2026-11-01T00:30:00+00:00" for row in report["dataset"]))

    def test_conflicting_duplicate_candles_are_rejected(self):
        data = records(count=40)
        data.append(dict(data[0], close=data[0]["close"] + 1, high=data[0]["high"] + 1))
        with self.assertRaisesRegex(ValueError, "conflicting BTC candles"):
            load_btc_1m_candles(data)

    def test_only_complete_btc_one_minute_candles_are_used(self):
        data = records(count=30)
        data.append(dict(data[0], is_complete=False, timestamp="2026-11-01T00:50:00+00:00"))
        data.append(dict(data[0], granularity_seconds=300, timestamp="2026-11-01T00:51:00+00:00"))
        loaded = load_btc_1m_candles(data)
        self.assertEqual(len(loaded), 30)


if __name__ == "__main__":
    unittest.main()
