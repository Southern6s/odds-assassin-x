import unittest
from engine.btc_transfer_dataset import attach_btc_transfer_features


class BTCTransferDatasetTests(unittest.TestCase):
    def setUp(self):
        self.times = [f"2026-01-01T00:{i:02d}:00Z" for i in (0, 1, 2, 3)]
        self.series = {
            "BTC-USD": [{"timestamp": t, "close": 100 + i} for i, t in enumerate(self.times)],
            "NQ=F": [{"timestamp": t, "close": 200 + 2*i} for i, t in enumerate(self.times)],
        }
        self.base = {
            "market_ticker": "KXBTC15M-TEST",
            "forecast_at": self.times[-1],
            "underlying_symbol": "BTC-USD",
            "event_duration_seconds": 900,
            "is_binary": True,
            "settlement_source": "Kalshi BTC settlement index",
        }

    def test_attaches_only_past_or_at_forecast_time_features(self):
        future = {"timestamp": "2026-01-01T00:04:00Z", "close": 10000}
        self.series["BTC-USD"].append(future)
        report = attach_btc_transfer_features([self.base], self.series,
            context_symbols=("NQ=F",), max_staleness_seconds=60)
        self.assertEqual(report["eligible_rows"], 1)
        row = report["rows"][0]
        self.assertEqual(row["cross_asset_features_as_of"], self.times[-1].replace("Z", "+00:00"))
        self.assertEqual(row["prediction_target"], "BTC_KALSHI_15M")
        self.assertTrue(row["cross_asset_research_only"])
        self.assertNotEqual(row["feature_cross_asset_btc_close"], 10000)
        self.assertIn("feature_peer_nq_f_corr_btc", report["feature_names"])

    def test_non_btc_contracts_are_excluded(self):
        other = dict(self.base, underlying_symbol="ETH-USD")
        report = attach_btc_transfer_features([other], self.series, context_symbols=("NQ=F",))
        self.assertEqual(report["eligible_rows"], 0)
        self.assertEqual(report["skipped"]["not_btc_15m"], 1)

    def test_non_15m_and_naive_forecasts_are_excluded(self):
        short = dict(self.base, event_duration_seconds=300)
        naive = dict(self.base, forecast_at="2026-01-01T00:03:00")
        report = attach_btc_transfer_features([short, naive], self.series, context_symbols=("NQ=F",))
        self.assertEqual(report["eligible_rows"], 0)
        self.assertEqual(report["skipped"]["not_btc_15m"], 1)
        self.assertEqual(report["skipped"]["invalid_forecast_time"], 1)

    def test_missing_peer_is_explicit_not_imputed(self):
        report = attach_btc_transfer_features([self.base], {"BTC-USD": self.series["BTC-USD"]},
            context_symbols=("NQ=F",), max_staleness_seconds=60)
        row = report["rows"][0]
        self.assertEqual(row["feature_peer_nq_f_status"], "missing")
        self.assertIsNone(row["feature_peer_nq_f_corr_btc"])

    def test_stale_btc_abstains(self):
        stale_row = dict(self.base, forecast_at="2026-01-01T00:05:00Z")
        report = attach_btc_transfer_features([stale_row], self.series,
            context_symbols=("NQ=F",), max_staleness_seconds=1)
        self.assertEqual(report["eligible_rows"], 0)
        self.assertEqual(report["skipped"]["btc_data_unavailable"], 1)


if __name__ == "__main__":
    unittest.main()
