import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from engine.forecast_ledger import ForecastLedger


class ForecastLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.ledger = ForecastLedger(Path(self.temp.name) / "ledger.sqlite3")
        self.cutoff = datetime(2026, 11, 1, 12, tzinfo=timezone.utc)

    def tearDown(self):
        self.temp.cleanup()

    def record(self, ticker="BTC15M-1", model="model-a", p=0.7, regime="trend"):
        return self.ledger.record_forecast(
            market_ticker=ticker,
            forecast_at=self.cutoff,
            model_id=model,
            model_version="v1",
            probability_yes=p,
            market_yes_mid=0.55,
            regime=regime,
            data_snapshot_id="snapshot-001",
            feature_schema_version="btc-15m-v1",
            source_timestamps={"btc_candle": self.cutoff - timedelta(seconds=1)},
        )

    def test_records_forecast_and_rejects_future_inputs(self):
        self.assertTrue(self.record())
        with self.assertRaisesRegex(ValueError, "future input"):
            self.ledger.record_forecast(
                market_ticker="BTC15M-2", forecast_at=self.cutoff,
                model_id="model-a", model_version="v1", probability_yes=0.6,
                data_snapshot_id="snapshot-002", feature_schema_version="v1",
                source_timestamps={"btc": self.cutoff + timedelta(seconds=1)},
            )

    def test_duplicate_is_idempotent_but_conflicting_rewrite_is_rejected(self):
        self.assertTrue(self.record())
        self.assertFalse(self.record())
        with self.assertRaisesRegex(ValueError, "conflicting content"):
            self.record(p=0.71)

    def test_settlement_must_follow_forecast_and_cannot_be_rewritten(self):
        self.record()
        with self.assertRaisesRegex(ValueError, "after every recorded forecast"):
            self.ledger.record_settlement(
                market_ticker="BTC15M-1", resolved_at=self.cutoff,
                outcome_yes=1, settlement_source="official",
            )
        resolved = self.cutoff + timedelta(minutes=15)
        self.assertTrue(self.ledger.record_settlement(
            market_ticker="BTC15M-1", resolved_at=resolved,
            outcome_yes=1, settlement_source="official-kalshi",
        ))
        self.assertFalse(self.ledger.record_settlement(
            market_ticker="BTC15M-1", resolved_at=resolved,
            outcome_yes=1, settlement_source="official-kalshi",
        ))
        with self.assertRaisesRegex(ValueError, "conflicting settlement"):
            self.ledger.record_settlement(
                market_ticker="BTC15M-1", resolved_at=resolved,
                outcome_yes=0, settlement_source="official-kalshi",
            )

    def test_evaluation_scores_model_market_and_regimes(self):
        for index in range(25):
            ticker = f"BTC15M-{index}"
            p = 0.8 if index % 2 == 1 else 0.2
            self.ledger.record_forecast(
                market_ticker=ticker,
                forecast_at=self.cutoff + timedelta(minutes=index),
                model_id="challenger", model_version="v2",
                probability_yes=p, market_yes_mid=0.5,
                regime="high_vol" if index < 20 else "low_vol",
                data_snapshot_id=f"snapshot-{index}",
                feature_schema_version="btc-15m-v1",
                source_timestamps={"btc": self.cutoff + timedelta(minutes=index)},
            )
            self.ledger.record_settlement(
                market_ticker=ticker,
                resolved_at=self.cutoff + timedelta(minutes=index, seconds=900),
                outcome_yes=int(index % 2 == 1),
                settlement_source="official",
            )
        report = self.ledger.evaluate(min_regime_observations=20)
        item = report["leaderboard"][0]
        self.assertEqual(item["all_forecasts"]["observations"], 25)
        self.assertAlmostEqual(item["all_forecasts"]["brier"], 0.04, places=12)
        self.assertEqual(item["market_quote_matched"]["model"]["observations"], 25)
        self.assertEqual(item["regime_scores"]["high_vol"]["observations"], 20)
        self.assertNotIn("low_vol", item["regime_scores"])
        self.assertTrue(report["paper_only"])
        self.assertFalse(report["live_trading"])
        self.assertEqual(report["promotion_status"], "not_implemented_requires_independent_gates")

    def test_requires_timezone_aware_timestamps(self):
        with self.assertRaisesRegex(ValueError, "timezone"):
            self.ledger.record_forecast(
                market_ticker="BTC15M-X", forecast_at="2026-11-01T12:00:00",
                model_id="m", model_version="v1", probability_yes=0.5,
                data_snapshot_id="s", feature_schema_version="v1",
                source_timestamps={"btc": "2026-11-01T11:59:00+00:00"},
            )


if __name__ == "__main__":
    unittest.main()
