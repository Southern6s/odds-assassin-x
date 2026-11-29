import unittest

from engine.shadow_pipeline import run_shadow_inference


FEATURES = (
    "trade_count", "contract_volume", "block_contract_volume", "yes_vwap",
    "no_vwap", "market_count", "yes_bid_contracts", "yes_ask_contracts",
    "no_bid_contracts", "no_ask_contracts",
)


class ShadowPipelineTests(unittest.TestCase):
    def test_generates_paper_forecast_with_exchange_event_catalog(self):
        training = []
        for index, label in enumerate((0, 1, 0, 1)):
            row = {
                "forecast_at": f"2026-11-20T0{index}:00:00+00:00",
                "resolved_at": f"2026-11-20T1{index}:00:00+00:00",
                "probability_label_yes": label,
            }
            for name in FEATURES:
                row[f"feature_{name}"] = float(index + 1)
            training.append(row)
        shadow = [{
            "captured_at": "2026-11-29T12:30:00+00:00",
            "ticker": "MKT-1",
            "market": {"ticker": "MKT-1", "event_ticker": "EVT-1",
                       "category": "Sports"},
            "quote": {"yes_bid": 0.4, "yes_ask": 0.5},
        }]
        trades = [{
            "trade_id": "trade-1", "ticker": "MKT-1",
            "created_time": "2026-11-29T11:30:00+00:00",
            "count": 3, "yes_price": 0.6, "no_price": 0.4,
            "taker_outcome_side": "yes", "taker_book_side": "bid",
            "is_block_trade": False,
        }]
        report = {"category_leaderboard": [
            {"category": "Sports", "status": "PAPER_RESEARCH_ELIGIBLE"}
        ]}
        result = run_shadow_inference(
            training, shadow, trades, report,
            market_catalog=[
                {"ticker": "MKT-1", "event_ticker": "EVT-1"},
                {"ticker": "MKT-2", "event_ticker": "EVT-1"},
            ],
            min_training_rows=2,
        )[0]
        self.assertEqual(result["forecast_status"], "forecast_generated_paper_only")
        self.assertIsNotNone(result["model_probability_yes"])
        self.assertEqual(result["feature_market_count"], 1)
        self.assertTrue(result["paper_only"])
        self.assertFalse(result["live_trading"])

    def test_missing_completed_bucket_blocks_forecast(self):
        shadow = [{
            "captured_at": "2026-11-29T11:45:00+00:00",
            "market": {"ticker": "MKT-1", "event_ticker": "EVT-1",
                       "category": "Sports"},
        }]
        result = run_shadow_inference(
            [], shadow, [], {"category_leaderboard": [
                {"category": "Sports", "status": "PAPER_RESEARCH_ELIGIBLE"}
            ]},
            market_catalog=[{"ticker": "MKT-1", "event_ticker": "EVT-1"}],
        )[0]
        self.assertIsNone(result["model_probability_yes"])
        self.assertEqual(result["forecast_status"],
                         "opt_out_missing_point_in_time_features")
        self.assertTrue(result["paper_only"])
        self.assertFalse(result["live_trading"])


if __name__ == "__main__":
    unittest.main()
