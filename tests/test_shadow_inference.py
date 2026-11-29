import unittest
from datetime import datetime, timedelta, timezone

from engine.shadow_inference import forecast_shadow_records


class ShadowInferenceTests(unittest.TestCase):
    def setUp(self):
        self.cutoff = datetime(2026, 11, 29, 12, tzinfo=timezone.utc)
        self.features = ("signal",)
        self.category_report = {"category_leaderboard": [
            {"category": "sports", "status": "PAPER_RESEARCH_ELIGIBLE"}
        ]}
        self.history = []
        for i in range(40):
            forecast = self.cutoff - timedelta(days=10, minutes=i)
            label = i % 2
            self.history.append({
                "forecast_at": forecast.isoformat(),
                "resolved_at": (forecast + timedelta(minutes=1)).isoformat(),
                "probability_label_yes": label,
                "feature_signal": float(label * 2 - 1),
            })
        self.live = {
            "captured_at": self.cutoff.isoformat(),
            "market": {"ticker": "KXTEST", "category": "sports"},
            "quote": {"yes_bid": 0.44, "yes_ask": 0.48},
            "feature_signal": 1.0,
            "paper_only": True,
            "live_trading": False,
        }

    def test_generates_probability_only_for_eligible_category(self):
        result = forecast_shadow_records(
            self.history, [self.live], self.features, self.category_report,
            min_training_rows=30,
        )[0]
        self.assertEqual(result["forecast_status"], "forecast_generated_paper_only")
        self.assertGreater(result["model_probability_yes"], 0.5)
        self.assertAlmostEqual(result["market_yes_mid"], 0.46, places=12)
        self.assertTrue(result["paper_only"])
        self.assertFalse(result["live_trading"])

    def test_unknown_category_fails_closed(self):
        live = dict(self.live, market={"ticker": "KXTEST", "category": "unknown"})
        result = forecast_shadow_records(
            self.history, [live], self.features, self.category_report,
        )[0]
        self.assertEqual(result["forecast_status"], "opt_out_category")
        self.assertIsNone(result["model_probability_yes"])

    def test_future_resolutions_are_not_used(self):
        future_only = [dict(row, resolved_at=(self.cutoff + timedelta(days=1)).isoformat())
                       for row in self.history]
        result = forecast_shadow_records(
            future_only, [self.live], self.features, self.category_report,
            min_training_rows=30,
        )[0]
        self.assertEqual(result["forecast_status"], "opt_out_training_or_feature_failure")
        self.assertIsNone(result["model_probability_yes"])

    def test_missing_live_feature_fails_closed(self):
        live = dict(self.live)
        live.pop("feature_signal")
        result = forecast_shadow_records(
            self.history, [live], self.features, self.category_report,
            min_training_rows=30,
        )[0]
        self.assertEqual(result["forecast_status"], "opt_out_training_or_feature_failure")
        self.assertIsNone(result["model_probability_yes"])


if __name__ == "__main__":
    unittest.main()
