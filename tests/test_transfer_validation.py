import unittest
from engine.transfer_validation import evaluate_btc_transfer_ablation


def row(ticker, forecast, resolved, probability, outcome, market=0.5, *, oos=True, regime="quiet"):
    return {"market_ticker": ticker, "forecast_at": forecast, "resolved_at": resolved,
            "model_probability": probability, "market_yes_mid": market,
            "outcome_yes": outcome, "out_of_sample": oos, "regime": regime,
            "underlying_symbol": "BTC-USD", "event_duration_seconds": 900,
            "is_binary": True, "settlement_source": "Kalshi BTC settlement index"}


class TransferValidationTests(unittest.TestCase):
    def test_candidate_must_beat_reference_and_market_on_same_rows(self):
        reference = [
            row("A", "2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z", .55, 1),
            row("B", "2026-01-01T00:15:00Z", "2026-01-01T00:30:00Z", .45, 0)]
        candidate = [
            row("A", "2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z", .9, 1),
            row("B", "2026-01-01T00:15:00Z", "2026-01-01T00:30:00Z", .1, 0)]
        result = evaluate_btc_transfer_ablation(reference, candidate,
            scored_as_of="2026-01-02T00:00:00Z", minimum_observations=2)
        self.assertEqual(result["status"], "PROMISING_NOT_PROVEN")
        self.assertEqual(result["observations"], 2)
        self.assertGreater(result["metrics"]["candidate_brier_improvement_vs_reference"], 0)
        self.assertGreater(result["metrics"]["candidate_brier_skill_vs_market"], 0)

    def test_unmatched_and_immature_rows_are_not_scored(self):
        reference = [
            row("A", "2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z", .6, 1),
            row("B", "2026-01-01T00:15:00Z", "2026-01-01T00:30:00Z", .6, 1)]
        candidate = [
            row("A", "2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z", .7, 1),
            row("C", "2026-01-01T00:30:00Z", "2026-01-01T00:45:00Z", .7, 1)]
        result = evaluate_btc_transfer_ablation(reference, candidate,
            scored_as_of="2026-01-01T00:20:00Z", minimum_observations=2)
        self.assertEqual(result["observations"], 1)
        self.assertEqual(result["reference_only"], 1)
        self.assertEqual(result["candidate_only"], 1)
        self.assertEqual(result["status"], "INSUFFICIENT_DATA")

    def test_rejects_mismatched_outcomes(self):
        ref = [row("A", "2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z", .6, 1)]
        candidate = [row("A", "2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z", .7, 0)]
        with self.assertRaisesRegex(ValueError, "outcome"):
            evaluate_btc_transfer_ablation(ref, candidate, scored_as_of="2026-01-02T00:00:00Z")

    def test_rejects_naive_timestamps_and_duplicate_forecasts(self):
        bad = [row("A", "2026-01-01T00:00:00", "2026-01-01T00:15:00Z", .6, 1)]
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            evaluate_btc_transfer_ablation(bad, bad, scored_as_of="2026-01-02T00:00:00Z")
        duplicate = [
            row("A", "2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z", .6, 1),
            row("A", "2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z", .6, 1)]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_btc_transfer_ablation(duplicate, duplicate, scored_as_of="2026-01-02T00:00:00Z")

    def test_rejects_non_btc_or_non_15_minute_contracts(self):
        invalid = row("A", "2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z", .6, 1)
        invalid["underlying_symbol"] = "ETH-USD"
        with self.assertRaisesRegex(ValueError, "explicit binary BTC 15-minute"):
            evaluate_btc_transfer_ablation([invalid], [invalid],
                scored_as_of="2026-01-02T00:00:00Z")

    def test_in_sample_rows_are_excluded(self):
        rows = [row("A", "2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z", .7, 1, oos=False)]
        result = evaluate_btc_transfer_ablation(rows, rows, scored_as_of="2026-01-02T00:00:00Z")
        self.assertEqual(result["status"], "INSUFFICIENT_DATA")
        self.assertEqual(result["observations"], 0)


if __name__ == "__main__":
    unittest.main()
