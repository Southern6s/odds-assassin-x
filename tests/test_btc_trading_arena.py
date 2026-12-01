from __future__ import annotations

import unittest

from engine.btc_trading_arena import run_btc_trading_arena
from engine.paper_execution import PaperExecutionConfig


def _category_report():
    return {
        "category_leaderboard": [{
            "category": "BTC_15M",
            "status": "PAPER_RESEARCH_ELIGIBLE",
            "status_reason": "test_fixture",
        }],
        "category_opt_outs": {},
    }


def _rows(probability):
    return [{
        "market_ticker": "KXBTC15M-TEST",
        "forecast_at": "2026-01-01T00:00:00+00:00",
        "model_probability": probability,
        "quote_age_seconds": 1,
        "market_yes_bid": 0.10,
        "market_yes_bid_size": 20,
        "market_yes_ask": 0.20,
        "market_yes_ask_size": 20,
        "market_no_bid": 0.70,
        "market_no_bid_size": 20,
        "market_no_ask": 0.80,
        "market_no_ask_size": 20,
        "category": "BTC_15M",
    }]


class BtcTradingArenaTests(unittest.TestCase):
    def test_models_receive_separate_equal_paper_accounts(self):
        report = run_btc_trading_arena(
            {"aggressive": _rows(0.80), "conservative": _rows(0.22)},
            starting_bankroll=50,
            category_report=_category_report(),
            execution_config=PaperExecutionConfig(
                min_entry_edge=0.05,
                fee_per_contract=0.0,
                slippage_per_contract=0.0,
                max_trade_risk=20,
                max_portfolio_risk=40,
                max_contracts=10,
                daily_loss_limit=5,
            ),
        )
        self.assertTrue(report["paper_only"])
        self.assertFalse(report["live_trading"])
        self.assertFalse(report["shared_decisions_during_replay"])
        self.assertEqual(report["accounts"]["aggressive"]["starting_virtual_bankroll"], 50)
        self.assertEqual(report["accounts"]["conservative"]["starting_virtual_bankroll"], 50)
        self.assertEqual(report["accounts"]["aggressive"]["entry_count"], 1)
        self.assertEqual(report["accounts"]["conservative"]["entry_count"], 0)

    def test_arena_rejects_different_market_observations(self):
        rows_b = _rows(0.7)
        rows_b[0]["market_yes_ask"] = 0.25
        with self.assertRaisesRegex(ValueError, "identical shared quotes"):
            run_btc_trading_arena(
                {"a": _rows(0.8), "b": rows_b},
                category_report=_category_report(),
            )

    def test_arena_rejects_mismatched_timestamps(self):
        rows_b = _rows(0.7)
        rows_b[0]["forecast_at"] = "2026-01-01T00:00:01+00:00"
        with self.assertRaisesRegex(ValueError, "identical market/timestamp"):
            run_btc_trading_arena(
                {"a": _rows(0.8), "b": rows_b},
                category_report=_category_report(),
            )

    def test_arena_requires_positive_bankroll(self):
        with self.assertRaisesRegex(ValueError, "starting_bankroll"):
            run_btc_trading_arena(
                {"a": _rows(0.8)},
                starting_bankroll=0,
                category_report=_category_report(),
            )


if __name__ == "__main__":
    unittest.main()
