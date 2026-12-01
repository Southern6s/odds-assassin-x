import unittest
from engine.btc_virtual_account import VirtualAccount, VirtualAccountConfig, project_virtual_account


def event(event_id, event_type, at, ticker, payload):
    return {"event_id": event_id, "event_type": event_type, "occurred_at": at,
            "market_ticker": ticker, "payload": payload}


class BtcVirtualAccountTests(unittest.TestCase):
    def setUp(self):
        self.account = VirtualAccount(100.0, VirtualAccountConfig(
            max_trade_risk=30.0, max_portfolio_risk=60.0,
            daily_loss_limit=10.0, max_contracts_per_position=20))

    def buy(self, event_id="b1", qty=10, price=0.20, fee=0.01, side="yes",
            at="2026-12-01T12:00:00Z", ticker="BTC-15M-A"):
        return event(event_id, "ESTIMATED_FILL", at, ticker,
                     {"action":"BUY","side":side,"contracts":qty,
                      "price":price,"fee_per_contract":fee})

    def sell(self, event_id="s1", qty=4, price=0.35, fee=0.01, side="yes",
             at="2026-12-01T12:05:00Z", ticker="BTC-15M-A"):
        return event(event_id, "ESTIMATED_FILL", at, ticker,
                     {"action":"SELL","side":side,"contracts":qty,
                      "price":price,"fee_per_contract":fee})

    def test_buy_debits_cash_and_reserves_fee_in_cost_basis(self):
        self.account.apply_event(self.buy())
        self.assertAlmostEqual(self.account.cash, 97.9)
        self.assertAlmostEqual(self.account.open_risk, 2.1)

    def test_partial_sell_realizes_profit_and_keeps_runner(self):
        self.account.apply_event(self.buy())
        result = self.account.apply_event(self.sell())
        self.assertAlmostEqual(result["realized_net_pnl"], 0.52)
        self.assertAlmostEqual(self.account.cash, 99.26)
        self.assertEqual(self.account.positions[("BTC-15M-A","yes")].contracts, 6)
        self.assertAlmostEqual(self.account.open_risk, 1.26)

    def test_cannot_sell_more_than_held_or_go_short(self):
        self.account.apply_event(self.buy())
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.account.apply_event(self.sell(qty=11))

    def test_cash_and_trade_risk_are_hard_limits(self):
        with self.assertRaisesRegex(ValueError, "insufficient virtual cash"):
            self.account.apply_event(self.buy(qty=100, price=0.99, fee=0.02))
        with self.assertRaisesRegex(ValueError, "per-trade risk"):
            self.account.apply_event(self.buy(qty=31, price=0.99, fee=0.02))

    def test_position_and_portfolio_limits(self):
        self.account.apply_event(self.buy(qty=10))
        with self.assertRaisesRegex(ValueError, "position contract limit"):
            self.account.apply_event(self.buy(event_id="b2", qty=11, at="2026-12-01T12:01:00Z"))
        small = VirtualAccount(100, VirtualAccountConfig(60, 3, 10, 20))
        with self.assertRaisesRegex(ValueError, "portfolio open-risk"):
            small.apply_event(self.buy(qty=15, price=0.20, fee=0.01))

    def test_duplicate_retry_is_idempotent_and_conflict_rejected(self):
        first = self.account.apply_event(self.buy())
        second = self.account.apply_event(self.buy())
        self.assertFalse(first["idempotent_duplicate"])
        self.assertTrue(second["idempotent_duplicate"])
        self.assertAlmostEqual(self.account.cash, 97.9)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.account.apply_event(self.buy(price=0.21))

    def test_backdated_event_rejected(self):
        self.account.apply_event(self.buy())
        with self.assertRaisesRegex(ValueError, "chronological"):
            self.account.apply_event(self.sell(at="2026-12-01T11:59:00Z"))

    def test_settlement_requires_explicit_outcome_and_realizes_binary_payout(self):
        self.account.apply_event(self.buy())
        result = self.account.apply_event(event(
            "settle-1","SETTLEMENT","2026-12-01T12:15:00Z","BTC-15M-A",
            {"outcome":"yes","fee_per_contract":0.0}))
        self.assertAlmostEqual(result["realized_net_pnl"], 7.9)
        self.assertAlmostEqual(self.account.cash, 107.9)
        self.assertEqual(self.account.positions, {})

    def test_losing_settlement_trips_daily_loss_gate_for_new_buys(self):
        account = VirtualAccount(100, VirtualAccountConfig(30, 60, 8, 20))
        account.apply_event(self.buy(qty=10, price=0.90, fee=0.0))
        account.apply_event(event("loss","SETTLEMENT","2026-12-01T12:02:00Z",
                                  "BTC-15M-A",{"outcome":"no"}))
        self.assertAlmostEqual(account.realized_net_pnl, -9.0)
        with self.assertRaisesRegex(ValueError, "daily realized-loss"):
            account.apply_event(self.buy(event_id="b2", qty=1, price=0.20, fee=0.0,
                                         at="2026-12-01T12:03:00Z", ticker="BTC-15M-B"))

    def test_mark_requires_executable_bid_depth_for_full_position(self):
        self.account.apply_event(self.buy())
        partial = self.account.snapshot({"BTC-15M-A":{"yes":{"bid":0.30,"bid_size":5}}})
        self.assertIsNone(partial["equity_estimate"])
        self.assertFalse(partial["mark_coverage_complete"])
        full = self.account.snapshot({"BTC-15M-A":{"yes":{"bid":0.30,"bid_size":10,
                                                           "fee_per_contract":0.01,
                                                           "slippage_per_contract":0.01}}})
        self.assertAlmostEqual(full["equity_estimate"], 100.7)
        self.assertAlmostEqual(full["unrealized_net_pnl_estimate"], 0.7)

    def test_zero_bid_depth_is_unmarked_not_an_exception(self):
        self.account.apply_event(self.buy())
        report = self.account.snapshot({"BTC-15M-A":{"yes":{"bid":0.30,"bid_size":0}}})
        self.assertIsNone(report["equity_estimate"])
        self.assertFalse(report["mark_coverage_complete"])

    def test_sell_fee_cannot_create_negative_cash(self):
        self.account.apply_event(self.buy())
        with self.assertRaisesRegex(ValueError, "sell-side fee"):
            self.account.apply_event(self.sell(qty=1, price=0.0, fee=200.0))

    def test_settlement_fee_cannot_create_negative_cash(self):
        self.account.apply_event(self.buy())
        with self.assertRaisesRegex(ValueError, "borrowing"):
            self.account.apply_event(event(
                "settle-expensive","SETTLEMENT","2026-12-01T12:15:00Z","BTC-15M-A",
                {"outcome":"no","fee_per_contract":20.0}))

    def test_projection_returns_account_snapshot(self):
        report = project_virtual_account([self.buy(), self.sell()], starting_bankroll=100,
            config=VirtualAccountConfig(30,60,10,20),
            mark_quotes={"BTC-15M-A":{"yes":{"bid":0.34,"bid_size":6}}})
        self.assertEqual(report["applied_event_count"], 2)
        self.assertAlmostEqual(report["realized_net_pnl"], 0.52)
        self.assertAlmostEqual(report["cash"], 99.26)
        self.assertTrue(report["paper_only"])
        self.assertFalse(report["live_trading"])


if __name__ == "__main__":
    unittest.main()
