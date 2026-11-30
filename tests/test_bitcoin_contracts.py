import unittest

from engine.bitcoin_contracts import assess_bitcoin_15m_market, filter_bitcoin_15m_markets


class BitcoinContractGateTests(unittest.TestCase):
    def setUp(self):
        self.market = {
            "ticker": "KXBTC15M-26NOV291200",
            "title": "Bitcoin price above $90,000 at 12:15 UTC?",
            "market_type": "binary",
            "rules_primary": "Resolves yes if the Bitcoin reference price is above the strike.",
            "settlement_source": "Coinbase BTC-USD reference",
            "event_start_time": "2026-11-29T12:00:00Z",
            "event_end_time": "2026-11-29T12:15:00Z",
        }

    def test_accepts_only_explicit_btc_binary_15_minute_contract(self):
        result = assess_bitcoin_15m_market(self.market)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["status"], "ELIGIBLE_FOR_BTC_15M_RESEARCH")
        self.assertEqual(result["window_seconds"], 900)
        self.assertTrue(result["paper_only"])
        self.assertFalse(result["live_trading"])

    def test_rejects_eth_even_when_other_fields_look_eligible(self):
        market = dict(self.market, title="Ethereum price above $3,000?")
        result = assess_bitcoin_15m_market(market)
        self.assertFalse(result["eligible"])
        self.assertIn("non_bitcoin_asset_reference", result["reasons"])

    def test_rejects_missing_window_or_settlement_source(self):
        market = dict(self.market)
        market.pop("event_end_time")
        market["settlement_source"] = ""
        result = assess_bitcoin_15m_market(market)
        self.assertFalse(result["eligible"])
        self.assertIn("missing_or_invalid_event_window", result["reasons"])
        self.assertIn("missing_explicit_settlement_source", result["reasons"])

    def test_rejects_non_15_minute_window(self):
        market = dict(self.market, event_end_time="2026-11-29T12:30:00Z")
        result = assess_bitcoin_15m_market(market)
        self.assertIn("event_window_not_exactly_15_minutes", result["reasons"])

    def test_rejects_naive_timestamps_and_non_binary_contracts(self):
        market = dict(self.market, event_start_time="2026-11-29T12:00:00",
                       market_type="scalar")
        result = assess_bitcoin_15m_market(market)
        self.assertIn("missing_or_invalid_event_window", result["reasons"])
        self.assertIn("not_explicitly_binary", result["reasons"])

    def test_batch_report_preserves_opt_out_reasons(self):
        report = filter_bitcoin_15m_markets([self.market, {"ticker": "OTHER"}])
        self.assertEqual(report["scanned"], 2)
        self.assertEqual(report["eligible_count"], 1)
        self.assertEqual(report["opt_out_count"], 1)
        self.assertEqual(report["eligible_tickers"], [self.market["ticker"]])
        self.assertFalse(report["live_trading"])


if __name__ == "__main__":
    unittest.main()
