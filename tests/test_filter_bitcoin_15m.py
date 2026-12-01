import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.filter_bitcoin_15m import build_cohort_report


class BitcoinCohortScriptTests(unittest.TestCase):
    def test_reads_snapshot_raw_market_and_keeps_rejection_audit(self):
        eligible = {
            "ticker": "KXBTC15M-TEST",
            "title": "Bitcoin price above strike?",
            "market_type": "binary",
            "rules_primary": "Bitcoin reference price at event end.",
            "settlement_source": "Coinbase BTC-USD",
            "event_start_time": "2026-11-29T12:00:00Z",
            "event_end_time": "2026-11-29T12:15:00Z",
        }
        with TemporaryDirectory() as folder:
            source = Path(folder) / "snapshots.jsonl"
            source.write_text(
                json.dumps({"raw": eligible, "captured_at": "2026-11-29T12:01:00Z"}) + "\n"
                + json.dumps({"raw": {"ticker": "KXETH-TEST", "title": "Ethereum"}}) + "\n",
                encoding="utf-8",
            )
            report = build_cohort_report(source)
        self.assertEqual(report["scanned"], 2)
        self.assertEqual(report["eligible_count"], 1)
        self.assertEqual(report["opt_out_count"], 1)
        self.assertEqual(report["eligible_tickers"], ["KXBTC15M-TEST"])
        self.assertEqual(report["decisions"][0]["source_line"], 1)
        self.assertTrue(report["paper_only"])
        self.assertFalse(report["live_trading"])


if __name__ == "__main__":
    unittest.main()
