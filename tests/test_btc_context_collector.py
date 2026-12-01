from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from urllib.parse import parse_qs, urlparse

from engine.btc_context_collector import (
    CoinbaseMarketDataClient,
    CoinbaseMarketDataError,
    collect_btc_context,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def candle(ts, close=100.0):
    return [ts, close - 1, close + 1, close, close, 10.0]


class CoinbaseCollectorTests(unittest.TestCase):
    def test_normalizes_start_and_close_timestamps(self):
        def opener(request, timeout):
            query = parse_qs(urlparse(request.full_url).query)
            self.assertEqual(query["granularity"], ["60"])
            return FakeResponse([candle(1_700_000_000)])

        client = CoinbaseMarketDataClient(opener=opener, retry_attempts=0)
        rows = client.get_candles(
            "BTC-USD", start_ts=1_700_000_000,
            end_ts=1_700_000_060, granularity=60,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["provider"], "coinbase_exchange")
        self.assertEqual(rows[0]["product_id"], "BTC-USD")
        self.assertEqual(rows[0]["timestamp"], "2023-11-14T22:14:20+00:00")
        self.assertEqual(rows[0]["close"], 100.0)

    def test_rejects_malformed_or_invalid_candle(self):
        client = CoinbaseMarketDataClient(
            opener=lambda request, timeout: FakeResponse([[1, 2, 1, 2, 2, 1]]),
            retry_attempts=0,
        )
        with self.assertRaises(CoinbaseMarketDataError):
            client.get_candles(
                "BTC-USD", start_ts=0, end_ts=60, granularity=60
            )

    def test_collector_skips_incomplete_candles_and_records_availability(self):
        class StubClient:
            def get_candles(self, product_id, **kwargs):
                return [
                    {
                        "provider": "coinbase_exchange",
                        "product_id": product_id,
                        "granularity_seconds": 60,
                        "candle_start_at": "2023-11-14T22:13:20+00:00",
                        "timestamp": "2023-11-14T22:14:20+00:00",
                        "open": 100.0, "high": 101.0, "low": 99.0,
                        "close": 100.0, "volume": 5.0,
                    },
                    {
                        "provider": "coinbase_exchange",
                        "product_id": product_id,
                        "granularity_seconds": 60,
                        "candle_start_at": "2023-11-14T22:14:20+00:00",
                        "timestamp": "2023-11-14T22:15:20+00:00",
                        "open": 100.0, "high": 101.0, "low": 99.0,
                        "close": 100.0, "volume": 5.0,
                    },
                ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "btc.jsonl"
            report = collect_btc_context(
                StubClient(), start_ts=1_700_000_000,
                end_ts=1_700_000_120, granularity=60,
                products=("BTC-USD",),
                output_path=path,
                as_of=datetime(2023, 11, 14, 22, 14, 20, tzinfo=timezone.utc),
            )
            records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(report["candles_written"], 1)
        self.assertEqual(report["candles_skipped_incomplete"], 1)
        self.assertTrue(records[0]["is_complete"])
        self.assertTrue(records[0]["paper_only"])
        self.assertEqual(records[0]["product_id"], "BTC-USD")
        self.assertIn("available_at", records[0])
        self.assertEqual(records[0]["availability_source"], "collector_response_received_at")
        self.assertGreaterEqual(
            datetime.fromisoformat(records[0]["available_at"]),
            datetime.fromisoformat(records[0]["timestamp"]),
        )

    def test_chunks_requests_at_or_below_300_candles(self):
        calls = []

        def opener(request, timeout):
            query = parse_qs(urlparse(request.full_url).query)
            calls.append(query)
            return FakeResponse([])

        client = CoinbaseMarketDataClient(opener=opener, retry_attempts=0)
        client.get_candles(
            "BTC-USD", start_ts=1_700_000_000,
            end_ts=1_700_000_000 + 301 * 60, granularity=60,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["granularity"], ["60"])
        first_start = datetime.fromisoformat(calls[0]["start"][0])
        second_start = datetime.fromisoformat(calls[1]["start"][0])
        self.assertEqual((second_start - first_start).total_seconds(), 300 * 60)

    def test_requires_btc_as_prediction_target(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "BTC-USD"):
                collect_btc_context(
                    CoinbaseMarketDataClient(retry_attempts=0),
                    start_ts=0, end_ts=60, granularity=60,
                    products=("ETH-USD",),
                    output_path=Path(directory) / "context.jsonl",
                )

    def test_validates_granularity(self):
        client = CoinbaseMarketDataClient(retry_attempts=0)
        with self.assertRaisesRegex(ValueError, "granularity"):
            client.get_candles(
                "BTC-USD", start_ts=0, end_ts=60, granularity=120
            )


if __name__ == "__main__":
    unittest.main()
