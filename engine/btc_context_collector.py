"""Free, read-only Coinbase Exchange candle collection for BTC research.

Coinbase candle timestamps identify candle start time. This collector stores
both start and close timestamps and records when each response became
available to this process. Historical backfills are therefore not falsely
treated as point-in-time data at their old market timestamps.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_URL = "https://api.exchange.coinbase.com"
ALLOWED_GRANULARITIES = (60, 300, 900)
MAX_CANDLES_PER_REQUEST = 300


class CoinbaseMarketDataError(RuntimeError):
    """Raised for unsuccessful or malformed public market-data responses."""


class CoinbaseMarketDataClient:
    def __init__(
        self,
        *,
        opener: Callable[..., Any] = urlopen,
        timeout: float = 20.0,
        retry_attempts: int = 4,
        retry_backoff_seconds: float = 1.0,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if isinstance(retry_attempts, bool) or retry_attempts < 0:
            raise ValueError("retry_attempts must be nonnegative")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be nonnegative")
        self.opener = opener
        self.timeout = timeout
        self.retry_attempts = retry_attempts
        self.retry_backoff_seconds = retry_backoff_seconds
        self.sleeper = sleeper

    def _get_candle_page(
        self, product_id: str, start_ts: int, end_ts: int, granularity: int
    ) -> list[list[Any]]:
        query = urlencode({
            "start": datetime.fromtimestamp(start_ts, timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(end_ts, timezone.utc).isoformat(),
            "granularity": granularity,
        })
        url = f"{BASE_URL}/products/{product_id}/candles?{query}"
        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "OddsAssassinX-BTC-Research/1.0",
            },
            method="GET",
        )
        for attempt in range(self.retry_attempts + 1):
            try:
                with self.opener(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except HTTPError as exc:
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if not retryable or attempt >= self.retry_attempts:
                    raise CoinbaseMarketDataError(
                        f"Coinbase request failed with HTTP {exc.code}"
                    ) from exc
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = max(0.0, float(retry_after)) if retry_after else (
                        self.retry_backoff_seconds * (2 ** attempt)
                    )
                except (TypeError, ValueError):
                    delay = self.retry_backoff_seconds * (2 ** attempt)
                self.sleeper(min(delay, 30.0))
            except (URLError, TimeoutError, OSError) as exc:
                raise CoinbaseMarketDataError(f"Coinbase request failed: {exc}") from exc
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise CoinbaseMarketDataError("Coinbase returned invalid JSON") from exc
        if not isinstance(payload, list):
            raise CoinbaseMarketDataError("Coinbase candle response must be a list")
        if len(payload) > MAX_CANDLES_PER_REQUEST:
            raise CoinbaseMarketDataError("Coinbase returned more than 300 candles")
        for candle in payload:
            if not isinstance(candle, list) or len(candle) != 6:
                raise CoinbaseMarketDataError("Coinbase returned a malformed candle")
        return payload

    def get_candles(
        self,
        product_id: str,
        *,
        start_ts: int,
        end_ts: int,
        granularity: int = 60,
    ) -> list[dict[str, Any]]:
        """Return normalized candles; timestamp is candle close time in UTC."""
        if not isinstance(product_id, str) or not product_id.strip():
            raise ValueError("product_id must be non-empty")
        if isinstance(start_ts, bool) or not isinstance(start_ts, int) or start_ts < 0:
            raise ValueError("start_ts must be a nonnegative Unix timestamp")
        if isinstance(end_ts, bool) or not isinstance(end_ts, int) or end_ts <= start_ts:
            raise ValueError("end_ts must be greater than start_ts")
        if granularity not in ALLOWED_GRANULARITIES:
            raise ValueError("granularity must be 60, 300, or 900 seconds")

        step = granularity * MAX_CANDLES_PER_REQUEST
        rows: dict[int, dict[str, Any]] = {}
        chunk_start = start_ts
        while chunk_start < end_ts:
            chunk_end = min(chunk_start + step - granularity, end_ts)
            payload = self._get_candle_page(
                product_id, chunk_start, chunk_end, granularity
            )
            for raw in payload:
                try:
                    candle_start, low, high, open_price, close, volume = raw
                    candle_start = int(candle_start)
                    values = {
                        "low": float(low), "high": float(high),
                        "open": float(open_price), "close": float(close),
                        "volume": float(volume),
                    }
                except (TypeError, ValueError, OverflowError) as exc:
                    raise CoinbaseMarketDataError("Coinbase candle contains invalid values") from exc
                if any(not math.isfinite(value) for value in values.values()):
                    raise CoinbaseMarketDataError("Coinbase candle contains non-finite values")
                if min(values["low"], values["high"], values["open"], values["close"]) <= 0 or values["volume"] < 0:
                    raise CoinbaseMarketDataError("Coinbase candle contains invalid OHLCV values")
                if values["high"] < max(values["open"], values["close"], values["low"]):
                    raise CoinbaseMarketDataError("Coinbase candle high is inconsistent")
                if values["low"] > min(values["open"], values["close"], values["high"]):
                    raise CoinbaseMarketDataError("Coinbase candle low is inconsistent")
                if start_ts <= candle_start < end_ts:
                    close_ts = candle_start + granularity
                    rows[candle_start] = {
                        "provider": "coinbase_exchange",
                        "product_id": product_id,
                        "granularity_seconds": granularity,
                        "candle_start_at": datetime.fromtimestamp(
                            candle_start, timezone.utc
                        ).isoformat(),
                        "timestamp": datetime.fromtimestamp(
                            close_ts, timezone.utc
                        ).isoformat(),
                        **values,
                    }
            chunk_start = chunk_end + granularity
        return [rows[key] for key in sorted(rows)]


def collect_btc_context(
    client: CoinbaseMarketDataClient,
    *,
    start_ts: int,
    end_ts: int,
    granularity: int,
    output_path: str | Path,
    products: tuple[str, ...] = ("BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"),
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """Append completed BTC/peer candles with actual post-fetch availability time."""
    if not products or "BTC-USD" not in products:
        raise ValueError("products must include BTC-USD as the sole prediction target")
    if len(set(products)) != len(products):
        raise ValueError("products must be unique")
    cutoff = as_of or datetime.now(timezone.utc)
    if cutoff.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    cutoff = cutoff.astimezone(timezone.utc)
    captured_at = datetime.now(timezone.utc).isoformat()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "provider": "coinbase_exchange",
        "requested_products": list(products),
        "candles_written": 0,
        "candles_skipped_incomplete": 0,
        "products_failed": [],
        "captured_at": captured_at,
        "paper_only": True,
        "live_trading": False,
    }
    seen: set[tuple[str, str]] = set()
    with output.open("a", encoding="utf-8") as handle:
        for product in products:
            try:
                candles = client.get_candles(
                    product, start_ts=start_ts, end_ts=end_ts,
                    granularity=granularity,
                )
                # Timestamp after the response arrives: never backdate availability
                # to the request start or to the candle's historical close time.
                available_at = datetime.now(timezone.utc).isoformat()
                for candle in candles:
                    close_at = datetime.fromisoformat(candle["timestamp"])
                    if close_at > cutoff:
                        report["candles_skipped_incomplete"] += 1
                        continue
                    key = (product, candle["timestamp"])
                    if key in seen:
                        continue
                    seen.add(key)
                    record = {
                        **candle,
                        "captured_at": captured_at,
                        "available_at": available_at,
                        "availability_source": "collector_response_received_at",
                        "is_complete": True,
                        "paper_only": True,
                    }
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
                    report["candles_written"] += 1
            except (CoinbaseMarketDataError, ValueError, OSError) as exc:
                report["products_failed"].append({"product_id": product, "error": str(exc)})
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect free public BTC and crypto-peer candles (read-only)"
    )
    parser.add_argument("--start-ts", required=True, type=int)
    parser.add_argument("--end-ts", required=True, type=int)
    parser.add_argument("--granularity", type=int, choices=ALLOWED_GRANULARITIES, default=60)
    parser.add_argument("--products", default="BTC-USD,ETH-USD,SOL-USD,XRP-USD")
    parser.add_argument("--output", default="data/btc_context_candles.jsonl")
    args = parser.parse_args(argv)
    report = collect_btc_context(
        CoinbaseMarketDataClient(),
        start_ts=args.start_ts,
        end_ts=args.end_ts,
        granularity=args.granularity,
        products=tuple(item.strip() for item in args.products.split(",") if item.strip()),
        output_path=args.output,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not report["products_failed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
