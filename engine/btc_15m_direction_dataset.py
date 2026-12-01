"""Build leakage-safe BTC-only 15-minute directional research rows.

This target is BTC close-to-close direction, not a substitute for any Kalshi
contract's settlement rule. Only completed BTC-USD 1-minute candles are used.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .crypto_features import build_crypto_ohlcv_features


CANDLE_SECONDS = 60
HORIZON_SECONDS = 15 * 60
HISTORY_CANDLES = 21
FEATURE_NAMES = (
    "feature_crypto_return_1",
    "feature_crypto_return_5",
    "feature_crypto_return_20",
    "feature_crypto_realized_volatility",
    "feature_crypto_intrabar_range_pct",
    "feature_crypto_volume_zscore",
)


def _timestamp(value: Any, field: str) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone") from None
    return parsed.astimezone(timezone.utc)


def load_btc_1m_candles(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Filter complete BTC-USD 1m records and reject conflicting duplicates."""
    by_timestamp: dict[datetime, dict[str, Any]] = {}
    for source in records:
        if not isinstance(source, Mapping):
            raise ValueError("candle records must be mappings")
        if source.get("product_id") != "BTC-USD":
            continue
        if source.get("granularity_seconds") != CANDLE_SECONDS:
            continue
        if source.get("is_complete") is not True:
            continue
        stamp = _timestamp(source.get("timestamp"), "candle timestamp")
        candle = {
            "timestamp": stamp.isoformat(),
            "open": source.get("open"),
            "high": source.get("high"),
            "low": source.get("low"),
            "close": source.get("close"),
            "volume": source.get("volume"),
        }
        # Reuse the canonical feature validator on each row.
        build_crypto_ohlcv_features([candle], as_of=stamp)
        existing = by_timestamp.get(stamp)
        if existing is not None and existing != candle:
            raise ValueError(f"conflicting BTC candles for {stamp.isoformat()}")
        by_timestamp[stamp] = candle
    return [by_timestamp[stamp] for stamp in sorted(by_timestamp)]


def build_btc_15m_direction_dataset(
    records: Iterable[Mapping[str, Any]],
    *,
    sample_alignment_seconds: int = HORIZON_SECONDS,
) -> dict[str, Any]:
    """Build quarter-hour samples using 21 prior completed candles.

    A sample is emitted only when its forecast timestamp is aligned to the
    requested interval, its 21-candle history is contiguous, and all 15
    one-minute candles through the target timestamp are present. Features are
    computed from timestamps <= forecast_at; target labels use only the
    future endpoint close. Equal or lower endpoint closes are labelled 0
    (not-up), as explicitly documented in each row.
    """
    if (isinstance(sample_alignment_seconds, bool)
            or not isinstance(sample_alignment_seconds, int)
            or sample_alignment_seconds < 1):
        raise ValueError("sample_alignment_seconds must be a positive integer")
    candles = load_btc_1m_candles(records)
    by_time = {_timestamp(row["timestamp"], "candle timestamp"): row for row in candles}
    times = sorted(by_time)
    rows: list[dict[str, Any]] = []
    skipped_history = 0
    skipped_future = 0
    skipped_alignment = 0

    for forecast_at in times:
        if int(forecast_at.timestamp()) % sample_alignment_seconds:
            skipped_alignment += 1
            continue
        history_times = [
            forecast_at - timedelta(seconds=CANDLE_SECONDS * offset)
            for offset in range(HISTORY_CANDLES - 1, -1, -1)
        ]
        if any(stamp not in by_time for stamp in history_times):
            skipped_history += 1
            continue
        target_at = forecast_at + timedelta(seconds=HORIZON_SECONDS)
        future_times = [
            forecast_at + timedelta(seconds=CANDLE_SECONDS * offset)
            for offset in range(1, HORIZON_SECONDS // CANDLE_SECONDS + 1)
        ]
        if target_at not in by_time or any(stamp not in by_time for stamp in future_times):
            skipped_future += 1
            continue

        history = [by_time[stamp] for stamp in history_times]
        feature_report = build_crypto_ohlcv_features(
            history, as_of=forecast_at
        )
        if feature_report["feature_crypto_status"] != "ready_for_research":
            skipped_history += 1
            continue
        reference_close = float(by_time[forecast_at]["close"])
        target_close = float(by_time[target_at]["close"])
        if reference_close <= 0 or target_close <= 0:
            raise ValueError("BTC reference and target closes must be positive")

        row = {
            "asset": "BTC-USD",
            "target_definition": "future_15m_close_greater_than_forecast_close",
            "forecast_at": forecast_at.isoformat(),
            "target_at": target_at.isoformat(),
            "btc_reference_close": reference_close,
            "btc_target_close": target_close,
            "btc_return_15m": target_close / reference_close - 1.0,
            "target_btc_up_15m": int(target_close > reference_close),
            "feature_schema_version": "btc-1m-to-15m-direction-v1",
            "source_latest_timestamp": feature_report["feature_crypto_latest_candle_at"],
            "features": {name: feature_report[name] for name in FEATURE_NAMES},
            "paper_only": True,
            "live_trading": False,
        }
        rows.append(row)

    return {
        "dataset": rows,
        "asset": "BTC-USD",
        "target_definition": "BTC close at forecast_at + 15 minutes > BTC close at forecast_at",
        "feature_schema_version": "btc-1m-to-15m-direction-v1",
        "feature_names": list(FEATURE_NAMES),
        "input_candles": len(candles),
        "samples": len(rows),
        "skipped_alignment": skipped_alignment,
        "skipped_history": skipped_history,
        "skipped_future": skipped_future,
        "kalshi_settlement_equivalence": False,
        "paper_only": True,
        "live_trading": False,
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"line {line_number} must contain a JSON object")
            records.append(record)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build BTC 15-minute directional research dataset")
    parser.add_argument("--input", required=True, help="Collected BTC candle JSONL")
    parser.add_argument("--output", required=True, help="Output dataset JSONL")
    args = parser.parse_args(argv)
    report = build_btc_15m_direction_dataset(read_jsonl(args.input))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in report["dataset"]:
            handle.write(json.dumps(row, sort_keys=True) + "\\n")
    summary = {key: value for key, value in report.items() if key != "dataset"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if report["samples"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
