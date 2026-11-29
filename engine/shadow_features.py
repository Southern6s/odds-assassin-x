"""Point-in-time feature bridge for prospective Kalshi shadow inference.

Live features reuse the historical event-trade aggregation and are admitted only
when their UTC bucket has fully ended by the synchronized quote/depth capture.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from .event_research import build_event_trade_features


def _utc(value: Any) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("captured_at must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError("captured_at must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def attach_point_in_time_trade_features(
    shadow_records: Iterable[Mapping[str, Any]],
    trade_snapshots: Iterable[Mapping[str, Any]],
    *,
    bucket_seconds: int = 3600,
    max_feature_age_seconds: int = 86400,
    market_to_event: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Attach the latest fully completed event bucket to each shadow record.

    A partial current bucket is never used, even though the underlying trade
    aggregator can calculate it. Event mapping comes only from exchange market
    metadata in the shadow record; unknown events fail closed.
    """
    if isinstance(bucket_seconds, bool) or not isinstance(bucket_seconds, int) or bucket_seconds < 1:
        raise ValueError("bucket_seconds must be a positive integer")
    if (isinstance(max_feature_age_seconds, bool)
            or not isinstance(max_feature_age_seconds, int)
            or max_feature_age_seconds < 0):
        raise ValueError("max_feature_age_seconds must be a nonnegative integer")

    records = [dict(item) for item in shadow_records]
    trades = list(trade_snapshots)
    resolved_market_events: dict[str, str] = dict(market_to_event or {})
    for record in records:
        market = record.get("market")
        ticker = market.get("ticker") if isinstance(market, Mapping) else None
        event = market.get("event_ticker") if isinstance(market, Mapping) else None
        if isinstance(ticker, str) and ticker and isinstance(event, str) and event:
            resolved_market_events.setdefault(ticker, event)

    results: list[dict[str, Any]] = []
    for record in records:
        captured = _utc(record.get("captured_at"))
        market = record.get("market")
        ticker = market.get("ticker") if isinstance(market, Mapping) else None
        event = market.get("event_ticker") if isinstance(market, Mapping) else None
        record["feature_status"] = "opt_out_missing_completed_trade_bucket"
        record["feature_bucket_end"] = None
        if not isinstance(ticker, str) or not isinstance(event, str) or event not in resolved_market_events.values():
            results.append(record)
            continue

        event_rows = build_event_trade_features(
            trades, resolved_market_events, as_of=captured, bucket_seconds=bucket_seconds
        )
        eligible = []
        for row in event_rows:
            if row.get("event_ticker") != event:
                continue
            start = _utc(row["bucket_start"])
            end = start.timestamp() + bucket_seconds
            age = captured.timestamp() - end
            if end <= captured.timestamp() and 0 <= age <= max_feature_age_seconds:
                eligible.append((end, row))
        if not eligible:
            results.append(record)
            continue

        end, selected = max(eligible, key=lambda item: item[0])
        for key, value in selected.items():
            if key not in ("event_ticker", "bucket_start", "bucket_seconds", "diagnostics"):
                record[f"feature_{key}"] = value
        record["feature_bucket_end"] = datetime.fromtimestamp(end, timezone.utc).isoformat()
        record["feature_age_seconds"] = captured.timestamp() - end
        record["feature_status"] = "completed_event_bucket_attached"
        results.append(record)
    return results
