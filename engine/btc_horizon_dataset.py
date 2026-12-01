"""Availability-aware BTC horizon dataset builder for offline research.

A candle's market timestamp is not proof that it was known at that time.
Features are eligible only when their recorded available_at is <= forecast_at.
Future candles are read only to create offline targets.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from typing import Any, Iterable, Mapping

from .crypto_features import build_crypto_ohlcv_features


def _utc(value: Any, field: str) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone") from None
    return parsed.astimezone(timezone.utc)


def _positive_close(candle: Mapping[str, Any]) -> float:
    value = candle.get("close")
    if isinstance(value, bool) or value is None:
        raise ValueError("candle close must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("candle close must be numeric") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError("candle close must be finite and positive")
    return result


def build_btc_horizon_dataset(
    candles: Iterable[Mapping[str, Any]],
    forecast_times: Iterable[str | datetime],
    *,
    horizon_seconds: int = 900,
    max_feature_age_seconds: int = 60,
    return_windows: tuple[int, ...] = (1, 5, 20),
    volatility_window: int = 20,
    volume_window: int = 20,
) -> dict[str, Any]:
    """Build an availability-aware spot-return dataset.

    forecast_at is the actual decision time. The feature anchor is the latest
    completed candle both timestamped and recorded as available by forecast_at.
    The target is measured from that anchor to its exact horizon candle; the
    actual forecast-to-target duration is also recorded. Missing availability
    metadata is an explicit abstention, never silently assumed point-in-time.
    """
    if isinstance(horizon_seconds, bool) or not isinstance(horizon_seconds, int) or horizon_seconds < 1:
        raise ValueError("horizon_seconds must be a positive integer")
    if isinstance(max_feature_age_seconds, bool) or not isinstance(max_feature_age_seconds, int) or max_feature_age_seconds < 0:
        raise ValueError("max_feature_age_seconds must be a nonnegative integer")

    history = [dict(item) for item in candles]
    by_time: dict[datetime, dict[str, Any]] = {}
    available_by_time: dict[datetime, datetime | None] = {}
    for candle in history:
        stamp = _utc(candle.get("timestamp"), "candle timestamp")
        if stamp in by_time:
            raise ValueError("duplicate candle timestamps are not allowed")
        by_time[stamp] = candle
        raw_available = candle.get("available_at")
        available = _utc(raw_available, "available_at") if raw_available else None
        if available is not None and available < stamp:
            raise ValueError("available_at cannot precede candle close timestamp")
        available_by_time[stamp] = available
    ordered_times = sorted(by_time)
    close_by_time = {stamp: _positive_close(candle) for stamp, candle in by_time.items()}

    cutoffs = [_utc(value, "forecast_at") for value in forecast_times]
    if len(cutoffs) != len(set(cutoffs)):
        raise ValueError("forecast_times must be unique")
    cutoffs.sort()

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for cutoff in cutoffs:
        point_in_time_times = [
            stamp for stamp in ordered_times
            if stamp <= cutoff
            and available_by_time[stamp] is not None
            and available_by_time[stamp] <= cutoff
        ]
        if not point_in_time_times:
            skipped.append({"forecast_at": cutoff.isoformat(), "reason": "no_verified_available_features"})
            continue
        anchor_at = point_in_time_times[-1]
        age = (cutoff - anchor_at).total_seconds()
        if age > max_feature_age_seconds:
            skipped.append({"forecast_at": cutoff.isoformat(), "reason": "stale_or_missing_btc_features"})
            continue

        target_at = anchor_at + timedelta(seconds=horizon_seconds)
        if target_at <= cutoff:
            skipped.append({"forecast_at": cutoff.isoformat(), "reason": "target_not_after_forecast_time"})
            continue
        future_close = close_by_time.get(target_at)
        if future_close is None:
            skipped.append({"forecast_at": cutoff.isoformat(), "reason": "no_exact_horizon_candle"})
            continue

        eligible_candles = [by_time[stamp] for stamp in point_in_time_times]
        features = build_crypto_ohlcv_features(
            eligible_candles,
            as_of=cutoff,
            return_windows=return_windows,
            volatility_window=volatility_window,
            volume_window=volume_window,
        )
        if features["feature_crypto_status"] != "ready_for_research":
            skipped.append({"forecast_at": cutoff.isoformat(), "reason": "insufficient_feature_history"})
            continue

        current_close = close_by_time[anchor_at]
        target_return = future_close / current_close - 1.0
        rows.append({
            "asset": "BTC-USD",
            "forecast_at": cutoff.isoformat(),
            "feature_anchor_at": anchor_at.isoformat(),
            "feature_available_at": available_by_time[anchor_at].isoformat(),
            "target_at": target_at.isoformat(),
            "horizon_seconds": horizon_seconds,
            "actual_forecast_to_target_seconds": (target_at - cutoff).total_seconds(),
            "spot_close_at_forecast_anchor": current_close,
            "spot_close_at_target": future_close,
            "target_return": target_return,
            "target_up": int(target_return > 0.0),
            "target_direction": "up" if target_return > 0 else ("down" if target_return < 0 else "flat"),
            "feature_age_seconds": age,
            "availability_verified": True,
            **features,
        })

    return {
        "dataset": "btc_spot_horizon_research",
        "target_definition": "BTC-USD spot close return from latest verified available feature anchor to exact horizon candle; target_up is 1 only for strictly positive return",
        "availability_policy": "features require available_at <= forecast_at; missing availability metadata abstains",
        "rows": rows,
        "skipped": skipped,
        "row_count": len(rows),
        "skipped_count": len(skipped),
        "paper_only": True,
        "live_trading": False,
        "kalshi_contract_label": False,
    }
