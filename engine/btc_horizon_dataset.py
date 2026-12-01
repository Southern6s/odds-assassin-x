"""Leakage-safe BTC horizon dataset builder for offline research.

This creates a BTC spot-return target, NOT a Kalshi contract settlement label.
Features use completed candles at/before each decision cutoff; the future candle
is read only to create the offline target. No network access or order placement.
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
    """Build point-in-time BTC return rows and report every abstention.

    Candle timestamps are completed-bar close times. A row requires an exact
    candle at the decision cutoff and another exactly one horizon later.
    target_up means the future BTC spot close is strictly above the cutoff
    close; flat is NO. The future candle never enters feature calculation.
    """
    if isinstance(horizon_seconds, bool) or not isinstance(horizon_seconds, int) or horizon_seconds < 1:
        raise ValueError("horizon_seconds must be a positive integer")
    if isinstance(max_feature_age_seconds, bool) or not isinstance(max_feature_age_seconds, int) or max_feature_age_seconds < 0:
        raise ValueError("max_feature_age_seconds must be a nonnegative integer")

    history = [dict(item) for item in candles]
    by_time: dict[datetime, dict[str, Any]] = {}
    for candle in history:
        stamp = _utc(candle.get("timestamp"), "candle timestamp")
        if stamp in by_time:
            raise ValueError("duplicate candle timestamps are not allowed")
        by_time[stamp] = candle
    ordered = [by_time[key] for key in sorted(by_time)]
    close_by_time = {stamp: _positive_close(candle) for stamp, candle in by_time.items()}

    cutoffs = [_utc(value, "forecast_at") for value in forecast_times]
    if len(cutoffs) != len(set(cutoffs)):
        raise ValueError("forecast_times must be unique")
    cutoffs.sort()

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for cutoff in cutoffs:
        current_close = close_by_time.get(cutoff)
        if current_close is None:
            skipped.append({"forecast_at": cutoff.isoformat(), "reason": "no_exact_cutoff_candle"})
            continue
        future_at = cutoff + timedelta(seconds=horizon_seconds)
        future_close = close_by_time.get(future_at)
        if future_close is None:
            skipped.append({"forecast_at": cutoff.isoformat(), "reason": "no_exact_horizon_candle"})
            continue

        features = build_crypto_ohlcv_features(
            ordered,
            as_of=cutoff,
            return_windows=return_windows,
            volatility_window=volatility_window,
            volume_window=volume_window,
        )
        latest_raw = features["feature_crypto_latest_candle_at"]
        latest_at = _utc(latest_raw, "latest candle") if latest_raw else None
        age = (cutoff - latest_at).total_seconds() if latest_at else None
        if age is None or age > max_feature_age_seconds:
            skipped.append({"forecast_at": cutoff.isoformat(), "reason": "stale_or_missing_btc_features"})
            continue
        if features["feature_crypto_status"] != "ready_for_research":
            skipped.append({"forecast_at": cutoff.isoformat(), "reason": "insufficient_feature_history"})
            continue

        target_return = future_close / current_close - 1.0
        rows.append({
            "asset": "BTC-USD",
            "forecast_at": cutoff.isoformat(),
            "target_at": future_at.isoformat(),
            "horizon_seconds": horizon_seconds,
            "spot_close_at_forecast": current_close,
            "spot_close_at_target": future_close,
            "target_return": target_return,
            "target_up": int(target_return > 0.0),
            "target_direction": "up" if target_return > 0 else ("down" if target_return < 0 else "flat"),
            "feature_age_seconds": age,
            **features,
        })

    return {
        "dataset": "btc_spot_horizon_research",
        "target_definition": "BTC-USD spot close return over exact horizon; target_up is 1 only for strictly positive return",
        "rows": rows,
        "skipped": skipped,
        "row_count": len(rows),
        "skipped_count": len(skipped),
        "paper_only": True,
        "live_trading": False,
        "kalshi_contract_label": False,
    }
