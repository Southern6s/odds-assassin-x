"""Leakage-safe crypto OHLCV features for offline prediction research.

Input candles must represent completed bars. Their timestamp is the bar close
time, not the time a collector downloaded the bar. This module never fetches
data, predicts market outcomes, or places orders.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping


def _utc(value: Any, field: str) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone") from None
    return parsed.astimezone(timezone.utc)


def _number(candle: Mapping[str, Any], key: str) -> float:
    value = candle.get(key)
    if isinstance(value, bool) or value is None:
        raise ValueError(f"candle {key} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"candle {key} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"candle {key} must be finite")
    return result


def build_crypto_ohlcv_features(
    candles: Iterable[Mapping[str, Any]],
    *,
    as_of: datetime,
    return_windows: tuple[int, ...] = (1, 5, 20),
    volatility_window: int = 20,
    volume_window: int = 20,
) -> dict[str, Any]:
    """Build features from completed candles whose close time is <= as_of.

    Required candle schema: timestamp (UTC ISO-8601 close time), open, high,
    low, close, volume. Returns are simple close-to-close returns. Realized
    volatility is the square root of summed squared log returns. The current
    candle's volume is compared with preceding candles only.
    """
    cutoff = _utc(as_of, "as_of")
    if not return_windows or any(
        isinstance(w, bool) or not isinstance(w, int) or w < 1
        for w in return_windows
    ):
        raise ValueError("return_windows must contain positive integers")
    if len(set(return_windows)) != len(return_windows):
        raise ValueError("return_windows must be unique")
    for name, value in (("volatility_window", volatility_window),
                        ("volume_window", volume_window)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{name} must be an integer of at least 2")

    eligible = []
    for source in candles:
        stamp = _utc(source.get("timestamp"), "candle timestamp")
        if stamp > cutoff:
            continue
        candle = dict(source)
        values = {key: _number(candle, key)
                  for key in ("open", "high", "low", "close", "volume")}
        if (values["open"] <= 0 or values["high"] <= 0 or values["low"] <= 0
                or values["close"] <= 0 or values["volume"] < 0):
            raise ValueError("OHLC prices must be positive and volume nonnegative")
        if values["high"] < max(values["open"], values["close"], values["low"]):
            raise ValueError("candle high is inconsistent with OHLC values")
        if values["low"] > min(values["open"], values["close"], values["high"]):
            raise ValueError("candle low is inconsistent with OHLC values")
        eligible.append((stamp, values))

    eligible.sort(key=lambda item: item[0])
    timestamps = [item[0] for item in eligible]
    if len(timestamps) != len(set(timestamps)):
        raise ValueError("duplicate completed candle timestamps are not allowed")
    closes = [item[1]["close"] for item in eligible]
    volumes = [item[1]["volume"] for item in eligible]
    result: dict[str, Any] = {
        "feature_crypto_candle_count": len(eligible),
        "feature_crypto_latest_close": closes[-1] if closes else None,
        "feature_crypto_latest_candle_at": timestamps[-1].isoformat() if timestamps else None,
        "feature_crypto_status": "insufficient_history",
    }
    for window in return_windows:
        result[f"feature_crypto_return_{window}"] = (
            closes[-1] / closes[-1-window] - 1
            if len(closes) > window else None
        )

    log_returns = [
        math.log(closes[i] / closes[i-1]) for i in range(1, len(closes))
    ]
    result["feature_crypto_realized_volatility"] = (
        math.sqrt(sum(value * value for value in log_returns[-volatility_window:]))
        if len(log_returns) >= volatility_window else None
    )
    if len(eligible) >= 1:
        latest = eligible[-1][1]
        result["feature_crypto_intrabar_range_pct"] = (
            latest["high"] - latest["low"]
        ) / latest["open"]
    else:
        result["feature_crypto_intrabar_range_pct"] = None

    prior_volumes = volumes[-(volume_window + 1):-1]
    if len(prior_volumes) == volume_window:
        baseline = mean(prior_volumes)
        deviation = pstdev(prior_volumes)
        result["feature_crypto_volume_zscore"] = (
            (volumes[-1] - baseline) / deviation if deviation > 0 else None
        )
    else:
        result["feature_crypto_volume_zscore"] = None

    required = [result[f"feature_crypto_return_{window}"] for window in return_windows]
    if (all(value is not None for value in required)
            and result["feature_crypto_realized_volatility"] is not None
            and result["feature_crypto_volume_zscore"] is not None):
        result["feature_crypto_status"] = "ready_for_research"
    return result
