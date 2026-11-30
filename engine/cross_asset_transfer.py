"""Point-in-time cross-asset context for BTC-only forecasting.

NASDAQ instruments and other liquid crypto assets are context inputs, never
prediction targets for the Kalshi BTC contract. This module aligns completed
bars by close timestamp, normalizes price information into returns, and
excludes stale/future observations. It fetches no data and places no orders.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping


DEFAULT_CONTEXT_ASSETS = (
    "NQ=F",       # Nasdaq-100 futures
    "QQQ",        # Nasdaq-100 ETF
    "ETH-USD",    # largest liquid crypto peer
    "SOL-USD",
    "XRP-USD",
)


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


def _close(bar: Mapping[str, Any]) -> float:
    raw = bar.get("close")
    if isinstance(raw, bool) or raw is None:
        raise ValueError("bar close must be numeric")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("bar close must be numeric") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("bar close must be finite and positive")
    return value


def _clean_series(
    bars: Iterable[Mapping[str, Any]], *, as_of: datetime, symbol: str
) -> list[tuple[datetime, float]]:
    result = []
    for bar in bars:
        stamp = _utc(bar.get("timestamp"), f"{symbol} timestamp")
        if stamp > as_of:
            continue
        result.append((stamp, _close(bar)))
    result.sort(key=lambda item: item[0])
    stamps = [item[0] for item in result]
    if len(stamps) != len(set(stamps)):
        raise ValueError(f"duplicate timestamps for {symbol}")
    return result


def _returns(series: list[tuple[datetime, float]]) -> dict[datetime, float]:
    return {
        series[index][0]: math.log(series[index][1] / series[index - 1][1])
        for index in range(1, len(series))
    }


def _corr(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    left_mean, right_mean = mean(left), mean(right)
    left_sd, right_sd = pstdev(left), pstdev(right)
    if left_sd <= 1e-15 or right_sd <= 1e-15:
        return None
    covariance = sum(
        (a - left_mean) * (b - right_mean) for a, b in zip(left, right)
    ) / len(left)
    return max(-1.0, min(1.0, covariance / (left_sd * right_sd)))


def build_cross_asset_context(
    series_by_symbol: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    as_of: datetime,
    btc_symbol: str = "BTC-USD",
    context_symbols: Iterable[str] = DEFAULT_CONTEXT_ASSETS,
    return_windows: tuple[int, ...] = (1, 3, 12),
    correlation_window: int = 48,
    lead_lags: tuple[int, ...] = (1, 2, 3),
    max_staleness_seconds: int = 180,
) -> dict[str, Any]:
    """Build BTC and peer context from completed, timestamped bars.

    All symbols must use the same bar interval and close-time timestamp
    convention. Return windows count bars, not minutes. Correlations use
    exactly timestamp-matched completed one-bar returns. A peer is marked
    stale and all its features are null when its latest bar is too old.

    This function creates input features only. It does not claim that a
    cross-asset relationship is predictive or stable; that must be learned
    and tested on chronological BTC contract outcomes.
    """
    cutoff = _utc(as_of, "as_of")
    symbols = tuple(dict.fromkeys(str(item) for item in context_symbols))
    if btc_symbol in symbols:
        raise ValueError("BTC target symbol must not also be a context symbol")
    if not symbols:
        raise ValueError("at least one context symbol is required")
    if not return_windows or any(
        isinstance(window, bool) or not isinstance(window, int) or window < 1
        for window in return_windows
    ):
        raise ValueError("return_windows must contain positive integers")
    if len(set(return_windows)) != len(return_windows):
        raise ValueError("return_windows must be unique")
    if isinstance(correlation_window, bool) or not isinstance(correlation_window, int) or correlation_window < 3:
        raise ValueError("correlation_window must be at least 3")
    if not lead_lags or any(
        isinstance(lag, bool) or not isinstance(lag, int) or lag < 1
        for lag in lead_lags
    ):
        raise ValueError("lead_lags must contain positive integers")
    if len(set(lead_lags)) != len(lead_lags):
        raise ValueError("lead_lags must be unique")
    if isinstance(max_staleness_seconds, bool) or max_staleness_seconds < 0:
        raise ValueError("max_staleness_seconds must be nonnegative")
    if btc_symbol not in series_by_symbol:
        raise ValueError(f"missing required BTC series: {btc_symbol}")

    required = {btc_symbol, *symbols}
    cleaned = {
        symbol: _clean_series(
            series_by_symbol.get(symbol, ()), as_of=cutoff, symbol=symbol
        )
        for symbol in required
    }
    btc = cleaned[btc_symbol]
    if not btc:
        raise ValueError("no completed BTC bars available as of forecast time")
    btc_returns = _returns(btc)
    btc_latest_at, btc_latest_close = btc[-1]
    if (cutoff - btc_latest_at).total_seconds() > max_staleness_seconds:
        raise ValueError("BTC source is stale; abstain from cross-asset forecast")

    output: dict[str, Any] = {
        "feature_cross_asset_as_of": cutoff.isoformat(),
        "feature_cross_asset_btc_close": btc_latest_close,
        "feature_cross_asset_btc_latest_at": btc_latest_at.isoformat(),
        "feature_cross_asset_status": "ready_for_research",
        "feature_cross_asset_symbols": list(symbols),
    }
    for window in return_windows:
        output[f"feature_btc_return_{window}"] = (
            btc[-1][1] / btc[-1 - window][1] - 1 if len(btc) > window else None
        )

    for symbol in symbols:
        prefix = f"feature_peer_{symbol.replace('=', '_').replace('-', '_').replace('.', '_').lower()}"
        peer = cleaned[symbol]
        if not peer:
            output[f"{prefix}_status"] = "missing"
            for window in return_windows:
                output[f"{prefix}_return_{window}"] = None
            output[f"{prefix}_corr_btc"] = None
            output[f"{prefix}_lead_corr_btc_next_aligned"] = None
            output[f"{prefix}_btc_lead_corr_peer_next_aligned"] = None
            output[f"{prefix}_lead_lag_observations"] = 0
            for lag in lead_lags:
                output[f"{prefix}_lead_corr_btc_lag_{lag}_aligned"] = None
                output[f"{prefix}_btc_lead_corr_peer_lag_{lag}_aligned"] = None
                output[f"{prefix}_lead_lag_observations_{lag}"] = 0
            output[f"{prefix}_relative_realized_volatility"] = None
            output[f"{prefix}_relative_return_1"] = None
            continue

        latest_at, latest_close = peer[-1]
        age = max(0.0, (cutoff - latest_at).total_seconds())
        if age > max_staleness_seconds:
            output[f"{prefix}_status"] = "stale"
            for window in return_windows:
                output[f"{prefix}_return_{window}"] = None
            output[f"{prefix}_corr_btc"] = None
            output[f"{prefix}_lead_corr_btc_next_aligned"] = None
            output[f"{prefix}_btc_lead_corr_peer_next_aligned"] = None
            output[f"{prefix}_lead_lag_observations"] = 0
            for lag in lead_lags:
                output[f"{prefix}_lead_corr_btc_lag_{lag}_aligned"] = None
                output[f"{prefix}_btc_lead_corr_peer_lag_{lag}_aligned"] = None
                output[f"{prefix}_lead_lag_observations_{lag}"] = 0
            output[f"{prefix}_relative_realized_volatility"] = None
            output[f"{prefix}_relative_return_1"] = None
            continue

        peer_returns = _returns(peer)
        output[f"{prefix}_status"] = "fresh"
        output[f"{prefix}_age_seconds"] = age
        output[f"{prefix}_latest_at"] = latest_at.isoformat()
        output[f"{prefix}_latest_close"] = latest_close
        for window in return_windows:
            value = (
                peer[-1][1] / peer[-1 - window][1] - 1
                if len(peer) > window else None
            )
            output[f"{prefix}_return_{window}"] = value

        common_times = sorted(set(btc_returns).intersection(peer_returns))
        common_times = common_times[-correlation_window:]
        left = [btc_returns[stamp] for stamp in common_times]
        right = [peer_returns[stamp] for stamp in common_times]
        output[f"{prefix}_corr_btc"] = _corr(left, right)
        # Lead/lag diagnostics are calculated only from completed, aligned
        # historical returns. "next_aligned" means the next shared timestamp,
        # not necessarily the next fixed-duration bar when data is missing.
        output[f"{prefix}_lead_corr_btc_next_aligned"] = (
            _corr(right[:-1], left[1:]) if len(common_times) >= 4 else None
        )
        output[f"{prefix}_btc_lead_corr_peer_next_aligned"] = (
            _corr(left[:-1], right[1:]) if len(common_times) >= 4 else None
        )
        output[f"{prefix}_lead_lag_observations"] = max(0, len(common_times) - 1)
        for lag in lead_lags:
            # A lag of k compares peer returns at t with BTC returns k
            # subsequent aligned observations later (and vice versa).
            usable = len(common_times) - lag
            output[f"{prefix}_lead_corr_btc_lag_{lag}_aligned"] = (
                _corr(right[:-lag], left[lag:]) if usable >= 3 else None
            )
            output[f"{prefix}_btc_lead_corr_peer_lag_{lag}_aligned"] = (
                _corr(left[:-lag], right[lag:]) if usable >= 3 else None
            )
            output[f"{prefix}_lead_lag_observations_{lag}"] = max(0, usable)
        peer_vol = pstdev(right) if len(right) >= 3 else None
        btc_vol = pstdev(left) if len(left) >= 3 else None
        output[f"{prefix}_relative_realized_volatility"] = (
            peer_vol / btc_vol if peer_vol is not None and btc_vol is not None
            and btc_vol > 1e-15 else None
        )
        btc_one = output.get("feature_btc_return_1")
        peer_one = output.get(f"{prefix}_return_1")
        output[f"{prefix}_relative_return_1"] = (
            peer_one - btc_one
            if peer_one is not None and btc_one is not None else None
        )
        output[f"{prefix}_aligned_return_observations"] = len(common_times)

    return output
