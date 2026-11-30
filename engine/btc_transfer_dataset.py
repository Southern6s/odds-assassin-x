"""Attach point-in-time cross-market features to BTC 15-minute forecast rows.

All non-BTC instruments are context inputs only. Each row is built using
completed bars at or before its forecast timestamp; no settlement outcome is
used to construct features.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable, Mapping

from .cross_asset_transfer import DEFAULT_CONTEXT_ASSETS, build_cross_asset_context


def attach_btc_transfer_features(
    forecast_rows: Iterable[Mapping[str, Any]],
    series_by_symbol: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    context_symbols: Iterable[str] = DEFAULT_CONTEXT_ASSETS,
    max_staleness_seconds: int = 180,
    lead_lags: tuple[int, ...] = (1, 2, 3),
) -> dict[str, Any]:
    """Return eligible BTC 15m rows enriched with causal market-context features.

    Non-BTC and non-900-second contracts are rejected from this BTC research
    cohort. BTC source failures are reported as abstentions; missing/stale
    context peers remain explicit null features rather than being imputed.
    """
    symbols = tuple(context_symbols)
    enriched: list[dict[str, Any]] = []
    skipped = {"not_btc_15m": 0, "invalid_forecast_time": 0, "btc_data_unavailable": 0}
    feature_names: set[str] = set()

    for source in forecast_rows:
        symbol = str(source.get("underlying_symbol", "")).upper()
        duration = source.get("event_duration_seconds")
        eligible = (
            symbol in {"BTC", "BTC-USD", "XBT"}
            and isinstance(duration, int) and not isinstance(duration, bool)
            and duration == 900
            and source.get("is_binary") is True
            and isinstance(source.get("settlement_source"), str)
            and bool(source["settlement_source"].strip())
        )
        if not eligible:
            skipped["not_btc_15m"] += 1
            continue
        try:
            as_of = datetime.fromisoformat(
                str(source["forecast_at"]).replace("Z", "+00:00")
            )
            if as_of.tzinfo is None:
                raise ValueError("forecast_at must be timezone-aware")
        except (KeyError, TypeError, ValueError):
            skipped["invalid_forecast_time"] += 1
            continue

        try:
            features = build_cross_asset_context(
                series_by_symbol,
                as_of=as_of,
                context_symbols=symbols,
                max_staleness_seconds=max_staleness_seconds,
                lead_lags=lead_lags,
            )
        except (KeyError, ValueError):
            skipped["btc_data_unavailable"] += 1
            continue

        row = dict(source)
        row.update(features)
        row["cross_asset_features_as_of"] = features["feature_cross_asset_as_of"]
        row["cross_asset_research_only"] = True
        row["prediction_target"] = "BTC_KALSHI_15M"
        enriched.append(row)
        feature_names.update(
            key for key, value in features.items()
            if key.startswith("feature_") and isinstance(value, (int, float))
            and not isinstance(value, bool)
        )

    return {
        "rows": enriched,
        "feature_names": sorted(feature_names),
        "eligible_rows": len(enriched),
        "skipped": skipped,
        "prediction_target": "BTC_KALSHI_15M",
        "context_symbols": list(symbols),
        "paper_only": True,
        "live_trading": False,
    }
