"""Fail-closed eligibility gate for Kalshi 15-minute Bitcoin contracts.

This gate deliberately requires explicit event-window and settlement metadata.
A ticker/title keyword match alone is never enough to admit a contract.
"""
from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Mapping

WINDOW_SECONDS = 15 * 60
_NON_BTC_ASSETS = re.compile(
    r"\b(ETH|ETHEREUM|SOL|SOLANA|XRP|RIPPLE|DOGE|DOGECOIN|ADA|CARDANO|"
    r"AVAX|AVALANCHE|LTC|LITECOIN|BNB|BITCOIN CASH|BCH)\b",
    re.IGNORECASE,
)


def _timestamp(value: Any, field: str) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def assess_bitcoin_15m_market(market: Mapping[str, Any]) -> dict[str, Any]:
    """Return an auditable eligibility decision for one raw Kalshi market.

    Required explicit fields:
      ticker, title, market_type=binary, rules_primary,
      settlement_source, event_start_time, event_end_time.
    The caller should pass the raw market object, not only normalized fields.
    """
    reasons: list[str] = []
    ticker = market.get("ticker")
    title = market.get("title") or market.get("subtitle")
    rules = market.get("rules_primary")
    settlement_source = market.get("settlement_source")
    searchable = " ".join(
        str(value) for value in (ticker, title, rules) if value is not None
    )

    if not isinstance(ticker, str) or not ticker.strip():
        reasons.append("missing_ticker")
    if not isinstance(title, str) or not title.strip():
        reasons.append("missing_title")
    if str(market.get("market_type", "")).lower() != "binary":
        reasons.append("not_explicitly_binary")
    if not re.search(r"\b(bitcoin|btc)\b", searchable, re.IGNORECASE):
        reasons.append("bitcoin_not_explicitly_identified")
    if _NON_BTC_ASSETS.search(searchable):
        reasons.append("non_bitcoin_asset_reference")
    if not isinstance(rules, str) or not rules.strip():
        reasons.append("missing_primary_settlement_rules")
    elif not re.search(r"\b(bitcoin|btc)\b", rules, re.IGNORECASE):
        reasons.append("settlement_rules_do_not_identify_bitcoin")
    if not isinstance(settlement_source, str) or not settlement_source.strip():
        reasons.append("missing_explicit_settlement_source")

    start = _timestamp(market.get("event_start_time"), "event_start_time")
    end = _timestamp(market.get("event_end_time"), "event_end_time")
    if start is None or end is None:
        reasons.append("missing_or_invalid_event_window")
    elif (end - start).total_seconds() != WINDOW_SECONDS:
        reasons.append("event_window_not_exactly_15_minutes")

    return {
        "ticker": ticker if isinstance(ticker, str) else None,
        "eligible": not reasons,
        "status": "ELIGIBLE_FOR_BTC_15M_RESEARCH" if not reasons else "OPT_OUT",
        "reasons": reasons,
        "event_start_time": start.isoformat() if start else None,
        "event_end_time": end.isoformat() if end else None,
        "window_seconds": WINDOW_SECONDS if start and end and (end - start).total_seconds() == WINDOW_SECONDS else None,
        "paper_only": True,
        "live_trading": False,
    }


def filter_bitcoin_15m_markets(markets: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Assess a batch without silently discarding rejected market reasons."""
    decisions = [assess_bitcoin_15m_market(market) for market in markets]
    eligible = [item for item in decisions if item["eligible"]]
    return {
        "scope": "bitcoin_only_kalshi_15m",
        "scanned": len(decisions),
        "eligible_count": len(eligible),
        "opt_out_count": len(decisions) - len(eligible),
        "eligible_tickers": [item["ticker"] for item in eligible],
        "decisions": decisions,
        "paper_only": True,
        "live_trading": False,
    }
