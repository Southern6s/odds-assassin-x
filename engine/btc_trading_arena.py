"""Independent, paper-only BTC model trading arena.

Each candidate receives the same timestamped market observations and a
separate virtual risk budget. Candidate decisions are replayed independently;
there is no shared state or cross-model position netting.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Iterable, Mapping

from .paper_execution import PaperExecutionConfig, simulate_paper_execution


_SHARED_FIELDS = (
    "market_ticker", "forecast_at", "quote_age_seconds",
    "market_yes_bid", "market_yes_bid_size",
    "market_yes_ask", "market_yes_ask_size",
    "market_no_bid", "market_no_bid_size",
    "market_no_ask", "market_no_ask_size",
    "category",
)


def _positive_finite(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be positive and finite")
    return number


def _normalize_candidates(
    model_rows: Mapping[str, Iterable[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(model_rows, Mapping) or not model_rows:
        raise ValueError("model_rows must contain at least one named model")
    normalized: dict[str, list[dict[str, Any]]] = {}
    reference_keys: set[tuple[str, str]] | None = None
    reference_quotes: dict[tuple[str, str], tuple[Any, ...]] | None = None

    for raw_name, raw_rows in model_rows.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("model names must be non-empty strings")
        rows = list(raw_rows)
        if not rows:
            raise ValueError(f"{raw_name} has no prediction rows")
        keyed: dict[tuple[str, str], dict[str, Any]] = {}
        quote_map: dict[tuple[str, str], tuple[Any, ...]] = {}
        for raw in rows:
            if not isinstance(raw, Mapping):
                raise ValueError(f"{raw_name} rows must be mappings")
            row = dict(raw)
            ticker, timestamp = row.get("market_ticker"), row.get("forecast_at")
            if not isinstance(ticker, str) or not ticker.strip():
                raise ValueError(f"{raw_name} row is missing market_ticker")
            if not isinstance(timestamp, str) or not timestamp.strip():
                raise ValueError(f"{raw_name} row is missing forecast_at")
            key = (ticker, timestamp)
            if key in keyed:
                raise ValueError(f"{raw_name} contains duplicate market/timestamp rows")
            probability = row.get("model_probability")
            if isinstance(probability, bool):
                raise ValueError(f"{raw_name} model_probability must be numeric")
            try:
                p = float(probability)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{raw_name} model_probability must be numeric") from exc
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError(f"{raw_name} model_probability must be in [0, 1]")
            quote_map[key] = tuple(row.get(field) for field in _SHARED_FIELDS)
            keyed[key] = row
        if reference_keys is None:
            reference_keys, reference_quotes = set(keyed), quote_map
        elif set(keyed) != reference_keys:
            raise ValueError("all models must receive identical market/timestamp observations")
        elif quote_map != reference_quotes:
            raise ValueError("all models must receive identical shared quotes and metadata")
        normalized[raw_name.strip()] = [keyed[key] for key in sorted(keyed, key=lambda k: (k[1], k[0]))]

    if len(normalized) != len(model_rows):
        raise ValueError("model names must be unique after trimming whitespace")
    return normalized


def run_btc_trading_arena(
    model_rows: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    starting_bankroll: float = 100.0,
    execution_config: PaperExecutionConfig = PaperExecutionConfig(),
    category_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Run independent candidate paper accounts against identical observations.

    The bankroll is a per-model virtual risk allocation for this replay, not
    real funds. Each account runs the existing depth-aware paper simulator
    independently. This first arena version does not simulate queue priority,
    guarantee fills, or force settlement of positions still open at replay end.
    """
    bankroll = _positive_finite(starting_bankroll, "starting_bankroll")
    candidates = _normalize_candidates(model_rows)
    if not isinstance(category_report, Mapping):
        raise ValueError("an authoritative category_report is required")

    # Constrain each model's risk envelope to its own equal virtual allocation.
    config = replace(
        execution_config,
        max_trade_risk=min(execution_config.max_trade_risk, bankroll),
        max_portfolio_risk=min(execution_config.max_portfolio_risk, bankroll),
    )
    accounts: dict[str, dict[str, Any]] = {}
    for name, rows in candidates.items():
        result = simulate_paper_execution(
            rows, config=config, category_report=category_report
        )
        combined = result["combined_net_pnl_estimate"]
        accounts[name] = {
            "starting_virtual_bankroll": bankroll,
            "ending_equity_estimate": bankroll + combined,
            "net_return_pct_estimate": 100.0 * combined / bankroll,
            "capital_utilization_pct": 100.0 * result["peak_open_risk"] / bankroll,
            **result,
        }

    leaderboard = [
        {
            "model": name,
            "realized_net_pnl_estimate": account["realized_net_pnl"],
            "unrealized_net_pnl_estimate": account["unrealized_net_pnl_estimate"],
            "combined_net_pnl_estimate": account["combined_net_pnl_estimate"],
            "net_return_pct_estimate": account["net_return_pct_estimate"],
            "peak_open_risk": account["peak_open_risk"],
            "capital_utilization_pct": account["capital_utilization_pct"],
            "entry_count": account["entry_count"],
            "exit_count": account["exit_count"],
            "open_position_count": len(account["open_positions"]),
        }
        for name, account in accounts.items()
    ]
    leaderboard.sort(
        key=lambda item: (
            item["combined_net_pnl_estimate"],
            -item["peak_open_risk"],
            item["model"],
        ),
        reverse=True,
    )
    return {
        "arena": "btc_model_trading_arena",
        "paper_only": True,
        "live_trading": False,
        "shared_decisions_during_replay": False,
        "post_market_knowledge_sharing_only": True,
        "starting_virtual_bankroll_per_model": bankroll,
        "models_compared": len(accounts),
        "observations_per_model": len(next(iter(candidates.values()))),
        "accounts": accounts,
        "leaderboard": leaderboard,
        "limitations": [
            "Displayed depth is an optimistic fill ceiling, not a fill guarantee.",
            "Queue priority and market impact are not modeled.",
            "Open positions are marked, not forcibly settled, at replay end.",
            "This report is a paper simulation, not evidence of live profitability.",
        ],
    }
