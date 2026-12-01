from __future__ import annotations

import pytest

from engine.btc_trading_arena import run_btc_trading_arena
from engine.paper_execution import PaperExecutionConfig


def _category_report():
    return {
        "category_leaderboard": [{
            "category": "BTC_15M",
            "status": "PAPER_RESEARCH_ELIGIBLE",
            "status_reason": "test_fixture",
        }],
        "category_opt_outs": {},
    }


def _rows(probability):
    return [{
        "market_ticker": "KXBTC15M-TEST",
        "forecast_at": "2026-01-01T00:00:00+00:00",
        "model_probability": probability,
        "quote_age_seconds": 1,
        "market_yes_bid": 0.10,
        "market_yes_bid_size": 20,
        "market_yes_ask": 0.20,
        "market_yes_ask_size": 20,
        "market_no_bid": 0.70,
        "market_no_bid_size": 20,
        "market_no_ask": 0.80,
        "market_no_ask_size": 20,
        "category": "BTC_15M",
    }]


def test_models_receive_separate_equal_paper_accounts():
    report = run_btc_trading_arena(
        {"aggressive": _rows(0.80), "conservative": _rows(0.22)},
        starting_bankroll=50,
        category_report=_category_report(),
        execution_config=PaperExecutionConfig(
            min_entry_edge=0.05,
            fee_per_contract=0.0,
            slippage_per_contract=0.0,
            max_trade_risk=20,
            max_portfolio_risk=40,
            max_contracts=10,
            daily_loss_limit=5,
        ),
    )
    assert report["paper_only"] is True
    assert report["live_trading"] is False
    assert report["shared_decisions_during_replay"] is False
    assert report["accounts"]["aggressive"]["starting_virtual_bankroll"] == 50
    assert report["accounts"]["conservative"]["starting_virtual_bankroll"] == 50
    assert report["accounts"]["aggressive"]["entry_count"] == 1
    assert report["accounts"]["conservative"]["entry_count"] == 0


def test_arena_rejects_different_market_observations():
    rows_b = _rows(0.7)
    rows_b[0]["market_yes_ask"] = 0.25
    with pytest.raises(ValueError, match="identical shared quotes"):
        run_btc_trading_arena(
            {"a": _rows(0.8), "b": rows_b},
            category_report=_category_report(),
        )


def test_arena_rejects_mismatched_timestamps():
    rows_b = _rows(0.7)
    rows_b[0]["forecast_at"] = "2026-01-01T00:00:01+00:00"
    with pytest.raises(ValueError, match="identical market/timestamp"):
        run_btc_trading_arena(
            {"a": _rows(0.8), "b": rows_b},
            category_report=_category_report(),
        )


def test_arena_requires_positive_bankroll():
    with pytest.raises(ValueError, match="starting_bankroll"):
        run_btc_trading_arena(
            {"a": _rows(0.8)},
            starting_bankroll=0,
            category_report=_category_report(),
        )
