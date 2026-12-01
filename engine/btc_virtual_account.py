"""Conservative paper-only virtual-account accounting for BTC arena replays.

Consumes immutable arena event records. It never submits orders. Buys require
available cash and risk capacity; sells cannot exceed long inventory; contract
settlement requires an explicit YES/NO outcome.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from typing import Any, Mapping, Sequence


def _timestamp(value: Any) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("event timestamp must be ISO-8601") from exc
    if parsed.tzinfo is None:
        raise ValueError("event timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


def _number(value: Any, name: str, *, minimum: float = 0.0, maximum: float | None = None) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return result


def _contracts(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("contracts must be a positive integer")
    return value


@dataclass(frozen=True)
class VirtualAccountConfig:
    max_trade_risk: float = 10.0
    max_portfolio_risk: float = 25.0
    daily_loss_limit: float = 5.0
    max_contracts_per_position: int = 20


@dataclass
class _Position:
    market_ticker: str
    side: str
    contracts: int
    average_cost_per_contract: float


@dataclass
class VirtualAccount:
    starting_bankroll: float
    config: VirtualAccountConfig = VirtualAccountConfig()
    cash: float = field(init=False)
    realized_net_pnl: float = field(default=0.0, init=False)
    total_fees: float = field(default=0.0, init=False)
    positions: dict[tuple[str, str], _Position] = field(default_factory=dict, init=False)
    _event_ids: dict[str, str] = field(default_factory=dict, init=False)
    _last_timestamp: datetime | None = field(default=None, init=False)
    _daily_realized: dict[str, float] = field(default_factory=dict, init=False)
    _fills: int = field(default=0, init=False)
    _settlements: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.starting_bankroll = _number(self.starting_bankroll, "starting_bankroll", minimum=0.000001)
        self.cash = self.starting_bankroll
        for name in ("max_trade_risk", "max_portfolio_risk", "daily_loss_limit"):
            _number(getattr(self.config, name), name, minimum=0.000001)
        if (isinstance(self.config.max_contracts_per_position, bool)
                or not isinstance(self.config.max_contracts_per_position, int)
                or self.config.max_contracts_per_position < 1):
            raise ValueError("max_contracts_per_position must be a positive integer")

    @property
    def open_risk(self) -> float:
        return sum(p.contracts * p.average_cost_per_contract for p in self.positions.values())

    def _realize(self, amount: float, timestamp: datetime) -> None:
        self.realized_net_pnl += amount
        day = timestamp.date().isoformat()
        self._daily_realized[day] = self._daily_realized.get(day, 0.0) + amount

    def apply_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        """Apply one ESTIMATED_FILL or SETTLEMENT event from ArenaLedger history."""
        if not isinstance(event, Mapping):
            raise ValueError("event must be a mapping")
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("event_id must be non-empty")
        timestamp = _timestamp(event.get("occurred_at"))
        event_type, payload, ticker = event.get("event_type"), event.get("payload"), event.get("market_ticker")
        if not isinstance(payload, Mapping):
            raise ValueError("event payload must be a mapping")
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("market_ticker must be non-empty")
        try:
            identity = json.dumps(
                {"event_type": event_type, "occurred_at": timestamp.isoformat(),
                 "market_ticker": ticker, "payload": dict(payload)},
                sort_keys=True, separators=(",", ":"), allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("event payload must be finite JSON-compatible data") from exc
        if event_id in self._event_ids:
            if self._event_ids[event_id] == identity:
                return {"event_id": event_id, "idempotent_duplicate": True}
            raise ValueError("event_id reused with conflicting content")
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("account events must be chronological")
        if event_type not in ("ESTIMATED_FILL", "SETTLEMENT"):
            raise ValueError("only ESTIMATED_FILL and SETTLEMENT affect account balances")
        result = (self._apply_fill(ticker, payload, timestamp) if event_type == "ESTIMATED_FILL"
                  else self._apply_settlement(ticker, payload, timestamp))
        self._event_ids[event_id] = identity
        self._last_timestamp = timestamp
        return {"event_id": event_id, "idempotent_duplicate": False, **result}

    def _apply_fill(self, ticker: str, payload: Mapping[str, Any], timestamp: datetime) -> dict[str, Any]:
        action, side = payload.get("action"), payload.get("side")
        if action not in ("BUY", "SELL"):
            raise ValueError("fill action must be BUY or SELL")
        if side not in ("yes", "no"):
            raise ValueError("fill side must be yes or no")
        quantity = _contracts(payload.get("contracts"))
        price = _number(payload.get("price"), "price", maximum=1.0)
        fee_per_contract = _number(payload.get("fee_per_contract", 0.0), "fee_per_contract")
        fee = quantity * fee_per_contract
        key = (ticker, side)
        position = self.positions.get(key)
        if action == "BUY":
            if self._daily_realized.get(timestamp.date().isoformat(), 0.0) <= -self.config.daily_loss_limit:
                raise ValueError("daily realized-loss limit blocks new buys")
            if position and position.contracts + quantity > self.config.max_contracts_per_position:
                raise ValueError("position contract limit exceeded")
            debit = quantity * price + fee
            if debit > self.cash + 1e-9:
                raise ValueError("insufficient virtual cash; borrowing is disabled")
            if debit > self.config.max_trade_risk + 1e-9:
                raise ValueError("per-trade risk limit exceeded")
            if self.open_risk + debit > self.config.max_portfolio_risk + 1e-9:
                raise ValueError("portfolio open-risk limit exceeded")
            old_qty = position.contracts if position else 0
            old_basis = old_qty * position.average_cost_per_contract if position else 0.0
            new_qty = old_qty + quantity
            average_cost = (old_basis + debit) / new_qty
            self.cash -= debit
            self.total_fees += fee
            self.positions[key] = _Position(ticker, side, new_qty, average_cost)
            self._fills += 1
            return {"action": action, "contracts": quantity, "cash_delta": -debit,
                    "cash": self.cash, "open_risk": self.open_risk}
        if position is None or quantity > position.contracts:
            raise ValueError("sell quantity exceeds independently held position")
        proceeds = quantity * price - fee
        if proceeds < 0 and self.cash + proceeds < -1e-9:
            raise ValueError("insufficient virtual cash to cover sell-side fee")
        basis = quantity * position.average_cost_per_contract
        pnl = proceeds - basis
        self.cash += proceeds
        self.total_fees += fee
        self._realize(pnl, timestamp)
        remaining = position.contracts - quantity
        if remaining:
            position.contracts = remaining
        else:
            del self.positions[key]
        self._fills += 1
        return {"action": action, "contracts": quantity, "cash_delta": proceeds,
                "realized_net_pnl": pnl, "cash": self.cash, "open_risk": self.open_risk}

    def _apply_settlement(self, ticker: str, payload: Mapping[str, Any], timestamp: datetime) -> dict[str, Any]:
        outcome = payload.get("outcome")
        if outcome not in ("yes", "no"):
            raise ValueError("settlement outcome must be authoritative yes or no")
        fee_per_contract = _number(payload.get("fee_per_contract", 0.0), "fee_per_contract")
        matching = [position for key, position in self.positions.items() if key[0] == ticker]
        if not matching:
            raise ValueError("no open position exists for this market settlement")
        total_net_payout = sum(
            position.contracts * (1.0 if position.side == outcome else 0.0)
            - position.contracts * fee_per_contract
            for position in matching
        )
        if self.cash + total_net_payout < -1e-9:
            raise ValueError("settlement fees would require borrowing; settlement rejected")
        settled = []
        for key, position in list(self.positions.items()):
            if key[0] != ticker:
                continue
            payout = position.contracts * (1.0 if position.side == outcome else 0.0)
            fee = position.contracts * fee_per_contract
            basis = position.contracts * position.average_cost_per_contract
            pnl = payout - fee - basis
            self.cash += payout - fee
            self.total_fees += fee
            self._realize(pnl, timestamp)
            settled.append({"side": position.side, "contracts": position.contracts,
                            "payout": payout, "realized_net_pnl": pnl})
            del self.positions[key]
        self._settlements += 1
        return {"settled_positions": settled, "cash": self.cash,
                "realized_net_pnl": sum(item["realized_net_pnl"] for item in settled),
                "open_risk": self.open_risk}

    def snapshot(self, mark_quotes: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Mark longs only when executable bid depth covers the entire position."""
        quotes = mark_quotes or {}
        marked_value, unrealized = 0.0, 0.0
        unmarked, position_rows = [], []
        for (ticker, side), position in sorted(self.positions.items()):
            market = quotes.get(ticker, {})
            quote = market.get(side, {}) if isinstance(market, Mapping) else {}
            bid = quote.get("bid") if isinstance(quote, Mapping) else None
            size = quote.get("bid_size") if isinstance(quote, Mapping) else None
            if bid is None or size is None:
                unmarked.append({"market_ticker": ticker, "side": side, "contracts": position.contracts})
                position_rows.append({"market_ticker": ticker, "side": side,
                                      "contracts": position.contracts,
                                      "average_cost_per_contract": position.average_cost_per_contract,
                                      "mark_status": "INSUFFICIENT_EXECUTABLE_BID_DEPTH"})
                continue
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ValueError("bid_size must be a nonnegative integer")
            if size < position.contracts:
                unmarked.append({"market_ticker": ticker, "side": side, "contracts": position.contracts})
                position_rows.append({"market_ticker": ticker, "side": side,
                                      "contracts": position.contracts,
                                      "average_cost_per_contract": position.average_cost_per_contract,
                                      "mark_status": "INSUFFICIENT_EXECUTABLE_BID_DEPTH"})
                continue
            bid = _number(bid, "bid", maximum=1.0)
            fee = _number(quote.get("fee_per_contract", 0.0), "fee_per_contract")
            slippage = _number(quote.get("slippage_per_contract", 0.0), "slippage_per_contract")
            liquidation = max(0.0, bid - slippage) * position.contracts - fee * position.contracts
            basis = position.average_cost_per_contract * position.contracts
            pnl = liquidation - basis
            marked_value += liquidation
            unrealized += pnl
            position_rows.append({"market_ticker": ticker, "side": side, "contracts": position.contracts,
                                  "average_cost_per_contract": position.average_cost_per_contract,
                                  "executable_bid": bid, "estimated_liquidation_value": liquidation,
                                  "unrealized_net_pnl": pnl, "mark_status": "DEPTH_COVERED_ESTIMATE"})
        complete = not unmarked
        equity = self.cash + marked_value if complete else None
        return {
            "starting_bankroll": self.starting_bankroll, "cash": self.cash,
            "open_risk_cost_basis": self.open_risk, "realized_net_pnl": self.realized_net_pnl,
            "unrealized_net_pnl_estimate": unrealized if complete else None,
            "equity_estimate": equity,
            "return_pct_estimate": 100.0 * (equity - self.starting_bankroll) / self.starting_bankroll
                if equity is not None else None,
            "total_fees": self.total_fees, "fill_events": self._fills,
            "settlement_events": self._settlements, "open_positions": position_rows,
            "unmarked_positions": unmarked, "mark_coverage_complete": complete,
            "paper_only": True, "live_trading": False,
        }


def project_virtual_account(events: Sequence[Mapping[str, Any]], *, starting_bankroll: float,
                            config: VirtualAccountConfig = VirtualAccountConfig(),
                            mark_quotes: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Replay account-affecting ledger events and return a conservative snapshot."""
    account = VirtualAccount(starting_bankroll, config)
    results = [account.apply_event(event) for event in events]
    snapshot = account.snapshot(mark_quotes)
    snapshot["applied_event_count"] = len(results)
    snapshot["event_results"] = results
    return snapshot
