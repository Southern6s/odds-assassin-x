"""Research simulator for staged partial exits in binary contracts.

Consumes timestamped executable bids and displayed bid depth only. It never
submits orders. A scale-out level is completed only when its full target
quantity has been simulated as filled; insufficient depth leaves it pending.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class ScaleOutLevel:
    """A net-profit trigger and fraction of the original position to close."""

    net_profit_per_contract: float
    fraction_of_initial: float
    name: str = "scale_out"


@dataclass(frozen=True)
class ScaleOutFill:
    timestamp: str
    level: str
    contracts: int
    bid: float
    executable_price: float
    net_profit_per_contract: float
    net_profit: float


def _finite(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _timestamp(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("timestamp must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("timestamp must be an ISO-8601 string") from exc
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a timezone")
    return parsed.isoformat()


def validate_scale_out_plan(levels: Iterable[ScaleOutLevel]) -> tuple[ScaleOutLevel, ...]:
    plan = tuple(levels)
    if not plan:
        raise ValueError("at least one scale-out level is required")
    previous_trigger = -math.inf
    total_fraction = 0.0
    for level in plan:
        trigger = _finite(level.net_profit_per_contract, "net_profit_per_contract")
        fraction = _finite(level.fraction_of_initial, "fraction_of_initial")
        if trigger < 0:
            raise ValueError("scale-out profit triggers must be nonnegative")
        if not 0 < fraction <= 1:
            raise ValueError("fraction_of_initial must be in (0, 1]")
        if trigger <= previous_trigger:
            raise ValueError("scale-out profit triggers must be strictly increasing")
        if not isinstance(level.name, str) or not level.name.strip():
            raise ValueError("scale-out level name must be non-empty")
        total_fraction += fraction
        if total_fraction > 1.0 + 1e-12:
            raise ValueError("scale-out fractions cannot exceed the initial position")
        previous_trigger = trigger
    return plan


def simulate_scale_out(
    *,
    initial_contracts: int,
    entry_price: float,
    quotes: Iterable[Mapping[str, Any]],
    levels: Iterable[ScaleOutLevel],
    entry_fee_per_contract: float = 0.0,
    exit_fee_per_contract: float = 0.0,
    slippage_per_contract: float = 0.0,
) -> dict[str, Any]:
    """Replay staged exits; never fills more than the visible bid size.

    Each level targets its stated fraction of the initial position (not the
    remaining position). A level remains pending if available depth is too
    small to complete its target. Net P&L includes entry/exit fees and the
    explicit adverse slippage allowance.
    """
    if isinstance(initial_contracts, bool) or not isinstance(initial_contracts, int) or initial_contracts < 1:
        raise ValueError("initial_contracts must be a positive integer")
    entry = _finite(entry_price, "entry_price")
    if not 0 < entry <= 1:
        raise ValueError("entry_price must be in (0, 1]")
    entry_fee = _finite(entry_fee_per_contract, "entry_fee_per_contract")
    exit_fee = _finite(exit_fee_per_contract, "exit_fee_per_contract")
    slippage = _finite(slippage_per_contract, "slippage_per_contract")
    if min(entry_fee, exit_fee, slippage) < 0:
        raise ValueError("fees and slippage must be nonnegative")
    plan = validate_scale_out_plan(levels)
    target_quantities = [
        min(initial_contracts, int(math.ceil(
            initial_contracts * level.fraction_of_initial - 1e-12
        )))
        for level in plan
    ]
    if sum(target_quantities) > initial_contracts:
        raise ValueError(
            "rounded scale-out quantities exceed the initial contract count"
        )
    completed = [0] * len(plan)
    closed = 0
    fills: list[ScaleOutFill] = []
    last_timestamp: datetime | None = None

    for quote in quotes:
        if not isinstance(quote, Mapping):
            raise ValueError("each quote must be a mapping")
        stamp_text = _timestamp(quote.get("timestamp"))
        stamp = datetime.fromisoformat(stamp_text)
        if last_timestamp is not None and stamp <= last_timestamp:
            raise ValueError("quote timestamps must be strictly increasing")
        last_timestamp = stamp
        bid = _finite(quote.get("bid"), "bid")
        size_value = _finite(quote.get("bid_size"), "bid_size")
        if not 0 <= bid <= 1:
            raise ValueError("bid must be between 0 and 1")
        if size_value < 0 or not size_value.is_integer():
            raise ValueError("bid_size must be a nonnegative integer")
        available = int(size_value)
        executable = max(0.0, bid - slippage)
        net_per_contract = executable - exit_fee - entry - entry_fee
        for index, level in enumerate(plan):
            target_total = min(
                initial_contracts,
                int(math.ceil(initial_contracts * level.fraction_of_initial - 1e-12)),
            )
            outstanding = target_total - completed[index]
            if outstanding <= 0 or available <= 0:
                continue
            if net_per_contract < level.net_profit_per_contract:
                continue
            quantity = min(outstanding, available, initial_contracts - closed)
            if quantity <= 0:
                continue
            fills.append(ScaleOutFill(
                timestamp=stamp_text,
                level=level.name,
                contracts=quantity,
                bid=bid,
                executable_price=executable,
                net_profit_per_contract=net_per_contract,
                net_profit=net_per_contract * quantity,
            ))
            completed[index] += quantity
            closed += quantity
            available -= quantity

    realized = sum(fill.net_profit for fill in fills)
    return {
        "initial_contracts": initial_contracts,
        "contracts_closed": closed,
        "contracts_remaining": initial_contracts - closed,
        "realized_net_pnl": realized,
        "completed_levels": [plan[i].name for i, count in enumerate(completed)
                             if count >= min(initial_contracts, int(math.ceil(
                                 initial_contracts * plan[i].fraction_of_initial - 1e-12)))],
        "pending_levels": [plan[i].name for i, count in enumerate(completed)
                           if count < min(initial_contracts, int(math.ceil(
                               initial_contracts * plan[i].fraction_of_initial - 1e-12)))],
        "fills": [fill.__dict__ for fill in fills],
        "paper_only": True,
        "live_trading": False,
        "fills_are_estimates": True,
    }
