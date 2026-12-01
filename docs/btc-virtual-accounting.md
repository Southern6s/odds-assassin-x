# BTC virtual-account accounting

Status: paper-only account projection. Real-money trading is disabled.

## Purpose

The independent model bankroll must behave like a finite account, not merely a risk ceiling. This module projects account state from immutable arena event records and enforces cash, inventory, trade-risk, portfolio-risk, contract-count, and daily realized-loss limits.

## Event contract

Feed VirtualAccount.apply_event() dictionaries returned by ArenaLedger.account_history():

- ESTIMATED_FILL payload: action (BUY or SELL), side (yes or no), positive integer contracts, binary price, optional nonnegative fee_per_contract.
- SETTLEMENT payload: authoritative outcome (yes or no) and optional fee_per_contract.

Prices must represent the modeled executable fill price; slippage should already be included in that price. Fees are accounted separately. The module does not invent fills, infer settlement outcomes, or access exchange APIs.

## Account rules

- BUY debits cash immediately by quantity times price plus fees.
- No borrowing, short selling, or selling more contracts than held.
- Position cost basis includes entry fees; partial exits release average cost basis proportionally and realize net P&L after exit fees.
- BUYs are blocked by insufficient cash, per-trade risk, portfolio open-risk, position-size, and daily realized-loss limits.
- SELLs and settlement remain available after a daily loss gate is reached.
- Settlement pays $1 per winning binary contract and $0 per losing contract, less explicit settlement fees; only the supplied authoritative YES/NO outcome is used.
- Identical event retries are idempotent; conflicting event IDs and backdated events are rejected.

## Mark-to-market

A position is marked only when an executable bid and displayed bid size covering the entire position are supplied. If any open position lacks sufficient bid depth, total equity and return are reported as unknown rather than filling the gap with a theoretical midpoint or optimistic mark. Marked liquidation values include supplied exit fees and slippage.

## Important boundaries

This is a deterministic account projector, not yet wired into run_btc_trading_arena or the SQLite event writer. The integration step must record simulator estimated fills with exact quantities, executable prices, and fees, then replay those events through this projector. Do not treat an ENTRY summary as a fill until its fee and execution fields are fully specified.

The ledger currently scopes account records to a replay. A persistent season-long account spanning multiple sealed replays needs a separate portfolio identity and carefully ordered cross-replay event stream; do not silently reset or combine bankrolls. Queue priority and market impact remain execution-model limitations. Everything remains paper-only.
