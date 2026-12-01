# BTC Model Trading Arena

**Status:** first paper-only orchestration layer; research infrastructure, not a validated profitable strategy.  
**Scope:** BTC 15-minute Kalshi contracts only.  
**Real-money trading:** disabled. No exchange order submission or API-key path is added.

## Purpose

The forecast leaderboard measures probability quality. The Trading Arena separately measures whether a model can turn its forecasts into conservative, executable-looking paper outcomes while managing a position throughout a contract's life.

Each candidate receives:
- The same market/timestamp observations and identical quote/depth metadata.
- An independent virtual bankroll and independent positions.
- The same fee, slippage, quote-age, depth and risk assumptions.
- No access to another candidate's actions or account state during replay.

Models may enter, abstain, manage an open position, partially exit, or retain a runner according to the supplied model-probability stream and the shared paper execution policy. The current orchestration layer uses `engine.paper_execution`; staged scale-out policies remain a separate research module until explicitly integrated and compared.

## Isolation and hive-mind protocol

1. Freeze the candidate roster, model versions, starting virtual bankroll, data snapshot, and execution assumptions before replay.
2. Replay chronological, point-in-time eligible observations. Every candidate must see the same timestamps and market quotes.
3. Run each candidate through a separate simulator invocation. No shared cash, positions, fills, or intra-market strategy messages.
4. Seal the per-model account reports after the market/replay window.
5. Only then publish standardized post-market findings to the research exchange: actions, fills/estimated fills, realized and unrealized P&L, fees, blocked signals, risk usage, open positions, and model confidence/probability history.
6. Researchers may propose improvements, but a separate evaluator must test them on historical walk-forward folds and untouched forward paper markets before promotion.

Knowledge sharing after a market is for hypothesis generation—not automatic code promotion. A model cannot promote itself or rewrite its own historical record.

## Account and execution rules

- Equal starting virtual bankroll per candidate; no cross-account transfers or borrowing.
- The configured per-trade and total open-risk limits are capped by that virtual bankroll.
- Existing hard gates remain active: minimum after-cost edge, quote freshness, visible ask depth for entries, visible bid depth for exits, fee and slippage allowances, and daily realized-loss limit.
- A missing or stale quote, missing size, or category not explicitly cleared by the authoritative out-of-sample category report fails closed.
- Partial exits are permitted by the underlying position-management logic when the configured exit policy and displayed bid depth permit them.
- Mark-to-market estimates are not realized profit. Unrealized P&L is reported separately.
- Displayed depth is only an upper bound; fills are estimates, not guarantees. Queue priority and market impact are not modeled in this first version.

## Reporting

The leaderboard reports estimated realized, unrealized and combined net P&L; return on virtual starting capital; peak open risk; capital utilization; entry/exit counts; and open positions. Per-account trade logs and blocked-signal reasons remain available for audit.

Do not declare a champion from one 15-minute market. Maintain both per-market snapshots and a rolling multi-market portfolio record. Evaluate long-run net results, drawdown, return on capital, turnover, calibration, regime stability, and uncertainty over many non-independent observations. Avoid treating consecutive 15-minute samples as statistically independent.

## Current limitations and next increments

This first layer orchestrates the existing depth-aware paper simulator; it does not yet provide a durable rolling account ledger, forced settlement accounting, order-book queue simulation, market-impact model, or hive-mind report store. Open positions at replay end are marked, not forcibly settled. These are explicit gaps, not assumed capabilities.

Next:
1. Add a durable append-only arena ledger with model/version, replay ID, market, timestamp, intents, estimated fills, account snapshots and post-market report hashes.
2. Add explicit contract lifecycle/settlement adapter so positions are settled only from authoritative Kalshi resolution rules.
3. Integrate staged partial-exit policy variants and compare them on identical quote replays.
4. Add conservative queue/fill stress tests and multi-market rolling account evaluation.
5. Add a promotion gate requiring walk-forward and forward-paper evidence; keep live trading disabled.
