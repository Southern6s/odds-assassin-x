# Bitcoin 15-minute research plan

**Status:** research specification; not a validated forecast or trading strategy.  
**Active scope:** BTC only, Kalshi 15-minute Bitcoin prediction contracts.  
**Execution:** paper-only; real-money trading and order placement remain disabled.

## 1. Research objective

Determine whether point-in-time Bitcoin market information can forecast the exact outcome of eligible Kalshi 15-minute BTC contracts more accurately than the contemporaneous Kalshi market-implied probability. The goal is measured out-of-sample predictive value, not frequent signals or high backtest returns.

Do not add weather, sports, tennis, ETH, altcoins, or other categories/assets to the active research cohort.

## 2. Contract eligibility and labels

Before including a contract, capture and validate its ticker, title, full rules, event start/end times, strike/reference definition, settlement source, and resolution status. Do not infer that all BTC contracts share identical settlement semantics.

- Include only contracts whose rules unambiguously define a binary BTC outcome over the intended 15-minute interval.
- Preserve the exact contract event window and the source's timezone/timestamp convention.
- Label only from the authoritative resolved outcome. Never infer a label from a nearby exchange candle or a market price.
- Exclude unresolved, cancelled, disputed, malformed, or ambiguous contracts.
- Keep YES/NO orientation consistent and test it explicitly.

## 3. Forecast timing and leakage controls

Every observation must have an explicit decision timestamp and contract window. Features must be available at or before that timestamp.

- Use completed BTC candles only; a candle is available only after its close timestamp.
- Never use a candle, trade, quote, order-book update, or macro observation timestamped after the forecast cutoff.
- Record both event time and collection time where possible. Do not substitute collection time for event time.
- Align all sources to UTC and document source precision, late-arriving data, outages, and duplicate handling.
- Keep all observations from the same decision timestamp/contract cohort together during splitting.
- Train only on outcomes that were already resolved by the simulated training cutoff.

## 4. BTC feature families

Start with features supported by reliable, timestamped free public data:

- Multi-horizon BTC returns and momentum from completed candles.
- Realized volatility, candle range, and volatility changes.
- Volume levels and normalized volume surprises.
- Venue-specific price differences and data-quality indicators where multiple venues are available.
- Cross-market lead/lag and relative-volatility features from Nasdaq and other
  liquid markets, only when timestamped source data are available and after
  BTC-specific out-of-sample validation. These markets are research inputs,
  never alternative prediction targets.
- Kalshi contract bid/ask, midpoint, spread, quote age, traded volume, and order-book depth/imbalance only when valid historical snapshots exist.

Do not fabricate historical order-book depth from OHLCV candles. Missing or insufficient history must remain missing and trigger an explicit research opt-out where required.

## 5. Nasdaq and broader-market hypothesis

The claim that Nasdaq-related movement helps explain BTC is a hypothesis, not a feature assumption. Test Nasdaq futures or equity-market context only as a separately identified feature family.

- Align timestamps carefully and account for Nasdaq market hours, holidays, and overnight gaps.
- Compare BTC-only models with BTC-plus-Nasdaq models on identical chronological out-of-sample observations.
- Measure incremental improvement in Brier score, log loss, and calibration; inspect performance by time-of-day and market regime.
- Do not forward-fill closed-market observations as if they were live prices.
- If the added data do not improve robust out-of-sample performance, remove the feature family.

## 6. Baselines and evaluation

All candidate models must be evaluated on the same eligible contracts and forecast cutoffs against:

1. Kalshi market-implied probability at decision time (prefer a valid two-sided quote midpoint; document any alternative).
2. A simple BTC-only baseline using only information available at the cutoff.
3. A neutral probability baseline as a diagnostic, not as the primary market benchmark.

Report Brier score, log loss, calibration, accuracy, coverage/abstention rate, sample count, and results by time period/regime. Report confidence intervals or other uncertainty estimates where sample size permits. Preserve fold-level results; do not hide weak periods in a single aggregate.

No candidate is promoted based solely on in-sample fit, accuracy alone, a tiny sample, or a favorable single market regime. Set minimum sample and promotion gates before inspecting final test results.

## 7. Fail-closed opt-out rules

An observation is ineligible when any required condition applies:

- Contract rules, BTC reference, or settlement outcome are ambiguous.
- Required BTC data are missing, stale, duplicated, out of order, or timestamp alignment cannot be verified.
- The decision-time Kalshi quote is missing, one-sided, stale, or otherwise unusable for the market baseline.
- Liquidity is insufficient for a meaningful market comparison.
- Feature history is below the declared minimum.
- The contract is cancelled, disputed, unresolved, or outside the defined 15-minute cohort.
- A venue outage or anomalous feed makes the observation unreliable.

Log the reason for every opt-out. Never silently replace missing inputs with guesses or present an abstention as a forecast.

## 8. Execution boundary

This plan does not authorize live trading and does not claim execution simulation. Testing remains paper-only. Any future paper position accounting must separately model executable bid/ask prices, fees, slippage, partial fills, liquidity, and early exits before any claim about realizable returns. Real-money order placement stays disabled.

## 9. Data and implementation notes

Use free public BTC market-data endpoints where practical and Kalshi's public market/trade/order-book data where available. The `engine.btc_context_collector` uses Coinbase Exchange's unauthenticated public candle endpoint for BTC-USD and optional liquid crypto peer context. It stores candle start and close timestamps separately and only marks a candle complete when its close time is at or before the collection cutoff. Its manual GitHub Actions workflow uploads the resulting JSONL as a 30-day artifact. Nasdaq/NQ ingestion is a separate follow-up: do not silently substitute an unverified feed or forward-fill closed-market prices. Respect source rate limits and terms. Persist raw timestamped snapshots so datasets can be reproduced; do not rely on ephemeral hosted storage for durable history.

The existing `engine.crypto_features` builder is a feature foundation, not a data collector, probability model, or proven edge. Adapt it only through BTC-specific, tested cohort logic. Do not change shared research defaults blindly; 15-minute cohorts need their own explicit feature-age and quote-freshness settings validated against actual feed cadence.

## 10. Scope discipline

Legacy tennis and other non-BTC research code may remain in the repository for history and reproducibility. It is inactive: do not schedule new collection, extend models, or include those categories in active reports. The active roadmap is Bitcoin-only until the user explicitly changes it.
