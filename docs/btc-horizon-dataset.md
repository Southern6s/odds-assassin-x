# BTC 15-minute point-in-time dataset

This module creates a research dataset for the **BTC spot return** over an
exact nominal 15-minute horizon. It is deliberately not a Kalshi contract
label. Kalshi contracts may use specific reference sources, strike definitions,
rounding, and settlement rules; those must be mapped and validated separately.

## Point-in-time availability contract

- Candle `timestamp` is its completed-bar close time.
- Collector `available_at` is recorded after the Coinbase response arrives;
  it is not backdated to the candle close or request start.
- A feature candle is eligible only when both its close timestamp and its
  recorded `available_at` are at or before the actual `forecast_at`.
- Legacy/backfilled rows without `available_at` are excluded from
  point-in-time forecasts. They may be used for clearly labeled exploratory
  research, but not treated as historically available observations.
- The feature anchor is the latest eligible candle. The target is the exact
  horizon candle after that anchor. The report also records the actual
  forecast-to-target duration, which can be slightly shorter than 900 seconds.
- Missing, stale, or insufficient inputs are explicit abstentions. No
  interpolation or forward filling occurs.

## Usage

```python
from datetime import datetime, timezone
from engine.btc_horizon_dataset import build_btc_horizon_dataset

report = build_btc_horizon_dataset(
    candles,
    [datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)],
    horizon_seconds=900,
)
```

The output is suitable for BTC spot-horizon feature research and chronological
validation. Do not score it as Kalshi contract accuracy or tradable edge. A
separate contract adapter must bind exact ticker, rules, reference price, event
window, and authoritative settlement label before Kalshi evaluation. All use
remains paper-only; live trading is disabled.
