# BTC 15-minute point-in-time dataset

This module creates a research dataset for the **BTC spot return** over an exact
15-minute horizon. It is deliberately not a Kalshi contract label. Kalshi
contracts may use specific reference sources, strike definitions, rounding,
and settlement rules; those must be mapped and validated separately.

## Data contract

- Input candles use UTC ISO-8601 close timestamps and completed OHLCV bars.
- A forecast row requires a candle exactly at the forecast cutoff.
- The target requires a candle exactly 900 seconds after that cutoff.
- Features are built only from candles with close timestamps at or before the
  forecast cutoff. Future candles are read only for the offline target.
- Incomplete history, stale inputs, and missing exact timestamps are recorded
  as explicit abstentions; no interpolation or forward filling occurs.
- target_up is 1 only when the future BTC spot close is strictly higher.
  Flat outcomes are labeled 0 and are also identified by target_direction.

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

The output is suitable for BTC spot-horizon feature research and later
chronological validation. Do not score it as Kalshi contract accuracy or
tradable edge. A separate contract adapter must bind exact ticker, rules,
reference price, event window, and authoritative settlement label before
Kalshi evaluation. All use remains paper-only; live trading is disabled.
