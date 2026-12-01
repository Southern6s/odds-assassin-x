# BTC Forecast Ledger and Audit Protocol

**Status:** first implementation of an immutable forecast/outcome audit ledger.  
**Scope:** BTC 15-minute research only.  
**Safety:** paper-only; live trading is disabled and no order-placement interface exists.

## Why this exists

A forecast must be recorded before its outcome is known. The ledger stores market ticker, forecast timestamp, model ID/version, YES probability, contemporaneous Kalshi midpoint (when available), regime label, data snapshot ID, feature schema version, and source timestamps. Outcomes are attached later from an authoritative settlement source.

Forecast identity is unique by (market ticker, forecast timestamp, model ID, model version). Identical retries are idempotent; attempts to rewrite a forecast with different content fail. A settlement is immutable and must occur after every recorded forecast for that market. Any source timestamp later than the forecast cutoff is rejected.

## Evaluation outputs

For each model/version, report:
- Brier score, log loss, accuracy, mean probability, and observed YES frequency;
- fixed-width calibration bins with sample counts;
- model-vs-Kalshi-midpoint Brier skill on identical quote-matched rows;
- regime-specific proper scores only when the preconfigured minimum sample is met;
- settled and unsettled forecast counts.

These are descriptive diagnostics, not automatic promotion decisions. The first implementation deliberately does not calculate statistical confidence intervals, infer independence, select trade thresholds, or promote models. Those are separate gates to be added and independently tested. Repeated and overlapping 15-minute observations are dependent; aggregate counts must not be interpreted as independent bets.

## Operating rules

1. Emit forecasts in shadow mode first; retain every model version.
2. Record the exact source timestamps and immutable data snapshot used.
3. Never use a future candle, quote, feature, or settlement in a forecast.
4. Attach only authoritative settlement outcomes, once.
5. Compare models and the market midpoint on identical settled observations.
6. Inspect calibration and regime slices; do not promote from one aggregate score.
7. Require later untouched data, dependence-aware uncertainty, multiple-testing controls, and realistic cost-aware paper execution before any promotion.
8. Keep real-money trading disabled.

## Local usage

```python
from engine.forecast_ledger import ForecastLedger

ledger = ForecastLedger("data/btc_forecasts.sqlite3")
ledger.record_forecast(
    market_ticker="EXACT_BTC_15M_TICKER",
    forecast_at="2026-11-01T12:00:00Z",
    model_id="lightgbm",
    model_version="candidate-001",
    probability_yes=0.57,
    market_yes_mid=0.53,
    data_snapshot_id="sha256-or-immutable-snapshot-id",
    feature_schema_version="btc-15m-v1",
    source_timestamps={"btc_candles": "2026-11-01T11:59:00Z"},
    regime="high_volatility",
    status="shadow",
)
# After authoritative settlement:
ledger.record_settlement(
    market_ticker="EXACT_BTC_15M_TICKER",
    resolved_at="2026-11-01T12:15:00Z",
    outcome_yes=1,
    settlement_source="authoritative-settlement-reference",
)
report = ledger.evaluate()
```

The example timestamps and ticker are illustrative only. Do not use them as live data.
