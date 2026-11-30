# Crypto and tennis research expansion (paper-only)

This PR adds deterministic feature builders, not a trading strategy and not a
claim of predictive edge. Both modules are offline and dependency-free.

## Crypto

`engine.crypto_features.build_crypto_ohlcv_features` accepts completed OHLCV
candles with UTC `timestamp` equal to the candle close time and numeric
`open/high/low/close/volume`. It filters out any candle after the requested
decision timestamp and emits multi-horizon returns, realized volatility,
intrabar range, and a volume z-score. Missing history remains null and the
status remains `insufficient_history`; callers must not impute it into a
tradable signal.

For a free initial collector, Binance documents unauthenticated public market
data endpoints and downloadable public candle archives. Do not assume one
venue represents the whole crypto market: venue-specific prices, outages,
symbol mappings, and timestamp precision need explicit handling. Order-book
imbalance is intentionally not included in this first PR because historical
full-depth snapshots are not generally available from public candle archives.

## Tennis

`engine.tennis_features.build_tennis_pre_match_features` reconstructs overall
and surface-specific Elo, recent win rate, and days since last match. Only
matches with `completed_at` strictly before the target match start contribute.
The input schema is explicit: `completed_at`, `player1_id`, `player2_id`,
`winner_id`, and `surface`. Unknown outcomes, retirements without a clear
winner, doubles/team matches, and ambiguous surfaces must be filtered upstream.

A surface-history threshold controls `ready_for_research`; otherwise the
category slice is marked `opt_out_insufficient_surface_history`. This is a
research eligibility flag, not an automatic bet. Serve/return point models and
point-by-point Markov models are deferred until the project has a licensed,
timestamped point dataset with reliable match/player coverage.

## Evaluation rules

- Keep crypto and tennis as separate category cohorts; do not pool them with
  Kalshi binary-market labels.
- Evaluate chronologically and compare against the appropriate market-implied
  baseline on identical observations.
- Require Brier score, log loss, calibration, coverage, and minimum sample
  sizes before any category is eligible for paper signals.
- Any missing/late feature, uncertain label, or inadequate surface history
  must result in an explicit opt-out, not a guessed value.
- This repository remains read-only and paper-only. No exchange credentials,
  order placement, live trading, or execution simulation are introduced.

## Data references

- Binance public market-data-only endpoints and candles:
  https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md
- Binance downloadable public historical market data:
  https://github.com/binance/binance-public-data
- Tennis point/match data should be selected only after reviewing coverage,
  timestamps, licensing, and commercial-use restrictions. The feature builder
  here needs only completed match results and does not depend on a paid API.
