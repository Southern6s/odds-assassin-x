# Bitcoin 15-Minute Model Challenger Roster

## Objective

Build the strongest practical, evidence-tested research ensemble for Kalshi Bitcoin 15-minute binary contracts. This is a candidate roster, not a claim that any named model is already accurate or profitable. All models compete on the same point-in-time BTC data, market cohort, forecast timestamps, and untouched chronological test windows.

Paper-only is mandatory. Live trading stays disabled.

## Research conclusions that shape the roster

1. Short-horizon BTC return direction is difficult. A 2026 multi-timeframe BTC study reported ROC-AUC values around 0.57–0.61, and its gross backtest results were largely erased by transaction costs. Its corrected alignment also demonstrated how severe multi-timeframe leakage can be.
2. A 2026 high-frequency BTC volatility study compared HAR, LightGBM, GRU, BiLSTM, and a self-attention network using trades, order book, funding, open interest, and liquidation data. Nonlinear models beat HAR for the volatility target; self-attention and LightGBM were strongest, while on-chain inputs did not help and intraday on-chain variables worsened results.
3. Earlier research on short-horizon Bitcoin prediction found gradient boosting and recurrent networks useful, with an ensemble competitive at the 15-minute horizon. This supports testing these families, not assuming a win on Kalshi.

Research references:
- https://tommasozeri.github.io/research/btc-hf-volatility-neural-networks/
- https://www.mdpi.com/2571-9394/8/3/40
- https://doi.org/10.1016/j.jfds.2021.03.001

## Challenger roster

### Core directional probability candidates

| Candidate | Role | Priority | Notes |
|---|---|---:|---|
| Kalshi YES midpoint / executable-side baseline | Market benchmark | Mandatory | Must be scored on identical quote-matched timestamps. Midpoint is a forecast benchmark, not an executable fill. |
| Regularized logistic regression | Transparent low-variance baseline | Mandatory | Existing dependency-free implementation; keep as a sanity check and calibration reference. |
| LightGBM binary classifier | Primary nonlinear tabular challenger | Highest | Well suited to engineered price, flow, order-book, and derivatives features; use CPU mode and proper chronological tuning. |
| CatBoost classifier | Independent boosted-tree challenger | High | Tests whether categorical/regime interactions add value; CPU-compatible, but adds a dependency and runtime cost. |
| Random Forest | Bagged-tree challenger | High | Useful nonlinear comparator; do not assume superiority from one published benchmark. |
| GRU sequence classifier | Short-horizon sequential challenger | High after data gate | Train on rolling sequences of past-only BTC bars and microstructure features. |
| Temporal Transformer encoder | Attention-based sequential challenger | High after data gate | Test only with sufficient history, regularization, multiple seeds, and CPU/runtime budget. |
| Chronos-2 | Zero-shot time-series challenger | Shadow research | 120M-parameter model supporting multivariate and covariate-informed quantile forecasts. Convert forecast distributions to directional probabilities only through a separately calibrated, leakage-safe mapping. Benchmark runtime and memory on the actual runner before adoption. |

### Volatility and regime specialists

| Candidate | Role | Use |
|---|---|---|
| HAR-RV | Strong transparent realized-volatility benchmark | Predict future realized volatility; informs risk/regime, not YES/NO direction by itself. |
| GARCH-family model | Conditional volatility benchmark | Compare volatility clustering and shock response; no directional vote unless separately validated. |
| LightGBM volatility model | Nonlinear volatility challenger | Estimate next-window realized volatility and uncertainty. |
| GRU / attention volatility heads | Sequential volatility challengers | Separate targets from direction; avoid conflating volatility prediction with contract probability. |

### Foundation-model policy

- Chronos-2 is a promising shadow challenger because its public model card describes multivariate and covariate-informed forecasting, quantile outputs, and Apache-2.0 licensing. It remains unproven on BTC 15-minute binary outcomes and must not bypass calibration or chronological testing.
- TimesFM 3.0 is not a default self-hosted candidate: Google's public repository says its downloaded weights have a non-commercial, non-production license. Do not add those weights to this project. Revisit only if licensing and an affordable authorized inference path change.
- Do not add large models merely for their name or parameter count. Candidate inclusion depends on measurable incremental value, reproducibility, latency, resource use, and licensing.

References:
- Chronos-2 model card: https://huggingface.co/amazon/chronos-2
- TimesFM repository and weight-license notice: https://github.com/google-research/timesfm

## Required input data before a directional model can be fairly judged

The current repository's existing market-candle features describe Kalshi contract trading activity; they are not a substitute for underlying BTC spot/perpetual market data. The BTC 15-minute pipeline must collect and time-align, with source timestamps and freshness flags:

- BTC-only spot and perpetual OHLCV / trades;
- aggressor-side buy/sell volume, trade count, VWAP, trade-size distribution, and realized variance;
- best bid/ask, spread, microprice, order-flow imbalance, and multi-level depth/slope;
- funding rate, open-interest changes, and long/short liquidation flow where available;
- 1m/5m features plus 15m, 1h, and 4h context computed strictly as-of the forecast time;
- Kalshi contract rules, settlement definition, YES/NO bid/ask, depth, trades, fees, and quote timestamps.

Do not include public on-chain variables by default in this short-horizon roster. They may be added as a separately ablated challenger only if timestamp availability is provable and they improve untouched out-of-sample results.

## Competition protocol

1. Use the strict BTC 15-minute contract eligibility gate. Any ambiguous ticker, settlement source, event window, or non-BTC contract is OPT_OUT.
2. Build one canonical point-in-time feature table. Every feature must have an availability timestamp; no candle, quote, trade, funding, open-interest, liquidation, or higher-timeframe value may enter before it was actually known.
3. Use expanding/rolling chronological walk-forward folds. Labels may enter training only after settlement. Keep a final untouched holdout.
4. Evaluate all candidates on identical timestamps and labels. Publish coverage and missing-data rates; never reward a model for silently skipping difficult rows.
5. Score probabilities with Brier score, log loss, calibration error/reliability plots, and paired uncertainty intervals. Report AUC only as a secondary discrimination metric.
6. Compare to Kalshi midpoint on quote-matched rows and compare any paper decision to executable YES ask / NO ask (equivalently 1 - YES bid), after fees, spread, slippage, depth, and partial fills.
7. Test by volatility, trend, liquidity, and spread regime. Keep regime definitions pre-registered and point-in-time.
8. Run multiple seeds for neural models and use a statistical paired comparison for overlapping horizons.
9. Measure model correlation. Near-duplicate models are grouped or penalized so the ensemble does not count correlated forecasts as independent votes.
10. Candidate models start in shadow mode. Promotion requires a material, repeatable improvement over both incumbent ensemble and market baseline on untouched chronological data, with acceptable calibration, coverage, execution realism, and operational reliability.
11. If no model clears the gates, the correct output is abstain / no paper opportunity.

## Recommended build order

1. Complete and validate BTC 15-minute contract eligibility and actual Kalshi metadata mapping.
2. Build BTC-only market-data collection and 15-minute point-in-time dataset; verify data coverage and no-look-ahead tests.
3. Add LightGBM and Random Forest directional challengers, preserving the existing logistic model and Kalshi baseline.
4. Add CatBoost only if CPU runtime and dependency installation remain practical.
5. Add GRU and temporal Transformer sequence challengers after sufficient BTC history exists.
6. Add Chronos-2 in shadow mode only after a CPU feasibility test; do not let zero-shot outputs directly determine trade decisions.
7. Add volatility specialists as a separate ensemble channel, then test whether regime-aware weighting improves directional probability calibration and net paper outcomes.

## Safety and promotion

- Research and paper execution only; live order placement remains disabled.
- No candidate is promoted from architecture reputation, benchmark rank on unrelated datasets, in-sample performance, or one favorable week.
- Model retirement requires persistent, statistically credible out-of-sample degradation; a single losing forecast is not sufficient.
- A replacement must pass the same tests as a new model version. Preserve prior versions and audit records.
- Hard risk limits, conservative costs, and explicit abstention remain mandatory.
