# Cross-Asset Transfer Learning for BTC-Only Forecasts

## What "learn from Nasdaq and crypto peers" means here

The prediction target remains the outcome of a verified Kalshi Bitcoin 15-minute contract. Nasdaq-100 instruments and other liquid crypto assets are not allowed to change that target or create non-BTC trades. They are context sources that may help the BTC model recognize shared risk appetite, liquidity shocks, volatility regimes, and cross-market moves.

There are two distinct approaches:

1. **Cross-asset context features (implemented in this PR):** align completed BTC, Nasdaq, and crypto-peer bars by close timestamp and provide past-only returns, relative returns, and rolling BTC/peer return correlations to the BTC forecaster.
2. **Shared-weight transfer learning (future challenger):** pretrain a common temporal encoder across historical Nasdaq and crypto series, then fine-tune/calibrate its BTC output on BTC-only, point-in-time Kalshi outcomes. Keep a BTC-specific output head. Do not let labels from another asset masquerade as BTC contract outcomes.

The first approach is the lower-risk, CPU-friendly foundation. The second should be a separate candidate model and must prove incremental value on the exact same BTC test timestamps.

## Context universe

Initial suggested context sources, subject to actual data availability, timestamp quality, and licensing:
- Nasdaq-100 futures (NQ) and/or QQQ. These are highly related expressions of the same equity index; do not count both as independent model votes.
- ETH, SOL, and XRP as liquid crypto peers. These are context variables, not alternative prediction targets.
- BTC remains the sole target asset and sole contract category.

Use normalized returns and volatility rather than raw price levels so different asset scales do not dominate. Track source timestamp, staleness, and missingness. Do not forward-fill stale prices into an apparently fresh feature.

## Implemented feature contract

`engine.cross_asset_transfer.build_cross_asset_context(...)`:
- accepts pre-collected completed bars for BTC and peer symbols;
- includes only bars with close timestamps no later than `as_of`;
- rejects naive timestamps, invalid prices, and duplicate timestamps;
- requires BTC to be present and fresh;
- marks each peer fresh, stale, or missing;
- emits multi-window returns, relative one-bar returns, and rolling correlations using exactly timestamp-matched returns;
- returns features only; it does not fetch data, forecast, or trade.

All series must use the same bar interval and close-time convention. The caller must pass only symbols actually collected and licensed for the project. For a BTC 15-minute contract, use a forecast cutoff aligned to the contract's decision time and ensure every bar was completed and available then.

## Transfer-learning challenger design

A later shared-weight candidate may use a temporal encoder (for example, a compact Transformer or GRU) pretrained on multiple instruments. Recommended training discipline:

1. Pretrain representation learning on historical past-only sequences from NQ/QQQ, BTC, ETH, SOL, and XRP. Use self-supervised masked-step reconstruction or next-window return/volatility distribution tasks; no future sequence values may enter the context.
2. Normalize each series using training-window statistics only; include asset identity and source-quality indicators. Avoid raw-price scale leakage.
3. Fine-tune a BTC-specific head on BTC-only outcomes and features. The Kalshi label is binary settlement of the exact BTC 15-minute contract, not the next candle return.
4. Calibrate probabilities on a chronological validation window; freeze calibration before the final holdout.
5. Compare against a BTC-only model, a simple market baseline, and the existing ensemble on identical quote-matched timestamps.
6. Test transfer ablations: BTC-only; BTC + Nasdaq; BTC + crypto peers; all peers. If cross-asset context does not improve out-of-sample Brier/log loss, calibration, coverage, and cost-aware paper results, remove it.
7. Monitor regime changes and peer correlation drift. A relationship learned during one macro regime may reverse.

## Research cautions

- Cross-asset correlation is not causation and may be unstable.
- NQ and QQQ are highly redundant; correlated inputs are not independent evidence.
- Nasdaq trading hours and crypto's 24/7 market create clock/session gaps. Do not fabricate missing Nasdaq bars during closed sessions.
- A model trained on general time-series data may forecast prices well while failing to estimate the probability of a Kalshi binary event.
- A high score on generic forecasting benchmarks does not establish a tradable BTC edge.

Relevant public research:
- Chronos-2 is a pretrained 120M-parameter model with univariate, multivariate, and covariate-informed zero-shot forecasting; Apache-2.0 model card: https://huggingface.co/amazon/chronos-2
- A 2026 financial-return benchmark reports that pretrained time-series foundation models often rank well, but gains over random-walk baselines are small and sparse: https://arxiv.org/abs/2606.27100
- A 2026 financial TSFM benchmark reports zero-shot models did not beat random-walk baselines in its fixed-income/FX setting, highlighting domain mismatch: https://ieeexplore.ieee.org/abstract/document/11660673
- A 2025 cross-market Transformer study reports transfer from Dow Jones training to BTC and other instruments; this is a research lead, not independent proof of Kalshi edge: https://doi.org/10.1007/s13369-025-10242-6

## Safety

This module is research-only. All market forecasts remain BTC-only, paper-only, and subject to the model lifecycle policy. Live trading remains disabled. Missing/stale BTC data means abstain; missing/stale peer data means explicitly mark that peer unavailable rather than silently filling it.
