# Shared Intelligence Brain

## Purpose
A common research capability library for all Odds Assassin models. It is
domain-agnostic: models may contribute validated methods and reusable
representations, while the BTC 15-minute Kalshi model remains the only
prediction target.

## Components
- **SkillLedger:** evaluates matured chronological out-of-sample forecasts
  against the same-observation baseline using Brier, log loss, Brier skill,
  and a Beta posterior for the frequency of baseline-beating observations.
- **KnowledgeLibrary:** publishes reusable methods only after independent
  validation, minimum sample size, positive improvement, and an evidence
  reference. Target-specific labels, forecasts, and weights are not copied.
- **ReplayMemory:** bounded reservoir memory for representative prior
  experiences, with optional regime filtering.
- **PageHinkley:** detects sustained shifts in monitored forecast errors.
  A drift alert triggers evaluation; it does not automatically promote a model.

## Learning loop
1. Record timestamped forecasts; never train on labels before maturity.
2. Score candidates on common chronological out-of-sample observations
   against the same baseline.
3. Preserve representative past experiences and monitor error drift.
4. Publish reusable methods only after independent validation.
5. Let specialists adopt shared methods as shadow challengers.
6. Promote only after untouched BTC-specific evaluation, calibration,
   coverage, and realistic paper-execution tests.

## Guardrails
- paper_only=true; live_trading=false.
- Nasdaq and peer crypto may provide context or pretraining data, never
  alternate prediction targets for the Kalshi BTC contract.
- No blind copying of model weights or labels between assets.
- Drift detection is a warning, not proof of a regime change.
- Small samples remain in shadow/evaluation status.
- No automatic trading or profitability claim is introduced.

## Cross-market research, BTC-only deployment

Other markets are research laboratories, not alternate product targets. Nasdaq
futures/ETFs and liquid crypto peers may contribute point-in-time context,
candidate mathematical relationships, and pretraining experiences. The only
forecast target remains the BTC 15-minute Kalshi contract.

The cross-asset feature layer now includes:
- completed-bar BTC and peer returns over configurable bar-count windows;
- timestamp-matched historical return correlation;
- peer-return-leading-BTC and BTC-leading-peer correlations across configurable
  1-, 2-, and 3-observation aligned horizons by default;
- peer-to-BTC realized-volatility ratio;
- explicit missing/stale status and null features when source data is unusable.

Lead/lag fields are research diagnostics, not proof of predictive causality.
They must be tested as candidate BTC features in chronological, leakage-safe
walk-forward experiments, against the same Kalshi midpoint baseline and on
identical observations. A lag of k compares a source return with the other
market's return k subsequent aligned observations later. The alignment assumes
input series share a bar interval and close-time convention; aligned
observations can span more than one bar when timestamps are missing. Do not
treat an aligned lag as a fixed wall-clock duration without validating data
continuity.

No cross-market signal is adopted merely because its in-sample correlation is
high. Require adequate independent BTC outcomes, regime-aware out-of-sample
validation, calibration, and fee/spread/slippage/liquidity-aware paper
execution before calling it useful.

## Research basis
The design borrows from continual learning, experience replay, drift-aware
adaptation, and knowledge distillation. These methods address the stability /
plasticity problem: learning new information while retaining useful knowledge.
They must still be evaluated on this project's data and compute budget.
