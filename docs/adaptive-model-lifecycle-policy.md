# Adaptive Model Lifecycle Policy — Bitcoin 15-Minute Markets

## Purpose

ODDS ASSASSIN X must continuously improve its Bitcoin 15-minute forecasting ensemble. No model is permanent or entitled to influence forecasts because it was previously useful. Models earn, retain, or lose influence through reproducible out-of-sample evidence.

This policy governs research and paper evaluation only. Live trading remains disabled.

## 1. Candidate lifecycle

Each model version has one of these states:

- **candidate** — under evaluation; cannot influence production paper forecasts.
- **shadow** — emits forecasts for comparison but has zero ensemble weight.
- **active** — eligible for ensemble weight, subject to health and data-quality gates.
- **restricted** — temporarily down-weighted or excluded because of degradation, stale inputs, calibration failure, or insufficient evidence.
- **retired** — removed from the active roster; retained in the audit record.
- **reinstatement_candidate** — a retired model being evaluated as a new version; it must pass the same promotion gates as any other candidate.

A model version is immutable for evaluation purposes. Material code, feature, training-data, or configuration changes create a new version.

## 2. Evaluation protocol

Evaluate chronologically with walk-forward splits. At each forecast timestamp, training and model-selection data may contain only outcomes that had already settled before that timestamp. Never use future labels, revised future data, or test-fold outcomes to tune weights or thresholds.

Use the same eligible BTC 15-minute cohort and timestamps when comparing candidates. Record exclusions and coverage so a model cannot appear superior merely by forecasting fewer difficult cases.

Track at minimum:
- Brier score and log loss;
- calibration by probability bucket and reliability error;
- forecast coverage and abstention rate;
- performance by pre-defined BTC volatility/trend/liquidity regime;
- paired performance against the Kalshi market-implied baseline;
- paper execution results using executable bid/ask, spread, fees, slippage, available size, and partial-fill assumptions.

Report sample counts and uncertainty intervals. Do not promote based on a tiny sample, a single favorable period, in-sample fit, accuracy alone, or a headline return without execution costs.

## 3. Demotion and retirement

Apply a pre-registered rolling evaluation window and minimum sample threshold. If a model's evidence shows persistent degradation, materially worse proper scoring rules than the eligible ensemble/baseline, severe calibration drift, or unreliable data dependencies:

1. mark it restricted;
2. set its ensemble weight to zero when the failure is material or the evidence is insufficient;
3. open a replacement search and retain the model's forecasts and diagnostics for audit;
4. retire it after the configured failure criteria are met.

A single losing forecast or short noisy streak is not sufficient by itself. Use confidence intervals or paired statistical tests and a cooldown/recovery check to avoid oscillation.

## 4. Challenger search and promotion

Maintain a replaceable candidate bench. Candidate families may include regularized logistic models, Bayesian/shrinkage models, gradient-boosted trees, random forests, calibrated boosting, regime-aware models, and time-series architectures when their runtime, licensing, data requirements, and reproducibility are practical.

Every challenger must:
- use the same point-in-time data and eligible cohort as its incumbent comparator;
- pass leakage, reproducibility, missing-data, and calibration tests;
- beat the incumbent and demonstrate incremental value against the Kalshi baseline on untouched chronological evaluation data;
- retain adequate coverage and calibration;
- demonstrate positive paper expectancy only after conservative executable-price and cost assumptions, if an execution claim is made;
- pass a shadow period before receiving active weight.

A more complex model is not automatically stronger. Prefer the simplest candidate that demonstrates repeatable incremental out-of-sample value.

## 5. Adaptive ensemble governance

Ensemble weights may adapt only from outcomes settled before the forecast time. Start with conservative shrinkage toward equal or baseline-informed weights until enough evidence exists. Constrain weights to prevent one model from dominating on a small sample.

Measure forecast correlation and group highly correlated models so near-duplicates are not counted as independent votes. Model disagreement is a reason to inspect uncertainty and potentially abstain, not a reason to manufacture confidence.

Record the model versions, features/data timestamps, probabilities, uncertainty, weights, regime, market quote snapshot, eligibility decision, and eventual outcome for every forecast.

## 6. Abstention and safety

The ensemble must abstain when required inputs are missing or stale, the contract cannot be verified as a Bitcoin 15-minute binary market, liquidity or quote quality is inadequate, calibration is outside limits, disagreement is excessive, or no candidate demonstrates an edge after costs.

All evaluation and execution simulations remain paper-only. Live order placement must remain disabled. Any future execution design must enforce hard position, exposure, loss, liquidity, and order-size limits, plus auditable early-exit rules based on executable prices and costs.

## 7. Required audit outputs

Each evaluation cycle should publish:
- active, restricted, candidate, and retired model roster with version identifiers;
- reason codes for every demotion, retirement, abstention, and promotion;
- paired chronological scorecards against incumbent and Kalshi baseline;
- calibration, coverage, regime, and uncertainty reports;
- reproducible evaluation configuration and data-window identifiers;
- a clear decision: promote, retain, restrict, retire, or abstain.

No model is described as intelligent, accurate, or profitable based on architecture or reputation alone. Those claims require measured evidence.
