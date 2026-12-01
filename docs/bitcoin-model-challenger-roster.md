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

## Evidence-first recruitment and equation-sharing standard

Recruit mathematical models, research implementations, and model contributors because their methods have demonstrated repeatable predictive value—not because they are famous, large, complex, or impressive in-sample. A model is a **candidate**, not an approved contributor, until its evidence package passes the gates below.

### Evidence required from every candidate

Require a reproducible evidence dossier containing:

1. **Historical performance:** exact target definition, instrument/contract cohort, sampling frequency, forecast horizon, date range, number of independent observations, positive/negative outcome counts, missing-data coverage, and timestamped out-of-sample predictions. Separate training, validation, and untouched test results. Include all attempted variants, not just the winning run.
2. **Prediction quality:** Brier score, log loss, calibration curve, calibration intercept and slope, discrimination (ROC-AUC/PR-AUC where appropriate), confusion matrix at predeclared thresholds, and performance against both the incumbent model and the quote-matched Kalshi benchmark.
3. **Economic usefulness:** hypothetical decisions evaluated at executable bid/ask prices with fees, spread, slippage, depth, partial fills, latency, and rejected/unfilled orders. Report net expectancy per decision, net return, drawdown, turnover, exposure, tail losses, and the distribution of outcomes. Midpoint-only or gross-profit claims do not qualify.
4. **Statistical validity:** chronological walk-forward results; leakage and survivorship checks; uncertainty intervals; effective sample size; dependence-aware resampling; multiple-testing correction; and robustness across market regimes. Disclose selection bias, hyperparameter search breadth, and any post-hoc changes.
5. **Reproducibility:** source code or precise pseudocode, equation definitions, feature dictionary, units, parameter values, initialization, preprocessing, training procedure, random seeds, software/library versions, data provenance, and a deterministic replay path.
6. **Operational practicality:** inference latency at realistic load, CPU/RAM/storage requirements, update cadence, data dependencies and failure behavior, licensing, maintenance burden, and whether it can run economically on the project's available infrastructure.

A paper's reported results, vendor benchmark, backtest screenshot, or third-party leaderboard is a lead for investigation—not proof of BTC 15-minute performance. External results must be independently reproduced on our own point-in-time dataset before promotion.

### Equation and mathematical knowledge exchange

When a candidate qualifies for deeper review, capture and normalize its mathematical contribution in a shared, versioned equation library. Do not copy only a model name or opaque prediction score. For each equation/module, record:

- Canonical equation in LaTeX and machine-readable form where feasible.
- Plain-language interpretation, intended target, forecast horizon, and valid operating domain.
- Every variable's definition, unit, timestamp/availability rule, normalization, and missing-value behavior.
- Parameter meanings, fitted values, constraints, estimation method, and uncertainty.
- Assumptions, derivation or source, known failure modes, and conditions under which the equation should be disabled.
- Required input data, computational complexity, numerical stability, and implementation tests.
- Evidence card linking the exact equation/version to its chronological out-of-sample results.

Prefer modular, composable mathematical components with explicit input/output contracts. Examples include return and volatility estimators, order-flow imbalance, microprice, regime probabilities, change-point detection, Bayesian updating, state-space filters, calibrated probability mappings, and cost-aware decision thresholds. Each component must prove incremental value in an ablation against the same baseline. Do not assume a mathematically elegant equation is predictive.

Keep provenance and attribution. Respect source licenses and do not import proprietary weights, code, or restricted research materials without authorization. Knowledge transfer means documenting lawful equations, methods, and independently reproducible implementations—not obtaining private data or confidential intellectual property.

### Admission gates: positive evidence before sharing or promotion

Use staged admission:

- **Gate A — integrity:** data and labels are point-in-time correct; no leakage; definitions and code are reproducible; license is acceptable.
- **Gate B — predictive evidence:** on untouched chronological folds, probability scores improve versus the relevant baseline by a predeclared, practically meaningful margin. Report paired confidence intervals and uncertainty; do not infer a win from one favorable split.
- **Gate C — calibration:** probabilities are reliable overall and by material regime; calibration intercept/slope and reliability plots are acceptable; any recalibration is fitted only on past validation data and then frozen for the test.
- **Gate D — statistical credibility:** use dependence-aware block bootstrap or another justified method for serially dependent, overlapping 15-minute outcomes; account for repeated model/feature/hyperparameter trials (for example, false-discovery control or a pre-registered holdout); report effective sample size and power limitations.
- **Gate E — practical value:** after realistic execution costs, the candidate shows positive net expectancy with uncertainty bounds reported, acceptable drawdown/tail risk, sufficient coverage/liquidity, and operationally feasible latency and resource use. A positive point estimate alone is not enough.
- **Gate F — independent replication:** rerun from a clean environment and reproduce the result on a later time period or a separately held-out cohort before granting champion status.

A candidate may be useful as a **research-only module** even if it is not yet eligible to influence ensemble forecasts. Label its status precisely: inactive, support-role, research-only, shadow, probationary, or promoted. A model that fails a directional-prediction gate is not automatically discarded: record the failed task and move it to a suitable support role when it can contribute safely. Never describe a research-only model as proven or profitable.

### Model evaluation scorecard

Apply hard gates first; a weighted score must never compensate for leakage, invalid statistics, failed calibration, unacceptable licensing, or negative net practical value. For candidates that pass integrity gates, rank them using a transparent scorecard:

| Dimension | Suggested weight | What earns credit |
|---|---:|---|
| Historical out-of-sample performance | 25% | Repeatable improvement across chronological folds and later periods |
| Mathematical contribution / incremental value | 15% | Sound formulation, identifiable contribution, ablation-proven lift, stable parameters |
| Probability calibration | 15% | Reliable probabilities, low proper scoring loss, regime stability |
| Statistical validity and uncertainty | 15% | Dependence-aware inference, adequate effective sample, correction for multiple testing |
| Consistency and robustness | 15% | Similar performance across seeds, time periods, volatility/liquidity regimes; graceful degradation |
| Practical net value and operability | 15% | Positive cost-adjusted expectancy, manageable drawdown, coverage, latency, resource and maintenance costs |

Weights are ranking aids, not a substitute for evidence. Publish raw metrics alongside the score, missing-data coverage, uncertainty intervals, and gate outcomes. Do not rank candidates on a composite score if a required metric is unavailable.

### Consistency, drift, and retirement

- Track rolling and expanding out-of-sample performance, calibration drift, feature drift, regime-specific performance, and forecast coverage.
- Use predeclared review windows and minimum effective sample requirements; avoid reacting to a handful of losses or wins.
- Trigger shadowing, recalibration, or suspension when predeclared degradation thresholds are breached. Recalibration must use past data only.
- Remove a model from a specific task only after persistent, statistically credible degradation or a material operational/licensing failure. This is task-level demotion, not automatic deletion from the research hive; preserve its version, evidence, and reason.
- Promote replacements through the same gates. Keep a champion/challenger history and never silently overwrite a model's equation or parameters.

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

## Hive-wide model retention and support-role reassignment

**Core policy: underperformance on one prediction target is not a verdict on a model's overall usefulness.** The hive is a portfolio of specialized analytical capabilities, not a single leaderboard. Keep model code, equations, diagnostics, and experiment history unless there is a concrete safety, security, legal, licensing, or maintenance reason to remove them.

### Separate task performance from model value

Every model receives a task-specific evaluation. A weak BTC 15-minute directional score means only that it has not earned a directional forecasting role under the tested conditions. It does not establish that the model is useless for other tasks. Do not force every model to produce a YES/NO probability or give it a directional vote.

### Support-role assignments

When a model does not qualify for directional forecasting, evaluate it for one or more clearly scoped support roles:

| Support role | Example work | How contribution is measured |
|---|---|---|
| Data quality sentinel | Detect missing, stale, duplicated, misordered, or corrupted feeds; flag timestamp and candle alignment problems | Detection precision/recall, false-alert rate, time-to-detection |
| Feature engineer / researcher | Propose transformations, lag structures, interactions, robust normalization, and candidate features | Reproducible ablation lift on untouched chronological data |
| Volatility and risk analyst | Forecast realized volatility, tail risk, spread widening, liquidity stress, and adverse-move probability | Proper scoring rules, quantile loss, calibration, stress-period performance |
| Regime and change-point monitor | Identify trend, chop, volatility, liquidity, and structural-break regimes | Detection delay, false regime switches, stability and downstream value |
| Anomaly and event detector | Flag unusual order flow, liquidation bursts, quote dislocations, or feed anomalies | Precision/recall, lead time, alert usefulness, false positives |
| Calibration specialist | Diagnose overconfidence, underconfidence, drift, and regime-specific probability errors | Brier/log-loss improvement on later data without leakage |
| Ensemble critic | Find correlated errors, disagreement, fragile assumptions, and cases where the ensemble should abstain | Error-correlation reduction, useful abstention, improved reliability |
| Execution and cost analyst | Estimate spread, slippage, fill probability, depth consumption, latency, and exit quality | Forecast error versus realized paper execution; net-cost estimation accuracy |
| Research librarian / equation auditor | Normalize equations, document assumptions, reproduce published methods, test numerical stability | Reproducibility, test coverage, provenance completeness, useful verified modules |
| Simulation and test generator | Create edge cases, stress scenarios, synthetic diagnostics, and regression tests | Defect discovery, test coverage, reproducible failure detection |

These are examples, not automatic assignments. Select a role only when the model's architecture and evidence make it appropriate. A support model may report measurements, warnings, features, or research hypotheses; it must not silently become a trading signal.

### Reassignment lifecycle

1. Evaluate the model against a named task and target, not a vague overall rank.
2. If it misses the directional gate, preserve the result and identify what it does well (for example, volatility estimation, anomaly detection, calibration diagnostics, or data validation).
3. Run a role-fit trial with a defined input/output contract, baseline, metric, and time-bounded evaluation.
4. Promote it to a support role only when it demonstrates repeatable value for that role. Otherwise keep it as an inactive, documented research asset.
5. Reassess periodically and when new data, features, or methods become available. A model may move between roles or return to directional shadow testing, but must pass the relevant gates again.
6. Remove or archive it only for a documented reason such as unsafe behavior, invalid or unmaintainable code, incompatible licensing, security risk, or sustained lack of any useful contribution after reasonable role-fit trials.

### Hive integration and safeguards

- Use explicit task registries: model ID/version, assigned task, status, input schema, output schema, owner/maintainer, evaluation window, metrics, dependencies, and permitted downstream consumers.
- Keep support outputs typed and separated from directional probabilities. For example, a volatility estimate may adjust uncertainty or risk limits only through a separately validated integration.
- No support-role model gets an ensemble vote, changes a probability, suppresses an abstention, or triggers an order unless that exact downstream use passes its own chronological ablation and validation.
- Measure marginal contribution: compare the system with and without the module on the same timestamps, including false alerts, compute cost, latency, and maintenance burden.
- Prevent circular reinforcement. Models must not validate one another using predictions as if they were ground truth; labels and outcomes must come from independently sourced observations.
- Preserve disagreement. Do not average away useful uncertainty or reward consensus when the models share data, assumptions, or correlated errors.
- Keep a contribution ledger so useful discoveries from weaker predictors—features, equations, diagnostics, failure cases, and test cases—can benefit the entire hive with provenance intact.

The objective is to maximize the **total validated contribution of the hive**, not to maximize the number of directional predictors or punish models for being better at a different analytical task.

## Safety and promotion

- Research and paper execution only; live order placement remains disabled.
- No candidate is promoted from architecture reputation, benchmark rank on unrelated datasets, in-sample performance, or one favorable week.
- Model retirement requires persistent, statistically credible out-of-sample degradation; a single losing forecast is not sufficient.
- A replacement must pass the same tests as a new model version. Preserve prior versions and audit records.
- Hard risk limits, conservative costs, and explicit abstention remain mandatory.
