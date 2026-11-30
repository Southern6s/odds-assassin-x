# BTC Cross-Market Transfer Validation

This evaluator is the gate between cross-market research features and any
claim that they improve BTC 15-minute prediction.

## Paired comparison

For every candidate BTC forecast, compare against a BTC-only reference and
the contemporaneous Kalshi YES midpoint on the exact same matured
contract/forecast-time intersection. The evaluator reports unmatched and
immature rows rather than imputing them. Outcomes, resolution timestamps,
and market midpoints must agree across paired rows.

## Promotion discipline

- Forecast rows must be explicitly out-of-sample and timezone-aware.
- A contract is scored only after its resolution timestamp is at or before
  the scoring cutoff.
- Candidate, reference, and market baseline use identical observations.
- Report Brier score and log loss; compare candidate to both BTC-only
  reference and Kalshi market midpoint.
- PROMISING_NOT_PROVEN is a research status, not statistical significance,
  profitability, or permission to promote a model. It requires larger
  chronological walk-forward replication, regime checks, calibration review,
  and paper execution costs before adoption.
- Insufficient samples remain insufficient. No live trading or orders.

The caller is responsible for constructing truly chronological OOS forecasts
with training, feature selection, and calibration frozen before each test
window. This evaluator cannot repair leakage already present in input rows.
