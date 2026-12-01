# BTC 15-Minute Directional Research Dataset

**Scope:** BTC-USD only.  
**Input:** completed Coinbase Exchange BTC-USD 1-minute OHLCV candles.  
**Output:** quarter-hour-aligned BTC close-to-close direction samples.  
**Safety:** offline research only; no order placement; real-money trading remains disabled.

## Target definition

For a forecast timestamp (t), define:

[
Y_t = \mathbb{1}[C_{t+15m} > C_t]
]

where (C_t) is the close of the completed 1-minute BTC candle timestamped (t), and (C_{t+15m}) is the close of the completed candle timestamped exactly 15 minutes later. Equal or lower target closes are labelled 0 (not-up).

This is a generic BTC direction target. **It is not automatically equivalent to any Kalshi market's settlement condition.** Before using a dataset to evaluate a Kalshi contract, independently verify the exact ticker, threshold, reference source, observation time, rounding, and settlement rules. Keep this target separate from contract-level outcomes.

## Point-in-time features

Samples are emitted only at timestamps aligned to 900 seconds. The feature window contains 21 consecutive completed BTC 1-minute candles ending at the forecast timestamp. The feature allowlist is:

- 1-minute, 5-minute, and 20-minute close returns;
- 20-return realized volatility;
- latest completed candle intrabar range as a fraction of its open;
- latest completed candle volume z-score versus the preceding 20 candles.

All feature inputs have timestamps at or before the forecast timestamp. The target uses only the future endpoint close. Samples are skipped when the history window or any of the 15 future 1-minute candles is missing. Conflicting duplicate candles fail closed rather than being silently selected.

## Reproducibility

Input JSONL may contain peer assets or repeated artifact rows; only complete BTC-USD 1-minute records are eligible. Exact duplicate BTC candles are deduplicated. Conflicting duplicates for the same timestamp raise an error. Each output row records forecast and target timestamps, reference/target closes, return, binary target, feature schema version, and explicit safety flags.

## Usage

```bash
python -m engine.btc_15m_direction_dataset \
  --input data/btc_context_candles.jsonl \
  --output data/btc_15m_direction.jsonl
```

The summary reports skipped alignment/history/future windows and sample count. A zero-sample dataset exits nonzero. The resulting dataset is intended for chronological walk-forward experiments and baseline comparisons, not trade selection or a profitability claim.
