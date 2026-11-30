# BTC shared-brain integration

The shared-intelligence primitives are now connected to a BTC 15-minute
forecast scoring adapter. The adapter consumes out-of-sample prediction rows
from model competition, but accepts a row only when exchange/contract metadata
explicitly identifies a binary BTC contract, a 900-second event duration, and
a non-empty settlement source.

## Data flow

1. A model competition emits one prediction row per model and common
   out-of-sample market/forecast timestamp.
2. The adapter waits until `resolved_at <= scored_as_of`; unresolved forecasts
   are skipped and never enter the skill ledger.
3. Each eligible row is scored against the same decision-time Kalshi YES
   midpoint. Rows without that market baseline are skipped.
4. A stable hash of model, market ticker, forecast time, and resolution time
   makes append-only JSONL scoring idempotent across repeated workflow runs.
5. The adapter rebuilds SkillLedger snapshots from persisted events, so
   history survives process restarts and model challengers can be compared.

## Contract metadata required

Each prediction row must include `underlying_symbol` (BTC, BTC-USD, or XBT),
`event_duration_seconds: 900`, `is_binary: true`, and a non-empty
`settlement_source`. Missing metadata is an opt-out, not an assumption.
Prediction rows also require timezone-aware `forecast_at` and
`resolved_at`, a binary `outcome_yes`, a model probability, a market midpoint,
and a market ticker.

## Safety and limits

- BTC is the only target; Nasdaq and other crypto may remain auxiliary inputs.
- This is post-resolution research scoring, not live inference or execution.
- The append-only ledger is a research artifact; workflows must upload it as an
  artifact if it is to survive GitHub-hosted runner teardown.
- A repeated workflow must download the prior artifact before scoring to
  maintain a continuous history. If no prior ledger is supplied, it starts a
  fresh ledger and must not be described as lifetime skill.
- Small samples remain shadow/evaluating; this adapter never promotes a model
  or enables real-money trading.
- `paper_only=true`; `live_trading=false`.

## CLI

After a BTC-only model competition report is generated:

```bash
python -m engine.shared_brain_adapter \
  --predictions btc-competition.json \
  --ledger shared-brain-ledger.jsonl \
  --scored-as-of 2026-01-01T12:00:00Z
```

The report must contain `model_predictions`; those rows are marked
`out_of_sample: true` by the common-fold competition output. The adapter
requires that marker as well as the BTC contract metadata above.
