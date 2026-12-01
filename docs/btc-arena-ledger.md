# BTC Arena append-only ledger

**Status:** paper-only event journal for the independent BTC model arena.  
**Live trading:** disabled; this module has no exchange order-submission path.

## What it records

A replay is created with immutable data-snapshot and execution-configuration hashes plus a frozen roster of model IDs, versions, and equal (or explicitly configured) starting virtual bankrolls. Each model receives a separate account namespace.

Append-only events include decisions, order intents, estimated fills, cancels, position snapshots, risk snapshots, and settlements. Every event has a caller-supplied idempotency key, a timezone-aware timestamp, canonical JSON payload, and a per-model SHA-256 hash chain. Identical retries are idempotent; reusing an event ID with different content is rejected. Events cannot be backdated relative to the previous event in that model account.

Accounts and event rows are protected against update/delete at the SQLite layer. A replay can transition only once from OPEN to SEALED. No new events can be appended after sealing. Hive reports are accepted only after sealing and are themselves immutable.

## Minimal use

```python
from engine.btc_arena_ledger import ArenaLedger

ledger = ArenaLedger("data/btc_arena.sqlite")
ledger.create_replay(
    "replay-2026-12-01-001",
    data_snapshot_hash="sha256-of-frozen-inputs",
    execution_config_hash="sha256-of-frozen-execution-config",
    created_at="2026-12-01T12:00:00Z",
    accounts=[
        {"model_id": "momentum", "model_version": "2.1", "starting_bankroll": 100},
        {"model_id": "reversal", "model_version": "1.4", "starting_bankroll": 100},
    ],
)
ledger.append_event(
    "replay-2026-12-01-001", "momentum",
    event_id="decision-0001", event_type="DECISION",
    occurred_at="2026-12-01T12:01:00Z",
    market_ticker="KXBTC15M-EXAMPLE",
    payload={"action": "ABSTAIN", "reason": "no_after_cost_edge"},
)
ledger.seal_replay("replay-2026-12-01-001", sealed_at="2026-12-01T12:15:00Z")
ledger.publish_hive_report(
    "replay-2026-12-01-001", "momentum",
    {"finding": "No positive edge in this regime"},
    published_at="2026-12-01T12:15:05Z",
)
```

## Integrity and boundaries

- This is an event journal and audit trail, not yet a complete cash/position projection engine. The simulator remains responsible for calculating fills, positions, cash/equity, fees, and P&L; those outputs should be recorded as event payloads/snapshots.
- A hash chain makes accidental or unauthorized edits detectable when independently verified; it is not a substitute for database access controls, backups, or externally anchored hashes.
- Equal starting virtual bankrolls do not imply a model can spend more than its available balance. The next account-projection layer must derive cash, exposure, drawdown, and insolvency from validated fills before this ledger is used as an account balance authority.
- Queue priority, market impact, and guaranteed fills are not modeled here. Estimated fills remain estimates.
- Hive reports are post-market research artifacts. They cannot alter sealed event history or promote a model; candidate improvements still require independent walk-forward and forward-paper evaluation.
