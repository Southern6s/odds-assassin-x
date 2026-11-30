# BTC Transfer Feature Dataset Adapter

This adapter makes the cross-market feature research usable by BTC model
competition datasets. It enriches each explicit binary 900-second BTC
contract forecast row with completed BTC/Nasdaq/crypto context bars as of
that row's forecast timestamp.

- BTC is the sole target; NQ/QQQ/ETH/SOL/XRP are context only.
- Future bars are excluded by the point-in-time feature builder.
- Missing/stale peers remain explicit null/status values.
- Stale or unavailable BTC source data causes abstention for that row.
- Only numeric feature fields are offered in the feature allowlist.
- Settlement labels are copied as metadata but never used in feature creation.
- The caller must still perform chronological walk-forward training and
  paired OOS validation against Kalshi's contemporaneous midpoint.

This is feature plumbing, not a trained model or evidence of predictive edge.
All use remains paper-only with live trading disabled.
