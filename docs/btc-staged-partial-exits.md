# BTC staged partial-exit research

`engine.scale_out` replays staged profit-taking plans for binary contracts.
Each level specifies a **net** profit-per-contract trigger and a fraction of
the original position to close. Fractions are measured against the original
size, not the shrinking remainder. The plan may intentionally leave a runner
open for later momentum, reversal, or settlement decisions.

## Execution assumptions

- Quotes must be timestamped and strictly chronological.
- A level triggers only after entry fees, exit fees, and the configured
  adverse slippage allowance are deducted.
- Simulated fills never exceed the displayed bid size at that timestamp.
- If depth is insufficient, the unfilled quantity remains pending and can be
  attempted against a later quote; it is not assumed filled.
- A quote is an optimistic displayed-depth estimate, not a guarantee of queue
  priority or execution. Results must be stress-tested with worse fills.
- The module is research-only. It does not submit orders; live trading remains
  disabled.

## Example research plan

A candidate plan might close 50% of the original position at a first net-profit
threshold, another 25% at a higher threshold, and leave 25% as a runner. These
are test parameters, not recommended live settings. Walk-forward evaluation
must compare them with full exits, no scale-out, and alternative schedules
using net P&L, drawdown, capital use, and missed-fill sensitivity.
