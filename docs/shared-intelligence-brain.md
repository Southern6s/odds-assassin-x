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

## Research basis
The design borrows from continual learning, experience replay, drift-aware
adaptation, and knowledge distillation. These methods address the stability /
plasticity problem: learning new information while retaining useful knowledge.
They must still be evaluated on this project's data and compute budget.
