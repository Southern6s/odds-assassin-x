"""BTC 15-minute adapter between model competition and shared intelligence.

Only explicit, binary BTC contracts with a 900-second event window and a
known settlement source are eligible. Scores are written only after resolution,
against the contemporaneous Kalshi YES midpoint, and are idempotent by forecast.
This module is an offline paper-research ledger; it never places orders.
"""
from __future__ import annotations

from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from .shared_intelligence import SkillLedger


def _utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def _probability(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a probability")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{field} must be between 0 and 1")
    return result


def _eligible_btc_15m(row: Mapping[str, Any]) -> bool:
    symbol = str(row.get("underlying_symbol", "")).upper()
    duration = row.get("event_duration_seconds")
    return (
        symbol in {"BTC", "BTC-USD", "XBT"}
        and isinstance(duration, int) and not isinstance(duration, bool)
        and duration == 900
        and row.get("is_binary") is True
        and row.get("out_of_sample") is True
        and isinstance(row.get("settlement_source"), str)
        and bool(row["settlement_source"].strip())
    )


class SharedBrainAdapter:
    """Score matured BTC 15m OOS forecasts and persist a deduplicated ledger."""

    def __init__(self, ledger_path: str | Path, *, minimum_observations: int = 50):
        self.path = Path(ledger_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.minimum_observations = minimum_observations

    def _read_events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if not isinstance(item, dict) or not item.get("observation_id"):
                    raise ValueError(f"invalid shared-brain ledger row {line_number}")
                events.append(item)
        return events

    def score(
        self,
        predictions_by_model: Mapping[str, Iterable[Mapping[str, Any]]],
        *,
        scored_as_of: str,
    ) -> dict[str, Any]:
        cutoff = _utc(scored_as_of, "scored_as_of")
        existing = self._read_events()
        seen = {item["observation_id"] for item in existing}
        additions: list[dict[str, Any]] = []
        skipped = {"not_btc_15m": 0, "not_matured": 0, "missing_market_baseline": 0}

        for model, predictions in predictions_by_model.items():
            if not isinstance(model, str) or not model.strip():
                raise ValueError("model names must be non-empty strings")
            for row in predictions:
                if not _eligible_btc_15m(row):
                    skipped["not_btc_15m"] += 1
                    continue
                forecast_at = _utc(row.get("forecast_at"), "forecast_at")
                resolved_at = _utc(row.get("resolved_at"), "resolved_at")
                if forecast_at >= resolved_at:
                    raise ValueError("forecast_at must precede resolved_at")
                if resolved_at > cutoff:
                    skipped["not_matured"] += 1
                    continue
                if row.get("market_yes_mid") is None:
                    skipped["missing_market_baseline"] += 1
                    continue
                ticker = row.get("market_ticker")
                if not isinstance(ticker, str) or not ticker.strip():
                    raise ValueError("eligible prediction requires market_ticker")
                outcome = row.get("outcome_yes")
                if isinstance(outcome, bool) or outcome not in (0, 1):
                    raise ValueError("outcome_yes must be binary 0 or 1")
                probability = _probability(row.get("model_probability"), "model_probability")
                baseline = _probability(row.get("market_yes_mid"), "market_yes_mid")
                identity = "|".join((model, ticker, forecast_at.isoformat(), resolved_at.isoformat()))
                observation_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
                if observation_id in seen:
                    continue
                additions.append({
                    "observation_id": observation_id,
                    "model": model,
                    "market_ticker": ticker,
                    "forecast_at": forecast_at.isoformat(),
                    "resolved_at": resolved_at.isoformat(),
                    "scored_at": cutoff.isoformat(),
                    "probability": probability,
                    "outcome": int(outcome),
                    "baseline_probability": baseline,
                    "underlying_symbol": row["underlying_symbol"],
                    "event_duration_seconds": 900,
                    "settlement_source": row["settlement_source"],
                    "paper_only": True,
                    "live_trading": False,
                })
                seen.add(observation_id)

        if additions:
            with self.path.open("a", encoding="utf-8") as handle:
                for item in additions:
                    handle.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")

        all_events = existing + additions
        ledger = SkillLedger(minimum_observations=self.minimum_observations)
        for item in all_events:
            ledger.record(
                item["model"], item["probability"], item["outcome"],
                item["baseline_probability"], matured=True, out_of_sample=True,
            )
        return {
            "newly_scored": len(additions),
            "total_scored": len(all_events),
            "skipped": skipped,
            "model_skill": ledger.export(),
            "paper_only": True,
            "live_trading": False,
        }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score matured BTC 15m OOS predictions into the paper-only shared brain"
    )
    parser.add_argument("--predictions", required=True,
                        help="Model competition JSON containing model_predictions")
    parser.add_argument("--ledger", required=True, help="Append-only JSONL ledger path")
    parser.add_argument("--scored-as-of", required=True,
                        help="Timezone-aware ISO-8601 scoring cutoff")
    args = parser.parse_args(argv)
    try:
        report = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
        predictions = report.get("model_predictions")
        if not isinstance(predictions, dict):
            raise ValueError("competition report has no model_predictions mapping")
        result = SharedBrainAdapter(args.ledger).score(
            predictions, scored_as_of=args.scored_as_of
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.exit(2, f"Shared-brain scoring failed: {exc}\\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
