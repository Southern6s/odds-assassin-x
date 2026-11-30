"""Paired, matured BTC forecast ablations for cross-market feature research.

This module compares a BTC-only challenger against a BTC-only reference and
the contemporaneous Kalshi YES midpoint on identical matured OOS contracts.
It is an evaluator, not a trainer or trading system.
"""
from __future__ import annotations
from datetime import datetime, timezone
import math
from typing import Any, Iterable, Mapping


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


def _index(rows: Iterable[Mapping[str, Any]], *, as_of: datetime,
           label: str) -> tuple[dict[tuple[str, str], dict[str, Any]], int]:
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    immature = 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} rows must be mappings")
        if row.get("out_of_sample") is not True:
            continue
        symbol = str(row.get("underlying_symbol", "")).upper()
        duration = row.get("event_duration_seconds")
        if (symbol not in {"BTC", "BTC-USD", "XBT"}
                or isinstance(duration, bool) or duration != 900
                or row.get("is_binary") is not True
                or not isinstance(row.get("settlement_source"), str)
                or not row["settlement_source"].strip()):
            raise ValueError(f"{label} row must be an explicit binary BTC 15-minute contract with settlement source")
        ticker = row.get("market_ticker")
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError(f"{label} row requires market_ticker")
        forecast = _utc(row.get("forecast_at"), f"{label}.forecast_at")
        resolved = _utc(row.get("resolved_at"), f"{label}.resolved_at")
        if forecast >= resolved:
            raise ValueError("forecast_at must precede resolved_at")
        if resolved > as_of:
            immature += 1
            continue
        outcome = row.get("outcome_yes")
        if isinstance(outcome, bool) or outcome not in (0, 1):
            raise ValueError("outcome_yes must be binary 0 or 1")
        key = (ticker, forecast.isoformat())
        if key in indexed:
            raise ValueError(f"duplicate {label} forecast identity: {key}")
        indexed[key] = {
            "resolved_at": resolved.isoformat(),
            "outcome": int(outcome),
            "probability": _probability(row.get("model_probability"), f"{label}.model_probability"),
            "market_probability": _probability(row.get("market_yes_mid"), f"{label}.market_yes_mid"),
            "regime": str(row.get("regime", "unknown")),
        }
    return indexed, immature


def _scores(probabilities: list[float], outcomes: list[int]) -> dict[str, float]:
    n = len(outcomes)
    brier = sum((p-y) ** 2 for p, y in zip(probabilities, outcomes)) / n
    clipped = [min(1-1e-15, max(1e-15, p)) for p in probabilities]
    logloss = -sum(y*math.log(p)+(1-y)*math.log(1-p)
                   for p, y in zip(clipped, outcomes)) / n
    return {"brier": brier, "log_loss": logloss}


def evaluate_btc_transfer_ablation(
    reference_predictions: Iterable[Mapping[str, Any]],
    candidate_predictions: Iterable[Mapping[str, Any]],
    *,
    scored_as_of: str,
    minimum_observations: int = 100,
) -> dict[str, Any]:
    """Compare a transfer-feature candidate with reference and Kalshi baseline."""
    if isinstance(minimum_observations, bool) or not isinstance(minimum_observations, int) or minimum_observations < 1:
        raise ValueError("minimum_observations must be a positive integer")
    cutoff = _utc(scored_as_of, "scored_as_of")
    reference, reference_immature = _index(reference_predictions, as_of=cutoff, label="reference")
    candidate, candidate_immature = _index(candidate_predictions, as_of=cutoff, label="candidate")
    common = sorted(set(reference).intersection(candidate), key=lambda item: (item[1], item[0]))
    outcomes: list[int] = []
    reference_probs: list[float] = []
    candidate_probs: list[float] = []
    market_probs: list[float] = []
    regimes: dict[str, list[int]] = {}
    for key in common:
        ref, cand = reference[key], candidate[key]
        if ref["resolved_at"] != cand["resolved_at"] or ref["outcome"] != cand["outcome"]:
            raise ValueError("paired forecasts disagree on resolution or outcome")
        if ref["market_probability"] != cand["market_probability"]:
            raise ValueError("paired forecasts must use the same Kalshi market baseline")
        outcomes.append(ref["outcome"])
        reference_probs.append(ref["probability"])
        candidate_probs.append(cand["probability"])
        market_probs.append(ref["market_probability"])
        regimes.setdefault(ref["regime"], []).append(len(outcomes)-1)
    n = len(outcomes)
    result: dict[str, Any] = {
        "observations": n,
        "reference_only": len(set(reference) - set(candidate)),
        "candidate_only": len(set(candidate) - set(reference)),
        "reference_immature": reference_immature,
        "candidate_immature": candidate_immature,
        "scored_as_of": cutoff.isoformat(),
        "paper_only": True,
        "live_trading": False,
    }
    if n == 0:
        result.update({"status": "INSUFFICIENT_DATA", "metrics": {}})
        return result
    ref_scores = _scores(reference_probs, outcomes)
    cand_scores = _scores(candidate_probs, outcomes)
    market_scores = _scores(market_probs, outcomes)
    result["metrics"] = {
        "reference_btc_only": ref_scores,
        "candidate_with_transfer_features": cand_scores,
        "kalshi_market_midpoint": market_scores,
        "candidate_brier_improvement_vs_reference": ref_scores["brier"] - cand_scores["brier"],
        "candidate_brier_skill_vs_market": 1-cand_scores["brier"]/market_scores["brier"] if market_scores["brier"] > 0 else None,
        "candidate_log_loss_improvement_vs_reference": ref_scores["log_loss"] - cand_scores["log_loss"],
    }
    result["regime_observations"] = {name: len(indices) for name, indices in sorted(regimes.items())}
    if n < minimum_observations:
        result["status"] = "INSUFFICIENT_DATA"
    elif (ref_scores["brier"] > cand_scores["brier"]
          and market_scores["brier"] > cand_scores["brier"]
          and ref_scores["log_loss"] > cand_scores["log_loss"]):
        result["status"] = "PROMISING_NOT_PROVEN"
    else:
        result["status"] = "NO_DEMONSTRATED_IMPROVEMENT"
    return result
